import argparse
import jax
import jax.numpy as jnp
import numpy as np
import optax
from typing import NamedTuple, Any
from flax.training.train_state import TrainState
import distrax
import jaxmarl
from jaxmarl.wrappers.baselines import LogWrapper
import wandb
from hydra import initialize, compose
import os
from omegaconf import OmegaConf
import re
import time
from networks import LSTMEncoder, BeliefModel, ActorCritic, sample_hand_from_belief_learned
from utils import (
    batchify,
    unbatchify,
    save_model_checkpoint,
    get_cross_play_scores,
    plot_xp_matrix,
    generate_action_plots,
    evaluate_belief_models,
    log_convention_metrics,
    log_global_metrics,
    load_json_list,
)
from safetensors.flax import load_file
from flax.traverse_util import unflatten_dict
from conventions.base import BaseConventionRewardWrapper
from conventions.utils import get_verifier
import copy
from functools import partial

class Transition(NamedTuple):
    """
    Container for one step of experience in the rollout.
    
    All of these tensors are stored with a leading time dimension T when
    collected into a trajectory, and a batch dimension B = NUM_ACTORS.
    
    Attributes
    ----------
    done : jnp.ndarray
        Boolean flags indicating whether episode ended before this transition.
    action : jnp.ndarray
        Chosen actions for each actor.
    prev_action : jnp.ndarray
        Previous actions (used for convention-aware belief marginalisation).
    value : jnp.ndarray
        Baseline value estimates from critic.
    reward : jnp.ndarray
        Scalar rewards for each actor.
    log_prob : jnp.ndarray
        Log-probabilities of the chosen actions under current policy.
    obs : jnp.ndarray
        Observations for each actor.
    hand : jnp.ndarray
        Encoded private hand for each actor.
    info : jnp.ndarray
        Extra environment info (dict-like pytree from LogWrapper + convention wrapper).
    avail_actions : jnp.ndarray
        Mask of legal actions for each actor.
    env_state : Any
        Underlying environment state (kept at env batch shape E).
    hidden_state : Any
        Recurrent hidden state used by actor-critic.
    encoded_state : jnp.ndarray
        Encoded history representation from the belief model encoder.
    hand_plus_deck : jnp.ndarray
        Counts of card types in hand + deck (for belief model training).
    card_knowledge : jnp.ndarray
        Current player belief over possible cards (per card slot).
    convention: jnp.ndarray -- NOT USED NOW
        Convention for the transition.
    conv_action_idxs: jnp.ndarray
        Indexes of the convention actions for each transition.
    """
    done: jnp.ndarray
    action: jnp.ndarray
    prev_action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    hand: jnp.ndarray
    info: jnp.ndarray
    avail_actions: jnp.ndarray
    env_state: Any
    hidden_state: Any
    encoded_state: jnp.ndarray
    hand_plus_deck: jnp.ndarray
    card_knowledge: jnp.ndarray
    # convention: jnp.ndarray
    conv_action_idxs: jnp.ndarray


def main():
    args = parse_args()
    raw_path = args.experiment

    if not raw_path.startswith("config/") or not raw_path.endswith(".yaml"):
        raise ValueError(
            f"Expected experiment argument like 'config/name.yaml', got: {raw_path}"
        )

    config_name = raw_path[len("config/") : -len(".yaml")]

    # Tell Hydra where configs live and compose the chosen one
    with initialize(version_base=None, config_path="config"):
        cfg = compose(config_name=config_name)

        config = OmegaConf.to_container(cfg, resolve=True)
        update_config(config)

        if not config["HYP_TUNE"]:
            single_run(config)
        else:
            tune(config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        nargs="?",
        default="config/ippo.yaml",
        help="Experiment config name (e.g. ippo, obl, oblpiconv, oblbeliefconv)",
    )
    return parser.parse_args()


def update_config(config):
    num_agents = config["ENV_KWARGS"]["num_agents"]
    # If we are training only the belief model, override a bunch of config flags.
    if config["TRAIN_BELIEF_MODEL"]:
        assert config["TRAIN_POLICY"] is False
        config["OBL"] = True
        config["ACTING_PLAYER_ONLY"] = False
        config["BELIEF_MODEL_FOLDER"] = False
        config["NUM_STEPS"] = config["BM_NUM_STEPS"]
        config["TOTAL_TIMESTEPS"] = config["BM_TOTAL_TIMESTEPS"]

    # Configure OBL-specific behaviour.
    if config["OBL"]:
        # Public RNN is used so the recurrent state sees only public info.
        config["PUBLIC_RNN"] = True
        if config["ACTING_PLAYER_ONLY"]:
            # For OBL_APO, discounting and GAE need to be 1.0.
            assert config["k"] % num_agents == 0
            config["GAMMA"] = 1
            config["GAE_LAMBDA"] = 1
    else:
        # Without OBL, we always compute values for both acting and non-acting players.
        config["ACTING_PLAYER_ONLY"] = (
            False  # Necessary since GAE always uses values from the perspective of both acting and non-acting player
        )

    # If we use a public RNN, we also add FF streams with private info.
    if config["PUBLIC_RNN"]:
        config["ACTOR_FF_STREAM"] = True
        config["CRITIC_FF_STREAM"] = True

    # Derived configuration quantities.
    # NUM_ACTORS is number of per-player environments (one per player per env).
    config["NUM_ACTORS"] = num_agents * config["NUM_ENVS"]
    # NUM_UPDATES is total PPO-like update steps.
    config["NUM_UPDATES"] = (
        int(config["TOTAL_TIMESTEPS"]) // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    # Per-update minibatch size.
    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    # Split updates into outer loops for logging / XP evaluation.
    config["NUM_OUTER_UPDATES"] = config["NUM_UPDATES"] // config["LOG_INTERVAL"]
    config["NUM_UPDATES_PER_INNER_LOOP"] = (
        config["NUM_UPDATES"] // config["NUM_OUTER_UPDATES"]
    )
    # Number of available devices (usually GPUs).
    config["NUM_GPUS"] = jax.device_count()

    if config["CONVENTION_FILE"]:
        config["CONVENTIONS"] = load_json_list(os.path.join(
            "unit_conventions",
            config["CONVENTION_FILE"]
        ))

    config["NUM_CONVENTIONS"] = len(config["CONVENTIONS"])


def single_run(config):
    if config["SEED"] != False:
        seed = config["SEED"]
    else:
        seed = np.random.randint(10000)
    rng = jax.random.PRNGKey(seed)

    run_name, tags = get_run_name_and_tags(config)
    default_wandb_run_name = run_name + config["SUFFIX"]
    if config.get("RUN_NAME_OVERRIDE"):
        wandb_run_name = config["RUN_NAME_OVERRIDE"]
    else:
        wandb_run_name = default_wandb_run_name

    if config.get("RUN_NAME_SUFFIX"):
        wandb_run_name += "_" + config["RUN_NAME_SUFFIX"]

    run = wandb.init(
        name=wandb_run_name,
        tags=tags,
        config=config,
        mode=config["WANDB_MODE"],
    )
    wandb.define_metric("update_steps")                # axis variable
    # wandb.define_metric("*", step_metric="update_steps")
    wandb.run.log_code(".")
    with jax.disable_jit(False):
        train_jit = make_train(config, run_name, wandb_run_name)
        out = train_jit(rng)
        run.finish()


def tune(default_config):
    default_config["CHECKPOINTS"] = False
    default_config["TOTAL_TIMESTEPS"] = 1e9
    run_name, tags = get_run_name_and_tags(default_config)
    wandb_run_name = run_name + default_config["SUFFIX"]
    print('Default Config:', default_config)

    if default_config["SEED"] != False:
        default_seed = default_config["SEED"]
    else:
        default_seed = np.random.randint(10000)

    def objective():
        wandb.init(project="multi-sweeps")
        config = copy.deepcopy(default_config)
        for k, v in dict(wandb.config).items():
            config[k] = v

        print("running experiment with params:", config)
        
        rng = jax.random.PRNGKey(default_seed)
        train_jit = make_train(config, run_name, wandb_run_name)
        out = train_jit(rng)
    
    sweep_config = {
        "name": f"conv_action_masking_coef_sweep",
        "method": "grid",
        "metric": {
            "name": "Avg SP",
            "goal": "maximize",
        },
        "parameters": {
            "CONV_ACTION_MASKING_COEF": {
                "values": [
                    0.000001,
                    0.000005,
                    0.00001,
                    0.00005,
                    0.0001,
                    0.0005,
                    0.001,
                    0.005,
                    0.01,
                    0.05,
                    0.1,
                    0.2,
                    0.5,
                ]
            }
        }
    }

    wandb.login()
    sweep_id = wandb.sweep(
        sweep_config, entity="shshnkreddy", project="multi-sweeps"
    )
    wandb.agent(sweep_id, objective)


def get_run_name_and_tags(config):
    run_name = ""
    tags = []
    num_agents = str(config["ENV_KWARGS"]["num_agents"]) + "P"
    convention_name = os.path.splitext(config["CONVENTION_FILE"])[0]

    if config["TRAIN_POLICY"]:
        if config["OBL"]:
            # Determine the level first
            if config["BELIEF_MODEL_FOLDER"] is False:
                level = "1"
                tags += ["L1", "CountBM"]

            else:
                belief_model_filename = sorted(
                    [
                        f
                        for f in os.listdir(config["BELIEF_MODEL_FOLDER"])
                        if f.endswith(".safetensors")
                    ]
                )[0]
                # extract the number after 'L' and increment
                level = str(
                    int(re.search(r"L(\d+)", belief_model_filename).group(1)) + 1
                )
                tags += [f"L{level}"]

            # Now build the OBL name with the level included
            run_name += f"OBL{level}_{num_agents}"
            tags += [f"OBL{level}"]
            belief_model_filename = sorted(
                [
                    f
                    for f in os.listdir(config["BELIEF_MODEL_FOLDER"])
                    if f.endswith(".safetensors")
                ]
            )[0]
            level = str(int(re.search(r"L\d+", belief_model_filename).group()[1]) + 1)
            if config["CONV_AWARE_BELIEF_MODEL"] and convention_name:
                run_name += f"_BM_{convention_name}"
                tags += [f"BM_{convention_name}"]
            if config["CRITIC_CENTRALIZED"]:
                tags += ["CENTRAL"]
            else:
                tags += ["LOCAL"]
            if config["CONV_BELIEF_INJECTION"]:
                tags += ["_BELIEF_INJECTION"]

        elif config["CRITIC_CENTRALIZED"]:
            tags += ["MAPPO"]
            run_name += "_" + num_agents
            tags += [num_agents]
        else:
            run_name += "_" + num_agents
            tags += [num_agents]
            tags += ["IPPO"]

        if any(float(x) != 0.0 for x in config["R_MIX"]):
            if convention_name: # Only append if a convention name was found
                run_name += "_" + convention_name
                tags += [convention_name]

    elif config["TRAIN_BELIEF_MODEL"]:
        if config["ACTOR_CRITIC_FOLDER"] is False:
            level = 0
        else:
            actor_critic_filename = sorted(
                [
                    f
                    for f in os.listdir(config["ACTOR_CRITIC_FOLDER"])
                    if f.endswith(".safetensors")
                ]
            )[0]
            level = str(int(re.search(r"L(\d+)", actor_critic_filename).group(1)))
        run_name += f"BM{level}_" + num_agents
        tags += [f"BM{level}", num_agents]

        if convention_name:
            run_name += "_" + convention_name
            tags += [convention_name]

    return run_name, tags


def make_train(config, run_name, wandb_run_name):
    """
    Build the main training function for the OBL / PPO-style learner.

    Returns a callable:
        train(rng: jax.random.PRNGKey) -> dict
    """
    verifier, convention_strs = get_verifier(config)
    config["CONVENTIONS_STR"] = convention_strs

    env = make_hanabi_env(config, verifier)

    # Load (or initialise dummy) belief model params for each device.
    if config["BELIEF_MODEL_FOLDER"] == False:
        # Dummy zero params when not loading a trained belief model.
        belief_model_params_stacked = jnp.zeros(config["NUM_GPUS"])
    else:
        # Load multiple .safetensors belief model checkpoints and stack them.
        belief_model_filenames = sorted([f for f in os.listdir(config["BELIEF_MODEL_FOLDER"]) if f.endswith(".safetensors")])
        belief_model_params_list = [unflatten_dict(load_file(os.path.join(config["BELIEF_MODEL_FOLDER"], f)), sep=",") for f in belief_model_filenames]
        belief_model_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *belief_model_params_list[:config["NUM_GPUS"]])
        print("Loaded BeliefModel Weights from: ")
        for f in belief_model_filenames:
            print(os.path.join(config["BELIEF_MODEL_FOLDER"], f))

    # Similarly, load (or initialise dummy) actor-critic params for each device.
    if config["ACTOR_CRITIC_FOLDER"] == False:
        actor_critic_params_stacked = jnp.zeros(config["NUM_GPUS"])
    else:
        actor_critic_filenames = sorted([f for f in os.listdir(config["ACTOR_CRITIC_FOLDER"]) if f.endswith(".safetensors")])
        actor_critic_params_list = [unflatten_dict(load_file(os.path.join(config["ACTOR_CRITIC_FOLDER"], f)), sep=",") for f in actor_critic_filenames]
        actor_critic_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *actor_critic_params_list[:config["NUM_GPUS"]])
        print("Loaded ActorCritic Weights from: ")
        for f in actor_critic_filenames:
            print(f)

    linear_schedule_fn = partial(_linear_schedule, config=config)

    return partial(
        train_loop,
        env=env,
        verifier=verifier,
        config=config,
        actor_critic_params_stacked=actor_critic_params_stacked,
        belief_model_params_stacked=belief_model_params_stacked,
        linear_schedule_fn=linear_schedule_fn,
        run_name=run_name,
        wandb_run_name=wandb_run_name,
    )


def _linear_schedule(count, *, config):
    """
    Compute a linear learning rate schedule based on update step `count`.

    The LR decays from initial value to 0 over NUM_UPDATES.
    """
    frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
    return config["LR"] * frac


def make_hanabi_env(config, verifier):
    env_kwargs = dict(config["ENV_KWARGS"])
    env_kwargs["num_cards_of_rank"] = np.array(env_kwargs["num_cards_of_rank"])
    env = jaxmarl.make(config["ENV_NAME"], **env_kwargs)
    env = BaseConventionRewardWrapper(env=env, verifier=verifier, r_mix=config["R_MIX"])
    env = LogWrapper(env)
    return env


def train_loop(
    rng,
    *,
    env,
    verifier,
    config,
    actor_critic_params_stacked,
    belief_model_params_stacked,
    linear_schedule_fn,
    run_name,
    wandb_run_name,
):
    rng, _rng = jax.random.split(rng)
    _rng = jax.random.split(_rng, config["NUM_GPUS"])

    init_fn = partial(
        _get_init_update_state,
        env=env,
        config=config,
        linear_schedule_fn=linear_schedule_fn,
    )
    update_states = jax.pmap(init_fn, axis_name="devices")(
        _rng, actor_critic_params_stacked, belief_model_params_stacked
    )

    # Match your original structure: update_agents is jitted, then pmapped.
    update_agents_bound = partial(update_agents, env=env, verifier=verifier, config=config)
    pmapped_update = jax.pmap(update_agents_bound, axis_name="devices")

    wandb.log({
            "Avg SP": 0,
            "Min SP": 0,
            "Max SP": 0,
            "Avg XP": 0,
            "UpdateStep": 0
    })
    last_call_time = time.time()

    print("Number of GPUs: ", config["NUM_GPUS"])
    print("Number of outer updates: ", config["NUM_OUTER_UPDATES"])
    for i in range(config["NUM_OUTER_UPDATES"]):

        print('\n')
        print("Outer Update Step:", i+1)

        before_update = time.time()
        update_states = pmapped_update(update_states, jnp.arange(config["NUM_GPUS"]))
        jax.block_until_ready(update_states)
        now = time.time()
        print("Time for Update:", now-before_update)

        # GET ALL WEIGHTS ON ONE GPU
        update_states_one_gpu = jax.tree.map(lambda x: jax.device_put(x, jax.devices()[0]), update_states)
        train_states = update_states_one_gpu[0][0]
        actor_critic_params = [jax.tree.map(lambda x: x[j], train_states).params for j in range(config["NUM_GPUS"])]
        bm_train_states = update_states_one_gpu[0][1] # TODO
        update_steps = update_states_one_gpu[1][0]

        # Create WANDB DICT_TO_LOG
        dict_to_log = {}

        # COMPUTE SP AND XP SCORES
        if config["XP_LOGGING"] and not config["TRAIN_BELIEF_MODEL"]:

            for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]):
                rng, _rng = jax.random.split(rng)
                _log_eval_policy_metrics(
                    _rng,
                    conv_idx,
                    conv_str_repr,
                    actor_critic_params=actor_critic_params,
                    update_steps=update_steps,
                    dict_to_log=dict_to_log,
                    config=config,
                )

            rng, _rng = jax.random.split(rng)
            _log_eval_policy_metrics(
                _rng,
                -1,
                "All",
                actor_critic_params=actor_critic_params,
                update_steps=update_steps,
                dict_to_log=dict_to_log,
                config=config,
            )

        if config["TRAIN_BELIEF_MODEL"]:
            for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]):
                rng, _rng = jax.random.split(rng)
                _log_eval_bm_metrics(
                    _rng,
                    conv_idx,
                    conv_str_repr,
                    bm_train_states=bm_train_states,
                    train_states=train_states,
                    config=config,
                )

        # SAVE CHECKPOINT
        if config["CHECKPOINTS"] == False and i != config["NUM_OUTER_UPDATES"]-1:
            pass

        else:
            if config["TRAIN_POLICY"]:
                print("Save ActorCritic Weights")
                list_train_states = [jax.tree.map(lambda x: x[j], train_states) for j in range(config["NUM_GPUS"])]
                for process_id, train_state in enumerate(list_train_states):
                    save_model_checkpoint(train_state, run_name, wandb_run_name, process_id, config)

            if config["TRAIN_BELIEF_MODEL"]:
                print("Save BeliefModel Weights")
                list_bm_train_states = [jax.tree.map(lambda x: x[j], bm_train_states) for j in range(config["NUM_GPUS"])]
                for process_id, bm_train_state in enumerate(list_bm_train_states):
                    save_model_checkpoint(bm_train_state, run_name, wandb_run_name, process_id, config)

        # COMPUTE REMAINING TIME
        elapsed = now - last_call_time
        if i >= 2:
            remaining = elapsed * (config["NUM_OUTER_UPDATES"] - i+1) / 3600
        else:
            remaining = 0
        dict_to_log["Time remaining in hours"] = remaining
        last_call_time = time.time()

        # WANDB
        wandb.log(dict_to_log)

    return {"update_states": update_states}


def _get_init_update_state(
    rng,
    actor_critic_params,
    belief_model_params,
    *,
    env,
    config,
    linear_schedule_fn,
):
    """
    Initialise all state needed for training on a single device.

    This includes:
    - Actor-critic network and optimiser.
    - Belief model network and optimiser.
    - Environment states and RNGs.
    - Recurrent hidden states for actor-critic and belief model.

    Parameters
    ----------
    rng : jax.random.PRNGKey
        Random key for this device.
    actor_critic_params : pytree or dummy
        Pre-loaded params or dummy placeholder.
    belief_model_params : pytree or dummy
        Pre-loaded params or dummy placeholder.

    Returns
    -------
    (runner_state, update_steps)
        runner_state contains all live training state for this device.
    """
    # INIT ACTOR-CRITIC NETWORK
    ac_network = ActorCritic(env.action_space(env.agents[0]).n, config=config)

    # Observation shape for a single agent.
    obs_shape = env.observation_space(env.agents[0]).shape
    if not isinstance(obs_shape, tuple):
        # Ensure we always treat observation as tuple-shaped.
        obs_shape = (int(obs_shape),)
    print('Obs shape:', obs_shape)

    if config["ACTOR_CRITIC_FOLDER"] == False:
        # Freshly initialise actor-critic parameters.
        rng, _rng = jax.random.split(rng)
        init_x = (
            jnp.zeros((1, config["NUM_ACTORS"], *obs_shape)),  # obs
            jnp.zeros((1, config["NUM_ACTORS"], env.hand_size * env.num_colors * env.num_ranks)),  # hand
            jnp.zeros((1, config["NUM_ACTORS"])),  # done
            jnp.zeros((1, config["NUM_ACTORS"], env.action_space(env.agents[0]).n)),  # avail_actions
        )
        # Initial recurrent state for all actors.
        init_hidden_state = ActorCritic.initialize_hidden_state(
            config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
        )
        # Initialise parameters using a dummy forward pass.
        ac_network_params = ac_network.init(_rng, init_hidden_state, init_x)
    else:
        # Use loaded actor-critic parameters.
        ac_network_params = actor_critic_params

    # Configure optimizer for actor-critic (with optional LR annealing).
    if config["ANNEAL_LR"]:
        ac_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=linear_schedule_fn, eps=1e-5),
        )
    else:
        ac_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(config["LR"], eps=1e-5),
        )

    # TrainState tracks params, optimizer and apply_fn for actor-critic.
    train_state = TrainState.create(
        apply_fn=ac_network.apply,
        params=ac_network_params,
        tx=ac_tx,
    )

    # INIT BELIEF MODEL NETWORK
    # When training policy and without a pre-trained belief model,
    # we can use a simple count-based model.
    count_based = config["TRAIN_POLICY"] and not config["BELIEF_MODEL_FOLDER"]
    belief_model = BeliefModel(
        hidden_size=config["LAYER_WIDTH"],
        num_colors=env.num_colors,
        num_ranks=env.num_ranks,
        hand_size=env.hand_size,
        num_rnn_layers=config["NUM_RNN_LAYERS"],
        num_ff_layers_encoder=config["NUM_FF_LAYERS_ENCODER"],
        num_ff_layers_decoder=config["NUM_FF_LAYERS_DECODER"],
        count_based=count_based,
    )

    if config["BELIEF_MODEL_FOLDER"] == False:
        # Freshly initialise belief model parameters.
        init_x = (
            jnp.zeros((1, config["NUM_ACTORS"], *obs_shape)),  # obs
            jnp.zeros((1, config["NUM_ACTORS"])),  # done
            jnp.zeros((1, config["NUM_ACTORS"], env.hand_size * env.num_colors * env.num_ranks)),  # hand
            jnp.zeros((1, config["NUM_ACTORS"], env.num_colors * env.num_ranks)),  # hand_plus_deck
            jnp.zeros((1, config["NUM_ACTORS"], env.hand_size, env.num_colors * env.num_ranks)),  # card_knowledge
        )
        # Hidden state for belief model encoder.
        init_hidden = LSTMEncoder.initialize_hidden_state(
            config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
        )
        rng, _rng = jax.random.split(rng)
        # Initialise params via dummy decode call.
        bm_params = belief_model.init(_rng, (_rng, init_hidden), init_x)
    else:
        # Use loaded belief model params.
        bm_params = belief_model_params

    # Configure optimizer for belief model.
    if config["ANNEAL_LR"]:
        bm_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=linear_schedule_fn, eps=1e-5),
        )
    else:
        bm_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=config["BM_LR"], eps=1e-5),
        )

    # TrainState for belief model.
    bm_train_state = TrainState.create(
        apply_fn=belief_model.apply,
        params=bm_params,
        tx=bm_tx,
    )

    # INIT ENV
    # Reset NUM_ENVS independent environments.
    rng, _rng = jax.random.split(rng)
    rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
    obs_EO_, env_state_E_ = jax.vmap(env.reset)(rng_E_)
    # All actors start as "done" to ensure RNN/reset behaviour is correct.
    done_B = jnp.ones((config["NUM_ACTORS"]), dtype=bool)
    # Initial hidden state for actor-critic and belief model encoders.
    init_hidden_state_LBW_ = ActorCritic.initialize_hidden_state(
        config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
    )
    bm_init_hidden_state_LBW_ = LSTMEncoder.initialize_hidden_state(
        config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
    )
    # Previous action initialised to a special no-op index (20).
    prev_action_B = jnp.ones((config["NUM_ACTORS"],), dtype=int) * 20
    # Runner state will be threaded through the scan over environment steps.
    runner_state = (
        train_state,
        bm_train_state,
        env_state_E_,
        prev_action_B,
        obs_EO_,
        done_B,
        init_hidden_state_LBW_,
        bm_init_hidden_state_LBW_,
        rng,
    )

    # update_steps counts how many inner-loop updates we have performed.
    return (runner_state, 0)


def update_agents(
    update_state,
    process_id,
    *,
    env,
    verifier,
    config,
):
    """
    Perform NUM_UPDATES_PER_INNER_LOOP PPO / OBL updates on a single device.

    Parameters
    ----------
    update_state : tuple
        (runner_state, update_steps) from `_get_init_update_state`.
    process_id : int
        Index of this device (used for logging).

    Returns
    -------
    update_state : tuple
        Updated (runner_state, update_steps) after inner-loop updates.
    """
    update_step_fn = partial(
        _update_step,
        env=env,
        verifier=verifier,
        config=config,
        process_id=process_id,
    )
    update_state, metric = jax.lax.scan(
        update_step_fn, update_state, None, config["NUM_UPDATES_PER_INNER_LOOP"]
    )
    return update_state


def _update_step(
    update_runner_state,
    unused,
    *,
    env,
    verifier,
    config,
    process_id,
):
    """
    Single "outer" update step:
    1. Collect on-policy trajectories for NUM_STEPS.
    2. Optionally generate OBL fictitious rollouts.
    3. Compute returns / advantages.
    4. Run PPO-style updates (multiple epochs, minibatches).
    5. Log metrics to Weights & Biases.
    """
    # COLLECT TRAJECTORIES
    runner_state, update_steps = update_runner_state
    # Extract initial hidden states used to seed PPO updates.
    init_hidden_state_LBW_, bm_init_hidden_state_LBW_ = runner_state[-3], runner_state[-2]

    env_step_fn = partial(_env_step, env=env, verifier=verifier, config=config)

    # For on-policy rollouts, we use no predetermined actions (all -1).
    predetermined_actions_TB = -jnp.ones(
        (config["NUM_STEPS"], config["NUM_ACTORS"]), dtype=int
    )
    # Scan over environment steps to collect NUM_STEPS transitions.
    runner_state, traj_batch_TB_ = jax.lax.scan(
        env_step_fn, runner_state, predetermined_actions_TB, config["NUM_STEPS"]
    )

    # Unpack runner_state after trajectory collection.
    (
        train_state,
        bm_train_state,
        last_env_state_E_,
        prev_action_B,
        last_obs_EO_,
        last_done_B,
        last_hidden_state_LBW_,
        last_bm_hidden_state_LBW_,
        rng,
    ) = runner_state

    jax.experimental.io_callback(log_convention_metrics, None, traj_batch_TB_.info, process_id, jnp.arange(len(config["CONVENTIONS"])))
    env_reward = traj_batch_TB_.info["env_reward"].mean()
    convention_reward = traj_batch_TB_.info["convention_reward"].mean()

    # COLLECT FICTITIOUS ROLLOUTS (OBL)
    if config["TRAIN_POLICY"] and config["OBL"]:
        # Generate fictitious trajectories and BM metrics.
        fict_runner_state_T_, fict_traj_batch_TKB_, bm_metrics_TE_ = _get_fict_traj_batch(
            rng,
            traj_batch_TB_,
            train_state=train_state,
            bm_train_state=bm_train_state,
            last_bm_hidden_state_LBW_=last_bm_hidden_state_LBW_,
            env=env,
            verifier=verifier,
            config=config,
        )

        # Extract final env states and values for fictitious rollouts.
        (
            fict_last_env_state_TE_,
            _,
            fict_last_obs_TEO_,
            fict_last_done_TB,
            fict_last_hidden_state_TLBW,
            _,
            _,
        ) = fict_runner_state_T_

        # Compute TD targets per time step and per fictitious rollout.
        compute_targets_fn = partial(
            _compute_targets,
            env=env,
            verifier=verifier,
            config=config,
            train_state=train_state,
        )
        fict_targets_TKB = jax.vmap(
            compute_targets_fn, (0, 0, 0, 0, 0)
        )(
            fict_last_env_state_TE_,
            fict_last_obs_TEO_,
            fict_last_done_TB,
            fict_last_hidden_state_TLBW,
            fict_traj_batch_TKB_,
        )

        # For outer updates, we only keep first fictitious trajectory (k=0).
        traj_batch_TB_ = jax.tree.map(lambda x: x[:, 0], fict_traj_batch_TKB_)
        targets_TB = fict_targets_TKB[:, 0]
        gae_TB = targets_TB - traj_batch_TB_.value

    elif config["TRAIN_POLICY"] and not config["OBL"]:
        # Standard on-policy GAE without fictitious rollouts.
        targets_TB = _compute_targets(
            last_env_state_E_,
            last_obs_EO_,
            last_done_B,
            last_hidden_state_LBW_,
            traj_batch_TB_,
            env=env,
            verifier=verifier,
            config=config,
            train_state=train_state,
        )
        gae_TB = targets_TB - traj_batch_TB_.value

        # When not training BM (or not OBL), we use dummy BM metrics.
        bm_metrics_TE_ = {
            "valid_percentage_hands": jnp.ones(1),
            "entropy_legal": jnp.zeros(1),
            "entropy_count": jnp.zeros(1),
        }

    elif not config["TRAIN_POLICY"]:
        # Belief-model only training uses zero targets and advantages.
        targets_TB = jnp.zeros_like(traj_batch_TB_.value)
        gae_TB = jnp.zeros_like(traj_batch_TB_.value)

        bm_metrics_TE_ = {
            "valid_percentage_hands": jnp.ones(1),
            "entropy_legal": jnp.zeros(1),
            "entropy_count": jnp.zeros(1),
        }

    # UPDATE NETWORK (PPO + BM)
    update_state = (train_state, bm_train_state, init_hidden_state_LBW_, bm_init_hidden_state_LBW_, traj_batch_TB_, gae_TB, targets_TB, rng)
    update_epoch_fn = partial(_update_epoch, config=config, env=env)
    update_state, (loss_info, bm_loss_info) = jax.lax.scan(
        update_epoch_fn, update_state, None, config["UPDATE_EPOCHS"]
    )
    train_state, bm_train_state = update_state[0], update_state[1]
    metric_TB_ = traj_batch_TB_.info
    metric = jax.tree.map(lambda x: x[-1].mean(), metric_TB_)

    loss_info = jax.tree.map(lambda x: x.mean(), loss_info)
    bm_loss_info = jax.tree.map(lambda x: x.mean(), bm_loss_info)
    bm_metrics = jax.tree.map(lambda x: x.mean(), bm_metrics_TE_)

    metric["loss"] = {
        "total_loss": loss_info[0],
        "value_loss": loss_info[1][0],
        "loss_actor": loss_info[1][1],
        "entropy": loss_info[1][2],
        "clip_frac": loss_info[1][3],
        "ratio": loss_info[1][4],
        "conv_action_masking_loss": loss_info[1][5],
        "valid_percentage_hands": bm_metrics["valid_percentage_hands"],
        "entropy_learned_BM": bm_metrics["entropy_legal"],
        "entropy_count_BM": bm_metrics["entropy_count"],
        "loss_belief_model": bm_loss_info[0],
        "entropy_belief_model": bm_loss_info[1][0],
        "loss_count": bm_loss_info[1][1],
    }

    jax.experimental.io_callback(log_global_metrics, None, metric, update_steps, env_reward, convention_reward, process_id)
    rng = update_state[-1]
    update_steps = update_steps + 1

    runner_state = (train_state, bm_train_state, last_env_state_E_, prev_action_B, last_obs_EO_, last_done_B, last_hidden_state_LBW_, last_bm_hidden_state_LBW_, rng)

    update_runner_state = (runner_state, update_steps)
    return update_runner_state, None


def _env_step(
    runner_state,
    predetermined_action_B,
    *,
    env,
    verifier,
    config,
):
    """
    One environment step used inside `jax.lax.scan`.

    This function:
    - Selects an action for each actor (or uses predetermined action).
    - Encodes history with the belief model.
    - Steps the environment.
    - Packs everything into a Transition object.
    """
    train_state, bm_train_state, env_state_E_, prev_action_B, obs_EO_, done_B, hidden_state_LBW_, bm_hidden_state_LBW_, rng = runner_state # Could make obs and done either both batches or both dicts

    # SELECT ACTION
    avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state.env_state)
    get_available_actions_fn = partial(
        verifier.get_available_actions,
        env.agents,
        mask_type=config["CONV_PI_INJECTION"],
    )
    avail_actions_EA_ = jax.vmap(get_available_actions_fn, (0, 0))(
        env_state_E_.env_state.env_state, avail_actions_EA_
    )

    avail_actions_BA = jax.lax.stop_gradient(
        batchify(avail_actions_EA_, env.agents, config["NUM_ACTORS"])
    )
    # Batchify observations from E×P dict to B×O array.
    obs_BO = batchify(obs_EO_, env.agents, config["NUM_ACTORS"])
    # Extract hands (E×P×H×C×R) and reshape into B×H×X representation.
    hand_EPHCR = env_state_E_.env_state.env_state.player_hands
    hand_BHX = hand_EPHCR.swapaxes(0, 1).reshape(
        (config["NUM_ACTORS"], hand_EPHCR.shape[2], -1)
    )
    # Extract deck and broadcast across players.
    deck_EDCR = env_state_E_.env_state.env_state.deck
    deck_BDX = jnp.stack([deck_EDCR] * env.num_agents).reshape(
        (config["NUM_ACTORS"], deck_EDCR.shape[1], -1)
    )
    # hand_plus_deck_BX is counts of each card type in hand + deck.
    hand_plus_deck_BX = hand_BHX.sum(axis=1) + deck_BDX.sum(axis=1)
    # Flatten hand into B×Y vector.
    hand_BY = hand_BHX.reshape((config["NUM_ACTORS"], -1))
    # Card knowledge (belief over card types for each card slot).
    card_knowledge_EPHX = env_state_E_.env_state.env_state.card_knowledge
    card_knowledge_BHX = card_knowledge_EPHX.swapaxes(0, 1).reshape(
        (config["NUM_ACTORS"],) + card_knowledge_EPHX.shape[2:]
    )

    # Actor-critic network input: add leading time dimension of size 1.
    ac_in_1B_ = (obs_BO[None], hand_BY[None], done_B[None], avail_actions_BA[None])
    # Forward pass through actor-critic to get new hidden state, logits and values.
    next_hidden_state_LBW_, action_logits_1BA, value_1B = train_state.apply_fn(
        train_state.params, hidden_state_LBW_, ac_in_1B_
    )
    action_logits_BA = action_logits_1BA.squeeze()
    value_B = value_1B.squeeze()
    # Build categorical policy distribution over actions.
    pi_BA_ = distrax.Categorical(action_logits_BA)
    # Sample actions unless predetermined actions are provided.
    rng, _rng = jax.random.split(rng)
    sampled_action_B = pi_BA_.sample(seed=_rng)
    # If predetermined_action_B == -1, use sampled action; otherwise override.
    action_B = sampled_action_B * (predetermined_action_B == -1) + predetermined_action_B * (
        predetermined_action_B != -1
    )
    log_prob_B = pi_BA_.log_prob(action_B)
    # Unbatch actions back into env dict form (E×P).
    env_act_E1_ = unbatchify(action_B, env.agents, config["NUM_ENVS"], env.num_agents)
    env_act_E_ = jax.tree.map(lambda x: x.squeeze(), env_act_E1_)

    # Encode history TODO DURING FICTITIOUS ROLLOUTS THIS DOESN'T NEED TO BE COMPUTED!!!
    next_bm_hidden_state_LBW_, encoded_state_BW = bm_train_state.apply_fn(
        bm_train_state.params,
        bm_hidden_state_LBW_,
        obs_BO,
        done_B,
        method=BeliefModel.encode,
    )

    # STEP ENV
    rng, _rng = jax.random.split(rng)
    rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
    # Step all environments in parallel.
    next_obs_EO_, next_env_state_E_, reward_E_, next_done_E_, info_EP_ = jax.vmap(
        env.step, in_axes=(0, 0, 0)
    )(rng_E_, env_state_E_, env_act_E_)
    # Batchify rewards and dones.
    reward_B = batchify(reward_E_, env.agents, config["NUM_ACTORS"]).squeeze()
    next_done_B = batchify(next_done_E_, env.agents, config["NUM_ACTORS"]).squeeze()
    # Re-shape info dict to B dimension.
    # Most info leaves are (E, P) and can be reshaped to (B,).
    # But `info["all_info"][k]` is (E, P, J) where J=num_verifiers; we must
    # preserve the trailing J axis. Otherwise, when J==1 it gets flattened
    # into B and downstream `take(i, axis=-1)` slices the actor axis.
    info_all_EPJ = info_EP_["all_info"]
    info_B_ = {
        **jax.tree.map(
            lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"])),
            {k: v for k, v in info_EP_.items() if k != "all_info"},
        ),
        "all_info": jax.tree.map(
            lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"], x.shape[-1])),
            info_all_EPJ,
        ),
    }
    # Get convention action indexes for each environment
    _conv_action_idxs_E = jax.vmap(verifier.get_conv_action_idxs_for_loss)(env_state_E_.env_state.env_state)
    conv_action_idxs_E = {i: _conv_action_idxs_E for i in env.agents}
    conv_action_idxs_B = batchify(conv_action_idxs_E, env.agents, config["NUM_ACTORS"]).squeeze()
    # Package step data into Transition (still single time step).
    transition_B_ = Transition(
        done_B,
        action_B,
        prev_action_B,
        value_B,
        reward_B,
        log_prob_B,
        obs_BO,
        hand_BY,
        info_B_,
        avail_actions_BA,
        env_state_E_,  # Technically doesn't have leading dimension B, but E. Doesn't matter though, as not used in gradient updates.
        hidden_state_LBW_,
        encoded_state_BW,
        hand_plus_deck_BX,
        card_knowledge_BHX,
        # convention_B,
        conv_action_idxs_B,
    )
    # Update runner state with next env and network states.
    runner_state = (
        train_state,
        bm_train_state,
        next_env_state_E_,
        action_B,
        next_obs_EO_,
        next_done_B,
        next_hidden_state_LBW_,
        next_bm_hidden_state_LBW_,
        rng,
    )
    return runner_state, transition_B_


def _get_fict_traj_batch(
    rng,
    traj_batch_TB_,
    *,
    train_state,
    bm_train_state,
    last_bm_hidden_state_LBW_,
    env,
    verifier,
    config,
):
    """
    Construct OBL fictitious trajectories by:
    1. Sampling fictitious private hands / decks from the belief model.
    2. Recomputing observations consistent with those hands.
    3. Rolling out k-step fictitious trajectories under the current policy.
    """
    # Sample fictitious states / obs for each time step T.
    rng, _rng = jax.random.split(rng)
    rng_T_ = jax.random.split(_rng, config["NUM_STEPS"])
    sample_fn = partial(
        _sample_fict_state_and_obs,
        bm_train_state=bm_train_state,
        env=env,
        config=config,
    )
    fict_env_state_TE_, fict_obs_TEO_, bm_metrics_TE_ = jax.vmap(
        sample_fn, (0, 0)
    )(traj_batch_TB_, rng_T_)

    # Extract some fields from original trajectories.
    done_TB, hidden_state_TLBW_, prev_action_TB, action_TB = (
        traj_batch_TB_.done,
        traj_batch_TB_.hidden_state,
        traj_batch_TB_.prev_action,
        traj_batch_TB_.action,
    )

    # Dummy BM hidden state for fictitious rollouts (we already sampled).
    rng, _rng = jax.random.split(rng)
    rng_T_ = jax.random.split(_rng, config["NUM_STEPS"])
    bm_hidden_state_TLBW_ = jax.tree.map(
        lambda x: jnp.zeros((config["NUM_STEPS"],) + x.shape),
        last_bm_hidden_state_LBW_,
    )  # Dummy, as it doesn't matter anymore after the fictitious state is already sampled.
    # Construct runner state per time step (T×(...)).
    fict_runner_state_T_ = (
        fict_env_state_TE_,
        prev_action_TB,
        fict_obs_TEO_,
        done_TB,
        hidden_state_TLBW_,
        bm_hidden_state_TLBW_,
        rng_T_,
    )

    # predetermined_actions_TKB has T steps, K fict steps, B actors.
    predetermined_actions_TKB = -jnp.ones(
        (config["NUM_STEPS"], config["k"], config["NUM_ACTORS"]), dtype=int
    )
    # First fictitious step uses the actual action taken in the real trajectory.
    predetermined_actions_TKB = predetermined_actions_TKB.at[:, 0].set(
        action_TB
    )

    # Vectorise fictitious rollouts over time dimension T.
    scanned_fn = partial(
        _scanned_env_step,
        env=env,
        verifier=verifier,
        config=config,
    )
    fict_runner_state_T_, fict_traj_batch_TKB_ = jax.vmap(
        scanned_fn, (None, None, 0, 0)
    )(train_state, bm_train_state, fict_runner_state_T_, predetermined_actions_TKB)
    return fict_runner_state_T_, fict_traj_batch_TKB_, bm_metrics_TE_


def _compute_targets(
    last_env_state_E_,
    last_obs_EO_,
    last_done_B,
    last_hidden_state_LBW_,
    traj_batch_TB_,
    *,
    env,
    verifier,
    config,
    train_state,
):
    """
    Compute TD(λ) / GAE targets given the last value estimate and trajectory.

    FIX: match the *exact* avail-actions construction used in `_env_step`,
    including convention-based masking via `verifier.get_available_actions`.
    """
    # Batchify last observation and construct critic input.
    last_obs_BO = batchify(last_obs_EO_, env.agents, config["NUM_ACTORS"])

    # Underlying Hanabi state (E axis) inside wrappers
    hanabi_state_E = last_env_state_E_.env_state.env_state

    # Flatten hands into B×Y to match `_env_step` / actor-critic input.
    last_hand_EPHCR = hanabi_state_E.player_hands
    last_hand_BY = last_hand_EPHCR.swapaxes(0, 1).reshape((config["NUM_ACTORS"], -1))

    # Legal moves (E×P×A), then apply the same convention masking as in `_env_step`.
    avail_actions_EA = jax.vmap(env.get_legal_moves)(hanabi_state_E)
    get_available_actions_fn = partial(
        verifier.get_available_actions,
        env.agents,
        mask_type=config["CONV_PI_INJECTION"],
    )
    avail_actions_EA = jax.vmap(get_available_actions_fn, (0, 0))(
        hanabi_state_E, avail_actions_EA
    )

    # Batchify to B×A and stop gradients, matching `_env_step`.
    avail_actions_BA = jax.lax.stop_gradient(
        batchify(avail_actions_EA, env.agents, config["NUM_ACTORS"])
    )

    ac_in_1B_ = (
        last_obs_BO[None],
        last_hand_BY[None],
        last_done_B[None],
        avail_actions_BA[None],
    )

    # Compute last value estimate at time T.
    _, _, last_value_1B = train_state.apply_fn(
        train_state.params, last_hidden_state_LBW_, ac_in_1B_
    )
    last_value_B = last_value_1B.squeeze()

    # GAE / TD(lambda) targets.
    targets_TB = _compute_targets_from_gae(
        traj_batch_TB_, last_value_B, last_done_B, config=config
    )
    return targets_TB



def _compute_targets_from_gae(traj_batch_TB_, last_value_B, last_done_B, *, config):
    """
    Classic GAE computation scanned backwards over time.
    """
    def _get_gae(gae_and_next_value_B_, transition_B_):
        gae_B, next_value_B, next_done_B = gae_and_next_value_B_
        done_B, value_B, reward_B = (
            transition_B_.done,
            transition_B_.value,
            transition_B_.reward,
        )
        delta_B = (
            reward_B
            + config["GAMMA"] * next_value_B * (1 - next_done_B)
            - value_B
        )
        gae_B = (
            delta_B
            + config["GAMMA"]
            * config["GAE_LAMBDA"]
            * (1 - next_done_B)
            * gae_B
        )
        return (gae_B, value_B, done_B), gae_B

    # Initial GAE state uses last value and done.
    init_B_ = (jnp.zeros_like(last_value_B), last_value_B, last_done_B)
    # Scan backwards over time dimension using reverse=True.
    _, gae_TB = jax.lax.scan(
        _get_gae,
        init_B_,
        traj_batch_TB_,
        reverse=True,
        unroll=16,
    )
    # Targets are V + advantage.
    return gae_TB + traj_batch_TB_.value


def _sample_fict_state_and_obs(
    traj_batch_B_,
    rng,
    *,
    bm_train_state,
    env,
    config,
):
    """
    For a single time step B, sample a new env_state and obs consistent
    with agent's belief about the acting player's hand.
    """
    # Acting player index per environment (E).
    acting_player_idx_E = jax.vmap(
        lambda x: jnp.nonzero(x, size=1)[0][0]
    )(traj_batch_B_.env_state.env_state.env_state.cur_player_idx)

    if config["CONV_BELIEF_INJECTION"]:
        # # For convention-aware belief marginalisation, we use previous actions.
        # log_env_state_E_ = traj_batch_B_.env_state
        # conv_env_state_E_ = log_env_state_E_.env_state
        # card_knowledge_EPHX = jax.vmap(belief_marginalizer.marginalize, (0,0))(conv_env_state_E_, acting_player_idx_E)
        raise NotImplementedError("Convention-aware belief marginalisation not implemented yet")

    card_knowledge_EPHX = traj_batch_B_.env_state.env_state.env_state.card_knowledge

    # Sample new hands / decks from the belief model.
    fict_env_state_E_, bm_metrics_E_ = sample_hand_from_belief_learned(
        bm_train_state,
        rng,
        traj_batch_B_.env_state.env_state.env_state,
        traj_batch_B_.encoded_state,
        traj_batch_B_.obs,
        acting_player_idx_E,
        card_knowledge_EPHX,
    )
    # Re-wrap into LogWrapper state (env_state + logging info).
    fict_conv_env_state_E_ = traj_batch_B_.env_state.env_state.replace(env_state=fict_env_state_E_)
    fict_env_state_E_ = traj_batch_B_.env_state.replace(env_state=fict_conv_env_state_E_)  # wrappers are so gnarly...

    # Extract hands and flatten to E×P×Y.
    fict_hands_EPHCR = fict_env_state_E_.env_state.env_state.player_hands
    fict_hands_EPY = fict_hands_EPHCR.reshape(fict_hands_EPHCR.shape[:2] + (-1,))

    def other_hands(aidx):
        """
        Rotate hands so viewpoint `aidx` sees all others' hands
        concatenated into a single vector.
        """
        hands_from_self_EPY = jnp.roll(
            fict_hands_EPY, -aidx, axis=1
        )
        other_hands_EZ = hands_from_self_EPY[:, 1:].reshape(
            (hands_from_self_EPY.shape[0], -1)
        )
        return other_hands_EZ

    # For each player, construct new observation with replaced private component.
    other_hands_PEZ = jnp.stack(
        [other_hands(aidx) for aidx in range(env.num_agents)]
    )
    obs_PEO = traj_batch_B_.obs.reshape(
        other_hands_PEZ.shape[:2] + (-1,)
    )
    fict_obs_PEO = obs_PEO.at[:, :, : other_hands_PEZ.shape[-1]].set(
        other_hands_PEZ
    )
    fict_obs_BO = fict_obs_PEO.reshape((config["NUM_ACTORS"], -1))
    fict_obs_EO_ = unbatchify(
        fict_obs_PEO, env.agents, config["NUM_ENVS"], env.num_agents
    )

    return fict_env_state_E_, fict_obs_EO_, bm_metrics_E_


def _scanned_env_step(
    train_state,
    bm_train_state,
    fict_runner_state,
    predetermined_actions_KB,
    *,
    env,
    verifier,
    config,
):
    """
    For a single time step, run k-step fictitious rollout with fixed
    action at step 0, and policy-driven actions afterwards.
    """
    fict_runner_state = (train_state, bm_train_state) + fict_runner_state
    env_step_fn = partial(_env_step, env=env, verifier=verifier, config=config)
    fict_runner_state, fict_traj_batch_KB_ = jax.lax.scan(
        env_step_fn, fict_runner_state, predetermined_actions_KB, config["k"]
    )
    # Return runner_state without train_state / bm_train_state.
    return fict_runner_state[2:], fict_traj_batch_KB_


def _update_epoch(
    update_state,
    unused,
    *,
    config,
    env,
):
    """
    Run one PPO epoch: shuffle data, split into minibatches, and apply
    actor-critic and belief model updates.
    """
    (
        train_state,
        bm_train_state,
        init_hidden_state_LBW_,
        bm_init_hidden_state_LBW_,
        traj_batch_TB_,
        gae_TB,
        targets_TB,
        rng,
    ) = update_state

    # Shuffle actors for each epoch and create minibatches.
    rng, _rng = jax.random.split(rng)
    batch = (
        init_hidden_state_LBW_,
        bm_init_hidden_state_LBW_,
        traj_batch_TB_,
        gae_TB,
        targets_TB,
    )

    # Shuffle along the batch axis (B dimension).
    permutation = jax.random.permutation(
        _rng, config["NUM_ACTORS"]
    )
    shuffled_batch = jax.tree.map(
        lambda x: jnp.take(x, permutation, axis=1), batch
    )
    # Split shuffled batch into NUM_MINIBATCHES along B dimension.
    minibatches = jax.tree.map(
        lambda x: jnp.swapaxes(
            jnp.reshape(
                x,
                [x.shape[0], config["NUM_MINIBATCHES"], -1]
                + list(x.shape[2:]),
            ),
            1,
            0,
        ),
        shuffled_batch,
    )

    # IMPORTANT: this is the same `_rng` as your nested version, reused
    # inside BM apply_fn as well.
    update_minbatch_fn = partial(
        _update_minbatch,
        config=config,
        env=env,
        bm_rng_key=_rng,
    )

    # Scan over all minibatches in this epoch.
    (train_state, bm_train_state), (
        total_loss,
        bm_total_loss,
    ) = jax.lax.scan(
        update_minbatch_fn, (train_state, bm_train_state), minibatches
    )
    update_state = (
        train_state,
        bm_train_state,
        init_hidden_state_LBW_,
        bm_init_hidden_state_LBW_,
        traj_batch_TB_,
        gae_TB,
        targets_TB,
        rng,
    )
    return update_state, (total_loss, bm_total_loss)


def _update_minbatch(
    train_states,
    batch_info,
    *,
    config,
    env,
    bm_rng_key,
):
    """
    Single PPO minibatch update for actor-critic and belief model.

    This function computes:
    - Policy loss (clipped surrogate objective).
    - Value loss (clipped value function).
    - Entropy bonus.
    - Belief model losses (legal card and count predictions).
    """
    train_state, bm_train_state = train_states
    (
        init_hidden_state_LMW_,
        bm_init_hidden_state_LMW_,
        traj_batch_TM_,
        gae_TM,
        targets_TM,
    ) = batch_info

    if config["TRAIN_POLICY"]:
        # Compute gradients for actor-critic.
        grad_fn = jax.value_and_grad(
            partial(
                _ac_loss_fn,
                train_state=train_state,
                traj_batch_TM_=traj_batch_TM_,
                init_hidden_state_LMW_=init_hidden_state_LMW_,
                gae_TM=gae_TM,
                targets_TM=targets_TM,
                config=config,
            ),
            has_aux=True,
        )
        total_loss, grads = grad_fn(
            train_state.params,
        )
        train_state = train_state.apply_gradients(grads=grads)
    else:
        # If not training policy, no-op loss.
        total_loss = (0, (0, 0, 0, 0, 0, 0, 0))

    if config["TRAIN_BELIEF_MODEL"]:
        # Compute gradients for belief model.
        bm_grad_fn = jax.value_and_grad(
            partial(
                _bm_loss_fn,
                bm_train_state=bm_train_state,
                bm_init_hidden_state_LMW_=bm_init_hidden_state_LMW_,
                traj_batch_TM_=traj_batch_TM_,
                config=config,
                env=env,
                rng_key=bm_rng_key,
            ),
            has_aux=True,
        )
        bm_total_loss, bm_grads = bm_grad_fn(
            bm_train_state.params,
        )
        bm_train_state = bm_train_state.apply_gradients(
            grads=bm_grads
        )
    else:
        bm_total_loss = (0, (0, 0))

    return (train_state, bm_train_state), (
        total_loss,
        bm_total_loss,
    )


def _ac_loss_fn(
    params,
    *,
    train_state,
    traj_batch_TM_,
    init_hidden_state_LMW_,
    gae_TM,
    targets_TM,
    config,
):
    """
    Compute actor-critic total loss and diagnostics.
    """
    # Mask over actors where more than one legal action exists.
    actor_mask_TM = (1 < traj_batch_TM_.avail_actions.sum(axis=-1))
    critic_mask_TM = 1 + jnp.zeros_like(actor_mask_TM)
    if config["ACTING_PLAYER_ONLY"]:
        # For OBL_APO, critic only trained on acting states.
        critic_mask_TM *= actor_mask_TM

    # RERUN NETWORK on stored obs/hand/done/avail-actions.
    _, action_logits_TMA, value_TM = train_state.apply_fn(
        params,
        init_hidden_state_LMW_,
        (
            traj_batch_TM_.obs,
            traj_batch_TM_.hand,
            traj_batch_TM_.done,
            traj_batch_TM_.avail_actions,
        ),
    )
    pi_TMA_ = distrax.Categorical(action_logits_TMA)
    log_prob_TM = pi_TMA_.log_prob(traj_batch_TM_.action)

    # CALCULATE CRITIC LOSS (clipped value).
    value_pred_clipped_TM = traj_batch_TM_.value + (
        value_TM - traj_batch_TM_.value
    ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
    value_losses_TM = jnp.square(value_TM - targets_TM)
    value_losses_clipped_TM = jnp.square(
        value_pred_clipped_TM - targets_TM
    )
    value_losses_TM = jnp.maximum(
        value_losses_TM, value_losses_clipped_TM
    )
    value_loss = 0.5 * (critic_mask_TM * value_losses_TM).sum() / critic_mask_TM.sum()

    # CALCULATE ACTOR LOSS (clipped surrogate).
    logratio_TM = log_prob_TM - traj_batch_TM_.log_prob
    ratio_TM = jnp.exp(logratio_TM)
    gae_mean = jnp.sum(actor_mask_TM * gae_TM) / actor_mask_TM.sum()
    gae_std = jnp.sqrt(
        jnp.sum(actor_mask_TM * (gae_TM - gae_mean) ** 2)
        / actor_mask_TM.sum()
    )
    gae_normalized_TM = (gae_TM - gae_mean) / (gae_std + 1e-10)
    actor_losses_TM = ratio_TM * gae_normalized_TM
    actor_losses_clipped_TM = (
        jnp.clip(
            ratio_TM,
            1.0 - config["CLIP_EPS"],
            1.0 + config["CLIP_EPS"],
        )
        * gae_normalized_TM
    )
    actor_losses_TM = -jnp.minimum(
        actor_losses_TM, actor_losses_clipped_TM
    )
    actor_loss = (
        actor_mask_TM * actor_losses_TM
    ).sum() / actor_mask_TM.sum()

    # conv action masking loss
    conv_applies_TM = traj_batch_TM_.info["convention_applies"]
    conv_not_applies_TM = 1.0 - jnp.asarray(conv_applies_TM).astype(jnp.float32)

    conv_action_idxs_TMA = traj_batch_TM_.conv_action_idxs

    # get probs for all actions
    prob_TMA = jax.nn.softmax(action_logits_TMA, axis=-1)

    # Probability of taking the convention action at each step
    prob_conv_action_TM = (prob_TMA * conv_action_idxs_TMA).sum(axis=-1)

    # Loss: minimize prob of convention action when convention does NOT apply
    conv_action_masking_loss = (prob_conv_action_TM * conv_not_applies_TM).sum() / (conv_not_applies_TM.sum() + 1e-10)

    # Entropy bonus encourages exploration.
    entropy = (
        actor_mask_TM * pi_TMA_.entropy()
    ).sum() / actor_mask_TM.sum()

    total_loss = (
        actor_loss
        + config["VF_COEF"] * value_loss
        - config["ENT_COEF"] * entropy
        + config["CONV_ACTION_MASKING_COEF"] * conv_action_masking_loss
    )

    # EXTRA DIAGNOSTICS
    clip_frac = (
        actor_mask_TM
        * (jnp.abs(ratio_TM - 1) > config["CLIP_EPS"])
    ).sum() / actor_mask_TM.sum()
    ratio = ratio_TM.mean()

    return total_loss, (
        value_loss,
        actor_loss,
        entropy,
        clip_frac,
        ratio,
        conv_action_masking_loss,
    )


def _bm_loss_fn(
    bm_params,
    *,
    bm_train_state,
    bm_init_hidden_state_LMW_,
    traj_batch_TM_,
    config,
    env,
    rng_key,
):
    """
    Compute belief model loss on current minibatch.

    The BM predicts:
    - Count distribution (cards remaining per slot).
    - Legal card distribution (which card in a slot).
    """
    (_, _), (
        logits_new_card_count_TMHX,
        logits_new_card_legal_TMHX,
    ) = bm_train_state.apply_fn(
        bm_params,
        (rng_key, bm_init_hidden_state_LMW_),
        (
            traj_batch_TM_.obs,
            traj_batch_TM_.done,
            traj_batch_TM_.hand,
            traj_batch_TM_.hand_plus_deck,
            traj_batch_TM_.card_knowledge,
        ),
    )

    # Ground-truth hand as one-hot over card types.
    hand_TMHX = traj_batch_TM_.hand.reshape(
        traj_batch_TM_.hand.shape[:2]
        + (env.hand_size, -1)
    )

    weights_TM = jnp.ones_like(traj_batch_TM_.info["convention_applies"])
    weights_TM = weights_TM * (1 - traj_batch_TM_.info["convention_applies"]) + traj_batch_TM_.info["convention_applies"] * config["CONV_WEIGHT"]
    weights_TM1 = weights_TM[..., jnp.newaxis]

    # Cross-entropy losses for count and legal distributions.
    loss_count = jnp.mean(
        optax.losses.softmax_cross_entropy(
            logits_new_card_count_TMHX, hand_TMHX
        ) * weights_TM1
    )
    loss_legal = jnp.mean(
        optax.losses.softmax_cross_entropy(
            logits_new_card_legal_TMHX, hand_TMHX
        ) * weights_TM1
    )

    entropy_count = jnp.mean(
        distrax.Categorical(
            logits_new_card_count_TMHX
        ).entropy()
    )
    entropy_legal = jnp.mean(
        distrax.Categorical(
            logits_new_card_legal_TMHX
        ).entropy()
    )
    return loss_legal, (entropy_legal, loss_count)


def _log_eval_policy_metrics(
    rng,
    conv_idx,
    conv_str_repr,
    *,
    actor_critic_params,
    update_steps,
    dict_to_log,
    config,
):
    before_xp = time.time()
    sp_scores, xp_scores, sp_play_card_knowledge, xp_play_card_knowledge, sp_action_matrices, xp_action_matrices, sp_convention_metrics, xp_convention_metrics = get_cross_play_scores(rng, actor_critic_params, conv_idx, config)
    avg_sp_score, avg_xp_score = sp_scores.mean(), xp_scores.mean()
    min_sp_score, max_sp_score = sp_scores.min(), sp_scores.max()

    now = time.time()
    print(f"{conv_str_repr} Time for XP:", now-before_xp)

    if conv_idx == -1:

        dict_to_log["Avg SP"] = avg_sp_score
        dict_to_log["Min SP"] = min_sp_score
        dict_to_log["Max SP"] = max_sp_score
        dict_to_log["Avg XP"] = avg_xp_score
        dict_to_log["UpdateStep"] = update_steps

        play_card_knowledge_names = ["Neither", "OnlyColor", "OnlyRank", "Both"] # "NeitherConv", "OnlyColorConv", "OnlyRankConv", "BothConv"]
        sp_play_card_knowledge = list(sp_play_card_knowledge)
        for j in range(len(play_card_knowledge_names)):
            for process_id in range(config["NUM_GPUS"]):
                dict_to_log[f"{process_id}_eval/{play_card_knowledge_names[j]}"] = sp_play_card_knowledge[j][process_id]

        for process_id in range(config["NUM_GPUS"]):
            fig = generate_action_plots(sp_action_matrices[process_id], process_id)
            wandb.log({f"{process_id}_eval/ActionMatrix/SP_{process_id}": fig})

        fig = plot_xp_matrix(sp_scores, xp_scores)
        wandb.log({f"{conv_str_repr}/XP_Matrix": fig})

    else:
        for process_id in range(config["NUM_GPUS"]):
            dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionApplies"] = sp_convention_metrics[0][process_id]
            dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionPlayed"] = sp_convention_metrics[1][process_id]
            dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionBroken"] = sp_convention_metrics[2][process_id]
            dict_to_log[f"{conv_str_repr}/{process_id}_eval/CumConventionActionTaken"] = sp_convention_metrics[3][process_id]


def _log_eval_bm_metrics(
    rng,
    conv_idx,
    conv_str_repr,
    *,
    bm_train_states,
    train_states,
    config,
):
    before_bm_eval = time.time()
    _config = copy.deepcopy(config)
    if config["ACTOR_CRITIC_FOLDER"] is False:
        _config["CONV_PI_INJECTION"] = "IFFI" # only do this for bm eval rollouts
    bm_acc, conv_played = evaluate_belief_models(bm_train_states, train_states.params, conv_idx, _config)
    now = time.time()
    print(f"{conv_str_repr} Time for BM Evaluation:", now-before_bm_eval)

    for process_id in range(config["NUM_GPUS"]):
        print(f"{conv_str_repr} Seed {process_id} - BM Accuracy:", bm_acc[process_id])
        print(f"{conv_str_repr} Seed {process_id} - Conv Played Mean:", conv_played[process_id])
        wandb.log({f"{conv_str_repr}/{process_id}_eval/BM Accuracy": bm_acc[process_id], f"{conv_str_repr}/{process_id}_eval/Conv Played Mean": conv_played[process_id]})


if __name__ == "__main__":
    main()


# def make_train(config, run_name, wandb_run_name): #OLD VERSION
#     """
#     Build the main training function for the OBL / PPO-style learner.
#
#     This function closes over the configuration, environment construction,
#     network initialisation and optimisation setup, and returns a callable:
#
#         train(rng: jax.random.PRNGKey) -> dict
#
#     that performs the full training loop (including OBL fictitious rollouts,
#     PPO updates, cross-play evaluation and checkpointing).
#     """
#     verifier, convention_strs = get_verifier(config)
#     config["CONVENTIONS_STR"] = convention_strs
#
#     env = make_hanabi_env(config, verifier)
#
#     # Load (or initialise dummy) belief model params for each device.
#     if config["BELIEF_MODEL_FOLDER"] == False:
#         # Dummy zero params when not loading a trained belief model.
#         belief_model_params_stacked = jnp.zeros(config["NUM_GPUS"])
#     else:
#         # Load multiple .safetensors belief model checkpoints and stack them.
#         belief_model_filenames = sorted([f for f in os.listdir(config["BELIEF_MODEL_FOLDER"]) if f.endswith(".safetensors")])
#         belief_model_params_list = [unflatten_dict(load_file(os.path.join(config["BELIEF_MODEL_FOLDER"], f)), sep=",") for f in belief_model_filenames]
#         belief_model_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *belief_model_params_list[:config["NUM_GPUS"]])
#         print("Loaded BeliefModel Weights from: ")
#         for f in belief_model_filenames:
#             print(
#                 os.path.join(config["BELIEF_MODEL_FOLDER"], f)
#             )
#
#     # Similarly, load (or initialise dummy) actor-critic params for each device.
#     if config["ACTOR_CRITIC_FOLDER"] == False:
#         actor_critic_params_stacked = jnp.zeros(config["NUM_GPUS"])
#     else:
#         actor_critic_filenames = sorted([f for f in os.listdir(config["ACTOR_CRITIC_FOLDER"]) if f.endswith(".safetensors")])
#         actor_critic_params_list = [unflatten_dict(load_file(os.path.join(config["ACTOR_CRITIC_FOLDER"], f)), sep=",") for f in actor_critic_filenames]
#         actor_critic_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *actor_critic_params_list[:config["NUM_GPUS"]])
#         print("Loaded ActorCritic Weights from: ")
#         for f in actor_critic_filenames:
#             print(f)
#
#     def linear_schedule(count):
#         """
#         Compute a linear learning rate schedule based on update step `count`.
#
#         The LR decays from initial value to 0 over NUM_UPDATES.
#         """
#         frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
#         return config["LR"] * frac
#
#     def _get_init_update_state(rng, actor_critic_params, belief_model_params):
#         """
#         Initialise all state needed for training on a single device.
#
#         This includes:
#         - Actor-critic network and optimiser.
#         - Belief model network and optimiser.
#         - Environment states and RNGs.
#         - Recurrent hidden states for actor-critic and belief model.
#
#         Parameters
#         ----------
#         rng : jax.random.PRNGKey
#             Random key for this device.
#         actor_critic_params : pytree or dummy
#             Pre-loaded params or dummy placeholder.
#         belief_model_params : pytree or dummy
#             Pre-loaded params or dummy placeholder.
#
#         Returns
#         -------
#         (runner_state, update_steps)
#             runner_state contains all live training state for this device.
#         """
#         # INIT ACTOR-CRITIC NETWORK
#         ac_network = ActorCritic(env.action_space(env.agents[0]).n, config=config)
#
#         # Observation shape for a single agent.
#         obs_shape = env.observation_space(env.agents[0]).shape
#         if not isinstance(obs_shape, tuple):
#             # Ensure we always treat observation as tuple-shaped.
#             obs_shape = (int(obs_shape),)
#         print('Obs shape:', obs_shape)
#
#         if config["ACTOR_CRITIC_FOLDER"] == False:
#             # Freshly initialise actor-critic parameters.
#             rng, _rng = jax.random.split(rng)
#             init_x = (
#                 jnp.zeros((1, config["NUM_ACTORS"], *obs_shape)),  # obs
#                 jnp.zeros((1, config["NUM_ACTORS"], env.hand_size * env.num_colors * env.num_ranks)),  # hand
#                 jnp.zeros((1, config["NUM_ACTORS"])),  # done
#                 jnp.zeros((1, config["NUM_ACTORS"], env.action_space(env.agents[0]).n)),  # avail_actions
#             )
#             # Initial recurrent state for all actors.
#             init_hidden_state = ActorCritic.initialize_hidden_state(
#                 config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
#             )
#             # Initialise parameters using a dummy forward pass.
#             ac_network_params = ac_network.init(_rng, init_hidden_state, init_x)
#         else:
#             # Use loaded actor-critic parameters.
#             ac_network_params = actor_critic_params
#
#         # Configure optimizer for actor-critic (with optional LR annealing).
#         if config["ANNEAL_LR"]:
#             ac_tx = optax.chain(
#                 optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
#                 optax.adam(learning_rate=linear_schedule, eps=1e-5),
#             )
#         else:
#             ac_tx = optax.chain(
#                 optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
#                 optax.adam(config["LR"], eps=1e-5),
#             )
#
#         # TrainState tracks params, optimizer and apply_fn for actor-critic.
#         train_state = TrainState.create(
#             apply_fn=ac_network.apply,
#             params=ac_network_params,
#             tx=ac_tx,
#         )
#
#         # INIT BELIEF MODEL NETWORK
#         # When training policy and without a pre-trained belief model,
#         # we can use a simple count-based model.
#         count_based = config["TRAIN_POLICY"] and not config["BELIEF_MODEL_FOLDER"]
#         belief_model = BeliefModel(
#             hidden_size=config["LAYER_WIDTH"],
#             num_colors=env.num_colors, 
#             num_ranks=env.num_ranks,
#             hand_size=env.hand_size,
#             num_rnn_layers=config["NUM_RNN_LAYERS"],
#             num_ff_layers_encoder=config["NUM_FF_LAYERS_ENCODER"],
#             num_ff_layers_decoder=config["NUM_FF_LAYERS_DECODER"],
#             count_based=count_based,
#         )
#
#         if config["BELIEF_MODEL_FOLDER"] == False:
#             # Freshly initialise belief model parameters.
#             init_x = (
#                 jnp.zeros((1, config["NUM_ACTORS"], *obs_shape)),  # obs
#                 jnp.zeros((1, config["NUM_ACTORS"])),  # done
#                 jnp.zeros((1, config["NUM_ACTORS"], env.hand_size * env.num_colors * env.num_ranks)),  # hand
#                 jnp.zeros((1, config["NUM_ACTORS"], env.num_colors * env.num_ranks)),  # hand_plus_deck
#                 jnp.zeros((1, config["NUM_ACTORS"], env.hand_size, env.num_colors * env.num_ranks)),  # card_knowledge
#             )
#             # Hidden state for belief model encoder.
#             init_hidden = LSTMEncoder.initialize_hidden_state(
#                 config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
#             )
#             rng, _rng = jax.random.split(rng)
#             # Initialise params via dummy decode call.
#             bm_params = belief_model.init(_rng, (_rng, init_hidden), init_x)
#         else:
#             # Use loaded belief model params.
#             bm_params = belief_model_params
#
#         # Configure optimizer for belief model.
#         if config["ANNEAL_LR"]:
#             bm_tx = optax.chain(
#                 optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
#                 optax.adam(learning_rate=linear_schedule, eps=1e-5),
#             )
#         else:
#             bm_tx = optax.chain(
#                 optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
#                 optax.adam(learning_rate=config["BM_LR"], eps=1e-5),
#             )
#
#         # TrainState for belief model.
#         bm_train_state = TrainState.create(
#             apply_fn=belief_model.apply,
#             params=bm_params,
#             tx=bm_tx,
#         )
#
#         # INIT ENV
#         # Reset NUM_ENVS independent environments.
#         rng, _rng = jax.random.split(rng)
#         rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
#         obs_EO_, env_state_E_ = jax.vmap(env.reset)(rng_E_)
#         # All actors start as "done" to ensure RNN/reset behaviour is correct.
#         done_B = jnp.ones((config["NUM_ACTORS"]), dtype=bool)
#         # Initial hidden state for actor-critic and belief model encoders.
#         init_hidden_state_LBW_ = ActorCritic.initialize_hidden_state(
#             config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
#         )
#         bm_init_hidden_state_LBW_ = LSTMEncoder.initialize_hidden_state(
#             config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
#         )
#         # Previous action initialised to a special no-op index (20).
#         prev_action_B = jnp.zeros((config["NUM_ACTORS"],), dtype=int) * 20  # 20 is no-op action
#         # Runner state will be threaded through the scan over environment steps.
#         runner_state = (
#             train_state,
#             bm_train_state,
#             env_state_E_,
#             prev_action_B,
#             obs_EO_,
#             done_B,
#             init_hidden_state_LBW_,
#             bm_init_hidden_state_LBW_,
#             rng,
#         )
#
#         # update_steps counts how many inner-loop updates we have performed.
#         return (runner_state, 0)
#
#     @jax.jit
#     def update_agents(update_state, process_id):
#         """
#         Perform NUM_UPDATES_PER_INNER_LOOP PPO / OBL updates on a single device.
#
#         Parameters
#         ----------
#         update_state : tuple
#             (runner_state, update_steps) from `_get_init_update_state`.
#         process_id : int
#             Index of this device (used for logging).
#
#         Returns
#         -------
#         update_state : tuple
#             Updated (runner_state, update_steps) after inner-loop updates.
#         """
#
#         # TRAIN LOOP
#         def _update_step(update_runner_state, unused):
#             """
#             Single "outer" update step:
#             1. Collect on-policy trajectories for NUM_STEPS.
#             2. Optionally generate OBL fictitious rollouts.
#             3. Compute returns / advantages.
#             4. Run PPO-style updates (multiple epochs, minibatches).
#             5. Log metrics to Weights & Biases.
#             """
#             # COLLECT TRAJECTORIES
#             runner_state, update_steps = update_runner_state
#             # Extract initial hidden states used to seed PPO updates.
#             init_hidden_state_LBW_, bm_init_hidden_state_LBW_ = runner_state[-3], runner_state[-2]
#             def _env_step(runner_state, predetermined_action_B):
#                 """
#                 One environment step used inside `jax.lax.scan`.
#
#                 This function:
#                 - Selects an action for each actor (or uses predetermined action).
#                 - Encodes history with the belief model.
#                 - Steps the environment.
#                 - Packs everything into a Transition object.
#                 """
#                 train_state, bm_train_state, env_state_E_, prev_action_B, obs_EO_, done_B, hidden_state_LBW_, bm_hidden_state_LBW_, rng = runner_state # Could make obs and done either both batches or both dicts
#
#                 # SELECT ACTION
#                 avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state.env_state)
#                 get_available_actions_fn = partial(
#                     verifier.get_available_actions,
#                     env.agents,
#                     mask_type=config["CONV_PI_INJECTION"],
#                 )
#                 avail_actions_EA_ = jax.vmap(get_available_actions_fn, (0, 0))(
#                     env_state_E_.env_state.env_state, avail_actions_EA_
#                 )
#
#                 avail_actions_BA = jax.lax.stop_gradient(
#                     batchify(avail_actions_EA_, env.agents, config["NUM_ACTORS"])
#                 )
#                 # Batchify observations from E×P dict to B×O array.
#                 obs_BO = batchify(obs_EO_, env.agents, config["NUM_ACTORS"])
#                 # Extract hands (E×P×H×C×R) and reshape into B×H×X representation.
#                 hand_EPHCR = env_state_E_.env_state.env_state.player_hands
#                 hand_BHX = hand_EPHCR.swapaxes(0, 1).reshape(
#                     (config["NUM_ACTORS"], hand_EPHCR.shape[2], -1)
#                 )
#                 # Extract deck and broadcast across players.
#                 deck_EDCR = env_state_E_.env_state.env_state.deck
#                 deck_BDX = jnp.stack([deck_EDCR] * env.num_agents).reshape(
#                     (config["NUM_ACTORS"], deck_EDCR.shape[1], -1)
#                 )
#                 # hand_plus_deck_BX is counts of each card type in hand + deck.
#                 hand_plus_deck_BX = hand_BHX.sum(axis=1) + deck_BDX.sum(axis=1)
#                 # Flatten hand into B×Y vector.
#                 hand_BY = hand_BHX.reshape((config["NUM_ACTORS"], -1))
#                 # Card knowledge (belief over card types for each card slot).
#                 card_knowledge_EPHX = env_state_E_.env_state.env_state.card_knowledge
#                 card_knowledge_BHX = card_knowledge_EPHX.swapaxes(0, 1).reshape(
#                     (config["NUM_ACTORS"],) + card_knowledge_EPHX.shape[2:]
#                 )
#
#                 # Actor-critic network input: add leading time dimension of size 1.
#                 ac_in_1B_ = (obs_BO[None], hand_BY[None], done_B[None], avail_actions_BA[None])
#                 # Forward pass through actor-critic to get new hidden state, logits and values.
#                 next_hidden_state_LBW_, action_logits_1BA, value_1B = train_state.apply_fn(
#                     train_state.params, hidden_state_LBW_, ac_in_1B_
#                 )
#                 action_logits_BA = action_logits_1BA.squeeze()
#                 value_B = value_1B.squeeze()
#                 # Build categorical policy distribution over actions.
#                 pi_BA_ = distrax.Categorical(action_logits_BA)
#                 # Sample actions unless predetermined actions are provided.
#                 rng, _rng = jax.random.split(rng)
#                 sampled_action_B = pi_BA_.sample(seed=_rng)
#                 # If predetermined_action_B == -1, use sampled action; otherwise override.
#                 action_B = sampled_action_B * (predetermined_action_B == -1) + predetermined_action_B * (
#                     predetermined_action_B != -1
#                 )
#                 log_prob_B = pi_BA_.log_prob(action_B)
#                 # Unbatch actions back into env dict form (E×P).
#                 env_act_E1_ = unbatchify(action_B, env.agents, config["NUM_ENVS"], env.num_agents)
#                 env_act_E_ = jax.tree.map(lambda x: x.squeeze(), env_act_E1_)
#
#                 # Encode history TODO DURING FICTITIOUS ROLLOUTS THIS DOESN'T NEED TO BE COMPUTED!!!
#                 next_bm_hidden_state_LBW_, encoded_state_BW = bm_train_state.apply_fn(
#                     bm_train_state.params,
#                     bm_hidden_state_LBW_,
#                     obs_BO,
#                     done_B,
#                     method=BeliefModel.encode,
#                 )
#
#                 # STEP ENV
#                 rng, _rng = jax.random.split(rng)
#                 rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
#                 # Step all environments in parallel.
#                 next_obs_EO_, next_env_state_E_, reward_E_, next_done_E_, info_EP_ = jax.vmap(
#                     env.step, in_axes=(0, 0, 0)
#                 )(rng_E_, env_state_E_, env_act_E_)
#                 # Batchify rewards and dones.
#                 reward_B = batchify(reward_E_, env.agents, config["NUM_ACTORS"]).squeeze()
#                 next_done_B = batchify(next_done_E_, env.agents, config["NUM_ACTORS"]).squeeze()
#                 # Re-shape info dict to B dimension.
#                 # Most info leaves are (E, P) and can be reshaped to (B,).
#                 # But `info["all_info"][k]` is (E, P, J) where J=num_verifiers; we must
#                 # preserve the trailing J axis. Otherwise, when J==1 it gets flattened
#                 # into B and downstream `take(i, axis=-1)` slices the actor axis.
#                 info_all_EPJ = info_EP_["all_info"]
#                 info_B_ = {
#                     **jax.tree.map(
#                         lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"])),
#                         {k: v for k, v in info_EP_.items() if k != "all_info"},
#                     ),
#                     "all_info": jax.tree.map(
#                         lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"], x.shape[-1])),
#                         info_all_EPJ,
#                     ),
#                 }
#                 # Get convention action indexes for each environment
#                 _conv_action_idxs_E = jax.vmap(verifier.get_conv_action_idxs_for_loss)(env_state_E_.env_state.env_state)
#                 conv_action_idxs_E = {i: _conv_action_idxs_E for i in env.agents}
#                 conv_action_idxs_B = batchify(conv_action_idxs_E, env.agents, config["NUM_ACTORS"]).squeeze()
#                 # Package step data into Transition (still single time step).
#                 transition_B_ = Transition(
#                     done_B,
#                     action_B,
#                     prev_action_B,
#                     value_B,
#                     reward_B,
#                     log_prob_B,
#                     obs_BO,
#                     hand_BY,
#                     info_B_,
#                     avail_actions_BA,
#                     env_state_E_,  # Technically doesn't have leading dimension B, but E. Doesn't matter though, as not used in gradient updates.
#                     hidden_state_LBW_,
#                     encoded_state_BW,
#                     hand_plus_deck_BX,
#                     card_knowledge_BHX,
#                     # convention_B,
#                     conv_action_idxs_B,
#                 )
#                 # Update runner state with next env and network states.
#                 runner_state = (
#                     train_state,
#                     bm_train_state,
#                     next_env_state_E_,
#                     action_B,
#                     next_obs_EO_,
#                     next_done_B,
#                     next_hidden_state_LBW_,
#                     next_bm_hidden_state_LBW_,
#                     rng,
#                 )
#                 return runner_state, transition_B_
#
#             # For on-policy rollouts, we use no predetermined actions (all -1).
#             predetermined_actions_TB = -jnp.ones(
#                 (config["NUM_STEPS"], config["NUM_ACTORS"]), dtype=int
#             )
#             # Scan over environment steps to collect NUM_STEPS transitions.
#             runner_state, traj_batch_TB_ = jax.lax.scan(
#                 _env_step, runner_state, predetermined_actions_TB, config["NUM_STEPS"]
#             )
#
#             # Unpack runner_state after trajectory collection.
#             (
#                 train_state,
#                 bm_train_state,
#                 last_env_state_E_,
#                 prev_action_B,
#                 last_obs_EO_,
#                 last_done_B,
#                 last_hidden_state_LBW_,
#                 last_bm_hidden_state_LBW_,
#                 rng,
#             ) = runner_state
#
#             jax.experimental.io_callback(log_convention_metrics, None, traj_batch_TB_.info, process_id, jnp.arange(len(config["CONVENTIONS"])))
#             env_reward = traj_batch_TB_.info["env_reward"].mean()
#             convention_reward = traj_batch_TB_.info["convention_reward"].mean()
#
#             # COMPUTE TD(LAMBDA) TARGETS
#             def _compute_targets(last_env_state_E_, last_obs_EO_, last_done_B, last_hidden_state_LBW_, traj_batch_TB_):
#                 """
#                 Compute TD(λ) / GAE targets given the last value estimate and trajectory.
#                 """
#                 # Batchify last observation and construct critic input.
#                 last_obs_BO = batchify(last_obs_EO_, env.agents, config["NUM_ACTORS"])
#                 last_hand_EPHCR = last_env_state_E_.env_state.env_state.player_hands
#                 last_hand_BY = last_hand_EPHCR.swapaxes(0, 1).reshape(
#                     (config["NUM_ACTORS"], -1)
#                 )
#                 avail_actions_EA_ = avail_actions = jax.vmap(env.get_legal_moves)(
#                     last_env_state_E_.env_state.env_state
#                 )
#                 avail_actions_BA = jax.lax.stop_gradient(
#                     batchify(avail_actions, env.agents, config["NUM_ACTORS"])
#                 )
#                 ac_in_1B_ = (
#                     last_obs_BO[None],
#                     last_hand_BY[None],
#                     last_done_B[None],
#                     avail_actions_BA[None],
#                 )
#                 # Compute last value estimate at time T.
#                 _, _, last_value_1B = train_state.apply_fn(
#                     train_state.params, last_hidden_state_LBW_, ac_in_1B_
#                 )
#                 last_value_B = last_value_1B.squeeze()
#
#                 def _compute_targets_from_gae(traj_batch_TB_, last_value_B, last_done_B):
#                     """
#                     Classic GAE computation scanned backwards over time.
#                     """
#                     def _get_gae(gae_and_next_value_B_, transition_B_):
#                         gae_B, next_value_B, next_done_B = gae_and_next_value_B_
#                         done_B, value_B, reward_B = (
#                             transition_B_.done,
#                             transition_B_.value,
#                             transition_B_.reward,
#                         )
#                         delta_B = (
#                             reward_B
#                             + config["GAMMA"] * next_value_B * (1 - next_done_B)
#                             - value_B
#                         )
#                         gae_B = (
#                             delta_B
#                             + config["GAMMA"]
#                             * config["GAE_LAMBDA"]
#                             * (1 - next_done_B)
#                             * gae_B
#                         )
#                         return (gae_B, value_B, done_B), gae_B
#
#                     # Initial GAE state uses last value and done.
#                     init_B_ = (jnp.zeros_like(last_value_B), last_value_B, last_done_B)
#                     # Scan backwards over time dimension using reverse=True.
#                     _, gae_TB = jax.lax.scan(
#                         _get_gae,
#                         init_B_,
#                         traj_batch_TB_,
#                         reverse=True,
#                         unroll=16,
#                     )
#                     # Targets are V + advantage.
#                     return gae_TB + traj_batch_TB_.value
#
#                 targets_TB = _compute_targets_from_gae(
#                     traj_batch_TB_, last_value_B, last_done_B
#                 )
#                 return targets_TB
#
#             # COLLECT FICTITIOUS ROLLOUTS (OBL)
#             def _get_fict_traj_batch(rng, traj_batch_TB_):
#                 """
#                 Construct OBL fictitious trajectories by:
#                 1. Sampling fictitious private hands / decks from the belief model.
#                 2. Recomputing observations consistent with those hands.
#                 3. Rolling out k-step fictitious trajectories under the current policy.
#                 """
#                 def _sample_fict_state_and_obs(traj_batch_B_, rng):
#                     """
#                     For a single time step B, sample a new env_state and obs consistent
#                     with agent's belief about the acting player's hand.
#                     """
#                     # Acting player index per environment (E).
#                     acting_player_idx_E = jax.vmap(
#                         lambda x: jnp.nonzero(x, size=1)[0][0]
#                     )(traj_batch_B_.env_state.env_state.env_state.cur_player_idx)
#
#                     if config["CONV_BELIEF_INJECTION"]:
#                         # # For convention-aware belief marginalisation, we use previous actions.
#                         # log_env_state_E_ = traj_batch_B_.env_state
#                         # conv_env_state_E_ = log_env_state_E_.env_state
#                         # card_knowledge_EPHX = jax.vmap(belief_marginalizer.marginalize, (0,0))(conv_env_state_E_, acting_player_idx_E)
#                         raise NotImplementedError("Convention-aware belief marginalisation not implemented yet")
#
#                     card_knowledge_EPHX = traj_batch_B_.env_state.env_state.env_state.card_knowledge           
#
#                     # Sample new hands / decks from the belief model.
#                     fict_env_state_E_, bm_metrics_E_ = sample_hand_from_belief_learned(
#                         bm_train_state,
#                         rng,
#                         traj_batch_B_.env_state.env_state.env_state, 
#                         traj_batch_B_.encoded_state, 
#                         traj_batch_B_.obs, 
#                         acting_player_idx_E,
#                         card_knowledge_EPHX,
#                     )
#                     # Re-wrap into LogWrapper state (env_state + logging info).
#                     fict_conv_env_state_E_ = traj_batch_B_.env_state.env_state.replace(env_state=fict_env_state_E_)
#                     fict_env_state_E_ = traj_batch_B_.env_state.replace(env_state=fict_conv_env_state_E_)  # wrappers are so gnarly...
#
#                     # Extract hands and flatten to E×P×Y.
#                     fict_hands_EPHCR = fict_env_state_E_.env_state.env_state.player_hands
#                     fict_hands_EPY = fict_hands_EPHCR.reshape(fict_hands_EPHCR.shape[:2] + (-1,))
#
#                     def other_hands(aidx):
#                         """
#                         Rotate hands so viewpoint `aidx` sees all others' hands
#                         concatenated into a single vector.
#                         """
#                         hands_from_self_EPY = jnp.roll(
#                             fict_hands_EPY, -aidx, axis=1
#                         )
#                         other_hands_EZ = hands_from_self_EPY[:, 1:].reshape(
#                             (hands_from_self_EPY.shape[0], -1)
#                         )
#                         return other_hands_EZ
#
#                     # For each player, construct new observation with replaced private component.
#                     other_hands_PEZ = jnp.stack(
#                         [other_hands(aidx) for aidx in range(env.num_agents)]
#                     )
#                     obs_PEO = traj_batch_B_.obs.reshape(
#                         other_hands_PEZ.shape[:2] + (-1,)
#                     )
#                     fict_obs_PEO = obs_PEO.at[:, :, : other_hands_PEZ.shape[-1]].set(
#                         other_hands_PEZ
#                     )
#                     fict_obs_BO = fict_obs_PEO.reshape((config["NUM_ACTORS"], -1))
#                     fict_obs_EO_ = unbatchify(
#                         fict_obs_PEO, env.agents, config["NUM_ENVS"], env.num_agents
#                     )
#
#                     return fict_env_state_E_, fict_obs_EO_, bm_metrics_E_
#
#                 # Sample fictitious states / obs for each time step T.
#                 rng, _rng = jax.random.split(rng)
#                 rng_T_ = jax.random.split(_rng, config["NUM_STEPS"])
#                 fict_env_state_TE_, fict_obs_TEO_, bm_metrics_TE_ = jax.vmap(
#                     _sample_fict_state_and_obs, (0, 0)
#                 )(traj_batch_TB_, rng_T_)
#
#                 # Extract some fields from original trajectories.
#                 done_TB, hidden_state_TLBW_, prev_action_TB, action_TB = (
#                     traj_batch_TB_.done,
#                     traj_batch_TB_.hidden_state,
#                     traj_batch_TB_.prev_action,
#                     traj_batch_TB_.action,
#                 )
#
#                 # Dummy BM hidden state for fictitious rollouts (we already sampled).
#                 rng, _rng = jax.random.split(rng)
#                 rng_T_ = jax.random.split(_rng, config["NUM_STEPS"])
#                 bm_hidden_state_TLBW_ = jax.tree.map(
#                     lambda x: jnp.zeros((config["NUM_STEPS"],) + x.shape),
#                     last_bm_hidden_state_LBW_,
#                 )  # Dummy, as it doesn't matter anymore after the fictitious state is already sampled.
#                 # Construct runner state per time step (T×(...)).
#                 fict_runner_state_T_ = (
#                     fict_env_state_TE_,
#                     prev_action_TB,
#                     fict_obs_TEO_,
#                     done_TB,
#                     hidden_state_TLBW_,
#                     bm_hidden_state_TLBW_,
#                     rng_T_,
#                 )
#
#                 # predetermined_actions_TKB has T steps, K fict steps, B actors.
#                 predetermined_actions_TKB = -jnp.ones(
#                     (config["NUM_STEPS"], config["k"], config["NUM_ACTORS"]), dtype=int
#                 )
#                 # First fictitious step uses the actual action taken in the real trajectory.
#                 predetermined_actions_TKB = predetermined_actions_TKB.at[:, 0].set(
#                     action_TB
#                 )
#
#                 def _scanned_env_step(train_state, bm_train_state, fict_runner_state, predetermined_actions_KB):
#                     """
#                     For a single time step, run k-step fictitious rollout with fixed
#                     action at step 0, and policy-driven actions afterwards.
#                     """
#                     fict_runner_state = (train_state, bm_train_state) + fict_runner_state
#                     fict_runner_state, fict_traj_batch_KB_ = jax.lax.scan(
#                         _env_step, fict_runner_state, predetermined_actions_KB, config["k"]
#                     )
#                     # Return runner_state without train_state / bm_train_state.
#                     return fict_runner_state[2:], fict_traj_batch_KB_
#                 # Vectorise fictitious rollouts over time dimension T.
#                 fict_runner_state_T_, fict_traj_batch_TKB_ = jax.vmap(
#                     _scanned_env_step, (None, None, 0, 0)
#                 )(train_state, bm_train_state, fict_runner_state_T_, predetermined_actions_TKB)
#                 return fict_runner_state_T_, fict_traj_batch_TKB_, bm_metrics_TE_
#
#             # Handle three training regimes:
#             # 1) Policy training with OBL.
#             # 2) Policy training without OBL.
#             # 3) Belief model only training.
#             if config["TRAIN_POLICY"] and config["OBL"]:
#                 # Generate fictitious trajectories and BM metrics.
#                 fict_runner_state_T_, fict_traj_batch_TKB_, bm_metrics_TE_ = _get_fict_traj_batch(
#                     rng, traj_batch_TB_
#                 )
#
#                 # Extract final env states and values for fictitious rollouts.
#                 (
#                     fict_last_env_state_TE_,
#                     _,
#                     fict_last_obs_TEO_,
#                     fict_last_done_TB,
#                     fict_last_hidden_state_TLBW,
#                     _,
#                     _,
#                 ) = fict_runner_state_T_
#
#                 # Compute TD targets per time step and per fictitious rollout.
#                 fict_targets_TKB = jax.vmap(
#                     _compute_targets, (0, 0, 0, 0, 0)
#                 )(
#                     fict_last_env_state_TE_,
#                     fict_last_obs_TEO_,
#                     fict_last_done_TB,
#                     fict_last_hidden_state_TLBW,
#                     fict_traj_batch_TKB_,
#                 )
#
#                 # For outer updates, we only keep first fictitious trajectory (k=0).
#                 traj_batch_TB_ = jax.tree.map(lambda x: x[:, 0], fict_traj_batch_TKB_)
#                 targets_TB = fict_targets_TKB[:, 0]
#                 gae_TB = targets_TB - traj_batch_TB_.value
#
#             elif config["TRAIN_POLICY"] and not config["OBL"]:
#                 # Standard on-policy GAE without fictitious rollouts.
#                 targets_TB = _compute_targets(
#                     last_env_state_E_,
#                     last_obs_EO_,
#                     last_done_B,
#                     last_hidden_state_LBW_,
#                     traj_batch_TB_,
#                 )
#                 gae_TB = targets_TB - traj_batch_TB_.value
#
#                 # When not training BM (or not OBL), we use dummy BM metrics.
#                 bm_metrics_TE_ = {
#                     "valid_percentage_hands": jnp.ones(1),
#                     "entropy_legal": jnp.zeros(1),
#                     "entropy_count": jnp.zeros(1),
#                 }
#
#             elif not config["TRAIN_POLICY"]:
#                 # Belief-model only training uses zero targets and advantages.
#                 targets_TB = jnp.zeros_like(traj_batch_TB_.value)
#                 gae_TB = jnp.zeros_like(traj_batch_TB_.value)
#
#                 bm_metrics_TE_ = {
#                     "valid_percentage_hands": jnp.ones(1),
#                     "entropy_legal": jnp.zeros(1),
#                     "entropy_count": jnp.zeros(1),
#                 }
#
#             # UPDATE NETWORK (PPO + BM)
#             def _update_epoch(update_state, unused):
#                 """
#                 Run one PPO epoch: shuffle data, split into minibatches, and apply
#                 actor-critic and belief model updates.
#                 """
#                 def _update_minbatch(train_states, batch_info):
#                     """
#                     Single PPO minibatch update for actor-critic and belief model.
#
#                     This function computes:
#                     - Policy loss (clipped surrogate objective).
#                     - Value loss (clipped value function).
#                     - Entropy bonus.
#                     - Belief model losses (legal card and count predictions).
#                     """
#                     train_state, bm_train_state = train_states
#                     (
#                         init_hidden_state_LMW_,
#                         bm_init_hidden_state_LMW_,
#                         traj_batch_TM_,
#                         gae_TM,
#                         targets_TM,
#                     ) = batch_info
#
#                     def _loss_fn(params):
#                         """
#                         Compute actor-critic total loss and diagnostics.
#                         """
#                         # Mask over actors where more than one legal action exists.
#                         actor_mask_TM = (1 < traj_batch_TM_.avail_actions.sum(axis=-1))
#                         critic_mask_TM = 1 + jnp.zeros_like(actor_mask_TM)
#                         if config["ACTING_PLAYER_ONLY"]:
#                             # For OBL_APO, critic only trained on acting states.
#                             critic_mask_TM *= actor_mask_TM
#
#                         # RERUN NETWORK on stored obs/hand/done/avail-actions.
#                         _, action_logits_TMA, value_TM = train_state.apply_fn(
#                             params,
#                             init_hidden_state_LMW_,
#                             (
#                                 traj_batch_TM_.obs,
#                                 traj_batch_TM_.hand,
#                                 traj_batch_TM_.done,
#                                 traj_batch_TM_.avail_actions,
#                             ),
#                         )
#                         pi_TMA_ = distrax.Categorical(action_logits_TMA)
#                         log_prob_TM = pi_TMA_.log_prob(traj_batch_TM_.action)
#
#                         # CALCULATE CRITIC LOSS (clipped value).
#                         value_pred_clipped_TM = traj_batch_TM_.value + (
#                             value_TM - traj_batch_TM_.value
#                         ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
#                         value_losses_TM = jnp.square(value_TM - targets_TM)
#                         value_losses_clipped_TM = jnp.square(
#                             value_pred_clipped_TM - targets_TM
#                         )
#                         value_losses_TM = jnp.maximum(
#                             value_losses_TM, value_losses_clipped_TM
#                         )
#                         value_loss = 0.5 * (critic_mask_TM * value_losses_TM).sum() / critic_mask_TM.sum()
#
#                         # CALCULATE ACTOR LOSS (clipped surrogate).
#                         logratio_TM = log_prob_TM - traj_batch_TM_.log_prob
#                         ratio_TM = jnp.exp(logratio_TM)
#                         gae_mean = jnp.sum(actor_mask_TM * gae_TM) / actor_mask_TM.sum()
#                         gae_std = jnp.sqrt(
#                             jnp.sum(actor_mask_TM * (gae_TM - gae_mean) ** 2)
#                             / actor_mask_TM.sum()
#                         )
#                         gae_normalized_TM = (gae_TM - gae_mean) / (gae_std + 1e-10)
#                         actor_losses_TM = ratio_TM * gae_normalized_TM
#                         actor_losses_clipped_TM = (
#                             jnp.clip(
#                                 ratio_TM,
#                                 1.0 - config["CLIP_EPS"],
#                                 1.0 + config["CLIP_EPS"],
#                             )
#                             * gae_normalized_TM
#                         )
#                         actor_losses_TM = -jnp.minimum(
#                             actor_losses_TM, actor_losses_clipped_TM
#                         )
#                         actor_loss = (
#                             actor_mask_TM * actor_losses_TM
#                         ).sum() / actor_mask_TM.sum()
#
#                         # conv action masking loss
#                         conv_applies_TM = traj_batch_TM_.info["convention_applies"]
#                         conv_not_applies_TM = 1.0 - jnp.asarray(conv_applies_TM).astype(jnp.float32)
#
#                         conv_action_idxs_TMA = traj_batch_TM_.conv_action_idxs
#
#                         # get probs for all actions
#                         prob_TMA = jax.nn.softmax(action_logits_TMA, axis=-1)
#
#                         # Probability of taking the convention action at each step
#                         prob_conv_action_TM = (prob_TMA * conv_action_idxs_TMA).sum(axis=-1)
#
#                         # Loss: minimize prob of convention action when convention does NOT apply
#                         conv_action_masking_loss = (prob_conv_action_TM * conv_not_applies_TM).sum() / (conv_not_applies_TM.sum() + 1e-10)
#
#                         # Entropy bonus encourages exploration.
#                         entropy = (
#                             actor_mask_TM * pi_TMA_.entropy()
#                         ).sum() / actor_mask_TM.sum()
#
#                         total_loss = (
#                             actor_loss
#                             + config["VF_COEF"] * value_loss
#                             - config["ENT_COEF"] * entropy
#                             + config["CONV_ACTION_MASKING_COEF"] * conv_action_masking_loss
#                         )
#
#                         # EXTRA DIAGNOSTICS
#                         clip_frac = (
#                             actor_mask_TM
#                             * (jnp.abs(ratio_TM - 1) > config["CLIP_EPS"])
#                         ).sum() / actor_mask_TM.sum()
#                         ratio = ratio_TM.mean()
#
#                         return total_loss, (
#                             value_loss,
#                             actor_loss,
#                             entropy,
#                             clip_frac,
#                             ratio,
#                             conv_action_masking_loss,
#                         )
#
#                     if config["TRAIN_POLICY"]:
#                         # Compute gradients for actor-critic.
#                         grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
#                         total_loss, grads = grad_fn(
#                             train_state.params,
#                         )
#                         train_state = train_state.apply_gradients(grads=grads)
#                     else:
#                         # If not training policy, no-op loss.
#                         total_loss = (0, (0, 0, 0, 0, 0, 0, 0))
#
#                     def _bm_loss_fn(bm_params):
#                         """
#                         Compute belief model loss on current minibatch.
#
#                         The BM predicts:
#                         - Count distribution (cards remaining per slot).
#                         - Legal card distribution (which card in a slot).
#                         """
#                         (_, _), (
#                             logits_new_card_count_TMHX,
#                             logits_new_card_legal_TMHX,
#                         ) = bm_train_state.apply_fn(
#                             bm_params,
#                             (_rng, bm_init_hidden_state_LMW_),
#                             (
#                                 traj_batch_TM_.obs,
#                                 traj_batch_TM_.done,
#                                 traj_batch_TM_.hand,
#                                 traj_batch_TM_.hand_plus_deck,
#                                 traj_batch_TM_.card_knowledge,
#                             ),
#                         )
#
#                         # Ground-truth hand as one-hot over card types.
#                         hand_TMHX = traj_batch_TM_.hand.reshape(
#                             traj_batch_TM_.hand.shape[:2]
#                             + (env.hand_size, -1)
#                         )
#
#                         weights_TM = jnp.ones_like(traj_batch_TM_.info["convention_applies"])
#                         weights_TM = weights_TM * (1 - traj_batch_TM_.info["convention_applies"]) + traj_batch_TM_.info["convention_applies"] * config["CONV_WEIGHT"]
#                         weights_TM1 = weights_TM[..., jnp.newaxis]
#
#                         # Cross-entropy losses for count and legal distributions.
#                         loss_count = jnp.mean(
#                             optax.losses.softmax_cross_entropy(
#                                 logits_new_card_count_TMHX, hand_TMHX
#                             ) * weights_TM1
#                         )
#                         loss_legal = jnp.mean(
#                             optax.losses.softmax_cross_entropy(
#                                 logits_new_card_legal_TMHX, hand_TMHX
#                             ) * weights_TM1
#                         )
#
#                         entropy_count = jnp.mean(
#                             distrax.Categorical(
#                                 logits_new_card_count_TMHX
#                             ).entropy()
#                         )
#                         entropy_legal = jnp.mean(
#                             distrax.Categorical(
#                                 logits_new_card_legal_TMHX
#                             ).entropy()
#                         )
#                         return loss_legal, (entropy_legal, loss_count)
#
#                     if config["TRAIN_BELIEF_MODEL"]:
#                         # Compute gradients for belief model.
#                         bm_grad_fn = jax.value_and_grad(
#                             _bm_loss_fn, has_aux=True
#                         )
#                         bm_total_loss, bm_grads = bm_grad_fn(
#                             bm_train_state.params,
#                         )
#                         bm_train_state = bm_train_state.apply_gradients(
#                             grads=bm_grads
#                         )
#                     else:
#                         bm_total_loss = (0, (0, 0))
#
#                     return (train_state, bm_train_state), (
#                         total_loss,
#                         bm_total_loss,
#                     )
#
#                 # Unpack update_state: actor-critic / BM states and data.
#                 (
#                     train_state,
#                     bm_train_state,
#                     init_hidden_state_LBW_,
#                     bm_init_hidden_state_LBW_,
#                     traj_batch_TB_,
#                     gae_TB,
#                     targets_TB,
#                     rng,
#                 ) = update_state
#                 # Shuffle actors for each epoch and create minibatches.
#                 rng, _rng = jax.random.split(rng)
#                 batch = (
#                     init_hidden_state_LBW_,
#                     bm_init_hidden_state_LBW_,
#                     traj_batch_TB_,
#                     gae_TB,
#                     targets_TB,
#                 )
#
#                 # Shuffle along the batch axis (B dimension).
#                 permutation = jax.random.permutation(
#                     _rng, config["NUM_ACTORS"]
#                 )
#                 shuffled_batch = jax.tree.map(
#                     lambda x: jnp.take(x, permutation, axis=1), batch
#                 )
#                 # Split shuffled batch into NUM_MINIBATCHES along B dimension.
#                 minibatches = jax.tree.map(
#                     lambda x: jnp.swapaxes(
#                         jnp.reshape(
#                             x,
#                             [x.shape[0], config["NUM_MINIBATCHES"], -1]
#                             + list(x.shape[2:]),
#                         ),
#                         1,
#                         0,
#                     ),
#                     shuffled_batch,
#                 )
#
#                 # Scan over all minibatches in this epoch.
#                 (train_state, bm_train_state), (
#                     total_loss,
#                     bm_total_loss,
#                 ) = jax.lax.scan(
#                     _update_minbatch, (train_state, bm_train_state), minibatches
#                 )
#                 update_state = (
#                     train_state,
#                     bm_train_state,
#                     init_hidden_state_LBW_,
#                     bm_init_hidden_state_LBW_,
#                     traj_batch_TB_,
#                     gae_TB,
#                     targets_TB,
#                     rng,
#                 )
#                 return update_state, (total_loss, bm_total_loss)
#
#             update_state = (train_state, bm_train_state, init_hidden_state_LBW_, bm_init_hidden_state_LBW_, traj_batch_TB_, gae_TB, targets_TB, rng)
#             update_state, (loss_info, bm_loss_info) = jax.lax.scan(
#                 _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
#             )
#             train_state, bm_train_state = update_state[0], update_state[1]
#             metric_TB_ = traj_batch_TB_.info
#             metric = jax.tree.map(lambda x: x[-1].mean(), metric_TB_)
#
#             loss_info = jax.tree.map(lambda x: x.mean(), loss_info)
#             bm_loss_info = jax.tree.map(lambda x: x.mean(), bm_loss_info)
#             bm_metrics = jax.tree.map(lambda x: x.mean(), bm_metrics_TE_)
#
#             metric["loss"] = {
#                 "total_loss": loss_info[0],
#                 "value_loss": loss_info[1][0],
#                 "loss_actor": loss_info[1][1],
#                 "entropy": loss_info[1][2],
#                 "clip_frac": loss_info[1][3],
#                 "ratio": loss_info[1][4],
#                 "conv_action_masking_loss": loss_info[1][5],
#                 "valid_percentage_hands": bm_metrics["valid_percentage_hands"],
#                 "entropy_learned_BM": bm_metrics["entropy_legal"],
#                 "entropy_count_BM": bm_metrics["entropy_count"],
#                 "loss_belief_model": bm_loss_info[0],
#                 "entropy_belief_model": bm_loss_info[1][0],
#                 "loss_count": bm_loss_info[1][1],
#             }
#
#             jax.experimental.io_callback(log_global_metrics, None, metric, update_steps, env_reward, convention_reward, process_id)
#             rng = update_state[-1]
#             update_steps = update_steps + 1
#
#             runner_state = (train_state, bm_train_state, last_env_state_E_, prev_action_B, last_obs_EO_, last_done_B, last_hidden_state_LBW_, last_bm_hidden_state_LBW_, rng)
#
#             update_runner_state = (runner_state, update_steps)
#             return update_runner_state, None
#
#         update_state, metric = jax.lax.scan(_update_step, update_state, None, config["NUM_UPDATES_PER_INNER_LOOP"])
#         return update_state
#
#     def train(rng):
#
#         rng, _rng = jax.random.split(rng)
#         _rng = jax.random.split(_rng, config["NUM_GPUS"])
#         update_states = jax.pmap(_get_init_update_state, axis_name="devices")(_rng, actor_critic_params_stacked, belief_model_params_stacked)
#
#         pmapped_update = jax.pmap(update_agents, axis_name="devices")
#
#         wandb.log({
#                 "Avg SP": 0,
#                 "Min SP": 0,
#                 "Max SP": 0,
#                 "Avg XP": 0,
#                 "UpdateStep": 0
#         })
#         last_call_time = time.time()
#
#         print("Number of GPUs: ", config["NUM_GPUS"])
#         print("Number of outer updates: ", config["NUM_OUTER_UPDATES"])
#         for i in range(config["NUM_OUTER_UPDATES"]):
#
#             print('\n')
#             print("Outer Update Step:", i+1)
#
#             before_update = time.time()
#             update_states = pmapped_update(update_states, jnp.arange(config["NUM_GPUS"])) 
#             jax.block_until_ready(update_states)
#             now = time.time()
#             print("Time for Update:", now-before_update)
#
#             # GET ALL WEIGHTS ON ONE GPU
#             update_states_one_gpu = jax.tree.map(lambda x: jax.device_put(x, jax.devices()[0]), update_states)
#             train_states = update_states_one_gpu[0][0]
#             actor_critic_params = [jax.tree.map(lambda x: x[j], train_states).params for j in range(config["NUM_GPUS"])]
#             bm_train_states = update_states_one_gpu[0][1] # TODO
#             update_steps = update_states_one_gpu[1][0]
#
#             # Create WANDB DICT_TO_LOG
#             dict_to_log = {}
#
#             # COMPUTE SP AND XP SCORES
#             if config["XP_LOGGING"] and not config["TRAIN_BELIEF_MODEL"]:
#
#                 def log_eval_policy_metrics(rng, conv_idx, conv_str_repr):
#                     before_xp = time.time()
#                     sp_scores, xp_scores, sp_play_card_knowledge, xp_play_card_knowledge, sp_action_matrices, xp_action_matrices, sp_convention_metrics, xp_convention_metrics = get_cross_play_scores(rng, actor_critic_params, conv_idx, config)
#                     avg_sp_score, avg_xp_score = sp_scores.mean(), xp_scores.mean()
#                     min_sp_score, max_sp_score = sp_scores.min(), sp_scores.max()
#
#                     now = time.time()
#                     print(f"{conv_str_repr} Time for XP:", now-before_xp)
#
#                     if conv_idx == -1:
#
#                         dict_to_log["Avg SP"] = avg_sp_score
#                         dict_to_log["Min SP"] = min_sp_score
#                         dict_to_log["Max SP"] = max_sp_score
#                         dict_to_log["Avg XP"] = avg_xp_score
#                         dict_to_log["UpdateStep"] = update_steps
#
#                         play_card_knowledge_names = ["Neither", "OnlyColor", "OnlyRank", "Both"] # "NeitherConv", "OnlyColorConv", "OnlyRankConv", "BothConv"]
#                         sp_play_card_knowledge = list(sp_play_card_knowledge)
#                         # sp_play_card_knowledge[2] += sp_play_card_knowledge[3]
#                         # sp_play_card_knowledge[1] += sp_play_card_knowledge[2]
#                         # sp_play_card_knowledge[0] += sp_play_card_knowledge[1]
#                         for j in range(len(play_card_knowledge_names)):
#                             for process_id in range(config["NUM_GPUS"]):
#                                 dict_to_log[f"{process_id}_eval/{play_card_knowledge_names[j]}"] = sp_play_card_knowledge[j][process_id]
#
#                         for process_id in range(config["NUM_GPUS"]):
#                             fig = generate_action_plots(sp_action_matrices[process_id], process_id)
#                             wandb.log({f"{process_id}_eval/ActionMatrix/SP_{process_id}": fig})
#
#                         fig = plot_xp_matrix(sp_scores, xp_scores)
#                         wandb.log({f"{conv_str_repr}/XP_Matrix": fig})
#
#                     else:
#                         for process_id in range(config["NUM_GPUS"]):
#                             dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionApplies"] = sp_convention_metrics[0][process_id]
#                             dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionPlayed"] = sp_convention_metrics[1][process_id]
#                             dict_to_log[f"{conv_str_repr}/{process_id}_eval/FracConventionBroken"] = sp_convention_metrics[2][process_id]
#                             dict_to_log[f"{conv_str_repr}/{process_id}_eval/CumConventionActionTaken"] = sp_convention_metrics[3][process_id]
#
#                 for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]): 
#                     rng, _rng = jax.random.split(rng)
#                     log_eval_policy_metrics(_rng, conv_idx, conv_str_repr)
#
#                 rng, _rng = jax.random.split(rng)
#                 log_eval_policy_metrics(_rng, -1, "All")
#
#
#             if config["TRAIN_BELIEF_MODEL"]:
#                 def log_eval_bm_metrics(rng, conv_idx, conv_str_repr):
#                     before_bm_eval = time.time()
#                     _config = copy.deepcopy(config)
#                     if config["ACTOR_CRITIC_FOLDER"] is False:
#                         _config["CONV_PI_INJECTION"] = "IFFI" # only do this for bm eval rollouts
#                     bm_acc, conv_played = evaluate_belief_models(bm_train_states, train_states.params, conv_idx, _config)
#                     now = time.time()
#                     print(f"{conv_str_repr} Time for BM Evaluation:", now-before_bm_eval)
#
#                     for process_id in range(config["NUM_GPUS"]):
#                         print(f"{conv_str_repr} Seed {process_id} - BM Accuracy:", bm_acc[process_id])
#                         print(f"{conv_str_repr} Seed {process_id} - Conv Played Mean:", conv_played[process_id])
#                         wandb.log({f"{conv_str_repr}/{process_id}_eval/BM Accuracy": bm_acc[process_id], f"{conv_str_repr}/{process_id}_eval/Conv Played Mean": conv_played[process_id]})
#
#                 for conv_idx, conv_str_repr in enumerate(config["CONVENTIONS_STR"]): 
#                     rng, _rng = jax.random.split(rng)
#                     log_eval_bm_metrics(_rng, conv_idx, conv_str_repr)
#
#             # SAVE CHECKPOINT
#             if config["CHECKPOINTS"] == False and i != config["NUM_OUTER_UPDATES"]-1:
#                 pass
#
#             else:
#                 if config["TRAIN_POLICY"]:
#                     print("Save ActorCritic Weights")
#                     list_train_states = [jax.tree.map(lambda x: x[j], train_states) for j in range(config["NUM_GPUS"])]
#                     for process_id, train_state in enumerate(list_train_states):
#                         save_model_checkpoint(train_state, run_name, wandb_run_name, process_id, config)
#
#                 if config["TRAIN_BELIEF_MODEL"]:
#                     print("Save BeliefModel Weights")
#                     list_bm_train_states = [jax.tree.map(lambda x: x[j], bm_train_states) for j in range(config["NUM_GPUS"])]
#                     for process_id, bm_train_state in enumerate(list_bm_train_states):
#                         save_model_checkpoint(bm_train_state, run_name, wandb_run_name, process_id, config)         
#
#             # COMPUTE REMAINING TIME
#             elapsed = now - last_call_time
#             if i >= 2:
#                 remaining = elapsed * (config["NUM_OUTER_UPDATES"] - i+1) / 3600
#             else:
#                 remaining = 0
#             dict_to_log["Time remaining in hours"] = remaining
#             last_call_time = time.time()
#
#             # WANDB
#             wandb.log(dict_to_log)
#
#         return {"update_states": update_states}
#
#     return train
