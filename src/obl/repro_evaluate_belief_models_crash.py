# repro_evaluate_belief_models_crash.py
#
# Standalone repro for the crash inside utils.evaluate_belief_models(...)
# when running train.py config/belief0_CRP4_CYP3.yaml
#
# This script:
#  1) Reproduces the same "shape of arguments" that train.py passes:
#     - bm_train_states is a pmapped TrainState (leading axis = devices)
#     - agent_params is train_state.params from the same pmapped TrainState
#     - config is post-update_config(...) (like in train.py)
#     - and we mimic _log_eval_bm_metrics' config tweak: CONV_PI_INJECTION = "IFFI"
#  2) Calls evaluate_belief_models(...) and (ideally) triggers the same error.

import copy
from functools import partial
from pprint import pprint
import os

import json
import argparse
import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
from flax.training.train_state import TrainState
from obl.wrappers.convention_wrapper import ConventionEnvWrapper
from obl.wrappers.log_wrapper import LogEnvWrapper
import optax
import wandb
from jax.tree_util import tree_leaves, tree_flatten_with_path
from flax.traverse_util import unflatten_dict
from safetensors.flax import load_file
from hydra import initialize, compose
from omegaconf import OmegaConf

from agent import Agent
from networks import LSTMEncoder, BeliefModel, ActorCritic, sample_hand_from_belief_learned
from conventions.utils import get_verifier


def main():
    args = parse_args()
    raw_path = args.experiment

    config_name = raw_path[len("config/") : -len(".yaml")]
    with initialize(version_base=None, config_path="config"):
        cfg = compose(config_name=config_name)
        config = OmegaConf.to_container(cfg, resolve=True)

    update_config(config)

    print("=== Config AFTER train.update_config ===")
    pprint({k: config[k] for k in sorted(config.keys()) if k not in ("CONVENTIONS",)})

    verifier, convention_strs = get_verifier(config)
    config["CONVENTIONS_STR"] = convention_strs
    env = make_environment(config, verifier)

    print("Convention strings:", convention_strs)
    print("NUM_CONVENTIONS:", config["NUM_CONVENTIONS"])
    print("NUM_ENVS:", config["NUM_ENVS"])
    print("NUM_ACTORS:", config["NUM_ACTORS"])
    print("NUM_GPUS (device_count):", config["NUM_GPUS"])

    linear_schedule_fn = partial(_linear_schedule, config=config)
    init_fn = partial(
        _get_init_update_state,
        env=env,
        config=config,
        linear_schedule_fn=linear_schedule_fn,
    )

    seed = config.get("SEED", 0)
    if seed is False or seed is None:
        seed = np.random.randint(10000)
    rng = jax.random.PRNGKey(int(seed))

    rng, _rng = jax.random.split(rng)
    _rng = jax.random.split(_rng, int(config["NUM_GPUS"]))

    update_states = jax.pmap(init_fn, axis_name="devices")(
        _rng,
        jnp.zeros(int(config["NUM_GPUS"])),
        jnp.zeros(int(config["NUM_GPUS"])),
    )

    update_states_one_gpu = jax.tree.map(
        lambda x: jax.device_put(x, jax.devices()[0]), update_states
    )

    runner_state = update_states_one_gpu[0]
    train_states = runner_state[0]
    bm_train_states = runner_state[1]

    _config = copy.deepcopy(config)
    if config.get("ACTOR_CRITIC_FOLDER") is False:
        _config["CONV_PI_INJECTION"] = "IFFI"

    print("calling evaluate_belief_models(...)")

    for conv_idx, conv_label in enumerate(convention_strs):
        print(f"=== evaluate_belief_models(conv_idx={conv_idx}, label={conv_label}) ===")
        bm_acc, conv_played = evaluate_belief_models(
            bm_train_states,
            train_states.params,
            conv_idx,
            _config,
        )
        print("bm_acc:", bm_acc)
        print("conv_played:", conv_played)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        nargs="?",
        default="config/ippo.yaml",
        help="Experiment config path (e.g. config/belief0_CRP4_CYP3.yaml)",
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
        conv_spec = config["CONVENTION_FILE"]
        if os.path.exists(conv_spec):
            conv_path = conv_spec
        else:
            here = os.path.dirname(os.path.abspath(__file__))
            basename = os.path.basename(str(conv_spec))
            candidate_paths = [
                # Preferred: under conventions/config (repo-relative to this file).
                os.path.join(here, "conventions", "config", "unit_conventions", basename),
                os.path.join(here, "conventions", "config", "h_group_conventions", basename),
                # Back-compat:
                os.path.join(here, "unit_conventions", basename),
                os.path.join(here, "h_group_conventions", basename),
                os.path.join("unit_conventions", basename),
                os.path.join("h_group_conventions", basename),
            ]
            conv_path = next((p for p in candidate_paths if os.path.exists(p)), candidate_paths[-2])

        config["CONVENTIONS"] = load_json_list(os.path.abspath(conv_path))

    config["NUM_CONVENTIONS"] = len(config["CONVENTIONS"])


def _linear_schedule(count, *, config):
    """
    Compute a linear learning rate schedule based on update step `count`.

    The LR decays from initial value to 0 over NUM_UPDATES.
    """
    frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
    return config["LR"] * frac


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


def load_json_list(path):
    if path == "None":
        return []
    file = open(path)
    return json.load(file)


def make_environment(config, verifier):
    env_kwargs = dict(config["ENV_KWARGS"])
    env_kwargs["num_cards_of_rank"] = np.array(env_kwargs["num_cards_of_rank"])
    env = jaxmarl.make(config["ENV_NAME"], **env_kwargs)
    env = LogEnvWrapper(env)

    env = ConventionEnvWrapper(
        env=env,
        verifier=verifier,
        r_mix=config["R_MIX"],
        num_conventions=config["NUM_CONVENTIONS"],
        onehot_id_in_obs=bool(config["ONEHOT_ID_IN_OBS"]),  # <-- FIX
    )
    return env


def batchify(x_E_: dict, agent_list, num_actors):
    # x_E_[a] must be (E, F...)
    x_B_ = jnp.concatenate([x_E_[a] for a in agent_list], axis=0)  # (P*E, F...)
    return x_B_


def unbatchify(x_B_: jnp.ndarray, agent_list, num_envs, num_agents):
    # x_B_ must be (P*E, F...)
    chunks = jnp.split(x_B_, num_agents, axis=0)  # list of (E, F...)
    return {a: chunks[i] for i, a in enumerate(agent_list)}


def _bm_eval_mask_one_env(state_e, avail_e, conv_idx_e, *, verifier, agents, mask_type):
    return verifier.get_available_actions(
        agents,
        state_e,
        avail_e,
        mask_type=mask_type,
        convention_index=conv_idx_e,
    )


def _bm_eval_hidden_LBW_to_BL1W(hidden_state_LBW_):
    # (L,B,W) -> (B,L,1,W)
    return jax.tree.map(lambda x: x.transpose(1, 0, 2)[:, :, None, :], hidden_state_LBW_)


def _bm_eval_hidden_BL1W_to_LBW(hidden_state_BL1W_):
    # (B,L,1,W) -> (L,B,W)
    return jax.tree.map(lambda x: x.squeeze(axis=2).transpose(1, 0, 2), hidden_state_BL1W_)


def _bm_eval_agent_act_one(
    obs_o,
    done,
    avail_a,
    hidden_bl1w,
    rng,
    *,
    agent,
    agent_params,
):
    # Matches: _act = partial(agent.act, agent_params)
    return agent.act(agent_params, obs_o, done, avail_a, hidden_bl1w, rng)


def _bm_eval_belief_encode_hidden(
    bm_train_state,
    belief_model_params,
    bm_hidden_state_LBW_,
    obs_BO,
    done_B,
):
    next_hidden, encoded = bm_train_state.apply_fn(
        belief_model_params,
        bm_hidden_state_LBW_,
        obs_BO,
        done_B,
        method=BeliefModel.encode,
    )
    return next_hidden, encoded


def _bm_eval_unbatch_env_actions(actions_B, *, env, config):
    env_act_E1_ = unbatchify(actions_B, env.agents, config["NUM_ENVS"], env.num_agents)
    env_act_E_ = jax.tree.map(lambda x: x.squeeze(), env_act_E1_)
    return env_act_E_


def _bm_eval_actions_EP(env_act_E_, *, env):
    # Actions as (E, P)
    return jnp.stack([env_act_E_[agent_name] for agent_name in env.agents], axis=1)


def _bm_eval_pack_info_B(info_EP_, *, config):
    # keep info shaping (unchanged)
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
    return info_B_


def _bm_eval_belief_player_idx(next_env_state_E_):
    cur = next_env_state_E_.env_state.env_state.cur_player_idx  # (E,P)
    return jnp.argmax(cur, axis=-1).astype(jnp.int32)  # (E,)


def _bm_eval_resample_belief_player_hand(
    env_state_E_,
    fict_env_state_E_,
    belief_player_idx_E,
):
    # Resample only the belief player's hand into the *current* (pre-step) state
    player_hands_EPHCR = env_state_E_.env_state.env_state.player_hands
    fict_player_hands_EPHCR = fict_env_state_E_.player_hands

    E = player_hands_EPHCR.shape[0]
    env_ids = jnp.arange(E, dtype=jnp.int32)
    belief_player_idx_E = belief_player_idx_E.astype(jnp.int32)

    fict_selected_EHCR = fict_player_hands_EPHCR[env_ids, belief_player_idx_E]  # (E,H,C,R)
    re_sampled_player_hands_EPHCR = player_hands_EPHCR.at[env_ids, belief_player_idx_E].set(
        fict_selected_EHCR
    )

    resampled_env_state_E_ = env_state_E_.env_state.env_state.replace(
        player_hands=re_sampled_player_hands_EPHCR
    )
    return resampled_env_state_E_


def _bm_eval_convention_action_taken_specific(state_e, actions_ep, *, verifier, convention_index):
    return verifier._convention_action_taken(state_e, actions_ep, convention_index=convention_index)


def _bm_eval_convention_applies_specific(state_e, *, verifier, convention_index):
    return verifier.check_convention_applies(state_e, convention_index=convention_index)


def _bm_eval_convention_action_taken_by_id(state_e, actions_ep, convention_id, *, verifier):
    return verifier._convention_action_taken(state_e, actions_ep, convention_index=convention_id)


def _bm_eval_convention_applies_by_id(state_e, convention_id, *, verifier):
    return verifier.check_convention_applies(state_e, convention_index=convention_id)


def _bm_eval_taken_any(state_e, actions_ep, conv_ids_J, *, verifier):
    taken_J = jax.vmap(
        partial(_bm_eval_convention_action_taken_by_id, verifier=verifier),
        in_axes=(None, None, 0),
    )(state_e, actions_ep, conv_ids_J)
    return jnp.any(taken_J)


def _bm_eval_applies_any(state_e, conv_ids_J, *, verifier):
    applies_J = jax.vmap(
        partial(_bm_eval_convention_applies_by_id, verifier=verifier),
        in_axes=(None, 0),
    )(state_e, conv_ids_J)
    return jnp.any(applies_J)


def _bm_eval_compute_bm_acc_and_played(
    *,
    env_state_E_,
    actions_EP,
    resampled_env_state_E_,
    verifier,
    config,
    conv_idx_int,
):
    num_conventions = int(getattr(verifier, "num_conventions", config["NUM_CONVENTIONS"]))
    conv_ids_J = jnp.arange(num_conventions, dtype=jnp.int32)

    if conv_idx_int > -1:
        ci = jnp.int32(conv_idx_int)

        p0_convention_action_taken_E = jax.vmap(
            partial(_bm_eval_convention_action_taken_specific, verifier=verifier, convention_index=ci),
            in_axes=(0, 0),
        )(env_state_E_.env_state.env_state, actions_EP)

        p1_hand_sampled_correctly_E = jax.vmap(
            partial(_bm_eval_convention_applies_specific, verifier=verifier, convention_index=ci),
            in_axes=(0,),
        )(resampled_env_state_E_)

    else:
        # "All": any convention action taken / any convention applies
        p0_convention_action_taken_E = jax.vmap(
            partial(_bm_eval_taken_any, conv_ids_J=conv_ids_J, verifier=verifier),
            in_axes=(0, 0),
        )(env_state_E_.env_state.env_state, actions_EP)

        p1_hand_sampled_correctly_E = jax.vmap(
            partial(_bm_eval_applies_any, conv_ids_J=conv_ids_J, verifier=verifier),
            in_axes=(0,),
        )(resampled_env_state_E_)

    # Compute mean only where convention action is taken, handle empty case
    num_action_taken = p0_convention_action_taken_E.sum()
    bm_acc = jnp.where(
        num_action_taken > 0,
        (p1_hand_sampled_correctly_E * p0_convention_action_taken_E).sum() / num_action_taken,
        1.0,
    )

    conv_played_mean = p0_convention_action_taken_E.mean()
    return bm_acc, conv_played_mean

def _evaluate_belief_models_env_step(
    carry,
    unused,
    *,
    env,
    verifier,
    agent,
    bm_train_state,
    belief_model_params,
    agent_params,
    config,
    conv_idx_int,
):
    rng, done_B, env_state_E_, obs_EO_, hidden_state_LBW_, bm_hidden_state_LBW_ = carry

    # Legal moves from underlying Hanabi state
    avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state.env_state)

    # Mask legal actions using verifier (already indexed per-env convention)
    conv_idx_E = env_state_E_.convention_index
    mask_type = (config.get("CONV_PI_INJECTION") or "")

    avail_actions_EA_ = jax.vmap(
        partial(
            _bm_eval_mask_one_env,
            verifier=verifier,
            agents=env.agents,
            mask_type=mask_type,
        ),
        in_axes=(0, 0, 0),
    )(
        env_state_E_.env_state.env_state,
        avail_actions_EA_,
        conv_idx_E,
    )

    avail_actions_BA = jax.lax.stop_gradient(
        batchify(avail_actions_EA_, env.agents, config["NUM_ACTORS"])
    )
    obs_BO = batchify(obs_EO_, env.agents, config["NUM_ACTORS"])

    # (L,B,W) -> (B,L,1,W)
    hidden_state_BL1W_ = _bm_eval_hidden_LBW_to_BL1W(hidden_state_LBW_)

    rng, _rng = jax.random.split(rng)
    rng_B_ = jax.random.split(_rng, config["NUM_ACTORS"])

    next_hidden_state_BL1W_, actions_B = jax.vmap(
        partial(_bm_eval_agent_act_one, agent=agent, agent_params=agent_params),
        in_axes=(0, 0, 0, 0, 0),
    )(obs_BO, done_B, avail_actions_BA, hidden_state_BL1W_, rng_B_)

    # (B,L,1,W) -> (L,B,W)
    next_hidden_state_LBW_ = _bm_eval_hidden_BL1W_to_LBW(next_hidden_state_BL1W_)

    # Belief encode (hidden update; output unused, unchanged)
    next_bm_hidden_state_LBW_, _ = _bm_eval_belief_encode_hidden(
        bm_train_state,
        belief_model_params,
        bm_hidden_state_LBW_,
        obs_BO,
        done_B,
    )

    # Step envs
    rng, _rng = jax.random.split(rng)
    rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])

    env_act_E_ = _bm_eval_unbatch_env_actions(actions_B, env=env, config=config)

    next_obs_EO_, next_env_state_E_, reward_E_, next_done_E_, info_EP_ = jax.vmap(
        env.step, in_axes=(0, 0, 0)
    )(rng_E_, env_state_E_, env_act_E_)

    reward_B = batchify(reward_E_, env.agents, config["NUM_ACTORS"]).squeeze()
    next_done_B = batchify(next_done_E_, env.agents, config["NUM_ACTORS"]).squeeze()

    # keep info shaping (unchanged)
    _ = reward_B  # preserve computation shape/ordering; reward_B unused later
    _info_B_ = _bm_eval_pack_info_B(info_EP_, config=config)
    _ = _info_B_  # preserve computation shape/ordering; info_B_ unused later

    next_obs_BO = batchify(next_obs_EO_, env.agents, config["NUM_ACTORS"])

    # Encode next state for belief sampling
    _, next_encoded_state_BW = _bm_eval_belief_encode_hidden(
        bm_train_state,
        belief_model_params,
        next_bm_hidden_state_LBW_,
        next_obs_BO,
        next_done_B,
    )

    belief_player_idx_E = _bm_eval_belief_player_idx(next_env_state_E_)

    temp_bm_train_state = bm_train_state.replace(params=belief_model_params)

    fict_env_state_E_, bm_metrics_E_ = sample_hand_from_belief_learned(
        temp_bm_train_state,
        rng,
        next_env_state_E_.env_state.env_state,
        next_encoded_state_BW,
        next_obs_BO,
        belief_player_idx_E,
    )

    # Actions as (E, P)
    actions_EP = _bm_eval_actions_EP(env_act_E_, env=env)

    # Resample only the belief player's hand into the *current* (pre-step) state
    resampled_env_state_E_ = _bm_eval_resample_belief_player_hand(
        env_state_E_,
        fict_env_state_E_,
        belief_player_idx_E,
    )

    bm_acc, conv_played_mean = _bm_eval_compute_bm_acc_and_played(
        env_state_E_=env_state_E_,
        actions_EP=actions_EP,
        resampled_env_state_E_=resampled_env_state_E_,
        verifier=verifier,
        config=config,
        conv_idx_int=conv_idx_int,
    )

    next_carry = (
        rng,
        next_done_B,
        next_env_state_E_,
        next_obs_EO_,
        next_hidden_state_LBW_,
        next_bm_hidden_state_LBW_,
    )
    return next_carry, (bm_acc, conv_played_mean)


def _evaluate_belief_models_rollout(
    belief_model_params,
    agent_params,
    *,
    bm_train_state,
    env,
    verifier,
    agent,
    config,
    conv_idx,
):

    rng = jax.random.PRNGKey(42)
    rng, _rng = jax.random.split(rng)
    rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])

    obs_EO_, env_state_E_ = jax.vmap(
        env.reset,
        in_axes=(0, None),
    )(rng_E_, conv_idx)

    hidden_state_LBW_ = agent.initialize_hidden_state(
        config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
    )

    bm_hidden_state_LBW_ = LSTMEncoder.initialize_hidden_state(
        config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
    )

    init_carry = (
        rng,
        jnp.zeros((config["NUM_ACTORS"],), dtype=jnp.bool_),
        env_state_E_,
        obs_EO_,
        hidden_state_LBW_,
        bm_hidden_state_LBW_,
    )

    _, (bm_acc, conv_played) = jax.lax.scan(partial(
        _evaluate_belief_models_env_step,
        env=env,
        verifier=verifier,
        agent=agent,
        bm_train_state=bm_train_state,
        belief_model_params=belief_model_params,
        agent_params=agent_params,
        config=config,
        conv_idx_int=conv_idx,
    ), init_carry, xs=None, length=240)

    final_bm_acc = bm_acc.mean()
    final_conv_played_mean = conv_played.mean()

    return final_bm_acc, final_conv_played_mean


def evaluate_belief_models(bm_train_state, agent_params, conv_idx, config):
    verifier, _ = get_verifier(config)
    env = make_environment(config, verifier)
    agent = Agent(config, env)

    bm_eval_results = jax.vmap(partial(
        _evaluate_belief_models_rollout,
        bm_train_state=bm_train_state,
        env=env,
        verifier=verifier,
        agent=agent,
        config=config,
        conv_idx=conv_idx,
    ), in_axes=(0, 0))(
        bm_train_state.params, agent_params
    )

    return bm_eval_results

if __name__ == "__main__":
    main()
