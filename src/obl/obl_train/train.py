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
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
import os
import re
import time
from networks import LSTMEncoder, LSTMDecoder, BeliefModel, ActorCritic, sample_hand_from_belief_learned
from utils import batchify, unbatchify, save_model_checkpoint, get_cross_play_scores, plot_xp_matrix, generate_action_plots
from safetensors.flax import load_file
from flax.traverse_util import unflatten_dict
from verifiers import UnitConventionRewardWrapper, UnitConventionBeliefMarginalizer
import copy

# ABC_ means either pytree with all leaves having shape ABC, or a jnp.ndarray whose shape begins with ABC
# T = NUM_STEPS
# K = k
# E = NUM_ENVS
# P = NUM_PLAYERS
# B = BATCH_SIZE = NUM_ACTORS = E * P
# O = OBSERVATION_SPACE_SIZE
# A = ACTION_SPACE_SIZE
# H = HAND_SIZE
# C = NUM_COLORS
# R = NUM_RANKS
# X = C * R
# Y = H * C * R
# Z = (P - 1) * H * C * R
# D = DECK_SIZE
# M = MINIBATCH_SIZE
# W = LAYER_WIDTH
# L = NUM_RNN_LAYERS
# Q = T*E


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


def make_train(config, run_name, wandb_run_name):
    """
    Build the main training function for the OBL / PPO-style learner.

    This function closes over the configuration, environment construction,
    network initialisation and optimisation setup, and returns a callable:

        train(rng: jax.random.PRNGKey) -> dict

    that performs the full training loop (including OBL fictitious rollouts,
    PPO updates, cross-play evaluation and checkpointing).
    """
    # Create base Hanabi environment and apply convention-based reward wrapper.
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    env = UnitConventionRewardWrapper(env, config["CONVENTION"], config["R_MIX"])

    # Helper for belief marginalisation used in OBL fictitious rollouts.
    belief_marginalizer = UnitConventionBeliefMarginalizer(config["CONVENTION"])

    # If we are training only the belief model, override a bunch of config flags.
    if config["TRAIN_BELIEF_MODEL"]:
        assert config["TRAIN_POLICY"] == False
        config["OBL"] == False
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
            assert config["k"] % env.num_agents == 0
            config["GAMMA"] = 1
            config["GAE_LAMBDA"] = 1
    else:
        # Without OBL, we always compute values for both acting and non-acting players.
        config["ACTING_PLAYER_ONLY"] = False  # Necessary since GAE always uses values from the perspective of both acting and non-acting player

    # If we use a public RNN, we also add FF streams with private info.
    if config["PUBLIC_RNN"]:
        config["ACTOR_FF_STREAM"] = True
        config["CRITIC_FF_STREAM"] = True

    # Derived configuration quantities.
    # NUM_ACTORS is number of per-player environments (one per player per env).
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
    # NUM_UPDATES is total PPO-like update steps.
    config["NUM_UPDATES"] = int(config["TOTAL_TIMESTEPS"]) // config["NUM_STEPS"] // config["NUM_ENVS"]
    # Per-update minibatch size.
    config["MINIBATCH_SIZE"] = config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    # Split updates into outer loops for logging / XP evaluation.
    config["NUM_OUTER_UPDATES"] = config["NUM_UPDATES"] // config["LOG_INTERVAL"]
    config["NUM_UPDATES_PER_INNER_LOOP"] = config["NUM_UPDATES"] // config["NUM_OUTER_UPDATES"]
    # Number of available devices (usually GPUs).
    config["NUM_GPUS"] = jax.device_count()

    # Load (or initialise dummy) belief model params for each device.
    if config["BELIEF_MODEL_FOLDER"] == False:
        # Dummy zero params when not loading a trained belief model.
        belief_model_params_stacked = jnp.zeros(config["NUM_GPUS"])
    else:
        # Load multiple .safetensors belief model checkpoints and stack them.
        belief_model_filenames = sorted([f for f in os.listdir(config["BELIEF_MODEL_FOLDER"]) if f.endswith(".safetensors")])
        belief_model_params_list = [unflatten_dict(load_file(os.path.join(config["BELIEF_MODEL_FOLDER"], f)), sep=",") for f in belief_model_filenames]
        belief_model_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *belief_model_params_list[:config["NUM_GPUS"]])

    # Similarly, load (or initialise dummy) actor-critic params for each device.
    if config["ACTOR_CRITIC_FOLDER"] == False:
        actor_critic_params_stacked = jnp.zeros(config["NUM_GPUS"])
    else:
        actor_critic_filenames = sorted([f for f in os.listdir(config["ACTOR_CRITIC_FOLDER"]) if f.endswith(".safetensors")])
        actor_critic_params_list = [unflatten_dict(load_file(os.path.join(config["ACTOR_CRITIC_FOLDER"], f)), sep=",") for f in actor_critic_filenames]
        actor_critic_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *actor_critic_params_list[:config["NUM_GPUS"]])

    # Wrap environment with a logging wrapper that records episode-level stats.
    env = LogWrapper(env)

    def linear_schedule(count):
        """
        Compute a linear learning rate schedule based on update step `count`.

        The LR decays from initial value to 0 over NUM_UPDATES.
        """
        frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
        return config["LR"] * frac

    def _get_init_update_state(rng, actor_critic_params, belief_model_params):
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
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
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
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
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
        obs_EO_, env_state_E_ = jax.vmap(env.reset, in_axes=(0,))(rng_E_)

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
        prev_action_B = jnp.zeros((config["NUM_ACTORS"],), dtype=int) * 20  # 20 is no-op action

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

    @jax.jit
    def update_agents(update_state, process_id):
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

        # TRAIN LOOP
        def _update_step(update_runner_state, unused):
            """
            Single "outer" update step:

            1. Collect on-policy trajectories for NUM_STEPS.
            2. Optionally generate OBL fictitious rollouts.
            3. Compute returns / advantages.
            4. Run PPO-style updates (multiple epochs, minibatches).
            5. Log metrics to Weights & Biases.
            """
            runner_state, update_steps = update_runner_state

            # Extract initial hidden states used to seed PPO updates.
            init_hidden_state_LBW_, bm_init_hidden_state_LBW_ = runner_state[-3], runner_state[-2]

            def _env_step(runner_state, predetermined_action_B):
                """
                One environment step used inside `jax.lax.scan`.

                This function:
                - Selects an action for each actor (or uses predetermined action).
                - Encodes history with the belief model.
                - Steps the environment.
                - Packs everything into a Transition object.
                """
                (
                    train_state,
                    bm_train_state,
                    env_state_E_,
                    prev_action_B,
                    obs_EO_,
                    done_B,
                    hidden_state_LBW_,
                    bm_hidden_state_LBW_,
                    rng,
                ) = runner_state  # Could make obs and done either both batches or both dicts

                # SELECT ACTION
                # Compute legal moves per environment and batchify to shape (B, A).
                avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state)
                avail_actions_BA = jax.lax.stop_gradient(
                    batchify(avail_actions_EA_, env.agents, config["NUM_ACTORS"])
                )

                # Batchify observations from E×P dict to B×O array.
                obs_BO = batchify(obs_EO_, env.agents, config["NUM_ACTORS"])

                # Extract hands (E×P×H×C×R) and reshape into B×H×X representation.
                hand_EPHCR = env_state_E_.env_state.player_hands
                hand_BHX = hand_EPHCR.swapaxes(0, 1).reshape(
                    (config["NUM_ACTORS"], hand_EPHCR.shape[2], -1)
                )

                # Extract deck and broadcast across players.
                deck_EDCR = env_state_E_.env_state.deck
                deck_BDX = jnp.stack([deck_EDCR] * env.num_agents).reshape(
                    (config["NUM_ACTORS"], deck_EDCR.shape[1], -1)
                )

                # hand_plus_deck_BX is counts of each card type in hand + deck.
                hand_plus_deck_BX = hand_BHX.sum(axis=1) + deck_BDX.sum(axis=1)

                # Flatten hand into B×Y vector.
                hand_BY = hand_BHX.reshape((config["NUM_ACTORS"], -1))

                # Card knowledge (belief over card types for each card slot).
                card_knowledge_EPHX = env_state_E_.env_state.card_knowledge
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

                # Encode history with belief model encoder.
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
                info_B_ = jax.tree.map(lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"])), info_EP_)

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

            # For on-policy rollouts, we use no predetermined actions (all -1).
            predetermined_actions_TB = -jnp.ones(
                (config["NUM_STEPS"], config["NUM_ACTORS"]), dtype=int
            )

            # Scan over environment steps to collect NUM_STEPS transitions.
            runner_state, traj_batch_TB_ = jax.lax.scan(
                _env_step, runner_state, predetermined_actions_TB, config["NUM_STEPS"]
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

            # collect convention metrics before fictitious rollouts
            convention_mask = traj_batch_TB_.info["convention_action_taken"]
            num_convention = convention_mask.sum() + 1e-8

            # These metrics summarise convention compliance over the trajectory.
            break_rate = (
                traj_batch_TB_.info["convention_broken"] * convention_mask
            ).sum() / num_convention
            play_rate = (
                traj_batch_TB_.info["convention_played"] * convention_mask
            ).sum() / num_convention
            applies_rate = (traj_batch_TB_.info["convention_applies"]).mean()
            action_taken_rate = (traj_batch_TB_.info["convention_action_taken"]).mean()
            env_reward = traj_batch_TB_.info["env_reward"].mean()
            convention_reward = traj_batch_TB_.info["convention_reward"].mean()

            # COMPUTE TD(LAMBDA) TARGETS
            def _compute_targets(last_env_state_E_, last_obs_EO_, last_done_B, last_hidden_state_LBW_, traj_batch_TB_):
                """
                Compute TD(λ) / GAE targets given the last value estimate and trajectory.
                """
                # Batchify last observation and construct critic input.
                last_obs_BO = batchify(last_obs_EO_, env.agents, config["NUM_ACTORS"])
                last_hand_EPHCR = last_env_state_E_.env_state.player_hands
                last_hand_BY = last_hand_EPHCR.swapaxes(0, 1).reshape(
                    (config["NUM_ACTORS"], -1)
                )
                avail_actions_EA_ = avail_actions = jax.vmap(env.get_legal_moves)(
                    last_env_state_E_.env_state
                )
                avail_actions_BA = jax.lax.stop_gradient(
                    batchify(avail_actions, env.agents, config["NUM_ACTORS"])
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

                def _compute_targets_from_gae(traj_batch_TB_, last_value_B, last_done_B):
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

                targets_TB = _compute_targets_from_gae(
                    traj_batch_TB_, last_value_B, last_done_B
                )
                return targets_TB

            # COLLECT FICTITIOUS ROLLOUTS (OBL)
            def _get_fict_traj_batch(rng, traj_batch_TB_):
                """
                Construct OBL fictitious trajectories by:

                1. Sampling fictitious private hands / decks from the belief model.
                2. Recomputing observations consistent with those hands.
                3. Rolling out k-step fictitious trajectories under the current policy.
                """
                def _sample_fict_state_and_obs(traj_batch_B_, rng):
                    """
                    For a single time step B, sample a new env_state and obs consistent
                    with agent's belief about the acting player's hand.
                    """

                    # Acting player index per environment (E).
                    acting_player_idx_E = jax.vmap(
                        lambda x: jnp.nonzero(x, size=1)[0][0]
                    )(traj_batch_B_.env_state.env_state.cur_player_idx)

                    if config["CONV_AWARE"]:
                        # For convention-aware belief marginalisation, we use previous actions.
                        prev_action_EA = traj_batch_B_.prev_action.reshape(
                            (env.num_agents, config["NUM_ENVS"])
                        ).swapaxes(0, 1)
                        log_env_state_E_ = traj_batch_B_.env_state
                        env_state_E_ = log_env_state_E_.env_state
                        card_knowledge_EPHX = jax.vmap(
                            belief_marginalizer.marginalize, (0, 0, 0)
                        )(env_state_E_, prev_action_EA, acting_player_idx_E)

                    else:
                        # Without convention-aware marginalisation, use raw card_knowledge.
                        card_knowledge_EPHX = traj_batch_B_.env_state.env_state.card_knowledge

                    # Sample new hands / decks from the belief model.
                    fict_env_state_E_, bm_metrics_E_ = sample_hand_from_belief_learned(
                        bm_train_state,
                        rng,
                        traj_batch_B_.env_state.env_state,
                        traj_batch_B_.encoded_state,
                        traj_batch_B_.obs,
                        acting_player_idx_E,
                        card_knowledge_EPHX,
                    )
                    # Re-wrap into LogWrapper state (env_state + logging info).
                    fict_env_state_E_ = traj_batch_B_.env_state.replace(
                        env_state=fict_env_state_E_
                    )

                    # Extract hands and flatten to E×P×Y.
                    fict_hands_EPHCR = fict_env_state_E_.env_state.player_hands
                    fict_hands_EPY = fict_hands_EPHCR.reshape(
                        fict_hands_EPHCR.shape[:2] + (-1,)
                    )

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

                # Sample fictitious states / obs for each time step T.
                rng, _rng = jax.random.split(rng)
                rng_T_ = jax.random.split(_rng, config["NUM_STEPS"])
                fict_env_state_TE_, fict_obs_TEO_, bm_metrics_TE_ = jax.vmap(
                    _sample_fict_state_and_obs, (0, 0)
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

                def _scanned_env_step(train_state, bm_train_state, fict_runner_state, predetermined_actions_KB):
                    """
                    For a single time step, run k-step fictitious rollout with fixed
                    action at step 0, and policy-driven actions afterwards.
                    """
                    fict_runner_state = (train_state, bm_train_state) + fict_runner_state
                    fict_runner_state, fict_traj_batch_KB_ = jax.lax.scan(
                        _env_step, fict_runner_state, predetermined_actions_KB, config["k"]
                    )
                    # Return runner_state without train_state / bm_train_state.
                    return fict_runner_state[2:], fict_traj_batch_KB_

                # Vectorise fictitious rollouts over time dimension T.
                fict_runner_state_T_, fict_traj_batch_TKB_ = jax.vmap(
                    _scanned_env_step, (None, None, 0, 0)
                )(train_state, bm_train_state, fict_runner_state_T_, predetermined_actions_TKB)
                return fict_runner_state_T_, fict_traj_batch_TKB_, bm_metrics_TE_

            # Handle three training regimes:
            # 1) Policy training with OBL.
            # 2) Policy training without OBL.
            # 3) Belief model only training.
            if config["TRAIN_POLICY"] and config["OBL"]:
                # Generate fictitious trajectories and BM metrics.
                fict_runner_state_T_, fict_traj_batch_TKB_, bm_metrics_TE_ = _get_fict_traj_batch(
                    rng, traj_batch_TB_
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
                fict_targets_TKB = jax.vmap(
                    _compute_targets, (0, 0, 0, 0, 0)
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
            def _update_epoch(update_state, unused):
                """
                Run one PPO epoch: shuffle data, split into minibatches, and apply
                actor-critic and belief model updates.
                """
                def _update_minbatch(train_states, batch_info):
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

                    def _loss_fn(params):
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

                        # Entropy bonus encourages exploration.
                        entropy = (
                            actor_mask_TM * pi_TMA_.entropy()
                        ).sum() / actor_mask_TM.sum()

                        total_loss = (
                            actor_loss
                            + config["VF_COEF"] * value_loss
                            - config["ENT_COEF"] * entropy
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
                        )

                    if config["TRAIN_POLICY"]:
                        # Compute gradients for actor-critic.
                        grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                        total_loss, grads = grad_fn(
                            train_state.params,
                        )
                        train_state = train_state.apply_gradients(grads=grads)
                    else:
                        # If not training policy, no-op loss.
                        total_loss = (0, (0, 0, 0, 0, 0, 0))

                    def _bm_loss_fn(bm_params):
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
                            (_rng, bm_init_hidden_state_LMW_),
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
                        # Cross-entropy losses for count and legal distributions.
                        loss_count = jnp.mean(
                            optax.losses.softmax_cross_entropy(
                                logits_new_card_count_TMHX, hand_TMHX
                            )
                        )
                        loss_legal = jnp.mean(
                            optax.losses.softmax_cross_entropy(
                                logits_new_card_legal_TMHX, hand_TMHX
                            )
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

                    if config["TRAIN_BELIEF_MODEL"]:
                        # Compute gradients for belief model.
                        bm_grad_fn = jax.value_and_grad(
                            _bm_loss_fn, has_aux=True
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

                # Unpack update_state: actor-critic / BM states and data.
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

                # Scan over all minibatches in this epoch.
                (train_state, bm_train_state), (
                    total_loss,
                    bm_total_loss,
                ) = jax.lax.scan(
                    _update_minbatch, (train_state, bm_train_state), minibatches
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

            # Prepare update_state for PPO epochs and run UPDATE_EPOCHS.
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
            update_state, (loss_info, bm_loss_info) = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_state, bm_train_state = update_state[0], update_state[1]

            # Aggregate metrics over time by taking last timestep and averaging.
            metric_TB_ = traj_batch_TB_.info
            metric = jax.tree.map(lambda x: x[-1].mean(), metric_TB_)

            # Average losses / BM metrics over epochs and minibatches.
            loss_info = jax.tree.map(lambda x: x.mean(), loss_info)
            bm_loss_info = jax.tree.map(lambda x: x.mean(), bm_loss_info)
            bm_metrics = jax.tree.map(lambda x: x.mean(), bm_metrics_TE_)

            # Build nested dict of scalar metrics to log.
            metric["loss"] = {
                "total_loss": loss_info[0],
                "value_loss": loss_info[1][0],
                "loss_actor": loss_info[1][1],
                "entropy": loss_info[1][2],
                "clip_frac": loss_info[1][3],
                "ratio": loss_info[1][4],
                "valid_percentage_hands": bm_metrics["valid_percentage_hands"],
                "entropy_learned_BM": bm_metrics["entropy_legal"],
                "entropy_count_BM": bm_metrics["entropy_count"],
                "loss_belief_model": bm_loss_info[0],
                "entropy_belief_model": bm_loss_info[1][0],
                "loss_count": bm_loss_info[1][1],
            }

            def callback(metric, process_id, update_steps, break_rate, play_rate, applies_rate, env_reward, convention_reward, action_taken_rate):
                """
                Host-side callback (via io_callback) to log metrics to WandB.

                This runs on the CPU, outside of JIT, and can perform Python I/O.
                """
                # Prefix metrics by process_id to distinguish per-device logs.
                metric["loss"] = {
                    f"{process_id}/{key}": metric["loss"][key]
                    for key in metric["loss"]
                }
                dict_to_log = {
                    f"{process_id}/EP Returns": metric["returned_episode_returns"],
                    f"UpdateStep": update_steps,
                    f"{process_id}/Break Rate": break_rate,
                    f"{process_id}/Correct Play Rate": play_rate,
                    f"{process_id}/Applies Rate": applies_rate,
                    f"{process_id}/Env Reward": env_reward,
                    f"{process_id}/Convention Reward": convention_reward,
                    f"{process_id}/Convention Action Taken Rate": action_taken_rate,
                    **metric["loss"],
                }
                wandb.log(dict_to_log)

            # Call callback on host.
            jax.experimental.io_callback(
                callback,
                None,
                metric,
                process_id,
                update_steps,
                break_rate,
                play_rate,
                applies_rate,
                env_reward,
                convention_reward,
                action_taken_rate,
            )
            rng = update_state[-1]
            update_steps = update_steps + 1

            # Update runner_state with new env + network states.
            runner_state = (
                train_state,
                bm_train_state,
                last_env_state_E_,
                prev_action_B,
                last_obs_EO_,
                last_done_B,
                last_hidden_state_LBW_,
                last_bm_hidden_state_LBW_,
                rng,
            )

            update_runner_state = (runner_state, update_steps)
            return update_runner_state, None

        # Run NUM_UPDATES_PER_INNER_LOOP outer updates on this device.
        update_state, metric = jax.lax.scan(
            _update_step, update_state, None, config["NUM_UPDATES_PER_INNER_LOOP"]
        )
        return update_state

    def train(rng):
        """
        Top-level training function returned by `make_train`.

        This function:
        - PMAPs initialisation across devices.
        - PMAPs the inner training loop (`update_agents`).
        - Periodically evaluates self-play / cross-play scores.
        - Saves checkpoints and logs metrics to WandB.

        Parameters
        ----------
        rng : jax.random.PRNGKey
            Global random key for this run.

        Returns
        -------
        dict
            Dictionary containing final update_states.
        """

        # Split RNG across devices for initialisation.
        rng, _rng = jax.random.split(rng)
        _rng = jax.random.split(_rng, config["NUM_GPUS"])

        # Initialise per-device training states via pmap.
        update_states = jax.pmap(_get_init_update_state, axis_name="devices")(
            _rng, actor_critic_params_stacked, belief_model_params_stacked
        )

        # pmap over `update_agents` to distribute training.
        pmapped_update = jax.pmap(update_agents, axis_name="devices")

        # Log initial XP-related metrics.
        wandb.log(
            {
                "Avg SP": 0,
                "Min SP": 0,
                "Max SP": 0,
                "Avg XP": 0,
                "UpdateStep": 0,
            }
        )
        last_call_time = time.time()

        print("Number of GPUs: ", config["NUM_GPUS"])
        print("Number of outer updates: ", config["NUM_OUTER_UPDATES"])
        for i in range(config["NUM_OUTER_UPDATES"]):

            print('\n')
            print("Outer Update Step:", i + 1)

            # Distributed training step across devices.
            before_update = time.time()
            update_states = pmapped_update(update_states, jnp.arange(config["NUM_GPUS"]))
            jax.block_until_ready(update_states)
            now = time.time()
            print("Time for Update:", now - before_update)

            # GET ALL WEIGHTS ON ONE GPU
            # Gather multi-device state onto a single host/device for evaluation.
            update_states_one_gpu = jax.tree.map(
                lambda x: jax.device_put(x, jax.devices()[0]), update_states
            )
            train_states = update_states_one_gpu[0][0]
            # Extract actor-critic params for each process/device.
            actor_critic_params = [
                jax.tree.map(lambda x: x[j], train_states).params
                for j in range(config["NUM_GPUS"])
            ]
            bm_train_states = update_states_one_gpu[0][1]  # TODO: similar extraction if needed.
            update_steps = update_states_one_gpu[1][0]

            # Create WANDB DICT_TO_LOG for XP metrics and timing.
            dict_to_log = {}

            # COMPUTE SP AND XP SCORES
            if config["XP_LOGGING"] and not config["TRAIN_BELIEF_MODEL"]:
                # Evaluate cross-play and self-play scores for the current set of agents.
                before_xp = time.time()
                rng, _rng = jax.random.split(rng)
                (
                    sp_scores,
                    xp_scores,
                    sp_play_card_knowledge,
                    xp_play_card_knowledge,
                    sp_action_matrices,
                    xp_action_matrices,
                    sp_convention_metrics,
                    xp_convention_metrics,
                ) = get_cross_play_scores(_rng, actor_critic_params, config)
                avg_sp_score, avg_xp_score = sp_scores.mean(), xp_scores.mean()
                min_sp_score, max_sp_score = sp_scores.min(), sp_scores.max()

                # Summarise XP / SP scalars.
                dict_to_log["Avg SP"] = avg_sp_score
                dict_to_log["Min SP"] = min_sp_score
                dict_to_log["Max SP"] = max_sp_score
                dict_to_log["Avg XP"] = avg_xp_score
                dict_to_log["UpdateStep"] = update_steps

                # Break down play-card knowledge into cumulative categories.
                play_card_knowledge_names = ["Neither", "OnlyColor", "OnlyRank", "Both"]
                sp_play_card_knowledge = list(sp_play_card_knowledge)
                sp_play_card_knowledge[2] += sp_play_card_knowledge[3]
                sp_play_card_knowledge[1] += sp_play_card_knowledge[2]
                sp_play_card_knowledge[0] += sp_play_card_knowledge[1]
                for j in range(len(play_card_knowledge_names)):
                    for process_id in range(config["NUM_GPUS"]):
                        dict_to_log[
                            f"{process_id}_eval/{play_card_knowledge_names[j]}"
                        ] = sp_play_card_knowledge[j][process_id]
                # Log convention metrics for evaluation environments.
                for process_id in range(config["NUM_GPUS"]):
                    dict_to_log[
                        f"{process_id}_eval/FracConventionApplies"
                    ] = sp_convention_metrics[0][process_id]
                    dict_to_log[
                        f"{process_id}_eval/FracConventionPlayed"
                    ] = sp_convention_metrics[1][process_id]
                    dict_to_log[
                        f"{process_id}_eval/FracConventionBroken"
                    ] = sp_convention_metrics[2][process_id]
                    dict_to_log[
                        f"{process_id}_eval/CumConventionActionTaken"
                    ] = sp_convention_metrics[3][process_id]
                print("Avg SP:", avg_sp_score)
                print("Avg XP:", avg_xp_score)
                print("Max SP:", max_sp_score)
                print("Min SP:", min_sp_score)
                now = time.time()
                print("Time for XP:", now - before_xp)

                # Log action matrices as images.
                for process_id in range(config["NUM_GPUS"]):
                    fig = generate_action_plots(
                        sp_action_matrices[process_id], process_id
                    )
                    wandb.log({f"ActionMatrix/SP_{process_id}": fig})

                # Plot XP matrix (SP vs XP scores).
                fig = plot_xp_matrix(sp_scores, xp_scores)
                wandb.log({f"XP_Matrix": fig})

            # SAVE CHECKPOINTS
            if config["TRAIN_POLICY"]:
                # If CHECKPOINTS is False and we're not at the last outer update,
                # we still save the latest weights (overwriting previous ones).
                if config["CHECKPOINTS"] == False and i != config["NUM_OUTER_UPDATES"] - 1:
                    pass
                print("Save ActorCritic Weights")
                list_train_states = [
                    jax.tree.map(lambda x: x[j], train_states)
                    for j in range(config["NUM_GPUS"])
                ]
                for process_id, train_state in enumerate(list_train_states):
                    save_model_checkpoint(
                        train_state, run_name, wandb_run_name, process_id
                    )
            if config["TRAIN_BELIEF_MODEL"]:
                if config["CHECKPOINTS"] == False and i != config["NUM_OUTER_UPDATES"] - 1:
                    pass
                print("Save BeliefModel Weights")
                list_bm_train_states = [
                    jax.tree.map(lambda x: x[j], bm_train_states)
                    for j in range(config["NUM_GPUS"])
                ]
                for process_id, bm_train_state in enumerate(list_bm_train_states):
                    save_model_checkpoint(
                        bm_train_state, run_name, wandb_run_name, process_id
                    )

            # COMPUTE REMAINING TIME
            elapsed = now - last_call_time
            if i >= 2:
                # Rough estimate of remaining time (in hours).
                remaining = elapsed * (config["NUM_OUTER_UPDATES"] - i + 1) / 3600
            else:
                remaining = 0
            dict_to_log["Time remaining in hours"] = remaining
            last_call_time = time.time()

            # WANDB log for this outer update.
            wandb.log(dict_to_log)

        return {"update_states": update_states}

    return train


# Set run name and tags
def _get_run_name_and_tags(config):
    """
    Build a human-readable run name and a list of WandB tags from config.

    The naming encodes:
    - Algorithm family (OBL, MAPPO, IPPO, BM).
    - Number of players.
    - Level (L0 / L1 / ...).
    - Centralisation / locality.
    - RNN type.
    - Convention configuration.
    """
    run_name = ""
    tags = []
    num_agents = str(config["ENV_KWARGS"]["num_agents"]) + "P"
    if config["TRAIN_POLICY"]:
        if config["OBL"]:
            run_name += "OBL_" + num_agents
            tags += ["OBL", num_agents]
            if config["BELIEF_MODEL_FOLDER"] == False:
                run_name += "_L1"
                tags += ["L1", "CountBM"]
            else:
                belief_model_filename = sorted(
                    [
                        f
                        for f in os.listdir(config["BELIEF_MODEL_FOLDER"])
                        if f.endswith(".safetensors")
                    ]
                )[0]
                level = str(
                    int(re.search(r"L\d+", belief_model_filename).group()[1]) + 1
                )
                run_name += "_L" + level
                tags += ["L" + level]
            if config["CRITIC_CENTRALIZED"]:
                run_name += "_CENTRAL"
                tags += ["CENTRAL"]
            else:
                run_name += "_LOCAL"
                tags += ["LOCAL"]
            if config["CONV_AWARE"]:
                run_name += "_CONV_AWARE"
                tags += ["CONV_AWARE"]
        elif config["CRITIC_CENTRALIZED"]:
            run_name += "MAPPO"
            tags += ["MAPPO"]
            run_name += "_" + num_agents
            tags += [num_agents]
        else:
            run_name += "IPPO"
            run_name += "_" + num_agents
            tags += [num_agents]
            tags += ["IPPO"]

        if config["RNN"] not in ["LSTM", "GRU"]:
            run_name += "_FF"
            tags += "FF"
        else:
            run_name += "_" + config["RNN"]
            tags += [config["RNN"]]

        if any(float(x) != 0.0 for x in config["R_MIX"]):
            convention_name = (
                config["CONVENTION"][0]
                + "_"
                + str(config["CONVENTION"][1])
                + "_"
                + config["CONVENTION"][2]
                + "_"
                + str(config["CONVENTION"][3])
            )
            run_name += "_" + convention_name
            tags += [convention_name]

    elif config["TRAIN_BELIEF_MODEL"]:
        run_name += "BM_" + num_agents
        tags += ["BM", num_agents]
        if config["ACTOR_CRITIC_FOLDER"] == False:
            run_name += "_L0"
            tags += ["L0"]
        else:
            actor_critic_filename = sorted(
                [
                    f
                    for f in os.listdir(config["BELIEF_MODEL_FOLDER"])
                    if f.endswith(".safetensors")
                ]
            )[0]
            level = str(
                int(re.search(r"L\d+", actor_critic_filename).group()[1]) + 1
            )
            run_name += "_L" + level
            tags += ["L" + level]

    return run_name, tags


def single_run(config):
    """
    Run a single training job with the given (already-resolved) config.

    This function:
    - Draws or uses a fixed random seed.
    - Initialises WandB.
    - Builds the training function via `make_train`.
    - Executes training to completion.
    """

    # Decide seed (using config["SEED"] if present).
    if config["SEED"] != False:
        seed = config["SEED"]
    else:
        seed = np.random.randint(10000)
    rng = jax.random.PRNGKey(seed)

    # Construct run name and WandB tags.
    run_name, tags = _get_run_name_and_tags(config)
    wandb_run_name = run_name + config["SUFFIX"]

    # Configure WandB run.
    run = wandb.init(
        # project=config["PROJECT"],
        # entity=config["ENTITY"],
        name=wandb_run_name,
        tags=tags,
        config=config,
        mode=config["WANDB_MODE"],
    )
    # Log the full code snapshot for reproducibility.
    wandb.run.log_code(".")
    # Main training block (optionally could disable JIT here for debugging).
    with jax.disable_jit(False):
        train_jit = make_train(config, run_name, wandb_run_name)
        out = train_jit(rng)
        run.finish()


def tune(default_config):
    """
    Launch a WandB sweep for hyperparameter tuning.

    The sweep targets reward shaping parameters for a fixed base config.
    """
    # Prevent per-step checkpoint spam during sweeps.
    default_config["CHECKPOINTS"] = False
    default_config["TOTAL_TIMESTEPS"] = 1e9
    default_config["RNN"] = "LSTM"
    run_name, tags = _get_run_name_and_tags(default_config)
    wandb_run_name = run_name + default_config["SUFFIX"]
    print("Default Config:", default_config)

    # Seed for all sweep runs.
    if default_config["SEED"] != False:
        default_seed = default_config["SEED"]
    else:
        default_seed = np.random.randint(10000)

    def objective():
        """
        Objective function that WandB sweep agent calls.

        It:
        - Reads sweep parameters.
        - Overrides default_config fields.
        - Runs training with those parameters.
        """
        wandb.init(project=default_config["PROJECT"])
        config = copy.deepcopy(default_config)
        for k, v in dict(wandb.config).items():
            config[k] = v

        print("running experiment with params:", config)

        rng = jax.random.PRNGKey(default_seed)
        train_jit = make_train(config, run_name, wandb_run_name)
        out = train_jit(rng)

    # Define sweep over convention reward mixing.
    sweep_config = {
        "name": f"r_shaping_sweep_lstm",
        "method": "grid",
        "metric": {
            "name": "Avg SP",
            "goal": "maximize",
        },
        "parameters": {
            "CONVENTION": {
                "values": [
                    ["C", 0, "P", 4],
                    # ["C", 0, "P", 0],
                ]
            },
            "R_MIX": {
                "values": [
                    [0.0, 0.2, 0.0],
                    [0.0, 0.1, 0.0],
                    [0.0, 0.05, 0.0],
                ]
            },
        },
    }

    wandb.login()
    sweep_id = wandb.sweep(
        sweep_config, entity=default_config["ENTITY"], project=default_config["PROJECT"]
    )
    wandb.agent(sweep_id, objective)


@hydra.main(version_base=None, config_path="config", config_name="obl_hanabi")
def main(config):
    """
    Hydra entry-point.

    This:
    - Resolves the YAML config into a plain Python dict.
    - Decides between a single run and hyperparameter tuning.
    """
    config = OmegaConf.to_container(config)
    if config["HYP_TUNE"]:
        tune(config)
    else:
        single_run(config)


if __name__ == "__main__":
    main()


# import jax
# import jax.numpy as jnp
# import numpy as np
# import optax
# from typing import NamedTuple, Any
# from flax.training.train_state import TrainState
# import distrax
# import jaxmarl
# from jaxmarl.wrappers.baselines import LogWrapper
# import wandb
# import hydra
# from hydra.core.hydra_config import HydraConfig
# from omegaconf import OmegaConf
# import os
# import re
# import time
# from networks import LSTMEncoder, LSTMDecoder, BeliefModel, ActorCritic, sample_hand_from_belief_learned
# from utils import batchify, unbatchify, save_model_checkpoint, get_cross_play_scores, plot_xp_matrix, generate_action_plots
# from safetensors.flax import load_file
# from flax.traverse_util import unflatten_dict
# from verifiers import UnitConventionRewardWrapper, UnitConventionBeliefMarginalizer
# import copy
# # ABC_ means either pytree with all leaves having shape ABC, or a jnp.ndarray whose shape begins with ABC
# # T = NUM_STEPS
# # K = k
# # E = NUM_ENVS
# # P = NUM_PLAYERS
# # B = BATCH_SIZE = NUM_ACTORS = E * P
# # O = OBSERVATION_SPACE_SIZE
# # A = ACTION_SPACE_SIZE
# # H = HAND_SIZE
# # C = NUM_COLORS
# # R = NUM_RANKS
# # X = C * R
# # Y = H * C * R
# # Z = (P - 1) * H * C * R
# # D = DECK_SIZE
# # M = MINIBATCH_SIZE
# # W = LAYER_WIDTH
# # L = NUM_RNN_LAYERS
# # Q = T*E
#
# class Transition(NamedTuple):
#     done: jnp.ndarray
#     action: jnp.ndarray
#     prev_action: jnp.ndarray
#     value: jnp.ndarray
#     reward: jnp.ndarray
#     log_prob: jnp.ndarray
#     obs: jnp.ndarray
#     hand: jnp.ndarray
#     info: jnp.ndarray
#     avail_actions: jnp.ndarray
#     env_state: Any
#     hidden_state: Any
#     encoded_state: jnp.ndarray
#     hand_plus_deck: jnp.ndarray
#     card_knowledge: jnp.ndarray
#
#
# def make_train(config, run_name, wandb_run_name):
#     env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
#     env = UnitConventionRewardWrapper(env, config["CONVENTION"], config["R_MIX"])
#     belief_marginalizer = UnitConventionBeliefMarginalizer(config["CONVENTION"])
#     if config["TRAIN_BELIEF_MODEL"]:
#         assert config["TRAIN_POLICY"] == False
#         config["OBL"] == False
#         config["ACTING_PLAYER_ONLY"] = False
#         config["BELIEF_MODEL_FOLDER"] = False
#         config["NUM_STEPS"] = config["BM_NUM_STEPS"]
#         config["TOTAL_TIMESTEPS"] = config["BM_TOTAL_TIMESTEPS"]
#
#     if config["OBL"]:
#         config["PUBLIC_RNN"] = True
#         if config["ACTING_PLAYER_ONLY"]:
#             assert config["k"] % env.num_agents == 0
#             config["GAMMA"] = 1
#             config["GAE_LAMBDA"] = 1
#     else:
#         config["ACTING_PLAYER_ONLY"] = False # Necessary since GAE always uses values from the perspective of both acting and non-acting player
#
#     if config["PUBLIC_RNN"]:
#         config["ACTOR_FF_STREAM"] = True
#         config["CRITIC_FF_STREAM"] = True
#
#     config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
#     config["NUM_UPDATES"] = int(config["TOTAL_TIMESTEPS"]) // config["NUM_STEPS"] // config["NUM_ENVS"]
#     config["MINIBATCH_SIZE"] = config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
#     config["NUM_OUTER_UPDATES"] = config["NUM_UPDATES"] // config["LOG_INTERVAL"]
#     config["NUM_UPDATES_PER_INNER_LOOP"] = config["NUM_UPDATES"] // config["NUM_OUTER_UPDATES"]
#     config["NUM_GPUS"] = jax.device_count()
#
#     if config["BELIEF_MODEL_FOLDER"] == False:
#         belief_model_params_stacked = jnp.zeros(config["NUM_GPUS"])
#     else:
#         belief_model_filenames = sorted([f for f in os.listdir(config["BELIEF_MODEL_FOLDER"]) if f.endswith(".safetensors")])
#         belief_model_params_list = [unflatten_dict(load_file(os.path.join(config["BELIEF_MODEL_FOLDER"], f)), sep=",") for f in belief_model_filenames]
#         belief_model_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *belief_model_params_list[:config["NUM_GPUS"]])
#
#     if config["ACTOR_CRITIC_FOLDER"] == False:
#         actor_critic_params_stacked = jnp.zeros(config["NUM_GPUS"])
#     else:
#         actor_critic_filenames = sorted([f for f in os.listdir(config["ACTOR_CRITIC_FOLDER"]) if f.endswith(".safetensors")])
#         actor_critic_params_list = [unflatten_dict(load_file(os.path.join(config["ACTOR_CRITIC_FOLDER"], f)), sep=",") for f in actor_critic_filenames]
#         actor_critic_params_stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *actor_critic_params_list[:config["NUM_GPUS"]])
#
#     env = LogWrapper(env)
#
#     def linear_schedule(count):
#         frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
#         return config["LR"] * frac
#
#     def _get_init_update_state(rng, actor_critic_params, belief_model_params):
#         # INIT ACTOR-CRITIC NETWORK
#         ac_network = ActorCritic(env.action_space(env.agents[0]).n, config=config)
#         obs_shape = env.observation_space(env.agents[0]).shape
#         if not isinstance(obs_shape, tuple):
#             obs_shape = (int(obs_shape),)
#
#         if config["ACTOR_CRITIC_FOLDER"] == False:
#             rng, _rng = jax.random.split(rng)
#             init_x = (
#                 jnp.zeros((1, config["NUM_ACTORS"], *obs_shape)), #obs
#                 jnp.zeros((1, config["NUM_ACTORS"], env.hand_size * env.num_colors * env.num_ranks)), # hand
#                 jnp.zeros((1, config["NUM_ACTORS"])), # done
#                 jnp.zeros((1, config["NUM_ACTORS"], env.action_space(env.agents[0]).n)) # avail_actions
#             )
#             init_hidden_state = ActorCritic.initialize_hidden_state(config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"])
#             ac_network_params = ac_network.init(_rng, init_hidden_state, init_x)
#         else:
#             ac_network_params = actor_critic_params
#
#         if config["ANNEAL_LR"]:
#             ac_tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(learning_rate=linear_schedule, eps=1e-5))
#         else:
#             ac_tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(config["LR"], eps=1e-5))
#
#         train_state = TrainState.create(
#             apply_fn=ac_network.apply,
#             params=ac_network_params,
#             tx=ac_tx,
#         )
#
#         # INIT BELIEF MODEL NETWORK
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
#             init_x = (
#                 jnp.zeros((1, config["NUM_ACTORS"], *obs_shape)), #obs
#                 jnp.zeros((1, config["NUM_ACTORS"])), # done
#                 jnp.zeros((1, config["NUM_ACTORS"], env.hand_size * env.num_colors * env.num_ranks)), # hand
#                 jnp.zeros((1, config["NUM_ACTORS"], env.num_colors * env.num_ranks)), # hand_plus_deck
#                 jnp.zeros((1, config["NUM_ACTORS"], env.hand_size, env.num_colors * env.num_ranks)), # card_knowledge
#             )
#             init_hidden = LSTMEncoder.initialize_hidden_state(config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"])
#             rng, _rng = jax.random.split(rng)
#             bm_params = belief_model.init(_rng, (_rng, init_hidden), init_x)
#         else:
#             bm_params = belief_model_params
#
#         if config["ANNEAL_LR"]:
#             bm_tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(learning_rate=linear_schedule, eps=1e-5))
#         else:
#             bm_tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(learning_rate=config["BM_LR"], eps=1e-5))
#
#         bm_train_state = TrainState.create(
#             apply_fn=belief_model.apply,
#             params=bm_params,
#             tx=bm_tx,
#         )
#
#         # INIT ENV
#         rng, _rng = jax.random.split(rng)
#         rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
#         obs_EO_, env_state_E_ = jax.vmap(env.reset, in_axes=(0,))(rng_E_)
#         done_B = jnp.ones((config["NUM_ACTORS"]), dtype=bool)
#         init_hidden_state_LBW_ = ActorCritic.initialize_hidden_state(config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"])
#         bm_init_hidden_state_LBW_ = LSTMEncoder.initialize_hidden_state(config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"])
#         prev_action_B = jnp.zeros((config["NUM_ACTORS"],), dtype=int) * 20 # 20 is no-op action
#         runner_state = (train_state, bm_train_state, env_state_E_, prev_action_B, obs_EO_, done_B, init_hidden_state_LBW_, bm_init_hidden_state_LBW_, rng)
#
#         return (runner_state, 0)
#
#     @jax.jit
#     def update_agents(update_state, process_id):
#
#         # TRAIN LOOP
#         def _update_step(update_runner_state, unused):
#             # COLLECT TRAJECTORIES
#             runner_state, update_steps = update_runner_state
#             init_hidden_state_LBW_, bm_init_hidden_state_LBW_ = runner_state[-3], runner_state[-2]
#             def _env_step(runner_state, predetermined_action_B):
#                 train_state, bm_train_state, env_state_E_, prev_action_B, obs_EO_, done_B, hidden_state_LBW_, bm_hidden_state_LBW_, rng = runner_state # Could make obs and done either both batches or both dicts
#
#                 # SELECT ACTION
#                 avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state)
#                 avail_actions_BA = jax.lax.stop_gradient(batchify(avail_actions_EA_, env.agents, config["NUM_ACTORS"]))
#                 obs_BO = batchify(obs_EO_, env.agents, config["NUM_ACTORS"])
#                 hand_EPHCR = env_state_E_.env_state.player_hands
#                 hand_BHX = hand_EPHCR.swapaxes(0, 1).reshape((config["NUM_ACTORS"], hand_EPHCR.shape[2], -1))
#                 deck_EDCR = env_state_E_.env_state.deck
#                 deck_BDX = jnp.stack([deck_EDCR] * env.num_agents).reshape((config["NUM_ACTORS"], deck_EDCR.shape[1], -1))
#                 hand_plus_deck_BX = hand_BHX.sum(axis=1) + deck_BDX.sum(axis=1)
#                 hand_BY = hand_BHX.reshape((config["NUM_ACTORS"], -1))
#                 card_knowledge_EPHX = env_state_E_.env_state.card_knowledge
#                 card_knowledge_BHX = card_knowledge_EPHX.swapaxes(0, 1).reshape((config["NUM_ACTORS"], ) + card_knowledge_EPHX.shape[2:])
#
#                 ac_in_1B_ = (obs_BO[None], hand_BY[None], done_B[None], avail_actions_BA[None])
#                 next_hidden_state_LBW_, action_logits_1BA, value_1B = train_state.apply_fn(train_state.params, hidden_state_LBW_, ac_in_1B_)
#                 action_logits_BA = action_logits_1BA.squeeze()
#                 value_B = value_1B.squeeze()
#                 pi_BA_ = distrax.Categorical(action_logits_BA)
#                 rng, _rng = jax.random.split(rng)
#                 sampled_action_B = pi_BA_.sample(seed=_rng)
#                 action_B = sampled_action_B * (predetermined_action_B == -1) + predetermined_action_B * (predetermined_action_B != -1)
#                 log_prob_B = pi_BA_.log_prob(action_B)
#                 env_act_E1_ = unbatchify(action_B, env.agents, config["NUM_ENVS"], env.num_agents)
#                 env_act_E_ = jax.tree.map(lambda x: x.squeeze(), env_act_E1_)
#
#                 # Encode history TODO DURING FICTITIOUS ROLLOUTS THIS DOESN'T NEED TO BE COMPUTED!!!
#                 next_bm_hidden_state_LBW_, encoded_state_BW = bm_train_state.apply_fn(
#                     bm_train_state.params, 
#                     bm_hidden_state_LBW_, obs_BO, done_B,
#                     method=BeliefModel.encode
#                 )
#
#                 # STEP ENV
#                 rng, _rng = jax.random.split(rng)
#                 rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
#                 next_obs_EO_, next_env_state_E_, reward_E_, next_done_E_, info_EP_ = jax.vmap(env.step, in_axes=(0, 0, 0))(
#                     rng_E_, env_state_E_, env_act_E_
#                 )
#                 reward_B = batchify(reward_E_, env.agents, config["NUM_ACTORS"]).squeeze()
#                 next_done_B = batchify(next_done_E_, env.agents, config["NUM_ACTORS"]).squeeze()
#                 info_B_ = jax.tree.map(lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"])), info_EP_)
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
#                     env_state_E_, # Technically doesn't have leading dimension B, but E. Doesn't matter though, as not used in gradient updates.
#                     hidden_state_LBW_,
#                     encoded_state_BW,
#                     hand_plus_deck_BX,
#                     card_knowledge_BHX,
#                 )
#                 runner_state = (train_state, bm_train_state, next_env_state_E_, action_B, next_obs_EO_, next_done_B, next_hidden_state_LBW_, next_bm_hidden_state_LBW_, rng)
#                 return runner_state, transition_B_
#
#             predetermined_actions_TB = - jnp.ones((config["NUM_STEPS"], config["NUM_ACTORS"]), dtype=int)
#             runner_state, traj_batch_TB_ = jax.lax.scan(
#                 _env_step, runner_state, predetermined_actions_TB, config["NUM_STEPS"]
#             )
#
#             train_state, bm_train_state, last_env_state_E_, prev_action_B, last_obs_EO_, last_done_B, last_hidden_state_LBW_, last_bm_hidden_state_LBW_, rng = runner_state
#
#             # collect convention metrics before fictitious rollouts
#             convention_mask = traj_batch_TB_.info["convention_action_taken"]
#             num_convention = convention_mask.sum() + 1e-8  
#
#             break_rate = (traj_batch_TB_.info["convention_broken"] * convention_mask).sum() / num_convention
#             play_rate = (traj_batch_TB_.info["convention_played"] * convention_mask).sum() / num_convention
#             applies_rate = (traj_batch_TB_.info["convention_applies"]).mean()
#             action_taken_rate = (traj_batch_TB_.info["convention_action_taken"]).mean()
#             env_reward = traj_batch_TB_.info["env_reward"].mean()
#             convention_reward = traj_batch_TB_.info["convention_reward"].mean()
#
#             # COMPUTE TD(LAMBDA) TARGETS
#             def _compute_targets(last_env_state_E_, last_obs_EO_, last_done_B, last_hidden_state_LBW_, traj_batch_TB_):
#                 last_obs_BO = batchify(last_obs_EO_, env.agents, config["NUM_ACTORS"])
#                 last_hand_EPHCR = last_env_state_E_.env_state.player_hands
#                 last_hand_BY = last_hand_EPHCR.swapaxes(0, 1).reshape((config["NUM_ACTORS"],-1))
#                 avail_actions_EA_ = avail_actions = jax.vmap(env.get_legal_moves)(last_env_state_E_.env_state)
#                 avail_actions_BA = jax.lax.stop_gradient(batchify(avail_actions, env.agents, config["NUM_ACTORS"]))
#                 ac_in_1B_ = (last_obs_BO[None], last_hand_BY[None], last_done_B[None], avail_actions_BA[None])
#                 _, _, last_value_1B = train_state.apply_fn(train_state.params, last_hidden_state_LBW_, ac_in_1B_)
#                 last_value_B = last_value_1B.squeeze()
#
#                 def _compute_targets_from_gae(traj_batch_TB_, last_value_B, last_done_B):
#                     def _get_gae(gae_and_next_value_B_, transition_B_):
#                         gae_B, next_value_B, next_done_B = gae_and_next_value_B_
#                         done_B, value_B, reward_B = (
#                             transition_B_.done,
#                             transition_B_.value,
#                             transition_B_.reward,
#                         )
#                         delta_B  = reward_B + config["GAMMA"] * next_value_B * (1 - next_done_B) - value_B
#                         gae_B  = delta_B  + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - next_done_B) * gae_B
#                         return (gae_B, value_B, done_B), gae_B
#
#                     init_B_ = (jnp.zeros_like(last_value_B), last_value_B, last_done_B)
#                     _, gae_TB = jax.lax.scan(
#                         _get_gae,
#                         init_B_,
#                         traj_batch_TB_,
#                         reverse=True,
#                         unroll=16,
#                     )
#                     return gae_TB + traj_batch_TB_.value
#
#                 targets_TB = _compute_targets_from_gae(traj_batch_TB_, last_value_B, last_done_B)
#                 return targets_TB
#
#             # COLLECT FICTITIOUS ROLLOUTS
#             def _get_fict_traj_batch(rng, traj_batch_TB_):
#                 def _sample_fict_state_and_obs(traj_batch_B_, rng):
#
#                     acting_player_idx_E = jax.vmap(lambda x: jnp.nonzero(x, size=1)[0][0])(traj_batch_B_.env_state.env_state.cur_player_idx)
#
#                     if config["CONV_AWARE"]:
#                         prev_action_EA = traj_batch_B_.prev_action.reshape((env.num_agents, config["NUM_ENVS"])).swapaxes(0, 1)
#                         log_env_state_E_ = traj_batch_B_.env_state
#                         env_state_E_ = log_env_state_E_.env_state
#                         card_knowledge_EPHX = jax.vmap(belief_marginalizer.marginalize, (0, 0, 0))(env_state_E_, prev_action_EA, acting_player_idx_E)
#
#                     else: 
#                         card_knowledge_EPHX = traj_batch_B_.env_state.env_state.card_knowledge           
#
#                     fict_env_state_E_, bm_metrics_E_ = sample_hand_from_belief_learned(
#                         bm_train_state,
#                         rng,
#                         traj_batch_B_.env_state.env_state, 
#                         traj_batch_B_.encoded_state, 
#                         traj_batch_B_.obs, 
#                         acting_player_idx_E,
#                         card_knowledge_EPHX,
#                     )
#                     fict_env_state_E_ = traj_batch_B_.env_state.replace(env_state=fict_env_state_E_)
#
#                     fict_hands_EPHCR = fict_env_state_E_.env_state.player_hands
#                     fict_hands_EPY = fict_hands_EPHCR.reshape(fict_hands_EPHCR.shape[:2] + (-1,))
#
#                     def other_hands(aidx):
#                         hands_from_self_EPY = jnp.roll(fict_hands_EPY, -aidx, axis=1)
#                         other_hands_EZ = hands_from_self_EPY[:, 1:].reshape((hands_from_self_EPY.shape[0], -1))
#                         return other_hands_EZ
#
#                     other_hands_PEZ = jnp.stack([other_hands(aidx) for aidx in range(env.num_agents)])
#                     obs_PEO = traj_batch_B_.obs.reshape(other_hands_PEZ.shape[:2] + (-1,))
#                     fict_obs_PEO = obs_PEO.at[:, :, :other_hands_PEZ.shape[-1]].set(other_hands_PEZ)
#                     fict_obs_BO = fict_obs_PEO.reshape((config["NUM_ACTORS"], -1))
#                     fict_obs_EO_ = unbatchify(fict_obs_PEO, env.agents, config["NUM_ENVS"], env.num_agents)
#
#                     return fict_env_state_E_, fict_obs_EO_, bm_metrics_E_
#
#                 rng, _rng = jax.random.split(rng)
#                 rng_T_ = jax.random.split(_rng, config["NUM_STEPS"])
#                 fict_env_state_TE_, fict_obs_TEO_, bm_metrics_TE_ = jax.vmap(_sample_fict_state_and_obs, (0, 0))(traj_batch_TB_, rng_T_)
#
#                 done_TB, hidden_state_TLBW_, prev_action_TB, action_TB = traj_batch_TB_.done, traj_batch_TB_.hidden_state, traj_batch_TB_.prev_action, traj_batch_TB_.action
#
#                 rng, _rng = jax.random.split(rng)
#                 rng_T_ = jax.random.split(_rng, config["NUM_STEPS"])
#                 bm_hidden_state_TLBW_ = jax.tree.map(lambda x: jnp.zeros((config["NUM_STEPS"],) + x.shape), last_bm_hidden_state_LBW_) # Dummy, as it doesn't matter anymore after the fictitious state is already sampled.
#                 fict_runner_state_T_ = (fict_env_state_TE_, prev_action_TB, fict_obs_TEO_, done_TB, hidden_state_TLBW_, bm_hidden_state_TLBW_, rng_T_)
#
#                 predetermined_actions_TKB = - jnp.ones((config["NUM_STEPS"], config["k"], config["NUM_ACTORS"]), dtype=int)
#                 predetermined_actions_TKB = predetermined_actions_TKB.at[:, 0].set(action_TB)
#
#                 def _scanned_env_step(train_state, bm_train_state, fict_runner_state, predetermined_actions_KB):
#                     fict_runner_state = (train_state, bm_train_state) + fict_runner_state
#                     fict_runner_state, fict_traj_batch_KB_ = jax.lax.scan(
#                         _env_step, fict_runner_state, predetermined_actions_KB, config["k"]
#                     )
#                     return fict_runner_state[2:], fict_traj_batch_KB_
#                 fict_runner_state_T_, fict_traj_batch_TKB_ = jax.vmap(_scanned_env_step, (None, None, 0, 0))(train_state, bm_train_state, fict_runner_state_T_, predetermined_actions_TKB)
#                 return fict_runner_state_T_, fict_traj_batch_TKB_, bm_metrics_TE_
#
#             if config["TRAIN_POLICY"] and config["OBL"]:
#
#                 fict_runner_state_T_, fict_traj_batch_TKB_, bm_metrics_TE_ = _get_fict_traj_batch(rng, traj_batch_TB_)
#
#                 fict_last_env_state_TE_, _, fict_last_obs_TEO_, fict_last_done_TB, fict_last_hidden_state_TLBW, _, _ = fict_runner_state_T_
#
#                 fict_targets_TKB = jax.vmap(_compute_targets, (0, 0, 0, 0, 0))(
#                     fict_last_env_state_TE_, fict_last_obs_TEO_, fict_last_done_TB, fict_last_hidden_state_TLBW, fict_traj_batch_TKB_
#                 )
#
#                 traj_batch_TB_ = jax.tree.map(lambda x: x[:, 0], fict_traj_batch_TKB_)
#                 targets_TB = fict_targets_TKB[:, 0]
#                 gae_TB = targets_TB - traj_batch_TB_.value
#
#             elif config["TRAIN_POLICY"] and not config["OBL"]:
#                 targets_TB = _compute_targets(
#                     last_env_state_E_, last_obs_EO_, last_done_B, last_hidden_state_LBW_, traj_batch_TB_
#                 )
#                 gae_TB = targets_TB - traj_batch_TB_.value
#
#                 bm_metrics_TE_ = {
#                     "valid_percentage_hands": jnp.ones(1),
#                     "entropy_legal": jnp.zeros(1),
#                     "entropy_count": jnp.zeros(1),
#                 }
#
#             elif not config["TRAIN_POLICY"]:
#                 targets_TB = jnp.zeros_like(traj_batch_TB_.value)
#                 gae_TB = jnp.zeros_like(traj_batch_TB_.value)
#
#                 bm_metrics_TE_ = {
#                     "valid_percentage_hands": jnp.ones(1),
#                     "entropy_legal": jnp.zeros(1),
#                     "entropy_count": jnp.zeros(1),
#                 }
#
#             # UPDATE NETWORK
#             def _update_epoch(update_state, unused):
#                 def _update_minbatch(train_states, batch_info):
#                     train_state, bm_train_state = train_states
#                     init_hidden_state_LMW_, bm_init_hidden_state_LMW_, traj_batch_TM_, gae_TM, targets_TM = batch_info
#
#                     def _loss_fn(params):
#                         actor_mask_TM = (1 < traj_batch_TM_.avail_actions.sum(axis=-1))
#                         critic_mask_TM = 1 + jnp.zeros_like(actor_mask_TM)
#                         if config["ACTING_PLAYER_ONLY"]:
#                             critic_mask_TM *= actor_mask_TM
#
#                         # RERUN NETWORK
#                         _, action_logits_TMA, value_TM = train_state.apply_fn(
#                             params, 
#                             init_hidden_state_LMW_,
#                             (traj_batch_TM_.obs, traj_batch_TM_.hand, traj_batch_TM_.done, traj_batch_TM_.avail_actions),
#                         )
#                         pi_TMA_ = distrax.Categorical(action_logits_TMA)
#                         log_prob_TM = pi_TMA_.log_prob(traj_batch_TM_.action)
#
#                         # CALCULATE CRITIC LOSS
#                         value_pred_clipped_TM = traj_batch_TM_.value + (
#                                 value_TM - traj_batch_TM_.value
#                         ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
#                         value_losses_TM = jnp.square(value_TM - targets_TM)
#                         value_losses_clipped_TM = jnp.square(value_pred_clipped_TM - targets_TM)
#                         value_losses_TM = jnp.maximum(value_losses_TM, value_losses_clipped_TM)
#                         value_loss = 0.5 * (critic_mask_TM * value_losses_TM).sum()/critic_mask_TM.sum()
#
#                         # CALCULATE ACTOR LOSS
#                         logratio_TM = log_prob_TM - traj_batch_TM_.log_prob
#                         ratio_TM = jnp.exp(logratio_TM)
#                         gae_mean = jnp.sum(actor_mask_TM * gae_TM) / actor_mask_TM.sum()
#                         gae_std = jnp.sqrt(
#                             jnp.sum(actor_mask_TM * (gae_TM - gae_mean)**2) / actor_mask_TM.sum()
#                         )
#                         gae_normalized_TM = (gae_TM - gae_mean) / (gae_std + 1e-10)
#                         actor_losses_TM = ratio_TM * gae_normalized_TM
#                         actor_losses_clipped_TM = (
#                                 jnp.clip(
#                                     ratio_TM,
#                                     1.0 - config["CLIP_EPS"],
#                                     1.0 + config["CLIP_EPS"],
#                                 )
#                                 * gae_normalized_TM
#                         )
#                         actor_losses_TM = -jnp.minimum(actor_losses_TM, actor_losses_clipped_TM)
#                         actor_loss = (actor_mask_TM * actor_losses_TM).sum() / actor_mask_TM.sum()
#
#                         entropy = (actor_mask_TM * pi_TMA_.entropy()).sum() / actor_mask_TM.sum()
#
#                         total_loss = (
#                                 actor_loss
#                                 + config["VF_COEF"] * value_loss
#                                 - config["ENT_COEF"] * entropy
#                         )
#
#                         # EXTRA DIAGNOSTICS
#                         clip_frac = (actor_mask_TM * (jnp.abs(ratio_TM - 1) > config["CLIP_EPS"])).sum() / actor_mask_TM.sum()
#                         ratio = ratio_TM.mean()
#
#                         return total_loss, (value_loss, actor_loss, entropy, clip_frac, ratio)
#
#                     if config["TRAIN_POLICY"]:
#                         grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
#                         total_loss, grads = grad_fn(
#                             train_state.params,
#                         )
#                         train_state = train_state.apply_gradients(grads=grads)
#                     else:
#                         total_loss = (0, (0, 0, 0, 0, 0, 0))
#
#                     def _bm_loss_fn(bm_params):
#                         (_, _), (logits_new_card_count_TMHX, logits_new_card_legal_TMHX) = bm_train_state.apply_fn(
#                             bm_params, 
#                             (_rng, bm_init_hidden_state_LMW_), 
#                             (traj_batch_TM_.obs, traj_batch_TM_.done, traj_batch_TM_.hand, traj_batch_TM_.hand_plus_deck, traj_batch_TM_.card_knowledge),
#                         )
#
#                         hand_TMHX = traj_batch_TM_.hand.reshape(traj_batch_TM_.hand.shape[:2] + (env.hand_size, -1))
#                         loss_count = jnp.mean(optax.losses.softmax_cross_entropy(logits_new_card_count_TMHX, hand_TMHX))
#                         loss_legal = jnp.mean(optax.losses.softmax_cross_entropy(logits_new_card_legal_TMHX, hand_TMHX))
#
#                         entropy_count = jnp.mean(distrax.Categorical(logits_new_card_count_TMHX).entropy())
#                         entropy_legal = jnp.mean(distrax.Categorical(logits_new_card_legal_TMHX).entropy())
#                         return loss_legal, (entropy_legal, loss_count)
#
#                     if config["TRAIN_BELIEF_MODEL"]:
#                         bm_grad_fn = jax.value_and_grad(_bm_loss_fn, has_aux=True)
#                         bm_total_loss, bm_grads = bm_grad_fn(
#                             bm_train_state.params,
#                         )
#                         bm_train_state = bm_train_state.apply_gradients(grads=bm_grads)
#                     else:
#                         bm_total_loss = (0, (0, 0))
#
#                     return (train_state, bm_train_state), (total_loss, bm_total_loss)
#
#                 train_state, bm_train_state, init_hidden_state_LBW_, bm_init_hidden_state_LBW_, traj_batch_TB_, gae_TB, targets_TB, rng = update_state
#                 rng, _rng = jax.random.split(rng)
#                 batch = (init_hidden_state_LBW_, bm_init_hidden_state_LBW_, traj_batch_TB_, gae_TB, targets_TB)
#
#
#
#                 # Shuffle along the batch axis
#                 permutation = jax.random.permutation(_rng, config["NUM_ACTORS"])
#                 shuffled_batch = jax.tree.map(
#                     lambda x: jnp.take(x, permutation, axis=1), batch
#                 )
#                 minibatches = jax.tree.map(
#                     lambda x: jnp.swapaxes(
#                         jnp.reshape(
#                             x,
#                             [x.shape[0], config["NUM_MINIBATCHES"], -1] + list(x.shape[2:]),
#                         ),
#                         1, 0,
#                     ),
#                     shuffled_batch,
#                 )
#
#                 (train_state, bm_train_state), (total_loss, bm_total_loss) = jax.lax.scan(
#                     _update_minbatch, (train_state, bm_train_state), minibatches
#                 )
#                 update_state = (train_state, bm_train_state, init_hidden_state_LBW_, bm_init_hidden_state_LBW_, traj_batch_TB_, gae_TB, targets_TB, rng)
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
#
#             metric["loss"] = {
#                 "total_loss": loss_info[0],
#                 "value_loss": loss_info[1][0],
#                 "loss_actor": loss_info[1][1],
#                 "entropy": loss_info[1][2],
#                 "clip_frac": loss_info[1][3],
#                 "ratio": loss_info[1][4],
#                 "valid_percentage_hands": bm_metrics["valid_percentage_hands"],
#                 "entropy_learned_BM": bm_metrics["entropy_legal"],
#                 "entropy_count_BM": bm_metrics["entropy_count"],
#                 "loss_belief_model": bm_loss_info[0],
#                 "entropy_belief_model": bm_loss_info[1][0],
#                 "loss_count": bm_loss_info[1][1],
#             }
#
#             def callback(metric, process_id, update_steps, break_rate, play_rate, applies_rate, env_reward, convention_reward, action_taken_rate):
#                 metric["loss"] = {f"{process_id}/{key}": metric["loss"][key] for key in metric["loss"]}
#                 dict_to_log = {
#                     f"{process_id}/EP Returns": metric["returned_episode_returns"],
#                     f"UpdateStep": update_steps,
#                     f"{process_id}/Break Rate": break_rate,
#                     f"{process_id}/Correct Play Rate": play_rate,
#                     f"{process_id}/Applies Rate": applies_rate,
#                     f"{process_id}/Env Reward": env_reward,
#                     f"{process_id}/Convention Reward": convention_reward,
#                     f"{process_id}/Convention Action Taken Rate": action_taken_rate,
#                     **metric["loss"],
#
#                 }
#                 wandb.log(dict_to_log)
#
#             jax.experimental.io_callback(callback, None, metric, process_id, update_steps, break_rate, play_rate, applies_rate, env_reward, convention_reward, action_taken_rate)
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
#                 before_xp = time.time()
#                 rng, _rng = jax.random.split(rng)
#                 sp_scores, xp_scores, sp_play_card_knowledge, xp_play_card_knowledge, sp_action_matrices, xp_action_matrices, sp_convention_metrics, xp_convention_metrics = get_cross_play_scores(_rng, actor_critic_params, config)
#                 avg_sp_score, avg_xp_score = sp_scores.mean(), xp_scores.mean()
#                 min_sp_score, max_sp_score = sp_scores.min(), sp_scores.max()
#
#                 dict_to_log["Avg SP"] = avg_sp_score
#                 dict_to_log["Min SP"] = min_sp_score
#                 dict_to_log["Max SP"] = max_sp_score
#                 dict_to_log["Avg XP"] = avg_xp_score
#                 dict_to_log["UpdateStep"] = update_steps
#
#                 play_card_knowledge_names = ["Neither", "OnlyColor", "OnlyRank", "Both"]
#                 sp_play_card_knowledge = list(sp_play_card_knowledge)
#                 sp_play_card_knowledge[2] += sp_play_card_knowledge[3]
#                 sp_play_card_knowledge[1] += sp_play_card_knowledge[2]
#                 sp_play_card_knowledge[0] += sp_play_card_knowledge[1]
#                 for j in range(len(play_card_knowledge_names)):
#                     for process_id in range(config["NUM_GPUS"]):
#                         dict_to_log[f"{process_id}_eval/{play_card_knowledge_names[j]}"] = sp_play_card_knowledge[j][process_id]
#                 for process_id in range(config["NUM_GPUS"]):
#                     dict_to_log[f"{process_id}_eval/FracConventionApplies"] = sp_convention_metrics[0][process_id]
#                     dict_to_log[f"{process_id}_eval/FracConventionPlayed"] = sp_convention_metrics[1][process_id]
#                     dict_to_log[f"{process_id}_eval/FracConventionBroken"] = sp_convention_metrics[2][process_id]
#                     dict_to_log[f"{process_id}_eval/CumConventionActionTaken"] = sp_convention_metrics[3][process_id]
#                 print("Avg SP:", avg_sp_score)
#                 print("Avg XP:", avg_xp_score)
#                 print("Max SP:", max_sp_score)
#                 print("Min SP:", min_sp_score)
#                 now = time.time()
#                 print("Time for XP:", now-before_xp)
#
#                 for process_id in range(config["NUM_GPUS"]):
#                     fig = generate_action_plots(sp_action_matrices[process_id], process_id)
#                     wandb.log({f"ActionMatrix/SP_{process_id}": fig})
#
#                 fig = plot_xp_matrix(sp_scores, xp_scores)
#                 wandb.log({f"XP_Matrix": fig})
#
#             # SAVE CHECKPOINT
#             if config["TRAIN_POLICY"]:
#                 if config["CHECKPOINTS"] == False and i != config["NUM_OUTER_UPDATES"]-1:
#                     pass
#                 print("Save ActorCritic Weights")
#                 list_train_states = [jax.tree.map(lambda x: x[j], train_states) for j in range(config["NUM_GPUS"])]
#                 for process_id, train_state in enumerate(list_train_states):
#                     save_model_checkpoint(train_state, run_name, wandb_run_name, process_id)
#             if config["TRAIN_BELIEF_MODEL"]:
#                 if config["CHECKPOINTS"] == False and i != config["NUM_OUTER_UPDATES"]-1:
#                     pass
#                 print("Save BeliefModel Weights")
#                 list_bm_train_states = [jax.tree.map(lambda x: x[j], bm_train_states) for j in range(config["NUM_GPUS"])]
#                 for process_id, bm_train_state in enumerate(list_bm_train_states):
#                     save_model_checkpoint(bm_train_state, run_name, wandb_run_name, process_id)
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
#
# # Set run name and tags
# def _get_run_name_and_tags(config):
#     run_name= ""
#     tags = []
#     num_agents = str(config["ENV_KWARGS"]["num_agents"]) + "P"
#     if config["TRAIN_POLICY"]:
#         if config["OBL"]:
#             run_name += "OBL_" + num_agents
#             tags += ["OBL", num_agents]
#             if config["BELIEF_MODEL_FOLDER"] == False:
#                 run_name += "_L1"
#                 tags += ["L1", "CountBM"]
#             else:
#                 belief_model_filename = sorted([f for f in os.listdir(config["BELIEF_MODEL_FOLDER"]) if f.endswith(".safetensors")])[0]
#                 level = str(int(re.search(r'L\d+', belief_model_filename).group()[1]) + 1)
#                 run_name += "_L" + level
#                 tags += ["L" + level]
#             if config["CRITIC_CENTRALIZED"]:
#                 run_name += "_CENTRAL"
#                 tags += ["CENTRAL"]
#             else:
#                 run_name += "_LOCAL"
#                 tags += ["LOCAL"]
#             if config["CONV_AWARE"]:
#                 run_name += "_CONV_AWARE"
#                 tags += ["CONV_AWARE"]
#         elif config["CRITIC_CENTRALIZED"]:
#             run_name+= "MAPPO"
#             tags += ["MAPPO"]
#             run_name+= "_" + num_agents
#             tags += [num_agents]
#         else:
#             run_name+= "IPPO"
#             run_name+= "_" + num_agents
#             tags += [num_agents]
#             tags += ["IPPO"]
#
#         if config["RNN"] not in ["LSTM", "GRU"]:
#             run_name+= "_FF"
#             tags += "FF"
#         else:
#             run_name += "_" + config["RNN"]
#             tags += [config["RNN"]]
#
#         if any(float(x) != 0.0 for x in config["R_MIX"]):
#             convention_name = config["CONVENTION"][0] + "_" + str(config["CONVENTION"][1]) + "_" + config["CONVENTION"][2] + "_" + str(config["CONVENTION"][3])
#             run_name += "_" + convention_name
#             tags += [convention_name]
#
#     elif config["TRAIN_BELIEF_MODEL"]:
#         run_name += "BM_" + num_agents
#         tags += ["BM", num_agents]
#         if config["ACTOR_CRITIC_FOLDER"] == False:
#             run_name += "_L0"
#             tags += ["L0"]
#         else:
#             actor_critic_filename = sorted([f for f in os.listdir(config["BELIEF_MODEL_FOLDER"]) if f.endswith(".safetensors")])[0]
#             level = str(int(re.search(r'L\d+', actor_critic_filename).group()[1]) + 1)
#             run_name += "_L" + level
#             tags += ["L" + level]
#
#     return run_name, tags
#
#
# def single_run(config):
#     if config["SEED"] != False:
#         seed = config["SEED"]        
#     else:
#         seed = np.random.randint(10000)
#     rng = jax.random.PRNGKey(seed)
#
#     run_name, tags = _get_run_name_and_tags(config)
#     wandb_run_name = run_name + config["SUFFIX"]
#
#     run = wandb.init(
#         project=config["PROJECT"],
#         entity=config["ENTITY"],
#         name=wandb_run_name,
#         tags=tags,
#         config=config,
#         mode=config["WANDB_MODE"],
#     )
#     wandb.run.log_code(".")
#     with jax.disable_jit(False):
#         train_jit = make_train(config, run_name, wandb_run_name)
#         out = train_jit(rng)
#         run.finish()
#
#
# def tune(default_config):
#     default_config["CHECKPOINTS"] = False
#     default_config["TOTAL_TIMESTEPS"] = 1e9
#     default_config["RNN"] = "LSTM"
#     run_name, tags = _get_run_name_and_tags(default_config)
#     wandb_run_name = run_name + default_config["SUFFIX"]
#     print('Default Config:', default_config)
#
#     if default_config["SEED"] != False:
#         default_seed = default_config["SEED"]        
#     else:
#         default_seed = np.random.randint(10000)
#
#     def objective():
#         wandb.init(project=default_config["PROJECT"])
#         config = copy.deepcopy(default_config)
#         for k, v in dict(wandb.config).items():
#             config[k] = v
#
#         print("running experiment with params:", config)
#
#         rng = jax.random.PRNGKey(default_seed)
#         train_jit = make_train(config, run_name, wandb_run_name)
#         out = train_jit(rng)
#
#     sweep_config = {
#         "name": f"r_shaping_sweep_lstm",
#         "method": "grid",
#         "metric": {
#             "name": "Avg SP",
#             "goal": "maximize",
#         },
#         "parameters": {
#             "CONVENTION": {
#                 "values": [
#                     ["C", 0, "P", 4],
#                     # ["C", 0, "P", 0],
#                 ]
#             },
#             "R_MIX": {
#                 "values": [
#                     [0.0, 0.2, 0.0],
#                     [0.0, 0.1, 0.0],
#                     [0.0, 0.05, 0.0],
#                 ]
#             }
#         }
#     }
#
#     wandb.login()
#     sweep_id = wandb.sweep(
#         sweep_config, entity=default_config["ENTITY"], project=default_config["PROJECT"]
#     )
#     wandb.agent(sweep_id, objective)
#
# @hydra.main(version_base=None, config_path="config", config_name="obl_hanabi")
# def main(config):
#     config = OmegaConf.to_container(config)
#     if config["HYP_TUNE"]:
#         tune(config)
#     else:
#         single_run(config)
#
# if __name__ == "__main__":
#     main()
