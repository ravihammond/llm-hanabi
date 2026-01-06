from typing import Dict, Union, Any
import os
import inspect
import shutil
from safetensors.flax import save_file, load_file
from flax.traverse_util import flatten_dict
import wandb
from hydra.core.hydra_config import HydraConfig
from hydra.core.global_hydra import GlobalHydra
import jax
import jax.numpy as jnp
import itertools
import time
from agent import Agent
import jaxmarl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from verifiers import UnitConventionRewardWrapper, UnitConventionVerifier
from flax import struct
from networks import LSTMEncoder, BeliefModel, sample_hand_from_belief_learned
from jaxmarl.wrappers.baselines import LogWrapper
from functools import partial
from flax.training.train_state import TrainState
from omegaconf import OmegaConf
import json
from flax.core import FrozenDict


def batchify(x_E_: dict, agent_list, num_actors):
    """Reshapes a dictionary of agent arrays into a single flattened batch array.

    In Multi-Agent RL (MARL), environments often return dictionaries mapping
    agent IDs to arrays of shape (Num_Envs, ...). This function stacks these
    into a single array of shape (Num_Envs * Num_Agents, ...), which is
    often referred to as the 'Batch' dimension for efficient network processing.

    Args:
        x_E_ (dict): A dictionary where keys are agent identifiers (e.g., 'player_0')
            and values are JAX arrays of shape (Num_Envs, ...).
        agent_list (list): A list of agent identifiers ensuring a deterministic order.
        num_actors (int): The total number of actors in the batch (Num_Envs * Num_Agents).

    Returns:
        jnp.ndarray: A flattened array of shape (num_actors, ...).
    """
    x_PE_ = jnp.stack([x_E_[a] for a in agent_list])
    x_B_ = x_PE_.reshape((num_actors, -1))
    return x_B_


def unbatchify(x_B_: jnp.ndarray, agent_list, num_envs, num_agents):
    """Restores the agent-dictionary structure from a flattened batch array.

    This acts as the inverse of `batchify`. It takes the output of a neural network
    (which processes the flattened batch) and redistributes the data back into
    the dictionary format required by the environment `step` functions.

    Args:
        x_B_ (jnp.ndarray): The flattened batch array of shape
            (Num_Envs * Num_Agents, ...).
        agent_list (list): List of agent identifiers.
        num_envs (int): Number of parallel environments running.
        num_agents (int): Number of agents per environment.

    Returns:
        dict: A dictionary mapping agent IDs to arrays of shape (Num_Envs, ...).
    """
    x_PE_ = x_B_.reshape((num_agents, num_envs, -1))
    x_E_ = {a: x_PE_[i] for i, a in enumerate(agent_list)}
    return x_E_

def load_json_list(path):
    if path == "None":
        return []
    file = open(path)
    return json.load(file)


def to_hashable(x: Any) -> Union[FrozenDict, tuple, Any]:
    """
    Recursively converts:
    - dict -> FrozenDict
    - list -> tuple
    So that the object becomes hashable for JAX static arguments.
    """
    if isinstance(x, dict):
        return FrozenDict({k: to_hashable(v) for k, v in x.items()})
    elif isinstance(x, list):
        return tuple(to_hashable(v) for v in x)
    return x


def convention_to_str(convention: Dict) -> str:
    return "".join(map(str, convention))


def save_model_checkpoint(train_state, run_name, wandb_run_name, process_id, config):
    """Saves the model parameters and configuration to disk and logs to WandB.

    This function handles the serialization of the Flax TrainState (params) using
    `safetensors`. It attempts to locate the correct output directory via Hydra,
    falls back to a timestamped local directory if Hydra is not found, saves the
    weights, copies the calling script for reproducibility, and uploads the
    checkpoint as a WandB artifact.

    Args:
        train_state (TrainState): The Flax TrainState containing model parameters.
        run_name (str): The name of the current run (for filename generation).
        wandb_run_name (str): The WandB run name (for artifact tagging).
        process_id (int): The ID of the device/process (useful for multi-GPU setups).
        config (dict or DictConfig): The experiment configuration object.
    """

    def save_params(params: Dict, filename: Union[str, os.PathLike]) -> None:
        flattened_dict = flatten_dict(params, sep=",")
        save_file(flattened_dict, filename)

    params = train_state.params

    # Try to get output directory from Hydra
    save_dir = None
    try:
        # First try HydraConfig (when using @hydra.main)
        save_dir = HydraConfig.get().runtime.output_dir
    except (ValueError, AttributeError):
        # Try GlobalHydra instance (when using initialize/compose)
        try:
            gh = GlobalHydra.instance()
            if gh.is_initialized():
                # Access the hydra config from the global instance
                hydra_cfg = gh.hydra
                if hasattr(hydra_cfg, "runtime") and hasattr(
                    hydra_cfg.runtime, "output_dir"
                ):
                    save_dir = hydra_cfg.runtime.output_dir
        except (AttributeError, RuntimeError, TypeError):
            pass

    # If still no output dir, create Hydra-style output directory
    if save_dir is None:
        import datetime

        # Get the current working directory to create absolute path
        cwd = os.getcwd()
        now = datetime.datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H-%M-%S")
        save_dir = os.path.join(cwd, "outputs", date_str, time_str)

    os.makedirs(save_dir, exist_ok=True)
    print("Save directory:", save_dir)

    def _do_save(params):
        file_path = f"{save_dir}/{run_name}_seed_{process_id}.safetensors"
        save_params(params, file_path)

        script_path = os.path.abspath(inspect.stack()[0].filename)
        shutil.copy(script_path, os.path.join(save_dir, os.path.basename(script_path)))

        # Upload this to wandb as an artifact
        artifact = wandb.Artifact(f"{wandb_run_name}-checkpoint", type="checkpoint")
        artifact.add_file(file_path)
        wandb.log_artifact(artifact, aliases=["latest"])

    _do_save(params)

    # save config
    config_path = os.path.join(save_dir, "config.yaml")
    OmegaConf.save(config, config_path)
    print("Config saved to: ", config_path)


def get_cross_play_scores(rng, all_agents_params, config, joint_policy_batch_size=1):
    """Evaluates Self-Play (SP) and Cross-Play (XP) performance of a population.

    This function constructs a matrix of joint policies. If we have N independent
    training runs (seeds), we create an N x N matrix.
    - Diagonal elements (i, i) represent Self-Play (agent i plays with copy of i).
    - Off-diagonal elements (i, j) represent Cross-Play (agent i plays with agent j).

    High XP scores indicate that the agents have learned a robust, generalizable
    convention (Zero-Shot Coordination), rather than an arbitrary secret handshake
    specific to their random seed.

    Args:
        rng (chex.PRNGKey): JAX random key.
        all_agents_params (list): A list of parameter pytrees, one for each trained seed.
        config (dict): Configuration dict containing env settings and convention flags.
        joint_policy_batch_size (int): How many joint policy pairs to evaluate in parallel.
            Lower this if running out of memory.

    Returns:
        tuple: Contains:
            - sp_scores (jnp.ndarray): Array of Self-Play scores.
            - xp_scores (jnp.ndarray): Array of Cross-Play scores.
            - sp_metrics (tuple): (NeitherKnown, ColorKnown, RankKnown, BothKnown) stats for SP.
            - xp_metrics (tuple): Same stats for XP.
            - sp_action_matrices (jnp.ndarray): Action frequency matrix for SP.
            - xp_action_matrices (jnp.ndarray): Action frequency matrix for XP.
            - sp_convention_metrics (tuple): Convention adherence stats for SP.
            - xp_convention_metrics (tuple): Convention adherence stats for XP.
    """
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    env = UnitConventionRewardWrapper(
        env, config["CONVENTION"], [0.0, 0.0, 0.0]
    )  # don't shape, just get stats
    verifier = UnitConventionVerifier(config["CONVENTION"])
    play_action_range = jnp.arange(env.hand_size, 2 * env.hand_size)

    n = len(all_agents_params)
    # Generate indices for Self-Play: (0,0), (1,1), etc.
    sp_joint_policy_index_tuples = [
        tuple([i for _ in range(env.num_agents)]) for i in range(n)
    ]
    # Generate indices for Cross-Play: all permutations (0,1), (1,0), etc.
    xp_joint_policy_index_tuples = list(
        itertools.permutations(range(n), env.num_agents)
    )
    joint_policy_index_tuples = (
        sp_joint_policy_index_tuples + xp_joint_policy_index_tuples
    )

    num_rollouts = 5000
    rng, _rng = jax.random.split(rng)
    # Split RNGs for every single rollout of every joint policy
    rngs = jax.random.split(_rng, len(joint_policy_index_tuples) * num_rollouts)
    rngs = rngs.reshape((len(joint_policy_index_tuples), num_rollouts, 2))

    agent = Agent(config, env)

    def play_game(rng, agents_params):
        """Simulates a single episode of Hanabi for a specific team of agents."""
        rng, _rng = jax.random.split(rng)
        obs_O_, env_state = env.reset(_rng)
        hidden_states_L1W_ = [
            agent.initialize_hidden_state(
                config["RNN"], config["NUM_RNN_LAYERS"], 1, config["LAYER_WIDTH"]
            )
            for _ in agents_params
        ]
        cum_reward = 0.0
        done = False
        # Tracking variables for card knowledge statistics
        (
            num_plays,
            num_neither_known,
            num_color_known,
            num_rank_known,
            num_both_known,
        ) = (1e-10, 0, 0, 0, 0)
        action_matrix = jnp.zeros(
            (env.action_space(env.agents[0]).n, env.action_space(env.agents[0]).n),
            dtype=jnp.int32,
        )
        cum_convention_applies = 0
        cum_convention_played = 0
        cum_convention_broken = 0
        cum_convention_action_taken = 0
        ep_step = 0

        def cond_fn(val):
            (
                ep_step,
                cum_reward,
                cum_convention_applies,
                cum_convention_played,
                cum_convention_broken,
                cum_convention_action_taken,
                rng,
                done,
                env_state,
                obs_O_,
                hidden_states_L1W_,
                num_plays,
                num_neither_known,
                num_color_known,
                num_rank_known,
                num_both_known,
                prev_action,
                action_matrix,
            ) = val
            return jnp.logical_not(done)

        def body_fn(val):
            (
                ep_step,
                cum_reward,
                cum_convention_applies,
                cum_convention_played,
                cum_convention_broken,
                cum_convention_action_taken,
                rng,
                done,
                env_state,
                obs_O_,
                hidden_states_L1W_,
                num_plays,
                num_neither_known,
                num_color_known,
                num_rank_known,
                num_both_known,
                prev_action,
                action_matrix,
            ) = val
            avail_actions_A_ = env.get_legal_moves(env_state.env_state)

            # --- Convention Injection Logic (For Evaluation Debugging) ---
            # This logic allows forcefully modifying the available actions to enforce
            # or prevent convention adherence, used for testing hypotheses.

            def _unset_conv_action(avail_actions_A):
                # Removes the convention-dictated hint from legal moves
                new_avail_actions_A = {}
                for agent in env.agents:
                    new_avail_actions_A[agent] = (
                        avail_actions_A[agent].at[verifier.hint_action_idx].set(False)
                    )
                return new_avail_actions_A

            def _set_hint_action_only_if_conv_applies(avail_actions_A):
                # Forces the convention-dictated hint as the ONLY legal move
                new_avail_actions_A = {}
                for agent in env.agents:
                    new_avail_actions_A[agent] = jnp.zeros_like(
                        avail_actions_A[agent], dtype=jnp.float32
                    )  # set all actions to False
                    new_avail_actions_A[agent] = (
                        new_avail_actions_A[agent]
                        .at[verifier.hint_action_idx]
                        .set(True)
                    )

                return new_avail_actions_A

            def _action_selection(convention_applies, avail_actions_A, avail_actions_B):
                # Selects action set A if convention applies, otherwise B
                new_avail_actions_A = {}
                for agent in env.agents:
                    new_avail_actions_A[agent] = jnp.where(
                        convention_applies,
                        avail_actions_A[agent],
                        avail_actions_B[agent],
                    )
                return new_avail_actions_A

            convention_applies = verifier.check_convention_applies(env_state.env_state)

            # 'IF': Injection False (Disallow convention action if it applies)
            if "IF" in config["CONV_PI_INJECTION"]:
                avail_actions_A_ = _action_selection(
                    convention_applies,
                    avail_actions_A_,
                    _unset_conv_action(avail_actions_A_),
                )

            # 'FI': Forced Injection (Force convention action if it applies)
            if "FI" in config["CONV_PI_INJECTION"]:
                avail_actions_A_ = _action_selection(
                    convention_applies,
                    _set_hint_action_only_if_conv_applies(avail_actions_A_),
                    avail_actions_A_,
                )

            actions = {}
            actions_array = jnp.zeros((env.num_agents,), dtype=jnp.int32)

            # --- Agent Action Selection Loop ---
            for i, agent_id in enumerate(env.agents):
                rng, _rng = jax.random.split(rng)
                hidden_states_L1W_[i], actions[agent_id] = agent.act(
                    agents_params[i],
                    obs_O_[agent_id][None],
                    jnp.array([done]),
                    avail_actions_A_[agent_id][None],
                    hidden_states_L1W_[i],
                    _rng,
                )
                actions[agent_id] = actions[agent_id][0]
                actions_array = actions_array.at[i].set(actions[agent_id])

                # Check if the action was a "Play Card" action
                is_play = 1.0 * jnp.logical_and(
                    play_action_range[0] <= actions[agent_id],
                    play_action_range[-1] >= actions[agent_id],
                )

                # --- Metrics: What did the agent know about the card they played? ---
                def record_card_knowledge():
                    card_position = actions[agent_id] - env.hand_size
                    # Get actual ground truth of card
                    color, rank = jnp.nonzero(
                        env_state.env_state.player_hands[i][card_position], size=1
                    )
                    color, rank = color[0], rank[0]

                    cards_with_same_color_CR = (
                        jnp.arange(env.num_colors)[:, None] == color
                    ).astype(jnp.int32)
                    cards_with_same_rank_CR = (
                        jnp.arange(env.num_ranks)[None, :] == rank
                    ).astype(jnp.int32)

                    # Get agent's belief (knowledge) about this card
                    card_knowledge_CR = env_state.env_state.card_knowledge[i][
                        card_position
                    ].reshape((env.num_colors, env.num_ranks))
                    hand_plus_deck_CR = env_state.env_state.player_hands[i].sum(
                        axis=0
                    ) + env_state.env_state.deck.sum(axis=0)
                    possible_cards_CR = card_knowledge_CR * (0 < hand_plus_deck_CR)

                    # Check if knowledge implies exactly one color or one rank
                    color_known = 1.0 * jnp.sum(
                        possible_cards_CR * cards_with_same_color_CR
                    ) == jnp.sum(possible_cards_CR)
                    rank_known = 1.0 * jnp.sum(
                        possible_cards_CR * cards_with_same_rank_CR
                    ) == jnp.sum(possible_cards_CR)

                    return color_known, rank_known

                def do_nothing():
                    return False, False

                color_known, rank_known = jax.lax.cond(
                    is_play, record_card_knowledge, do_nothing
                )

                num_plays += is_play
                num_neither_known += is_play * (1 - color_known) * (1 - rank_known)
                num_color_known += is_play * color_known * (1 - rank_known)
                num_rank_known += is_play * (1 - color_known) * rank_known
                num_both_known += is_play * color_known * rank_known

            cur_player_idx = jnp.nonzero(env_state.env_state.cur_player_idx, size=1)[0][
                0
            ]
            cur_action = actions_array.at[cur_player_idx].get()

            # Update Action Matrix (Previous Action -> Current Action transition counts)
            action_matrix = jax.lax.cond(
                prev_action > -1,
                lambda am: am.at[prev_action, cur_action].add(1),
                lambda am: am,
                action_matrix,
            )

            rng, _rng = jax.random.split(rng)
            obs_O_, env_state, reward, dones, info = env.step(_rng, env_state, actions)

            cum_reward += reward["__all__"]
            # Accumulate convention metrics from the wrapper
            cum_convention_applies += info["convention_applies"].mean()
            cum_convention_played += info["convention_played"].mean()
            cum_convention_broken += info["convention_broken"].mean()
            cum_convention_action_taken += info["convention_action_taken"].mean()
            done = dones["__all__"]
            ep_step += 1
            return (
                ep_step,
                cum_reward,
                cum_convention_applies,
                cum_convention_played,
                cum_convention_broken,
                cum_convention_action_taken,
                rng,
                done,
                env_state,
                obs_O_,
                hidden_states_L1W_,
                num_plays,
                num_neither_known,
                num_color_known,
                num_rank_known,
                num_both_known,
                cur_action,
                action_matrix,
            )

        init_val = (
            ep_step,
            cum_reward,
            cum_convention_applies,
            cum_convention_played,
            cum_convention_broken,
            cum_convention_action_taken,
            rng,
            done,
            env_state,
            obs_O_,
            hidden_states_L1W_,
            num_plays,
            num_neither_known,
            num_color_known,
            num_rank_known,
            num_both_known,
            -1,
            action_matrix,
        )
        (
            ep_step,
            cum_reward,
            cum_convention_applies,
            cum_convention_played,
            cum_convention_broken,
            cum_convention_action_taken,
            _,
            _,
            _,
            _,
            _,
            num_plays,
            num_neither_known,
            num_color_known,
            num_rank_known,
            num_both_known,
            _,
            action_matrix,
        ) = jax.lax.while_loop(cond_fn, body_fn, init_val)

        percent_neither_known = num_neither_known / num_plays
        percent_color_known = num_color_known / num_plays
        percent_rank_known = num_rank_known / num_plays
        percent_both_known = num_both_known / num_plays

        percent_convention_applies = cum_convention_applies / (ep_step + 1e-8)
        percent_convention_played = cum_convention_played / (
            cum_convention_action_taken + 1e-8
        )
        percent_convention_broken = cum_convention_broken / (
            cum_convention_action_taken + 1e-8
        )

        return cum_reward, (
            percent_neither_known,
            percent_color_known,
            percent_rank_known,
            percent_both_known,
            action_matrix,
            percent_convention_applies,
            percent_convention_played,
            percent_convention_broken,
            cum_convention_action_taken,
        )

    def evaluate_joint_policy(rngs, agents_params):
        return jax.vmap(play_game, (0, None))(rngs, agents_params)

    @jax.jit
    def evaluate_joint_policies_batch(rngs, joint_policies):
        # Vmaps over the batch of different joint policies
        return jax.vmap(evaluate_joint_policy, (0, 0))(rngs, joint_policies)

    # --- Batched loop over joint policies ---
    # Processing large numbers of agent pairs (N*N permutations) can result in OOM
    # if done all at once. We batch the processing of these pairs.
    J = rngs.shape[0]
    scores_batch_outs = []
    percent_neither_known_batch_outs = []
    percent_color_known_batch_outs = []
    percent_rank_known_batch_outs = []
    percent_both_known_batch_outs = []
    action_matrix_batch_outs = []
    percent_convention_applies_batch_outs = []
    percent_convention_played_batch_outs = []
    percent_convention_broken_batch_outs = []
    cum_convention_action_taken_batch_outs = []
    for start in range(0, J, joint_policy_batch_size):
        time_before_batch = time.time()
        stop = min(start + joint_policy_batch_size, J)
        rngs_batch = rngs[start:stop]
        joint_policy_index_tuples_batch = joint_policy_index_tuples[start:stop]
        # Construct the params for the current batch of pairs
        joint_policies_list_batch = [
            [all_agents_params[i] for i in index_tuple]
            for index_tuple in joint_policy_index_tuples_batch
        ]
        joint_policies_batch = jax.tree.map(
            lambda *xs: jnp.stack(xs), *joint_policies_list_batch
        )

        # Evaluate the batch
        cum_reward, (
            percent_neither_known,
            percent_color_known,
            percent_rank_known,
            percent_both_known,
            action_matrix,
            percent_convention_applies,
            percent_convention_played,
            percent_convention_broken,
            cum_convention_action_taken,
        ) = evaluate_joint_policies_batch(rngs_batch, joint_policies_batch)

        scores_batch_outs.append(cum_reward)
        percent_neither_known_batch_outs.append(percent_neither_known)
        percent_color_known_batch_outs.append(percent_color_known)
        percent_rank_known_batch_outs.append(percent_rank_known)
        percent_both_known_batch_outs.append(percent_both_known)
        action_matrix_batch_outs.append(action_matrix)
        percent_convention_applies_batch_outs.append(percent_convention_applies)
        percent_convention_played_batch_outs.append(percent_convention_played)
        percent_convention_broken_batch_outs.append(percent_convention_broken)
        cum_convention_action_taken_batch_outs.append(cum_convention_action_taken)
        time_after_batch = time.time()
        time_per_joint_policy = (
            time_after_batch - time_before_batch
        ) / joint_policy_batch_size
        print("Time per joint_policy: ", time_per_joint_policy)

    # Concatenate results from all batches
    scores = jnp.concatenate(scores_batch_outs, axis=0)
    percent_neither_known = jnp.concatenate(percent_neither_known_batch_outs, axis=0)
    percent_color_known = jnp.concatenate(percent_color_known_batch_outs, axis=0)
    percent_rank_known = jnp.concatenate(percent_rank_known_batch_outs, axis=0)
    percent_both_known = jnp.concatenate(percent_both_known_batch_outs, axis=0)
    action_matrix = jnp.concatenate(action_matrix_batch_outs, axis=0)
    percent_convention_applies = jnp.concatenate(
        percent_convention_applies_batch_outs, axis=0
    )
    percent_convention_played = jnp.concatenate(
        percent_convention_played_batch_outs, axis=0
    )
    percent_convention_broken = jnp.concatenate(
        percent_convention_broken_batch_outs, axis=0
    )
    cum_convention_action_taken = jnp.concatenate(
        cum_convention_action_taken_batch_outs, axis=0
    )

    # Split back into SP (Self-Play) and XP (Cross-Play) components
    # The first 'sp_len' elements correspond to SP, the rest to XP.
    sp_len = len(sp_joint_policy_index_tuples)
    sp_scores = scores[:sp_len].mean(axis=-1)
    xp_scores = scores[sp_len:].mean(axis=-1)

    sp_percent_neither_known = percent_neither_known[:sp_len].mean(axis=-1)
    xp_percent_neither_known = percent_neither_known[sp_len:].mean(axis=-1)

    sp_percent_color_known = percent_color_known[:sp_len].mean(axis=-1)
    xp_percent_color_known = percent_color_known[sp_len:].mean(axis=-1)

    sp_percent_rank_known = percent_rank_known[:sp_len].mean(axis=-1)
    xp_percent_rank_known = percent_rank_known[sp_len:].mean(axis=-1)

    sp_percent_both_known = percent_both_known[:sp_len].mean(axis=-1)
    xp_percent_both_known = percent_both_known[sp_len:].mean(axis=-1)

    sp_action_matrices = action_matrix[:sp_len].mean(axis=1)
    xp_action_matrices = action_matrix[sp_len:].mean(axis=1)

    sp_percent_convention_applies = percent_convention_applies[:sp_len].mean(axis=1)
    xp_percent_convention_applies = percent_convention_applies[sp_len:].mean(axis=1)
    sp_percent_convention_played = percent_convention_played[:sp_len].mean(axis=1)
    xp_percent_convention_played = percent_convention_played[sp_len:].mean(axis=1)
    sp_percent_convention_broken = percent_convention_broken[:sp_len].mean(axis=1)
    xp_percent_convention_broken = percent_convention_broken[sp_len:].mean(axis=1)
    sp_cum_convention_action_taken = cum_convention_action_taken[:sp_len].mean(axis=1)
    xp_cum_convention_action_taken = cum_convention_action_taken[sp_len:].mean(axis=1)

    return (
        sp_scores,
        xp_scores,
        (
            sp_percent_neither_known,
            sp_percent_color_known,
            sp_percent_rank_known,
            sp_percent_both_known,
        ),
        (
            xp_percent_neither_known,
            xp_percent_color_known,
            xp_percent_rank_known,
            xp_percent_both_known,
        ),
        sp_action_matrices,
        xp_action_matrices,
        (
            sp_percent_convention_applies,
            sp_percent_convention_played,
            sp_percent_convention_broken,
            sp_cum_convention_action_taken,
        ),
        (
            xp_percent_convention_applies,
            xp_percent_convention_played,
            xp_percent_convention_broken,
            xp_cum_convention_action_taken,
        ),
    )

def evaluate_self_play(rng, params, config, num_eval_episodes=1024):
    """
    Evaluates a single set of agent parameters in self-play over X episodes.
    Designed to be called inside the inner training loop (JIT-compatible).

    Args:
        rng (chex.PRNGKey): JAX random key.
        params (FrozenDict): The parameters of the agent (ActorCritic).
        config (dict): Configuration dictionary.
        num_eval_episodes (int): Number of parallel episodes to run.

    Returns:
        jnp.ndarray: A list (array) of total rewards for each episode. Shape: (num_eval_episodes,)
    """
    # 1. Recreate Env for Eval (ensures clean state/shapes)
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    # Apply the same wrappers as training to ensure input shapes match
    env = UnitConventionRewardWrapper(
        env, config["CONVENTION"], [0.0, 0.0, 0.0] 
    )

    # 2. Initialize Agent helper
    agent = Agent(config, env)

    # 3. Define a single episode rollout function
    def play_episode(rng):
        rng, _rng = jax.random.split(rng)
        obs_O_, env_state = env.reset(_rng)

        # Initialize hidden state for 1 actor per agent (Self-Play)
        # Shape: (Num_Agents, L, 1, W) - The '1' is batch dim of 1 per agent
        hidden_states_L1W_ = [
            agent.initialize_hidden_state(
                config["RNN"], config["NUM_RNN_LAYERS"], 1, config["LAYER_WIDTH"]
            )
            for _ in range(env.num_agents)
        ]

        cum_reward = 0.0
        done = False

        # Define the scan loop for the episode
        def cond_fn(val):
            _, _, done, _, _ = val
            return jnp.logical_not(done)

        def body_fn(val):
            rng, env_state, done, hidden_states, cum_reward = val

            # Get legal moves
            avail_actions_A_ = env.get_legal_moves(env_state.env_state)

            # Helper to unset convention actions (matching your utils.py logic)
            # We assume 'verifier' logic isn't strictly needed for *score* eval 
            # unless you specifically want to enforce convention restrictions during eval.
            # If you do, you need to instantiate the verifier here. 
            # For pure self-play score, we usually just play naturally.
            
            actions = {}
            new_hidden_states = []
            
            # Act Loop
            rng, _rng = jax.random.split(rng)
            rngs_agents = jax.random.split(_rng, env.num_agents)
            
            for i, agent_id in enumerate(env.agents):
                # Add batch dim [None] for the network
                h_state, action = agent.act(
                    params,
                    obs_O_[agent_id][None],
                    jnp.array([done]),
                    avail_actions_A_[agent_id][None],
                    hidden_states[i],
                    rngs_agents[i]
                )
                actions[agent_id] = action[0] # Remove batch dim
                new_hidden_states.append(h_state)

            # Step Env
            rng, _rng = jax.random.split(rng)
            obs_O_next, env_state_next, reward, dones, _ = env.step(_rng, env_state, actions)
            
            cum_reward += reward["__all__"]
            done = dones["__all__"]
            
            return rng, env_state_next, done, new_hidden_states, cum_reward

        # Run episode to completion (or max steps if you want to add a counter)
        # Using 100 as safe max steps for Hanabi to prevent infinite loops in bad policies
        # or use while_loop if confidence in termination is high.
        init_val = (rng, env_state, done, hidden_states_L1W_, cum_reward)
        final_val = jax.lax.while_loop(cond_fn, body_fn, init_val)
        
        return final_val[4] # Return cum_reward

    # 4. Vmap over the requested number of seeds
    rng_splits = jax.random.split(rng, num_eval_episodes)
    scores = jax.vmap(play_episode)(rng_splits)
    
    return scores


def play_game_render(rng, agents_params, config):
    """Runs a single interactive game render loop (text-based).

    Allows a human to see the AI play or intervene to play a turn.
    """
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    agent = Agent(config, env)
    rng, _rng = jax.random.split(rng)
    obs_O_, env_state = env.reset(_rng)
    hidden_states_L1W_ = [
        agent.initialize_hidden_state(
            config["RNN"], config["NUM_RNN_LAYERS"], 1, config["LAYER_WIDTH"]
        )
        for _ in agents_params
    ]
    cum_reward = 0.0
    done = False
    turn = 0

    while not done:
        env.render(env_state)
        avail_actions_A_ = env.get_legal_moves(env_state)
        actions = {}
        for i, agent_id in enumerate(env.agents):
            hidden_states_L1W_[i], actions[agent_id] = agent.act(
                agents_params[i],
                obs_O_[agent_id][None],
                jnp.array([done]),
                avail_actions_A_[agent_id][None],
                hidden_states_L1W_[i],
            )
            actions[agent_id] = actions[agent_id][0]
            if i == 0 and turn % len(env.agents) == 0:
                print("AI action: ", actions[agent_id])
                actions[agent_id] = int(input("Enter your action: "))

        rng, _rng = jax.random.split(rng)
        obs_O_, env_state, reward, dones, _ = env.step(_rng, env_state, actions)

        cum_reward += reward["__all__"]
        done = dones["__all__"]
        turn += 1


def plot_xp_matrix(sp_scores, xp_scores, labels=None, save_path=None):
    """Generates a visualization of the Cross-Play Matrix.

    Produces a heatmap where:
    - The diagonal represents Self-Play scores.
    - The off-diagonals represent Cross-Play scores.
    - A specific color map (Red -> Yellow -> Green) highlights performance.

    Args:
        sp_scores (array): Self-Play scores of length D.
        xp_scores (array): Cross-Play scores of length D*(D-1).
        labels (list, optional): Labels for the axes (e.g., seed names).
        save_path (str, optional): Path to save the figure.

    Returns:
        matplotlib.figure.Figure: The generated heatmap figure.
    """
    d = len(sp_scores)
    assert len(xp_scores) == d * (d - 1), "xp_scores must have length d(d-1)"

    sp_mean = jnp.mean(sp_scores)
    sp_std = jnp.std(sp_scores)
    xp_mean = jnp.mean(xp_scores)
    xp_std = jnp.std(xp_scores)

    # Build the matrix
    M = np.zeros((d, d))
    off_idx = 0
    for i in range(d):
        for j in range(d):
            if i == j:
                M[i, j] = sp_scores[i]
            else:
                M[i, j] = xp_scores[off_idx]
                off_idx += 1

    # Custom red→green colormap
    cmap = LinearSegmentedColormap.from_list("red_green", ["red", "yellow", "green"])

    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(M, cmap=cmap, vmin=10, vmax=25)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Score")

    # Write numbers inside the matrix
    for i in range(d):
        for j in range(d):
            ax.text(
                j,
                i,
                f"{M[i, j]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=5,
            )

    ax.set_xticks(range(d))
    ax.set_yticks(range(d))
    labels = None
    if labels is not None:
        assert len(labels) == d, "labels must have length equal to diag"
        labels = [label.split("_seed_")[0] for label in labels]
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)

    ax.set_title(
        f"Avg SP: {sp_mean:.2f} $\\pm$ {sp_std:.2f}, Avg XP: {xp_mean:.2f} $\\pm$ {xp_std:.2f}"
    )

    plt.tight_layout()

    return fig

    # # Save figure if path is given
    # if save_path is not None:
    #     save_path = os.path.join(save_path, "XP_Matrix")
    #     plt.savefig(save_path, dpi=300, bbox_inches="tight")
    #     print(f"Figure saved to {save_path}")

    # plt.show()


# NOTE: this is for 2P Hanabi only
action_encoding = {
    0: "D0",
    1: "D1",
    2: "D2",
    3: "D3",
    4: "D4",
    5: "P0",
    6: "P1",
    7: "P2",
    8: "P3",
    9: "P4",
    10: "HR",
    11: "HY",
    12: "HG",
    13: "HW",
    14: "HB",
    15: "H1",
    16: "H2",
    17: "H3",
    18: "H4",
    19: "H5",
    20: "N",
}


def generate_action_plots(action_matrix, process_id):
    """Generates a heatmap of action transitions (Hint -> Play).

    Shows which play actions (P0-P4) tend to follow which hint actions (H*).
    This helps visualize the learned conventions (e.g., if Hint Red (10) strongly
    correlates with Play Slot 0 (5), that's a visible convention).
    """
    action_matrix = action_matrix / (action_matrix.sum(axis=1, keepdims=True) + 1e-10)
    hint_rows = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    play_cols = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    hint_play_action_matrix = action_matrix[jnp.array(hint_rows), :][
        :, jnp.array(play_cols)
    ]
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(hint_play_action_matrix, cmap="viridis")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Frequency")
    ax.set_xticks(range(len(play_cols)))
    ax.set_yticks(range(len(hint_rows)))
    ax.set_xticklabels([action_encoding[i] for i in play_cols], rotation=45, ha="right")
    ax.set_yticklabels([action_encoding[i] for i in hint_rows])
    ax.set_title(f"Process {process_id}")
    plt.tight_layout()
    return fig


@struct.dataclass
class BMEvalTransition:
    env_state: jaxmarl.environments.hanabi.hanabi_game.State
    actions: jnp.ndarray
    encoded_state: jnp.ndarray
    hidden_state: jnp.ndarray
    bm_hidden_state: jnp.ndarray
    info: jnp.ndarray


def evaluate_belief_models(bm_train_state, agent_params, config):
    """Evaluates the accuracy of the Belief Model.

    Runs a simulation where the Belief Model attempts to reconstruct the hands of
    agents. It measures 'Accuracy' specifically on instances where a convention
    was played—i.e., when a hint was given, did the Belief Model correctly
    deduce the content of the hinted cards?

    Args:
        bm_train_state (TrainState): State of the trained belief model.
        agent_params (dict): Parameters of the policy (Actor-Critic).
        config (dict): Experiment configuration.

    Returns:
        tuple: (Final Belief Model Accuracy, Mean 'Convention Played' Rate).
    """
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    env = UnitConventionRewardWrapper(
        env, config["CONVENTION"], [0.0, 0.0, 0.0]
    )  # don't shape, just get stats
    verifier = UnitConventionVerifier(config["CONVENTION"])

    env = LogWrapper(env)
    agent = Agent(config, env)

    def rollout(belief_model_params, agent_params):
        rng = jax.random.PRNGKey(42)
        rng, _rng = jax.random.split(rng)
        rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
        obs_EO_, env_state_E_ = jax.vmap(env.reset, in_axes=(0,))(rng_E_)
        hidden_state_LBW_ = agent.initialize_hidden_state(
            config["RNN"],
            config["NUM_RNN_LAYERS"],
            config["NUM_ACTORS"],
            config["LAYER_WIDTH"],
        )
        bm_hidden_state_LBW_ = LSTMEncoder.initialize_hidden_state(
            config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
        )

        def _env_step(carry, unused):
            (
                rng,
                done_B,
                env_state_E_,
                obs_EO_,
                hidden_state_LBW_,
                bm_hidden_state_LBW_,
            ) = carry
            # Convention index from wrapper state; vmap’d reset gives shape (E,)
            convention_index = env_state_E_.convention_index
            convention_index_B = jnp.tile(convention_index, env.num_agents)  # shape (B,)

            avail_actions_EA_ = jax.vmap(env.get_legal_moves)(
                env_state_E_.env_state.env_state
            )

            def _unset_conv_action(avail_actions_A):
                new_avail_actions_A = {}
                for agent in env.agents:
                    new_avail_actions_A[agent] = (
                        avail_actions_A[agent].at[verifier.hint_action_idx].set(False)
                    )
                return new_avail_actions_A

            def _set_hint_action_only_if_conv_applies(avail_actions_A):
                new_avail_actions_A = {}
                for agent in env.agents:
                    new_avail_actions_A[agent] = jnp.zeros_like(
                        avail_actions_A[agent], dtype=jnp.float32
                    )  # set all actions to False
                    new_avail_actions_A[agent] = (
                        new_avail_actions_A[agent]
                        .at[verifier.hint_action_idx]
                        .set(True)
                    )

                return new_avail_actions_A

            def _action_selection(convention_applies_E, A_actions_EA, B_actions_EA):
                new_avail_actions_EA = {}
                for agent in env.agents:
                    new_avail_actions_EA[agent] = jnp.where(
                        convention_applies_E, A_actions_EA[agent], B_actions_EA[agent]
                    )
                return new_avail_actions_EA

            convention_applies_E = jax.vmap(verifier.check_convention_applies, (0,))(
                env_state_E_.env_state.env_state
            )
            unset_conv_actions_EA_ = jax.vmap(_unset_conv_action, (0,))(
                avail_actions_EA_
            )
            set_hint_action_only_if_conv_applies_EA_ = jax.vmap(
                _set_hint_action_only_if_conv_applies, (0,)
            )(avail_actions_EA_)

            if "IF" in config["CONV_PI_INJECTION"]:
                avail_actions_EA_ = _action_selection(
                    convention_applies_E, avail_actions_EA_, unset_conv_actions_EA_
                )

            if "FI" in config["CONV_PI_INJECTION"]:
                avail_actions_EA_ = _action_selection(
                    convention_applies_E,
                    set_hint_action_only_if_conv_applies_EA_,
                    avail_actions_EA_,
                )

            avail_actions_BA = jax.lax.stop_gradient(
                batchify(avail_actions_EA_, env.agents, config["NUM_ACTORS"])
            )
            # Batchify observations from E×P dict to B×O array.
            obs_BO = batchify(obs_EO_, env.agents, config["NUM_ACTORS"])

            # Reshape hidden states from (L, B, W) to (B, L, 1, W) for actor-critic input
            # transpose(1, 0, 2) converts (L, B, W) -> (B, L, W), then add dimension to get (B, L, 1, W)
            hidden_state_BL1W_ = jax.tree.map(
                lambda x: x.transpose(1, 0, 2)[:, :, None, :], hidden_state_LBW_
            )
            _act = partial(agent.act, agent_params)
            rng, _rng = jax.random.split(rng)
            rng_B_ = jax.random.split(_rng, config["NUM_ACTORS"])

            next_hidden_state_BL1W_, actions_B = jax.vmap(_act, (0, 0, 0, 0, 0))(
                obs_BO, done_B, avail_actions_BA, hidden_state_BL1W_, rng_B_
            )

            # Reshape back from (B, L, 1, W) to (L, B, W)
            next_hidden_state_LBW_ = jax.tree.map(
                lambda x: x.squeeze(axis=2).transpose(1, 0, 2), next_hidden_state_BL1W_
            )

            next_bm_hidden_state_LBW_, encoded_state_BW = bm_train_state.apply_fn(
                belief_model_params,
                bm_hidden_state_LBW_,
                obs_BO,
                done_B,
                convention_index_B,
                method=BeliefModel.encode,
            )

            # STEP ENV
            rng, _rng = jax.random.split(rng)
            rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
            # Unbatch actions back into env dict form (E×P), then squeeze extra dimension
            env_act_E1_ = unbatchify(
                actions_B, env.agents, config["NUM_ENVS"], env.num_agents
            )
            env_act_E_ = jax.tree.map(lambda x: x.squeeze(), env_act_E1_)
            # Step all environments in parallel.
            next_obs_EO_, next_env_state_E_, reward_E_, next_done_E_, info_EP_ = (
                jax.vmap(env.step, in_axes=(0, 0, 0))(rng_E_, env_state_E_, env_act_E_)
            )
            # Batchify rewards and dones.
            reward_B = batchify(reward_E_, env.agents, config["NUM_ACTORS"]).squeeze()
            next_done_B = batchify(
                next_done_E_, env.agents, config["NUM_ACTORS"]
            ).squeeze()
            # Re-shape info dict to B dimension.
            info_B_ = jax.tree.map(
                lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"])), info_EP_
            )

            next_obs_BO = batchify(next_obs_EO_, env.agents, config["NUM_ACTORS"])
            # sample hand of new state
            _, next_encoded_state_BW = bm_train_state.apply_fn(
                belief_model_params,
                next_bm_hidden_state_LBW_,
                next_obs_BO,
                next_done_B,
                convention_index_B,
                method=BeliefModel.encode,
            )

            # Convert cur_player_idx (one-hot) to index array, same as in train.py
            acting_player_idx_E = jax.vmap(lambda x: jnp.nonzero(x, size=1)[0][0])(
                next_env_state_E_.env_state.env_state.cur_player_idx
            )

            # Create a TrainState with the correct params for this batch (belief_model_params from vmap)
            temp_bm_train_state = bm_train_state.replace(params=belief_model_params)

            fict_env_state_E_, bm_metrics_E_ = sample_hand_from_belief_learned(
                temp_bm_train_state,
                rng,
                next_env_state_E_.env_state.env_state,
                next_encoded_state_BW,
                next_obs_BO,
                acting_player_idx_E,
            )

            # convention_played has shape (E, P) - get first player's value (all players have same value)
            p0_convention_played_E = info_EP_["convention_played"][:, 0]  # Shape: (E,)
            p1_sampled_correctly_E = jax.vmap(
                verifier.check_own_hand_sampled_correctly, (0,)
            )(fict_env_state_E_).squeeze()

            # Compute mean only where convention played, handle empty case
            num_applies = p0_convention_played_E.sum()
            bm_acc = jnp.where(
                num_applies > 0,
                (p1_sampled_correctly_E * p0_convention_played_E).sum() / num_applies,
                1.0,  # if no convention played, assume 100% accuracy
            )

            return (
                rng,
                next_done_B,
                next_env_state_E_,
                next_obs_EO_,
                next_hidden_state_LBW_,
                next_bm_hidden_state_LBW_,
            ), (bm_acc, p0_convention_played_E.mean())

        init_carry = (
            rng,
            jnp.zeros((config["NUM_ACTORS"],), dtype=jnp.bool_),
            env_state_E_,
            obs_EO_,
            hidden_state_LBW_,
            bm_hidden_state_LBW_,
        )
        _, (bm_acc, conv_played) = jax.lax.scan(_env_step, init_carry, length=240)

        final_bm_acc = bm_acc.mean()
        final_conv_played_mean = conv_played.mean()
        return final_bm_acc, final_conv_played_mean

    @jax.jit
    def evaluate_belief_models_batch(belief_model_params, agent_params):
        return jax.vmap(rollout, (0, 0))(belief_model_params, agent_params)

    bm_eval_results = evaluate_belief_models_batch(bm_train_state.params, agent_params)

    return bm_eval_results
