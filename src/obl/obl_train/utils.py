from typing import Dict, Union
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
# from conventions.unit import UnitConventionRewardWrapper, UnitConventionVerifier, encode_convention, decode_convention
from flax import struct
from networks import LSTMEncoder, BeliefModel, sample_hand_from_belief_learned
from wrappers import ConvLogWrapper
from functools import partial
from flax.training.train_state import TrainState
from omegaconf import OmegaConf
from conventions.base import BaseConventionRewardWrapper
from conventions.utils import get_verifier
from jaxmarl.wrappers.baselines import LogWrapper

def batchify(x_E_: dict, agent_list, num_actors):
    x_PE_ = jnp.stack([x_E_[a] for a in agent_list])
    x_B_ = x_PE_.reshape((num_actors, -1))
    return x_B_

def unbatchify(x_B_: jnp.ndarray, agent_list, num_envs, num_agents):
    x_PE_ = x_B_.reshape((num_agents, num_envs, -1))
    x_E_ = {a: x_PE_[i] for i, a in enumerate(agent_list)}
    return x_E_

def save_model_checkpoint(train_state, run_name, wandb_run_name, process_id, config):
    def save_params(params: Dict, filename: Union[str, os.PathLike]) -> None:
        flattened_dict = flatten_dict(params, sep=",")
        save_file(flattened_dict, filename)

    params = train_state.params

    # Use SAVE_PATH from config if set (e.g. when launched via pipeline_train.py)
    save_dir = config.get("SAVE_PATH") or None

    if save_dir is None:
        # Try to get output directory from Hydra
        try:
            # First try HydraConfig (when using @hydra.main)
            save_dir = HydraConfig.get().runtime.output_dir
        except (ValueError, AttributeError):
            # Try GlobalHydra instance (when using initialize/compose)
            try:
                gh = GlobalHydra.instance()
                if gh.is_initialized():
                    hydra_cfg = gh.hydra
                    if hasattr(hydra_cfg, 'runtime') and hasattr(hydra_cfg.runtime, 'output_dir'):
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

        pass  # artifact upload disabled

    _do_save(params)

    # save config
    config_path = os.path.join(save_dir, "config.yaml")
    OmegaConf.save(config, config_path)
    print("Config saved to: ", config_path)

def get_cross_play_scores(rng, all_agents_params, conv_idx, config, joint_policy_batch_size=1):
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    verifier, _ = get_verifier(config)
    env = BaseConventionRewardWrapper(env=env, verifier=verifier, r_mix=None)
    play_action_range = jnp.arange(env.hand_size, 2 * env.hand_size)

    n = len(all_agents_params)
    sp_joint_policy_index_tuples = [tuple([i for _ in range(env.num_agents)]) for i in range(n)]
    xp_joint_policy_index_tuples = list(itertools.permutations(range(n), env.num_agents))
    joint_policy_index_tuples = sp_joint_policy_index_tuples + xp_joint_policy_index_tuples

    num_rollouts = 5000
    if config.get("DEBUG_EVAL", False):
        # Small debug run to see progress quickly.
        num_rollouts = int(config.get("DEBUG_EVAL_NUM_ROLLOUTS", 10))
        print(f"[eval][debug] overriding num_rollouts={num_rollouts}", flush=True)
    rng, _rng = jax.random.split(rng)
    rngs = jax.random.split(_rng, len(joint_policy_index_tuples) * num_rollouts)
    rngs = rngs.reshape((len(joint_policy_index_tuples), num_rollouts, 2))

    print(
        f"[eval] get_cross_play_scores: n={n} joint_policies={len(joint_policy_index_tuples)} "
        f"num_rollouts={num_rollouts} conv_idx={conv_idx} verifier={config.get('VERIFIER_TYPE')}",
        flush=True,
    )

    agent = Agent(config, env)

    def play_game(rng, agents_params):
        rng, _rng = jax.random.split(rng)
        obs_O_, env_state = env.reset(_rng)
        hidden_states_L1W_ = [agent.initialize_hidden_state(config["RNN"], config["NUM_RNN_LAYERS"], 1, config["LAYER_WIDTH"]) for _ in agents_params]
        cum_reward = 0.0
        done = False
        num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known = 1e-10, 0, 0, 0, 0
        action_matrix = jnp.zeros((env.action_space(env.agents[0]).n, env.action_space(env.agents[0]).n), dtype=jnp.int32)
        cum_convention_applies = 0
        cum_convention_played = 0
        cum_convention_broken = 0
        cum_convention_action_taken = 1e-10
        cum_conv_slot_action_taken = 1e-10
        cum_conv_slot_rank_known = 0
        cum_conv_slot_color_known = 0
        cum_conv_slot_both_known = 0
        cum_conv_slot_neither_known = 0
        ep_step = 1e-10 

        def cond_fn(val):
            ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, rng, done, env_state, obs_O_, hidden_states_L1W_, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, prev_action, action_matrix = val
            return jnp.logical_not(done)

        def body_fn(val):
            ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, rng, done, env_state, obs_O_, hidden_states_L1W_, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, prev_action, action_matrix = val
            avail_actions_A_ = env.get_legal_moves(env_state.env_state)
            avail_actions_A_ = verifier.get_available_actions(env.agents, env_state.env_state, avail_actions_A_, config["CONV_PI_INJECTION"])

            # Debug: very small, throttled prints (only first few steps of an episode).
            if config.get("DEBUG_EVAL", False):
                jax.debug.print(
                    "[eval][debug] ep_step={} done={} cur_player={} avail_sum_acting={} conv_idx={}",
                    ep_step,
                    done,
                    jnp.nonzero(env_state.env_state.cur_player_idx, size=1)[0][0],
                    avail_actions_A_[env.agents[0]].sum(),
                    conv_idx,
                )

            actions = {}
            actions_array = jnp.zeros((env.num_agents,), dtype=jnp.int32)
            
            for i, agent_id in enumerate(env.agents):
                rng, _rng = jax.random.split(rng)
                hidden_states_L1W_[i], actions[agent_id] = agent.act(
                    agents_params[i], 
                    obs_O_[agent_id][None], 
                    jnp.array([done]), 
                    avail_actions_A_[agent_id][None], 
                    hidden_states_L1W_[i],
                    _rng
                )
                actions[agent_id] = actions[agent_id][0]
                actions_array = actions_array.at[i].set(actions[agent_id])
                is_play = 1.0 * jnp.logical_and(
                    play_action_range[0] <= actions[agent_id],
                    play_action_range[-1] >= actions[agent_id]
                )
        
                def record_card_knowledge():
                    card_position = actions[agent_id] - env.hand_size
                    color, rank = jnp.nonzero(env_state.env_state.player_hands[i][card_position], size=1)
                    color, rank = color[0], rank[0]

                    cards_with_same_color_CR = (jnp.arange(env.num_colors)[:, None] == color).astype(jnp.int32)
                    cards_with_same_rank_CR = (jnp.arange(env.num_ranks)[None, :] == rank).astype(jnp.int32)

                    card_knowledge_CR = env_state.env_state.card_knowledge[i][card_position].reshape((env.num_colors, env.num_ranks))
                    hand_plus_deck_CR = env_state.env_state.player_hands[i].sum(axis=0) + env_state.env_state.deck.sum(axis=0)
                    possible_cards_CR = card_knowledge_CR * (0 < hand_plus_deck_CR)
                    color_known = 1.0 * jnp.sum(possible_cards_CR * cards_with_same_color_CR) == jnp.sum(possible_cards_CR)
                    rank_known = 1.0 * jnp.sum(possible_cards_CR * cards_with_same_rank_CR) == jnp.sum(possible_cards_CR)

                    return color_known, rank_known

                def do_nothing():
                    return False, False

                color_known, rank_known = jax.lax.cond(is_play, record_card_knowledge, do_nothing)

                num_plays += is_play
                num_neither_known += is_play * (1 - color_known) * (1 - rank_known)
                num_color_known += is_play * color_known * (1 - rank_known)
                num_rank_known += is_play * (1 - color_known) * rank_known
                num_both_known += is_play * color_known * rank_known

                # Track card knowledge for the specific convention (DEPRECATED, CAUSE CONV SLOT DOES NOT EXIST?)
                # conv_action_idxs_A = verifier.get_conv_action_idxs(env_state.env_state)
                # is_conv_action_taken = conv_action_idxs_A[actions[agent_id]]
                # cum_conv_slot_action_taken += is_conv_action_taken
                # # Only count for the acting player (i == cur_player_idx) to match cum_convention_action_taken counting
                # is_acting_player = jnp.equal(i, jnp.nonzero(env_state.env_state.cur_player_idx, size=1)[0][0])
                # cum_conv_slot_rank_known += is_conv_action_taken * is_acting_player * (1 - color_known) * rank_known
                # cum_conv_slot_color_known += is_conv_action_taken * is_acting_player * color_known * (1 - rank_known)
                # cum_conv_slot_both_known += is_conv_action_taken * is_acting_player * color_known * rank_known
                # cum_conv_slot_neither_known += is_conv_action_taken * is_acting_player * (1 - color_known) * (1 - rank_known)
            
            cur_player_idx = jnp.nonzero(env_state.env_state.cur_player_idx, size=1)[0][0]
            cur_action = actions_array.at[cur_player_idx].get()

            action_matrix = jax.lax.cond(
                prev_action > -1,
                lambda am: am.at[prev_action, cur_action].add(1),
                lambda am: am,
                action_matrix
            )

            rng, _rng = jax.random.split(rng)
            obs_O_, env_state, reward, dones, info = env.step(_rng, env_state, actions)

            cum_reward += reward["__all__"]
            if conv_idx > -1:
                info = jax.tree_util.tree_map(lambda x: x[:,conv_idx], info['all_info'])
            cum_convention_applies += info["convention_applies"].mean()
            cum_convention_played += info["convention_played"].mean()
            cum_convention_broken += info["convention_broken"].mean()
            cum_convention_action_taken += info["convention_action_taken"].mean()
            done = dones["__all__"]
            ep_step += 1
            return (ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, rng, done, env_state, obs_O_, hidden_states_L1W_, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, cur_action, action_matrix)

        init_val = (ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, rng, done, env_state, obs_O_, hidden_states_L1W_, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, -1, action_matrix)
        ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, _, _, _, _, _, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, _, action_matrix = jax.lax.while_loop(cond_fn, body_fn, init_val)
    
        percent_neither_known = num_neither_known / num_plays 
        percent_color_known = num_color_known / num_plays
        percent_rank_known = num_rank_known / num_plays 
        percent_both_known = num_both_known / num_plays

        percent_conv_slot_rank_known = cum_conv_slot_rank_known / (cum_conv_slot_action_taken)
        percent_conv_slot_color_known = cum_conv_slot_color_known / (cum_conv_slot_action_taken)
        percent_conv_slot_both_known = cum_conv_slot_both_known / (cum_conv_slot_action_taken)
        percent_conv_slot_neither_known = cum_conv_slot_neither_known / (cum_conv_slot_action_taken)

        percent_convention_applies = cum_convention_applies / (ep_step)
        percent_convention_played = cum_convention_played / (cum_convention_action_taken) 
        percent_convention_broken = cum_convention_broken / (cum_convention_action_taken)

        return cum_reward, (percent_neither_known, percent_color_known, percent_rank_known, percent_both_known, percent_conv_slot_neither_known, percent_conv_slot_color_known, percent_conv_slot_rank_known, percent_conv_slot_both_known, action_matrix, percent_convention_applies, percent_convention_played, percent_convention_broken, cum_convention_action_taken)

    def evaluate_joint_policy(rngs, agents_params):
        return jax.vmap(play_game, (0, None))(rngs, agents_params)

    @jax.jit 
    def evaluate_joint_policies_batch(rngs, joint_policies):
        return jax.vmap(evaluate_joint_policy, (0, 0))(rngs, joint_policies)

    # --- Batched loop over joint policies ---
    J = rngs.shape[0]
    scores_batch_outs = []
    percent_neither_known_batch_outs = []
    percent_color_known_batch_outs = []
    percent_rank_known_batch_outs = []
    percent_both_known_batch_outs = []
    percent_conv_slot_rank_known_batch_outs = []
    percent_conv_slot_color_known_batch_outs = []
    percent_conv_slot_both_known_batch_outs = []
    percent_conv_slot_neither_known_batch_outs = []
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
        joint_policies_list_batch = [[all_agents_params[i] for i in index_tuple] for index_tuple in joint_policy_index_tuples_batch]
        joint_policies_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *joint_policies_list_batch)
        cum_reward, (percent_neither_known, percent_color_known, percent_rank_known, percent_both_known, percent_conv_slot_neither_known, percent_conv_slot_color_known, percent_conv_slot_rank_known, percent_conv_slot_both_known, action_matrix, percent_convention_applies, percent_convention_played, percent_convention_broken, cum_convention_action_taken) = evaluate_joint_policies_batch(rngs_batch, joint_policies_batch)

        scores_batch_outs.append(cum_reward)
        percent_neither_known_batch_outs.append(percent_neither_known)
        percent_color_known_batch_outs.append(percent_color_known)
        percent_rank_known_batch_outs.append(percent_rank_known)
        percent_both_known_batch_outs.append(percent_both_known)
        percent_conv_slot_rank_known_batch_outs.append(percent_conv_slot_rank_known)
        percent_conv_slot_color_known_batch_outs.append(percent_conv_slot_color_known)
        percent_conv_slot_both_known_batch_outs.append(percent_conv_slot_both_known)
        percent_conv_slot_neither_known_batch_outs.append(percent_conv_slot_neither_known)
        action_matrix_batch_outs.append(action_matrix)
        percent_convention_applies_batch_outs.append(percent_convention_applies)
        percent_convention_played_batch_outs.append(percent_convention_played)
        percent_convention_broken_batch_outs.append(percent_convention_broken)
        cum_convention_action_taken_batch_outs.append(cum_convention_action_taken)
        time_after_batch = time.time()
        time_per_joint_policy = (time_after_batch - time_before_batch) / joint_policy_batch_size
        print("Time per joint_policy: ", time_per_joint_policy)

    scores = jnp.concatenate(scores_batch_outs, axis=0)
    percent_neither_known = jnp.concatenate(percent_neither_known_batch_outs, axis=0)
    percent_color_known = jnp.concatenate(percent_color_known_batch_outs, axis=0)
    percent_rank_known = jnp.concatenate(percent_rank_known_batch_outs, axis=0)
    percent_both_known = jnp.concatenate(percent_both_known_batch_outs, axis=0)
    percent_conv_slot_rank_known = jnp.concatenate(percent_conv_slot_rank_known_batch_outs, axis=0)
    percent_conv_slot_color_known = jnp.concatenate(percent_conv_slot_color_known_batch_outs, axis=0)
    percent_conv_slot_both_known = jnp.concatenate(percent_conv_slot_both_known_batch_outs, axis=0)
    percent_conv_slot_neither_known = jnp.concatenate(percent_conv_slot_neither_known_batch_outs, axis=0)
    action_matrix = jnp.concatenate(action_matrix_batch_outs, axis=0)
    percent_convention_applies = jnp.concatenate(percent_convention_applies_batch_outs, axis=0)
    percent_convention_played = jnp.concatenate(percent_convention_played_batch_outs, axis=0)
    percent_convention_broken = jnp.concatenate(percent_convention_broken_batch_outs, axis=0)
    cum_convention_action_taken = jnp.concatenate(cum_convention_action_taken_batch_outs, axis=0)

    # Split back into SP / XP and average over rollouts
    sp_len = len(sp_joint_policy_index_tuples)
    sp_scores_raw = scores[:sp_len]  # shape (sp_len, num_rollouts) — per-rollout scores
    sp_scores = sp_scores_raw.mean(axis=-1)
    xp_scores = scores[sp_len:].mean(axis=-1)
    
    sp_percent_neither_known = percent_neither_known[:sp_len].mean(axis=-1)
    xp_percent_neither_known = percent_neither_known[sp_len:].mean(axis=-1)

    sp_percent_color_known = percent_color_known[:sp_len].mean(axis=-1)
    xp_percent_color_known = percent_color_known[sp_len:].mean(axis=-1)

    sp_percent_rank_known = percent_rank_known[:sp_len].mean(axis=-1)
    xp_percent_rank_known = percent_rank_known[sp_len:].mean(axis=-1)

    sp_percent_both_known = percent_both_known[:sp_len].mean(axis=-1)
    xp_percent_both_known = percent_both_known[sp_len:].mean(axis=-1)

    sp_percent_conv_slot_rank_known = percent_conv_slot_rank_known[:sp_len].mean(axis=-1)
    xp_percent_conv_slot_rank_known = percent_conv_slot_rank_known[sp_len:].mean(axis=-1)
    
    sp_percent_conv_slot_color_known = percent_conv_slot_color_known[:sp_len].mean(axis=-1)
    xp_percent_conv_slot_color_known = percent_conv_slot_color_known[sp_len:].mean(axis=-1)
    
    sp_percent_conv_slot_both_known = percent_conv_slot_both_known[:sp_len].mean(axis=-1)
    xp_percent_conv_slot_both_known = percent_conv_slot_both_known[sp_len:].mean(axis=-1)
    
    sp_percent_conv_slot_neither_known = percent_conv_slot_neither_known[:sp_len].mean(axis=-1)
    xp_percent_conv_slot_neither_known = percent_conv_slot_neither_known[sp_len:].mean(axis=-1)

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

    return sp_scores, xp_scores, (sp_percent_neither_known, sp_percent_color_known, sp_percent_rank_known, sp_percent_both_known, sp_percent_conv_slot_neither_known, sp_percent_conv_slot_color_known, sp_percent_conv_slot_rank_known, sp_percent_conv_slot_both_known), (xp_percent_neither_known, xp_percent_color_known, xp_percent_rank_known, xp_percent_both_known, xp_percent_conv_slot_rank_known, xp_percent_conv_slot_color_known, xp_percent_conv_slot_both_known, xp_percent_conv_slot_neither_known), sp_action_matrices, xp_action_matrices, (sp_percent_convention_applies, sp_percent_convention_played, sp_percent_convention_broken, sp_cum_convention_action_taken), (xp_percent_convention_applies, xp_percent_convention_played, xp_percent_convention_broken, xp_cum_convention_action_taken), sp_scores_raw

def play_game_render(rng, agents_params, config):
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    agent = Agent(config, env)
    rng, _rng = jax.random.split(rng)
    obs_O_, env_state = env.reset(_rng)
    hidden_states_L1W_ = [agent.initialize_hidden_state(config["RNN"], config["NUM_RNN_LAYERS"], 1, config["LAYER_WIDTH"]) for _ in agents_params]
    cum_reward = 0.0
    done = False
    turn = 0
    
    while not done:
        env.render(env_state)
        avail_actions_A_ = env.get_legal_moves(env_state)
        actions = {}
        for i, agent_id in enumerate(env.agents):
            hidden_states_L1W_[i], actions[agent_id] = agent.act(
                agents_params[i], obs_O_[agent_id][None], jnp.array([done]), avail_actions_A_[agent_id][None], hidden_states_L1W_[i]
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
    d = len(sp_scores)
    assert len(xp_scores) == d*(d-1), "xp_scores must have length d(d-1)"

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
            ax.text(j, i, f"{M[i, j]:.2f}",
                    ha="center", va="center", color="black", fontsize=5)
    
    ax.set_xticks(range(d))
    ax.set_yticks(range(d))
    labels = None
    if labels is not None:
        assert len(labels) == d, "labels must have length equal to diag"
        labels = [label.split("_seed_")[0] for label in labels]
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)

    ax.set_title(f"Avg SP: {sp_mean:.2f} $\\pm$ {sp_std:.2f}, Avg XP: {xp_mean:.2f} $\\pm$ {xp_std:.2f}")
    
    plt.tight_layout()

    return fig

# NOTE: this is for 2P Hanabi only
action_encoding =  {0: 'D0', 1: 'D1', 2: 'D2', 3: 'D3', 4: 'D4', 5: 'P0', 6: 'P1', 7: 'P2', 8: 'P3', 9: 'P4', 10: 'HR', 11: 'HY', 12: 'HG', 13: 'HW', 14: 'HB', 15: 'H1', 16: 'H2', 17: 'H3', 18: 'H4', 19: 'H5', 20: 'N'}
def generate_action_plots(action_matrix, process_id):
    action_matrix = action_matrix / (action_matrix.sum(axis=1, keepdims=True)+1e-10)
    hint_rows = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    play_cols = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    hint_play_action_matrix = action_matrix[jnp.array(hint_rows), :][:, jnp.array(play_cols)]
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(hint_play_action_matrix, cmap='viridis', vmin=0, vmax=1)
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

def evaluate_belief_models(bm_train_state, agent_params, conv_idx, config):
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    verifier, _ = get_verifier(config)
    env = BaseConventionRewardWrapper(env=env, verifier=verifier, r_mix=None)
    env = LogWrapper(env)
    agent = Agent(config, env)

    def rollout(belief_model_params, agent_params):
        
        rng = jax.random.PRNGKey(42)
        rng, _rng = jax.random.split(rng)
        rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
        obs_EO_, env_state_E_ = jax.vmap(env.reset)(rng_E_)
        hidden_state_LBW_ = agent.initialize_hidden_state(config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"])
        bm_hidden_state_LBW_ = LSTMEncoder.initialize_hidden_state(
            config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
        )

        def _env_step(carry, unused):
            rng, done_B, env_state_E_, obs_EO_, hidden_state_LBW_, bm_hidden_state_LBW_ = carry
            avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state.env_state)
            # `get_available_actions(agents, state, avail_actions, mask_type, ...)` expects `agents`
            # as the *first positional* arg. Since `vmap` will pass `(state, avail_actions)`
            # positionally, we must bind `agents` positionally too (not as a keyword), otherwise
            # `state` gets routed into the `agents` slot and Python raises:
            # "got multiple values for argument 'agents'".
            get_available_actions_fn = partial(
                verifier.get_available_actions,
                env.agents,
                masks=config["CONV_PI_INJECTION"],
            )
            avail_actions_EA_ = jax.vmap(get_available_actions_fn, (0, 0))(
                env_state_E_.env_state.env_state, avail_actions_EA_
            )

            avail_actions_BA = jax.lax.stop_gradient(
                batchify(avail_actions_EA_, env.agents, config["NUM_ACTORS"])
            )
            # Batchify observations from E×P dict to B×O array.
            obs_BO = batchify(obs_EO_, env.agents, config["NUM_ACTORS"])
            
            # Reshape hidden states from (L, B, W) to (B, L, 1, W) for actor-critic input
            # transpose(1, 0, 2) converts (L, B, W) -> (B, L, W), then add dimension to get (B, L, 1, W)
            hidden_state_BL1W_ = jax.tree.map(lambda x: x.transpose(1, 0, 2)[:, :, None, :], hidden_state_LBW_)
            _act = partial(agent.act, agent_params)
            rng, _rng = jax.random.split(rng)
            rng_B_ = jax.random.split(_rng, config["NUM_ACTORS"])
        
            next_hidden_state_BL1W_, actions_B = jax.vmap(_act, (0, 0, 0, 0, 0))(obs_BO, done_B, avail_actions_BA, hidden_state_BL1W_, rng_B_)

            # Reshape back from (B, L, 1, W) to (L, B, W)
            next_hidden_state_LBW_ = jax.tree.map(lambda x: x.squeeze(axis=2).transpose(1, 0, 2), next_hidden_state_BL1W_)
            
            next_bm_hidden_state_LBW_, encoded_state_BW = bm_train_state.apply_fn(
                belief_model_params,
                bm_hidden_state_LBW_,
                obs_BO,
                done_B,
                method=BeliefModel.encode,
            )

            # STEP ENV
            rng, _rng = jax.random.split(rng)
            rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
            # Unbatch actions back into env dict form (E×P), then squeeze extra dimension
            env_act_E1_ = unbatchify(actions_B, env.agents, config["NUM_ENVS"], env.num_agents)
            env_act_E_ = jax.tree.map(lambda x: x.squeeze(), env_act_E1_)
            # Step all environments in parallel.
            next_obs_EO_, next_env_state_E_, reward_E_, next_done_E_, info_EP_ = jax.vmap(
                env.step, in_axes=(0, 0, 0)
            )(rng_E_, env_state_E_, env_act_E_)
            # Batchify rewards and dones.
            reward_B = batchify(reward_E_, env.agents, config["NUM_ACTORS"]).squeeze()
            next_done_B = batchify(next_done_E_, env.agents, config["NUM_ACTORS"]).squeeze()
            # Re-shape info dict to B dimension.
            # Preserve verifier axis `J` inside `all_info` (shape (E,P,J) -> (B,J)).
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


            next_obs_BO = batchify(next_obs_EO_, env.agents, config["NUM_ACTORS"])
            # sample hand of new state
            _, next_encoded_state_BW = bm_train_state.apply_fn(
                belief_model_params,
                next_bm_hidden_state_LBW_,
                next_obs_BO,
                next_done_B,
                method=BeliefModel.encode,
            )

            # Convert cur_player_idx (one-hot) to index array, same as in train.py
            # acting_player_idx_E = jax.vmap(
            #     lambda x: jnp.nonzero(x, size=1)[0][0]
            # )(env_state_E_.env_state.env_state.cur_player_idx)
            belief_player_idx_E = jax.vmap(
                lambda x: jnp.nonzero(x, size=1)[0][0]
            )(next_env_state_E_.env_state.env_state.cur_player_idx)
            
            # Create a TrainState with the correct params for this batch (belief_model_params from vmap)            
            temp_bm_train_state = bm_train_state.replace(params=belief_model_params)
            
            fict_env_state_E_, bm_metrics_E_ = sample_hand_from_belief_learned(
                temp_bm_train_state,
                rng,
                next_env_state_E_.env_state.env_state,
                next_encoded_state_BW,
                next_obs_BO,
                belief_player_idx_E,
            )

            # J = num_verifiers
            # `convention_action_taken` expects a *single* env state and an action array of
            # shape (num_agents,). Here we have a batch of E states, so vmap it and reshape
            # the actions from B (E * num_agents) back to (E, num_agents).
            actions_EP = jnp.stack([env_act_E_[agent] for agent in env.agents], axis=1)
            fict_player_hands_EPHCR = fict_env_state_E_.player_hands
            # move all hands one step back, so that the receiving player is the belief player
            player_hands_EPHCR = env_state_E_.env_state.env_state.player_hands
            re_sampled_player_hands_EPHCR = player_hands_EPHCR.at[:, belief_player_idx_E].set(fict_player_hands_EPHCR.at[:, belief_player_idx_E].get())
            resampled_env_state_E_ = env_state_E_.env_state.env_state.replace(player_hands=re_sampled_player_hands_EPHCR) # replace the receiving player's hand with the resampled hand

            p0_convention_action_taken_EJ = jax.vmap(verifier.convention_action_taken, in_axes=(0, 0))(
                env_state_E_.env_state.env_state, actions_EP
            )
            # p1_hand_sampled_correctly_EJ = jax.vmap(verifier.check_own_hand_sampled_correctly)(fict_env_state_E_)
            
            p1_hand_sampled_correctly_EJ = jax.vmap(verifier.check_convention_applies_all)(resampled_env_state_E_)
            
            if conv_idx > -1:
                p0_convention_action_taken_E = p0_convention_action_taken_EJ.at[:, conv_idx].get()
                p1_hand_sampled_correctly_E = p1_hand_sampled_correctly_EJ.at[:, conv_idx].get()
            else:
                p0_convention_action_taken_E = p0_convention_action_taken_EJ.any(axis=1)
                p1_hand_sampled_correctly_E = p1_hand_sampled_correctly_EJ.any(axis=1)

            correct = (p1_hand_sampled_correctly_E * p0_convention_action_taken_E).sum()
            taken = p0_convention_action_taken_E.sum()

            return (rng, next_done_B, next_env_state_E_, next_obs_EO_, next_hidden_state_LBW_, next_bm_hidden_state_LBW_), (correct, taken, p0_convention_action_taken_E.mean())

        init_carry = (rng, jnp.zeros((config["NUM_ACTORS"],), dtype=jnp.bool_), env_state_E_, obs_EO_, hidden_state_LBW_, bm_hidden_state_LBW_)
        _, (correct, taken, conv_played) = jax.lax.scan(_env_step, init_carry, length=240)

        total_correct = correct.sum()
        total_taken = taken.sum()
        final_bm_acc = jnp.where(total_taken > 0, total_correct / total_taken, 0.0)
        final_conv_played_mean = conv_played.mean()
        return final_bm_acc, final_conv_played_mean

    @jax.jit
    def evaluate_belief_models_batch(belief_model_params, agent_params):
        return jax.vmap(rollout, (0, 0))(belief_model_params, agent_params)

    bm_eval_results = evaluate_belief_models_batch(bm_train_state.params, agent_params)

    return bm_eval_results

def log_convention_metrics(info_dict_TB, process_id, conventions):
    def _log_convention_metrics(info_dict_TB, convention):
        applies = info_dict_TB["convention_applies"].astype(jnp.bool_)
        action_taken = info_dict_TB["convention_action_taken"].astype(jnp.bool_)
        followed_rate = info_dict_TB["convention_played"].astype(jnp.float32).mean()
        violated_rate = info_dict_TB["convention_broken"].astype(jnp.float32).mean()
        not_followed_rate = jnp.logical_and(
            applies,
            jnp.logical_not(action_taken),
        ).astype(jnp.float32).mean()
        wandb.log(
            {
                f"conventions/{convention}/{process_id}/followed_rate": followed_rate,
                f"conventions/{convention}/{process_id}/violated_rate": violated_rate,
                f"conventions/{convention}/{process_id}/not_followed_rate": not_followed_rate,
            }
        )

    # J = NUM_VERIFIERS
    all_info_TBJ = info_dict_TB["all_info"]
    for i, convention in enumerate(conventions): 
        _all_info_TB = jax.tree_util.tree_map(lambda x: x.take(i, axis=-1), all_info_TBJ) # take the i-th verifier's info
        _log_convention_metrics(_all_info_TB, convention)

    _log_convention_metrics(info_dict_TB, "All")

def _controller_method_name(method_code):
    method_names = ("fixed_lambda", "rcpo", "pi", "pid")
    return method_names[int(np.asarray(method_code))]


def log_global_metrics(metric, update_steps, env_reward, conv_reward, process_id):
    metric['loss'] = {f"{process_id}/{key}": metric["loss"][key] for key in metric["loss"]}
    if "episode_return_mean" in metric:
        episode_metric = {
            f"{process_id}/episode_return_mean": metric["episode_return_mean"],
            f"{process_id}/episodes_completed": metric["episodes_completed"],
        }
    else:
        episode_metric = {
            f"{process_id}/EP Returns": metric["returned_episode_returns"],
        }
    resolved_convention_metric_keys = {
        "constraint_followed_rate": "followed_rate",
        "constraint_explicit_violation_rate": "violated_rate",
        "constraint_not_followed_rate": "not_followed_rate",
    }
    resolved_convention_metric = {
        f"{process_id}/conventions/{target_key}": metric[source_key]
        for source_key, target_key in resolved_convention_metric_keys.items()
        if source_key in metric
    }
    constraint_metric_keys = {
        "constraint_T",
        "constraint_O",
        "constraint_V",
        "constraint_opportunity_rate",
        "constraint_explicit_violation_rate",
        "constraint_followed_rate",
        "constraint_not_followed_rate",
        "constraint_global_rate",
        "constraint_conditional_rate",
        "constraint_balanced_max",
        "constraint_selected_objective",
        "constraint_objective_error",
    }
    controller_metric_keys = {
        "lambda_before_update",
        "lambda_raw_after_update",
        "lambda_clamped_after_update",
        "rcpo_lr",
        "pid_integral",
        "pid_derivative",
        "has_prev_j",
        "previous_selected_objective",
    }
    constraint_metric = {
        f"{process_id}/{key}": value
        for key, value in metric.items()
        if key in constraint_metric_keys or key == "adaptive_lambda" or key in controller_metric_keys
    }
    if "controller_method_code" in metric:
        constraint_metric[f"{process_id}/controller_method"] = _controller_method_name(
            metric["controller_method_code"]
        )
    dict_to_log = {
        f"UpdateStep": update_steps,
        f"{process_id}/Env Reward": env_reward,
        f"{process_id}/Convention Reward": conv_reward,
        **episode_metric,
        **metric["loss"],
        **resolved_convention_metric,
        **constraint_metric,
    }
    wandb.log(dict_to_log)
