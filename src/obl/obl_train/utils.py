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
from conventions.unit import UnitConventionRewardWrapper, UnitConventionVerifier, encode_convention, decode_convention
from flax import struct
from networks import LSTMEncoder, BeliefModel, sample_hand_from_belief_learned
from wrappers import ConvLogWrapper
from functools import partial
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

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

        # Upload this to wandb as an artifact
        artifact = wandb.Artifact(f"{wandb_run_name}-checkpoint", type="checkpoint")
        artifact.add_file(file_path)
        wandb.log_artifact(artifact, aliases = ["latest"])

    _do_save(params)

    # save config
    config_path = os.path.join(save_dir, "config.yaml")
    OmegaConf.save(config, config_path)
    print("Config saved to: ", config_path)

def get_cross_play_scores(rng, all_agents_params, convention, config, joint_policy_batch_size=1):
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    env = UnitConventionRewardWrapper(env, [0.0, 0.0, 0.0], conv_aware_obs=config["CONV_AWARE_OBS"], include_discard=config["INCLUDE_DISCARD"]) # don't shape, just get stats
    verifier = UnitConventionVerifier
    play_action_range = jnp.arange(env.hand_size, 2 * env.hand_size)

    n = len(all_agents_params)
    sp_joint_policy_index_tuples = [tuple([i for _ in range(env.num_agents)]) for i in range(n)]
    xp_joint_policy_index_tuples = list(itertools.permutations(range(n), env.num_agents))
    joint_policy_index_tuples = sp_joint_policy_index_tuples + xp_joint_policy_index_tuples

    num_rollouts = 5000
    rng, _rng = jax.random.split(rng)
    rngs = jax.random.split(_rng, len(joint_policy_index_tuples) * num_rollouts)
    rngs = rngs.reshape((len(joint_policy_index_tuples), num_rollouts, 2))

    agent = Agent(config, env)

    def play_game(rng, agents_params):
        rng, _rng = jax.random.split(rng)
        obs_O_, env_state = env.reset(_rng, convention)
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

        def get_p2_conv_action_idx(convention):
            # convention[2]==0 : play, [2]==1 : discard
            is_play = (convention[2] == 0)
            return convention[3] + jax.lax.select(is_play, 5, 0)

        p2_conv_action_idx = get_p2_conv_action_idx(convention)

        def cond_fn(val):
            ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, rng, done, env_state, obs_O_, hidden_states_L1W_, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, prev_action, action_matrix = val
            return jnp.logical_not(done)

        def body_fn(val):
            ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, rng, done, env_state, obs_O_, hidden_states_L1W_, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, prev_action, action_matrix = val
            avail_actions_A_ = env.get_legal_moves(env_state.env_state)
            def _unset_conv_action(avail_actions_A):
                new_avail_actions_A = {}
                for agent in env.agents:
                    new_avail_actions_A[agent] = avail_actions_A[agent].at[verifier.get_hint_action_idx(convention)].set(False)
                return new_avail_actions_A

            def _set_hint_action_only_if_conv_applies(avail_actions_A):                    
                new_avail_actions_A = {}
                for agent in env.agents:
                    new_avail_actions_A[agent] = jnp.zeros_like(avail_actions_A[agent], dtype=jnp.float32) # set all actions to False
                    new_avail_actions_A[agent] = new_avail_actions_A[agent].at[verifier.get_hint_action_idx(convention)].set(True)

                return new_avail_actions_A

            def _action_selection(convention_applies, avail_actions_A, avail_actions_B):
                new_avail_actions_A = {}
                for agent in env.agents:
                    new_avail_actions_A[agent] = jnp.where(convention_applies, avail_actions_A[agent], avail_actions_B[agent])
                return new_avail_actions_A

            convention_applies = verifier.check_convention_applies(env_state.env_state, convention)
            
            if "IF" in config["CONV_PI_INJECTION"]:
                avail_actions_A_ = _action_selection(convention_applies, avail_actions_A_, _unset_conv_action(avail_actions_A_))

            if "FI" in config["CONV_PI_INJECTION"]:
                avail_actions_A_ = _action_selection(convention_applies, _set_hint_action_only_if_conv_applies(avail_actions_A_), avail_actions_A_)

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

                is_conv_action_taken = jnp.equal(actions[agent_id], p2_conv_action_idx)
                cum_conv_slot_action_taken += is_conv_action_taken
                # Only count for the acting player (i == cur_player_idx) to match cum_convention_action_taken counting
                is_acting_player = jnp.equal(i, jnp.nonzero(env_state.env_state.cur_player_idx, size=1)[0][0])
                cum_conv_slot_rank_known += is_conv_action_taken * is_acting_player * (1 - color_known) * rank_known
                cum_conv_slot_color_known += is_conv_action_taken * is_acting_player * color_known * (1 - rank_known)
                cum_conv_slot_both_known += is_conv_action_taken * is_acting_player * color_known * rank_known
                cum_conv_slot_neither_known += is_conv_action_taken * is_acting_player * (1 - color_known) * (1 - rank_known)
            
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

    return sp_scores, xp_scores, (sp_percent_neither_known, sp_percent_color_known, sp_percent_rank_known, sp_percent_both_known, sp_percent_conv_slot_neither_known, sp_percent_conv_slot_color_known, sp_percent_conv_slot_rank_known, sp_percent_conv_slot_both_known), (xp_percent_neither_known, xp_percent_color_known, xp_percent_rank_known, xp_percent_both_known, xp_percent_conv_slot_rank_known, xp_percent_conv_slot_color_known, xp_percent_conv_slot_both_known, xp_percent_conv_slot_neither_known), sp_action_matrices, xp_action_matrices, (sp_percent_convention_applies, sp_percent_convention_played, sp_percent_convention_broken, sp_cum_convention_action_taken), (xp_percent_convention_applies, xp_percent_convention_played, xp_percent_convention_broken, xp_cum_convention_action_taken)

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
    
    # # Save figure if path is given
    # if save_path is not None:
    #     save_path = os.path.join(save_path, "XP_Matrix")
    #     plt.savefig(save_path, dpi=300, bbox_inches="tight")
    #     print(f"Figure saved to {save_path}")
    
    # plt.show()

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

def evaluate_belief_models(bm_train_state, agent_params, convention, config):
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    env = UnitConventionRewardWrapper(env, [0.0, 0.0, 0.0], conv_aware_obs=config["CONV_AWARE_OBS"], include_discard=config["INCLUDE_DISCARD"]) # don't shape, just get stats
    verifier = UnitConventionVerifier

    env = ConvLogWrapper(env)
    agent = Agent(config, env)

    convention_E = jnp.repeat(convention[jnp.newaxis, :], config["NUM_ENVS"], axis=0)

    def rollout(belief_model_params, agent_params):
        
        rng = jax.random.PRNGKey(42)
        rng, _rng = jax.random.split(rng)
        rng_E_ = jax.random.split(_rng, config["NUM_ENVS"])
        obs_EO_, env_state_E_ = jax.vmap(env.reset, in_axes=(0,0))(rng_E_, convention_E)
        hidden_state_LBW_ = agent.initialize_hidden_state(config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"])
        bm_hidden_state_LBW_ = LSTMEncoder.initialize_hidden_state(
            config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
        )

        def _env_step(carry, unused):
            rng, done_B, env_state_E_, obs_EO_, hidden_state_LBW_, bm_hidden_state_LBW_ = carry
            avail_actions_EA_ = jax.vmap(env.get_legal_moves)(env_state_E_.env_state.env_state)
            def _unset_conv_action(avail_actions_A, convention: jnp.ndarray):
                hint_action_idx = verifier.get_hint_action_idx(convention)
                new_avail_actions_A = {}
                for agent in env.agents:
                    new_avail_actions_A[agent] = avail_actions_A[agent].at[hint_action_idx].set(False)
                return new_avail_actions_A

            def _set_hint_action_only_if_conv_applies(avail_actions_A, convention: jnp.ndarray):                    
                hint_action_idx = verifier.get_hint_action_idx(convention)
                new_avail_actions_A = {}
                for agent in env.agents:
                    new_avail_actions_A[agent] = jnp.zeros_like(avail_actions_A[agent], dtype=jnp.float32) # set all actions to False
                    new_avail_actions_A[agent] = new_avail_actions_A[agent].at[hint_action_idx].set(True)

                return new_avail_actions_A

            def _action_selection(convention_applies_E, A_actions_EA, B_actions_EA):
                new_avail_actions_EA = {}
                for agent in env.agents:
                    new_avail_actions_EA[agent] = jnp.where(convention_applies_E, A_actions_EA[agent], B_actions_EA[agent])
                return new_avail_actions_EA
                
            convention_applies_E = jax.vmap(verifier.check_convention_applies, (0,0))(env_state_E_.env_state.env_state, convention_E)
            unset_conv_actions_EA_ = jax.vmap(_unset_conv_action, (0,0))(avail_actions_EA_, convention_E)
            set_hint_action_only_if_conv_applies_EA_ = jax.vmap(_set_hint_action_only_if_conv_applies, (0,0))(avail_actions_EA_, convention_E)
            
            if "IF" in config["CONV_PI_INJECTION"]:
                avail_actions_EA_ = _action_selection(convention_applies_E, avail_actions_EA_, unset_conv_actions_EA_)
                
            if "FI" in config["CONV_PI_INJECTION"]:
                avail_actions_EA_ = _action_selection(convention_applies_E, set_hint_action_only_if_conv_applies_EA_, avail_actions_EA_)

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
            info_B_ = jax.tree.map(lambda x: x.swapaxes(0, 1).reshape((config["NUM_ACTORS"])), info_EP_)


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
            acting_player_idx_E = jax.vmap(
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
                acting_player_idx_E,
            )

            # convention_played has shape (E, P) - get first player's value (all players have same value)
            p0_convention_played_E = info_EP_["convention_played"][:, 0]  # Shape: (E,)
            p1_sampled_correctly_E = jax.vmap(verifier.check_own_hand_sampled_correctly, (0,0))(fict_env_state_E_, convention_E).squeeze()


            # Compute mean only where convention played, handle empty case
            num_applies = p0_convention_played_E.sum()
            bm_acc = jnp.where(
                num_applies > 0,
                (p1_sampled_correctly_E * p0_convention_played_E).sum() / num_applies,
                1.0, # if no convention played, assume 100% accuracy
            )

            return (rng, next_done_B, next_env_state_E_, next_obs_EO_, next_hidden_state_LBW_, next_bm_hidden_state_LBW_), (bm_acc, p0_convention_played_E.mean())

        init_carry = (rng, jnp.zeros((config["NUM_ACTORS"],), dtype=jnp.bool_), env_state_E_, obs_EO_, hidden_state_LBW_, bm_hidden_state_LBW_)
        _, (bm_acc, conv_played) = jax.lax.scan(_env_step, init_carry, length=240)

        final_bm_acc = bm_acc.mean()
        final_conv_played_mean = conv_played.mean()
        return final_bm_acc, final_conv_played_mean

    @jax.jit
    def evaluate_belief_models_batch(belief_model_params, agent_params):
        return jax.vmap(rollout, (0, 0))(belief_model_params, agent_params)

    bm_eval_results = evaluate_belief_models_batch(bm_train_state.params, agent_params)

    return bm_eval_results

def get_convention_metrics(info_dict_TB, convention_B4, convention4):
    """
    info_dict_TB: pytree; leaves shaped (T, B, ...)
    convention_B4: (B, 4)
    convention4: (4,)
    """
    # Row-wise match on the 4-vector convention.
    mask_B = jnp.all(convention_B4 == convention4[None, :], axis=-1)  # (B,)
    idxs = jnp.where(mask_B)[0]  # (n,)

    # Slice B-axis (axis=1) for every logged field.
    info_sel = jax.tree_util.tree_map(lambda x: jnp.take(x, idxs, axis=1), info_dict_TB)

    convention_mask = info_sel["convention_action_taken"]  # (T, n)
    denom = convention_mask.sum() + 1e-8

    break_rate = (info_sel["convention_broken"] * convention_mask).sum() / denom
    play_rate = (info_sel["convention_played"] * convention_mask).sum() / denom
    applies_rate = info_sel["convention_applies"].mean()
    action_taken_rate = info_sel["convention_action_taken"].mean()
    return break_rate, play_rate, applies_rate, action_taken_rate

def log_global_metrics(metric, update_steps, env_reward, conv_reward, process_id):
    metric['loss'] = {f"{process_id}/{key}": metric["loss"][key] for key in metric["loss"]}
    dict_to_log = {
        f"{process_id}/EP Returns": metric["returned_episode_returns"],
        f"UpdateStep": update_steps,
        f"{process_id}/Env Reward": env_reward,
        f"{process_id}/Convention Reward": conv_reward,
        **metric["loss"],
    }
    wandb.log(dict_to_log)

def log_convention_metrics(info_dict_TB, convention_B, conventions_encoded, process_id):

    for convention in conventions_encoded:
        conv_list = decode_convention(convention)
        conv_str_repr = conv_list[0] +  str(conv_list[1]) + conv_list[2] + str(conv_list[3])
        convention_metrics = get_convention_metrics(info_dict_TB, convention_B, convention)
        wandb.log({f"{conv_str_repr}/{process_id}_Break Rate": convention_metrics[0], f"{conv_str_repr}/{process_id}_Play Rate": convention_metrics[1], f"{conv_str_repr}/{process_id}_Applies Rate": convention_metrics[2], f"{conv_str_repr}/{process_id}_Action Taken Rate": convention_metrics[3]})

