from typing import Any, Dict, Union
import os
import inspect
import shutil
import sys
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
from conventions.utils import ProductionHSMRuntime, get_convention_runtime, get_verifier
from jaxmarl.wrappers.baselines import LogWrapper
from llm_hanabi.game_seed import (
    key_from_game_seed,
    keys_from_game_seed_range,
    runtime_key_from_game_seed_key,
)
from obl.obl_train import hsm as production_hsm

_RENDER_WIDTH = 88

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
    production_route = config.get("VERIFIER_TYPE") == "h-group"
    if production_route:
        convention_runtime = get_convention_runtime(config)
        assert isinstance(convention_runtime, ProductionHSMRuntime)
        verifier = None
        env = production_hsm.ProductionHSMIPPOWrapper(
            env,
            implementation=convention_runtime.implementation,
            semantic_profile=convention_runtime.semantic_profile,
        )
    else:
        verifier, _ = get_verifier(config)
        env = BaseConventionRewardWrapper(env=env, verifier=verifier, r_mix=None)
    play_action_range = jnp.arange(env.hand_size, 2 * env.hand_size)
    hsm_diagnostics = bool(config.get("HSM_EVAL_DIAGNOSTICS", False)) and not production_route
    hsm_profile = (
        production_hsm.semantic_profile_from_config(config)
        if hsm_diagnostics
        else None
    )

    n = len(all_agents_params)
    sp_joint_policy_index_tuples = [tuple([i for _ in range(env.num_agents)]) for i in range(n)]
    xp_joint_policy_index_tuples = list(itertools.permutations(range(n), env.num_agents))
    joint_policy_index_tuples = sp_joint_policy_index_tuples + xp_joint_policy_index_tuples

    num_rollouts = int(config.get("EVAL_NUM_GAMES", 5000))
    if config.get("DEBUG_EVAL", False):
        # Small debug run to see progress quickly.
        num_rollouts = int(config.get("DEBUG_EVAL_NUM_ROLLOUTS", 10))
        print(f"[eval][debug] overriding num_rollouts={num_rollouts}", flush=True)
    use_explicit_game_seed = (
        "EVAL_GAME_SEED" in config or "EVAL_GAME_INDEX" in config
    )
    if use_explicit_game_seed:
        game_seed = int(config.get("EVAL_GAME_SEED", 0))
        game_index = int(config.get("EVAL_GAME_INDEX", 0))
        concrete_game_seed = game_seed + game_index
        game_seed_keys = keys_from_game_seed_range(concrete_game_seed, num_rollouts)
        rngs = jnp.broadcast_to(
            game_seed_keys[None, :, :],
            (len(joint_policy_index_tuples), num_rollouts, 2),
        )
    else:
        rng, _rng = jax.random.split(rng)
        rngs = jax.random.split(_rng, len(joint_policy_index_tuples) * num_rollouts)
        rngs = rngs.reshape((len(joint_policy_index_tuples), num_rollouts, 2))

    theme = _console_theme()
    print(theme.style("[eval] Joint policies", "bold", "cyan"), flush=True)
    print(
        f"  {theme.muted('Models:')} {n} | "
        f"{theme.muted('policies:')} {len(joint_policy_index_tuples)} "
        f"(SP {len(sp_joint_policy_index_tuples)}, XP {len(xp_joint_policy_index_tuples)}) "
        f"| {theme.muted('games/policy:')} {num_rollouts}",
        flush=True,
    )
    print(
        f"  {theme.muted('Verifier:')} {config.get('VERIFIER_TYPE')} | "
        f"{theme.muted('conv_idx:')} {_format_conv_idx(conv_idx)}",
        flush=True,
    )
    if use_explicit_game_seed:
        last_game_seed = concrete_game_seed + max(num_rollouts - 1, 0)
        print(
            f"  {theme.muted('Game seeds:')} {concrete_game_seed}..{last_game_seed} "
            f"(base {game_seed}, index {game_index})",
            flush=True,
        )

    agent = Agent(config, env)

    def play_game(rng, agents_params, generation_id):
        game_seed_key = rng
        rng = runtime_key_from_game_seed_key(game_seed_key)
        obs_O_, env_state = env.reset(game_seed_key)
        if hsm_diagnostics:
            hsm_archive = production_hsm.initialize_jaxmarl_evaluation_archive(
                production_hsm.ArchiveReplaySpine(),
                generation_id=generation_id,
                state=env_state.env_state,
            )
            hsm_state = production_hsm.initialize_jaxmarl_evaluation_state(
                hsm_archive
            )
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
            base_val = val[:-1] if hsm_diagnostics else val
            ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, rng, done, env_state, obs_O_, hidden_states_L1W_, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, prev_action, action_matrix = base_val
            return jnp.logical_not(done)

        def body_fn(val):
            base_val = val[:-1] if hsm_diagnostics else val
            ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, rng, done, env_state, obs_O_, hidden_states_L1W_, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, prev_action, action_matrix = base_val
            if hsm_diagnostics:
                hsm_state = val[-1]
            environment_legal_A_ = env.get_legal_moves(env_state.env_state)
            if production_route:
                avail_actions_A_ = environment_legal_A_
            else:
                avail_actions_A_ = verifier.get_available_actions(
                    env.agents,
                    env_state.env_state,
                    environment_legal_A_,
                    config["CONV_PI_INJECTION"],
                )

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

            if hsm_diagnostics:
                authority_agent = env_state.env_state.seat_order[cur_player_idx]
                legal_by_agent = jnp.stack(
                    [environment_legal_A_[agent_id] for agent_id in env.agents]
                )
                selected_action = actions_array[authority_agent].astype(jnp.int8)
                hsm_state = production_hsm.observe_jaxmarl_diagnostic_decision(
                    production_hsm.ArchiveReplaySpine(),
                    hsm_state,
                    authority_legal_mask=legal_by_agent[authority_agent].astype(jnp.bool_),
                    selected_action_id=selected_action,
                    semantic_profile=hsm_profile,
                    workflow="ordinary",
                )

            action_matrix = jax.lax.cond(
                prev_action > -1,
                lambda am: am.at[prev_action, cur_action].add(1),
                lambda am: am,
                action_matrix
            )

            rng, _rng = jax.random.split(rng)
            obs_O_, env_state, reward, dones, info = env.step(_rng, env_state, actions)

            cum_reward += reward["__all__"]
            if production_route:
                action_time = info["hsm_action_time"]
                final_follow = action_time.final_follow[0].astype(jnp.float32)
                final_violation = action_time.final_violation[0].astype(jnp.float32)
                cum_convention_applies += 1.0
                cum_convention_played += final_follow
                cum_convention_broken += final_violation
                cum_convention_action_taken += jnp.logical_or(
                    action_time.final_follow[0],
                    action_time.final_violation[0],
                ).astype(jnp.float32)
            else:
                if conv_idx > -1:
                    info = jax.tree_util.tree_map(
                        lambda x: x[:, conv_idx], info["all_info"]
                    )
                cum_convention_applies += info["convention_applies"].mean()
                cum_convention_played += info["convention_played"].mean()
                cum_convention_broken += info["convention_broken"].mean()
                cum_convention_action_taken += info[
                    "convention_action_taken"
                ].mean()
            done = dones["__all__"]
            ep_step += 1
            next_val = (ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, rng, done, env_state, obs_O_, hidden_states_L1W_, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, cur_action, action_matrix)
            if hsm_diagnostics:
                return (*next_val, hsm_state)
            return next_val

        init_val = (ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, rng, done, env_state, obs_O_, hidden_states_L1W_, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, -1, action_matrix)
        if hsm_diagnostics:
            init_val = (*init_val, hsm_state)
        loop_result = jax.lax.while_loop(cond_fn, body_fn, init_val)
        base_result = loop_result[:-1] if hsm_diagnostics else loop_result
        ep_step, cum_reward, cum_convention_applies, cum_convention_played, cum_convention_broken, cum_convention_action_taken, _, _, _, _, _, num_plays, num_neither_known, num_color_known, num_rank_known, num_both_known, cum_conv_slot_action_taken, cum_conv_slot_neither_known, cum_conv_slot_color_known, cum_conv_slot_rank_known, cum_conv_slot_both_known, _, action_matrix = base_result
        if hsm_diagnostics:
            hsm_state = loop_result[-1]
            production_hsm.log_evaluation_metrics(
                hsm_state.metric_totals,
                workflow="ordinary",
                valid=hsm_state.valid,
            )
    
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

        result = (cum_reward, (percent_neither_known, percent_color_known, percent_rank_known, percent_both_known, percent_conv_slot_neither_known, percent_conv_slot_color_known, percent_conv_slot_rank_known, percent_conv_slot_both_known, action_matrix, percent_convention_applies, percent_convention_played, percent_convention_broken, cum_convention_action_taken))
        if hsm_diagnostics:
            return (*result, hsm_state.valid)
        return result

    def evaluate_joint_policy(rngs, agents_params, generation_ids):
        return jax.vmap(play_game, (0, None, 0))(
            rngs, agents_params, generation_ids
        )

    @jax.jit 
    def evaluate_joint_policies_batch(rngs, joint_policies, generation_ids):
        return jax.vmap(evaluate_joint_policy, (0, 0, 0))(
            rngs, joint_policies, generation_ids
        )

    # --- Batched loop over joint policies ---
    J = rngs.shape[0]
    # Archive Generation identity is lane-scoped, not seed-scoped: joint
    # policies intentionally replay the same Game Seeds in independent lanes.
    generation_ids = jnp.arange(
        1, J * num_rollouts + 1, dtype=jnp.uint32
    ).reshape((J, num_rollouts))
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
    print(f"  {theme.muted('Progress:')}", flush=True)
    for start in range(0, J, joint_policy_batch_size):
        time_before_batch = time.time()
        stop = min(start + joint_policy_batch_size, J)
        rngs_batch = rngs[start:stop]
        generation_ids_batch = generation_ids[start:stop]
        joint_policy_index_tuples_batch = joint_policy_index_tuples[start:stop]
        joint_policies_list_batch = [[all_agents_params[i] for i in index_tuple] for index_tuple in joint_policy_index_tuples_batch]
        joint_policies_batch = jax.tree.map(lambda *xs: jnp.stack(xs), *joint_policies_list_batch)
        batch_result = evaluate_joint_policies_batch(
            rngs_batch, joint_policies_batch, generation_ids_batch
        )
        if hsm_diagnostics:
            cum_reward, metrics_result, hsm_valid = batch_result
            production_hsm.require_valid_evaluation(hsm_valid)
        else:
            cum_reward, metrics_result = batch_result
        (percent_neither_known, percent_color_known, percent_rank_known, percent_both_known, percent_conv_slot_neither_known, percent_conv_slot_color_known, percent_conv_slot_rank_known, percent_conv_slot_both_known, action_matrix, percent_convention_applies, percent_convention_played, percent_convention_broken, cum_convention_action_taken) = metrics_result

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
        elapsed = time_after_batch - time_before_batch
        print(
            "    "
            f"{theme.muted(f'{stop:>2}/{J:<2}')} "
            f"{_format_joint_policy_batch(joint_policy_index_tuples_batch):<24} "
            f"{elapsed:>7.2f}s",
            flush=True,
        )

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
    xp_scores_raw = scores[sp_len:]
    sp_scores = sp_scores_raw.mean(axis=-1)
    xp_scores = xp_scores_raw.mean(axis=-1)
    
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

    result = (
        sp_scores,
        xp_scores,
        (
            sp_percent_neither_known,
            sp_percent_color_known,
            sp_percent_rank_known,
            sp_percent_both_known,
            sp_percent_conv_slot_neither_known,
            sp_percent_conv_slot_color_known,
            sp_percent_conv_slot_rank_known,
            sp_percent_conv_slot_both_known,
        ),
        (
            xp_percent_neither_known,
            xp_percent_color_known,
            xp_percent_rank_known,
            xp_percent_both_known,
            xp_percent_conv_slot_rank_known,
            xp_percent_conv_slot_color_known,
            xp_percent_conv_slot_both_known,
            xp_percent_conv_slot_neither_known,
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
        sp_scores_raw,
    )
    if config.get("EVAL_RETURN_SCORE_RAWS", False):
        return (*result, xp_scores_raw)
    return result


def _format_conv_idx(conv_idx: int) -> str:
    return "all" if int(conv_idx) < 0 else str(conv_idx)


def _format_joint_policy_batch(policy_tuples: list[tuple[int, ...]]) -> str:
    if len(policy_tuples) != 1:
        return f"batch x{len(policy_tuples)}"
    policy_tuple = policy_tuples[0]
    if len(set(policy_tuple)) == 1:
        return f"SP model {policy_tuple[0]}"
    return "XP " + " -> ".join(f"model {index}" for index in policy_tuple)


def render_self_play_game(
    actor_critic_params: Any,
    config: dict[str, Any],
    *,
    checkpoint_path: Any = None,
    model_seed: str | int | None = None,
    print_fn=print,
) -> float:
    """Render one greedy self-play game through the folder-eval path.

    Args:
        actor_critic_params: Parameters for the single selected checkpoint.
        config: Eval config containing the environment and resolved game seed.
        checkpoint_path: Optional checkpoint path shown in the trace header.
        model_seed: Optional model-seed selector shown in the trace header.
        print_fn: Output callable used for tests and console rendering.

    Returns:
        The final unshaped environment score for the rendered game.
    """

    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    production_route = config.get("VERIFIER_TYPE") == "h-group"
    if production_route:
        convention_runtime = get_convention_runtime(config)
        assert isinstance(convention_runtime, ProductionHSMRuntime)
        verifier = None
        env = production_hsm.ProductionHSMIPPOWrapper(
            env,
            implementation=convention_runtime.implementation,
            semantic_profile=convention_runtime.semantic_profile,
        )
    else:
        verifier, _ = get_verifier(config)
        env = BaseConventionRewardWrapper(env=env, verifier=verifier, r_mix=None)
    agent = Agent(config, env)

    resolved_game_seed = int(config["EVAL_GAME_SEED"]) + int(config["EVAL_GAME_INDEX"])
    game_seed_key = key_from_game_seed(resolved_game_seed)
    rng = runtime_key_from_game_seed_key(game_seed_key)
    obs_O_, env_state = env.reset(game_seed_key)
    agents_params = [actor_critic_params for _ in range(env.num_agents)]
    hidden_states_L1W_ = [
        agent.initialize_hidden_state(
            config["RNN"],
            config["NUM_RNN_LAYERS"],
            1,
            config["LAYER_WIDTH"],
        )
        for _ in agents_params
    ]
    done = False
    turn = 0
    cum_reward = 0.0
    theme = _render_theme(config, print_fn)

    print_fn("")
    print_fn(_render_rule(theme, "="))
    print_fn(theme.style("HANABI SELF-PLAY RENDER", "bold", "cyan"))
    print_fn(_render_meta_line("Checkpoint", checkpoint_path if checkpoint_path is not None else "<in-memory>", theme))
    print_fn(_render_meta_line("Model seed", model_seed if model_seed is not None else "<unknown>", theme))
    print_fn(_render_meta_line("Game seed", config["EVAL_GAME_SEED"], theme))
    print_fn(_render_meta_line("Game index", config["EVAL_GAME_INDEX"], theme))
    print_fn(_render_meta_line("Resolved Game Seed", resolved_game_seed, theme))
    print_fn(_render_rule(theme, "="))

    while not done:
        raw_state = env_state.env_state
        actor_seat = _current_seat(raw_state)
        actor_player = _player_index_for_seat(raw_state, actor_seat)

        print_fn("")
        print_fn(_format_turn_header(turn, actor_player, actor_seat, theme))
        for line in _format_board_lines(env, raw_state, theme):
            print_fn(line)
        for line in _format_visible_hand_lines(env, raw_state, theme):
            print_fn(line)

        avail_actions_A_ = env.get_legal_moves(raw_state)
        if not production_route:
            avail_actions_A_ = verifier.get_available_actions(
                env.agents,
                raw_state,
                avail_actions_A_,
                config["CONV_PI_INJECTION"],
            )

        actions = {}
        for i, agent_id in enumerate(env.agents):
            rng, _rng = jax.random.split(rng)
            hidden_states_L1W_[i], action = agent.act(
                agents_params[i],
                obs_O_[agent_id][None],
                jnp.array([done]),
                avail_actions_A_[agent_id][None],
                hidden_states_L1W_[i],
                _rng,
            )
            actions[agent_id] = jnp.asarray(action).reshape(-1)[0]

        acting_agent_id = env.agents[actor_player]
        chosen_action = _to_int(actions[acting_agent_id])
        print_fn(
            f"{theme.label('Action')} "
            f"{format_render_action(env, raw_state, actor_seat, chosen_action, theme=theme)}"
        )

        rng, _rng = jax.random.split(rng)
        obs_O_, env_state, reward, dones, _ = env.step(_rng, env_state, actions)
        step_reward = _to_float(reward["__all__"])
        cum_reward += step_reward
        post_snapshot = _board_snapshot(env_state.env_state)
        print_fn(
            f"{theme.label('Result')} "
            f"{_format_step_result(env, post_snapshot, step_reward, theme)}"
        )

        done = bool(np.asarray(dones["__all__"]))
        turn += 1

    print_fn("")
    print_fn(_render_rule(theme, "="))
    print_fn(f"{theme.label('Final Score')} {theme.score(_format_number(cum_reward))}")
    print_fn(_render_rule(theme, "="))
    return cum_reward


def format_render_action(
    env: Any,
    state: Any,
    actor_seat: int,
    action: int,
    *,
    color: bool = False,
    theme: Any | None = None,
) -> str:
    """Return a plain-English description of one JAXMARL Hanabi action."""

    if theme is None:
        theme = _RenderTheme(enabled=color)
    action = int(action)
    hand_size = int(env.hand_size)
    actor_player = _player_index_for_seat(state, actor_seat)
    actor_label = theme.player(f"Player {actor_player}")
    action_count = int(env.action_space(env.agents[0]).n)

    if action == action_count - 1:
        return f"{actor_label} -> {theme.muted('No-op')}"
    if 0 <= action < hand_size:
        card = np.asarray(state.player_hands)[actor_seat, action]
        return (
            f"{actor_label} -> {theme.discard('Discard')} "
            f"{theme.slot(action)} ({_card_identity(env, card, theme)})"
        )
    if hand_size <= action < 2 * hand_size:
        slot = action - hand_size
        card = np.asarray(state.player_hands)[actor_seat, slot]
        return (
            f"{actor_label} -> {theme.play('Play')} "
            f"{theme.slot(slot)} ({_card_identity(env, card, theme)})"
        )

    color_count = int(env.num_colors)
    rank_count = int(env.num_ranks)
    color_clue_end = 2 * hand_size + (int(env.num_agents) - 1) * color_count
    rank_clue_end = color_clue_end + (int(env.num_agents) - 1) * rank_count
    if 2 * hand_size <= action < color_clue_end:
        clue_index = action - 2 * hand_size
        color = clue_index % color_count
        return f"{actor_label} -> {theme.value('Hint')} {_color_name(env, color, theme)}"
    if color_clue_end <= action < rank_clue_end:
        clue_index = action - color_clue_end
        rank = clue_index % rank_count
        return f"{actor_label} -> {theme.value('Hint')} {theme.rank(rank + 1)}"

    return f"{actor_label} -> {theme.muted(f'Unknown action {action}')}"


def _format_board_lines(env: Any, state: Any, theme: Any) -> list[str]:
    snapshot = _board_snapshot(state)
    score = snapshot["score"]
    clues = snapshot["clues"]
    lives = snapshot["lives"]
    deck = snapshot["deck"]
    max_clues = int(env.max_info_tokens)
    max_lives = int(env.max_life_tokens)
    return [
        (
            f"{theme.label('Board')} "
            f"score {theme.score(f'{score}/25')}, "
            f"clues {theme.value(f'{clues}/{max_clues}')}, "
            f"lives {theme.value(f'{lives}/{max_lives}')}, "
            f"deck {theme.deck(str(deck))}"
        ),
        f"{theme.label('Fireworks')} {_format_fireworks(env, state, theme)}",
        f"{theme.label('Discards')} {_format_discards(env, state, theme)}",
    ]


def _format_visible_hand_lines(env: Any, state: Any, theme: Any) -> list[str]:
    lines = []
    hands = np.asarray(state.player_hands)
    current_seat = _current_seat(state)
    for seat in range(int(env.num_agents)):
        player = _player_index_for_seat(state, seat)
        suffix = f" {theme.play('<- current player')}" if seat == current_seat else ""
        lines.append(f"{theme.player(f'Player {player}')} seat {seat}{suffix}")
        for slot in range(int(env.hand_size)):
            card = hands[seat, slot]
            lines.append(f"  {_format_hand_card_line(env, state, seat, slot, card, theme)}")
    return lines


def _format_hand_card_line(
    env: Any,
    state: Any,
    seat: int,
    slot: int,
    card: Any,
    theme: Any,
) -> str:
    return (
        f"{theme.slot(slot)} "
        f"{_card_identity(env, card, theme)} "
        f"|| {_format_card_knowledge(env, state, seat, slot, theme)}"
    )


def _format_card_knowledge(env: Any, state: Any, seat: int, slot: int, theme: Any) -> str:
    colors_revealed = np.asarray(state.colors_revealed)[seat, slot]
    ranks_revealed = np.asarray(state.ranks_revealed)[seat, slot]
    knowledge = np.asarray(state.card_knowledge)[seat, slot].reshape(
        int(env.num_colors),
        int(env.num_ranks),
    )

    color_hint = theme.muted("X")
    if colors_revealed.any():
        color_hint = _color_symbol(env, int(np.argmax(colors_revealed)), theme)
    rank_hint = theme.muted("X")
    if ranks_revealed.any():
        rank_hint = theme.rank(int(np.argmax(ranks_revealed)) + 1)

    if not knowledge.any():
        possible = ""
    elif int(knowledge.sum()) == 1:
        possible = _card_identity(env, knowledge, theme)
    else:
        possible_colors = "".join(
            _color_symbol(env, color, theme)
            for color in range(int(env.num_colors))
            if knowledge[color].any()
        )
        possible_ranks = "".join(
            theme.rank(rank + 1)
            for rank in range(int(env.num_ranks))
            if knowledge[:, rank].any()
        )
        possible = f"{possible_colors}{possible_ranks}"

    return f"{color_hint}{rank_hint}|{possible}"


def _format_fireworks(env: Any, state: Any, theme: Any) -> str:
    fireworks = np.asarray(state.fireworks)
    stacks = [
        _style_card_text(
            env,
            color,
            f"{_color_symbol(env, color)}{int(fireworks[color].sum())}",
            theme,
        )
        for color in range(int(env.num_colors))
    ]
    return " ".join(stacks)


def _format_discards(env: Any, state: Any, theme: Any) -> str:
    discard_count = _to_int(state.num_cards_discarded)
    if discard_count == 0:
        return theme.muted("none")
    cards = [
        _card_identity(env, card, theme)
        for card in np.asarray(state.discard_pile)[:discard_count]
        if np.asarray(card).any()
    ]
    return " ".join(cards) if cards else theme.muted("none")


def _format_step_result(
    env: Any,
    post_snapshot: dict[str, int],
    reward: float,
    theme: Any,
) -> str:
    score = post_snapshot["score"]
    clues = post_snapshot["clues"]
    lives = post_snapshot["lives"]
    deck = post_snapshot["deck"]
    max_clues = int(env.max_info_tokens)
    max_lives = int(env.max_life_tokens)
    return (
        f"reward {theme.reward(_format_signed_number(reward), reward)}, "
        f"score {theme.score(f'{score}/25')}, "
        f"clues {theme.value(f'{clues}/{max_clues}')}, "
        f"lives {theme.value(f'{lives}/{max_lives}')}, "
        f"deck {theme.deck(str(deck))}"
    )


def _board_snapshot(state: Any) -> dict[str, int]:
    return {
        "score": _to_int(state.score),
        "clues": _to_int(np.asarray(state.info_tokens).sum()),
        "lives": _to_int(np.asarray(state.life_tokens).sum()),
        "deck": _to_int(np.asarray(state.deck).sum()),
    }


def _card_identity(env: Any, card: Any, theme: Any | None = None) -> str:
    if theme is None:
        theme = _RenderTheme(enabled=False)
    card_array = np.asarray(card)
    if not card_array.any():
        return theme.muted("empty")
    flat_index = int(np.argmax(card_array))
    color, rank = np.unravel_index(flat_index, card_array.shape)
    return _style_card_text(
        env,
        int(color),
        f"{_color_symbol(env, int(color))}{int(rank) + 1}",
        theme,
    )


def _target_player_for_relative_seat(state: Any, actor_seat: int, relative_target: int) -> int:
    target_seat = (int(actor_seat) + int(relative_target) + 1) % len(np.asarray(state.seat_order))
    return _player_index_for_seat(state, target_seat)


def _player_index_for_seat(state: Any, seat: int) -> int:
    return int(np.asarray(state.seat_order)[int(seat)])


def _current_seat(state: Any) -> int:
    return int(np.nonzero(np.asarray(state.cur_player_idx))[0][0])


def _color_symbol(env: Any, color: int, theme: Any | None = None) -> str:
    color_map = getattr(env, "color_map", None)
    if color_map is None:
        symbol = str(color)
    else:
        symbol = str(color_map[int(color)])
    if theme is None:
        return symbol
    return _style_card_text(env, int(color), symbol, theme)


def _color_name(env: Any, color: int, theme: Any | None = None) -> str:
    names = {
        "R": "red",
        "Y": "yellow",
        "G": "green",
        "W": "white",
        "B": "blue",
    }
    symbol = _color_symbol(env, color, None)
    name = names.get(symbol, symbol)
    if theme is None:
        return name
    return _style_card_text(env, int(color), name, theme)


def _format_delta(before: int, after: int, theme: Any, *, neutral: bool = False) -> str:
    diff = after - before
    text = f"{diff:+d} ({before} -> {after})"
    if neutral:
        return theme.value(text)
    if diff > 0:
        return theme.good(text)
    if diff < 0:
        return theme.bad(text)
    return theme.muted(text)


def _format_signed_number(value: float) -> str:
    formatted = _format_number(abs(value))
    sign = "+" if value >= 0 else "-"
    return f"{sign}{formatted}"


def _format_number(value: float) -> str:
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _to_int(value: Any) -> int:
    return int(np.asarray(value).reshape(-1)[0])


def _to_float(value: Any) -> float:
    return float(np.asarray(value).reshape(-1)[0])


class _RenderTheme:
    codes = {
        "reset": "\033[0m",
        "bold": "\033[1m",
        "dim": "\033[2m",
        "red": "\033[31m",
        "green": "\033[32m",
        "yellow": "\033[33m",
        "blue": "\033[34m",
        "magenta": "\033[35m",
        "cyan": "\033[36m",
        "white": "\033[37m",
        "bright_white": "\033[97m",
    }

    card_codes = {
        "R": ("red", "bold"),
        "Y": ("yellow", "bold"),
        "G": ("green", "bold"),
        "W": ("bright_white", "bold"),
        "B": ("blue", "bold"),
    }

    def __init__(self, *, enabled: bool) -> None:
        self.enabled = enabled

    def style(self, text: Any, *styles: str) -> str:
        text = str(text)
        if not self.enabled or not styles:
            return text
        prefix = "".join(self.codes[style] for style in styles if style in self.codes)
        return f"{prefix}{text}{self.codes['reset']}" if prefix else text

    def label(self, text: Any) -> str:
        return self.style(f"{text}:", "bold", "cyan")

    def muted(self, text: Any) -> str:
        return self.style(text, "dim")

    def value(self, text: Any) -> str:
        return self.style(text, "bright_white")

    def player(self, text: Any) -> str:
        return self.style(text, "bold", "magenta")

    def slot(self, value: Any) -> str:
        return self.style(value, "bold", "white")

    def rank(self, value: Any) -> str:
        return self.style(value, "bold", "white")

    def score(self, value: Any) -> str:
        return self.style(value, "bold", "green")

    def deck(self, value: Any) -> str:
        return self.style(value, "bold", "blue")

    def play(self, value: Any) -> str:
        return self.style(value, "bold", "green")

    def discard(self, value: Any) -> str:
        return self.style(value, "bold", "yellow")

    def reward(self, value: Any, raw_value: float) -> str:
        if raw_value > 0:
            return self.good(value)
        if raw_value < 0:
            return self.bad(value)
        return self.muted(value)

    def good(self, value: Any) -> str:
        return self.style(value, "bold", "green")

    def bad(self, value: Any) -> str:
        return self.style(value, "bold", "red")


def _render_theme(config: dict[str, Any], print_fn: Any) -> _RenderTheme:
    forced = config.get("RENDER_COLOR")
    if forced is not None:
        return _RenderTheme(enabled=bool(forced))
    if os.environ.get("NO_COLOR"):
        return _RenderTheme(enabled=False)
    if os.environ.get("FORCE_COLOR"):
        return _RenderTheme(enabled=True)
    if print_fn is not print:
        return _RenderTheme(enabled=False)
    return _RenderTheme(enabled=sys.stdout.isatty())


def _console_theme() -> _RenderTheme:
    if os.environ.get("NO_COLOR"):
        return _RenderTheme(enabled=False)
    if os.environ.get("FORCE_COLOR"):
        return _RenderTheme(enabled=True)
    return _RenderTheme(enabled=sys.stdout.isatty())


def _render_rule(theme: _RenderTheme, char: str = "-") -> str:
    return theme.muted(char * _RENDER_WIDTH)


def _render_meta_line(label: str, value: Any, theme: _RenderTheme) -> str:
    return f"{theme.muted(label + ':'):<20} {theme.value(value)}"


def _format_turn_header(
    turn: int,
    actor_player: int,
    actor_seat: int,
    theme: _RenderTheme,
) -> str:
    title = f"TURN {turn}"
    return f"{_render_rule(theme)}\n{theme.style(title, 'bold')}"


def _token_bar(value: int, maximum: int, theme: _RenderTheme, color: str) -> str:
    filled = "|" * max(0, min(value, maximum))
    empty = "." * max(0, maximum - value)
    return (
        "["
        f"{theme.style(filled, 'bold', color)}"
        f"{theme.muted(empty)}"
        "]"
    )


def _style_card_text(env: Any, color: int, text: Any, theme: _RenderTheme) -> str:
    symbol = _color_symbol(env, color, None)
    return theme.style(text, *theme.card_codes.get(symbol, ("bright_white",)))

def play_game_render(rng, agents_params, config):
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    agent = Agent(config, env)
    game_seed_key = rng
    rng = runtime_key_from_game_seed_key(game_seed_key)
    obs_O_, env_state = env.reset(game_seed_key)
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
        reset_seed_key = rng
        rng = runtime_key_from_game_seed_key(reset_seed_key)
        rng_E_ = jax.random.split(reset_seed_key, config["NUM_ENVS"])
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
