# -*- coding: utf-8 -*-
"""Shared Hanabi helpers extracted to break circular‑imports.

Any function used by BOTH run_game.py and parallel_runner.py should live here.
"""

from __future__ import annotations

import argparse
import datetime
import logging
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl import make
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from llm_hanabi.agent import AgentFactory
from llm_hanabi.agent.agent import Agent
from llm_hanabi.game_seed import runtime_key_from_game_seed_key
from llm_hanabi.persistence import GameRecorder

PRNGKey = jax.Array

SHORT_MODEL_NAMES: Dict[str, str] = {
    "openai/o3": "o3",
    "openai/o3-mini": "o3mini",
    "openai/o3-mini-high": "o3high",
    "openai/o4-mini": "o4mini",
    "openai/o4-mini-high": "o4high",
    "openai/gpt-4o": "gpt4o",
    "openai/gpt-4-turbo-preview": "gpt4t",
    "openai/gpt-3.5-turbo": "gpt35",
    "google/palm-2-chat-bison": "palm2",
    "google/gemini-pro": "gemini",
    "google/gemini-2.5-pro-preview": "gemini25pro",
    "google/gemini-2.5-pro-exp-03-25": "gemini25p0325",
    "anthropic/claude-3-opus": "claude3",
    "anthropic/claude-2": "claude2",
    "anthropic/claude-3.7-sonnet:thinking": "claude37",
    "mistralai/mixtral-8x22b": "mix22b",
    "mistralai/mistral-7b-instruct": "mistral7b",
    "meta-llama/llama-3-70b-instruct": "llama3",
    "meta-llama/llama-2-70b-chat": "llama2",
    "perplexity/pplx-70b-chat": "pplx70b",
    "deepseek/deepseek-r1": "deepseekr1",
    "deepseek/deepseek-r1:free": "deepseekr1",
}

logger = logging.getLogger(__name__)

def short_name(model_id: str) -> str:
    """Collapse a provider/model string into a short slug."""
    cleaned = model_id.split("/", 1)[-1].split(":", 1)[0]
    return SHORT_MODEL_NAMES.get(model_id, cleaned)


def setup_environment(args, rng: PRNGKey):
    """Create Hanabi env + params and return a fresh JAX key."""
    num_cards_of_rank = [int(x) for x in args.num_cards_of_rank.split(",")]
    hand_size = int(args.hand_size) if args.hand_size != "None" else None
    env_params = {
        "num_agents": args.num_agents,
        "num_colors": args.num_colors,
        "num_ranks": args.num_ranks,
        "hand_size": hand_size,
        "max_info_tokens": args.max_info_tokens,
        "max_life_tokens": args.max_life_tokens,
        "num_cards_of_ranks": np.array(num_cards_of_rank),
    }

    env = make(
        "hanabi",
        num_agents=args.num_agents,
        num_colors=args.num_colors,
        num_ranks=args.num_ranks,
        hand_size=hand_size,
        max_info_tokens=args.max_info_tokens,
        max_life_tokens=args.max_life_tokens,
        num_cards_of_rank=np.array(num_cards_of_rank),
    )
    logger.info(f"Hanabi environment created (rng={rng})")
    return env, env_params


# def create_agents(
#     args: argparse.Namespace,
#     env: HanabiEnv,
#     recorder: GameRecorder,
# ) -> List[Agent]:
#     """Instantiate Agent objects for each player."""
#     agents: List[Agent] = []
#     for i in range(len(env.agents)):
#         llm_parms: Dict[str, Any] = {
#             "model": args.model[i],
#             "recorder": recorder,
#             "llm_mode": args.llm_mode[i],
#             "stub": int(args.llm_stub[i]),
#             "max_retries": args.max_retries,
#         }
#         agent: Agent = AgentFactory.create(
#             agent_type = args.agent[i],
#             env = env,
#             player_idx = i,
#             agent_name = f"Agent_{i}_{args.agent[i]}",
#             h_group = int(args.h_group[i]),
#             llm_params = llm_parms,
#         )
#         agents.append(agent)
#     return agents

def create_agents(
    args: argparse.Namespace,
    env: HanabiEnv,
    recorder: GameRecorder,
) -> List[Agent]:
    """Instantiate Agent objects for each player."""
    agents: List[Agent] = []
    for i in range(len(env.agents)):
        agent: Agent = AgentFactory.create(
            args=args,
            agent_type=args.agent[i],
            env=env,
            recorder=recorder,
            player_idx=i,
            agent_name=f"Agent_{i}_{args.agent[i]}",
            h_group=int(args.h_group[i]),
        )
        agents.append(agent)
    return agents


def run_single_game(
    args: argparse.Namespace,
    game_index: int,
    game_rng: PRNGKey,
    recorder: GameRecorder,
    agent_names: List[str],
) -> Tuple[int, int, int, datetime.timedelta]:
    """Runs the simulation loop for one game of Hanabi.

    Args:
        game_index: The index of this game within the simulation run.
        env: The Hanabi environment instance.
        env_params: The environment parameters.
        agents: The list of initialized agent instances.
        agent_names: The list of descriptive names for the agents.
        base_rng: The base JAX PRNG key for this game.
        use_jit: Whether to JIT-compile the environment step function.
        recorder: The GameRecorder instance.

    Returns:
        The final score achieved in the game.
    """
    env, env_params = setup_environment(args, rng=game_rng)
    agents = create_agents(args, env, recorder)

    rng = runtime_key_from_game_seed_key(game_rng)

    game_id = recorder.start_game(
        game_index_in_run=game_index,
        num_players=len(agents),
        agent_names=agent_names,
    )

    obs_dict, state = env.reset(game_rng)
    last_obs_dict = None
    last_state = None
    game_start_time = datetime.datetime.now(datetime.timezone.utc)

    try:
        initial_deck_tensor = np.array(state.deck)          # (deck, C, R)
        num_starting_hand_cards = env.hand_size * env.num_agents

        # Put the cards that began in players’ hands back on top of the tensor-deck
        initial_hands = np.asarray(state.player_hands).reshape(
            num_starting_hand_cards, env.num_colors, env.num_ranks
        )
        initial_deck_tensor[:num_starting_hand_cards] = initial_hands

        # Convert one-hot tensors → [color_idx, rank_idx]
        initial_deck_list: list[list[int]] = []
        for card_tensor in initial_deck_tensor:
            flat_idx          = int(np.argmax(card_tensor))
            color_idx, rank_idx = divmod(flat_idx, env.num_ranks)
            initial_deck_list.append([color_idx, rank_idx])

        recorder.start_replay(game_id=game_id, deck=initial_deck_list)
    except Exception as e:
        logger.error("Failed to get initial deck for game %s: %s", game_id, e)
        initial_deck_list = []
        raise RuntimeError("Failed to get initial deck for game %s: %s", game_id, e)
    actions_taken: list[list[int]] = []

    cumulative_reward = 0.0
    best_score = int(state.score)
    turn = 0
    done = False
    termination_reason = "in_progress"

    logger.info("--- Starting Game %d (%s) ---", game_index, game_id)
    logger.info("\n" + "=" * 40 + "\n")

    while not done:
        turn_start_time = datetime.datetime.now(datetime.timezone.utc)
        logger.info("\n%s", env.get_obs_str(
            state,
            old_state=last_state,
            action=len(env.get_legal_moves(state)[env.agents[0]]) - 1
        ))
        # Check game ending conditions before taking action
        deck_empty = state.num_cards_dealt >= env.deck_size
        last_round_count = state.last_round_count + deck_empty
        last_round_done = last_round_count == env.num_agents + 1
        if sum(state.life_tokens) == 0:
            termination_reason = "lives_zero"
            done = True
        elif last_round_done:
            termination_reason = "deck_empty_finished"
            done = True
        elif int(state.score) == env_params["num_colors"] * env_params["num_ranks"]:
             termination_reason = "max_score"
             done = True

        if done:
            logger.info("Game %s ending turn %d. Reason: %s", game_id, turn, termination_reason)
            break

        # legal_moves_dict = env.get_legal_moves(state)
        current_player_idx = np.where(state.cur_player_idx == 1)[0][0]
        actions_this_turn: list[int] = []
        try:
            for i, agent in enumerate(agents):
                agent_obs = obs_dict[env.agents[i]]
                agent_last_obs = last_obs_dict[env.agents[i]] if last_obs_dict else None
                agent_legal_moves = env.get_legal_moves(state)[env.agents[i]]

                agent_action = agent.act(
                    obs_vector = agent_obs,
                    last_obs_vector = agent_last_obs,
                    turn = turn,
                    score = int(state.score),
                    legal_moves = agent_legal_moves,
                    game_id = game_id,
                )
                actions_this_turn.append(int(agent_action))
        except Exception as e:
            logger.error("Error in agent act(): %s", e, exc_info=True)
            termination_reason = "error_agent_act"
            done = True 
            continue

        # Record for replay
        actions_taken.append(actions_this_turn)
        action = actions_this_turn[current_player_idx]

        action_str = getattr(env, 'action_encoding', {}).get(action, f"ID:{action}")
        logger.info("Player %d (%s) chose action: %s (%d)",
                    current_player_idx, agent_names[current_player_idx], action_str, action)

        # Prepare actions dict for env.step (only current player's action matters)
        actions_for_step = {
            agent_id: (action if i == current_player_idx
                       else jnp.array(0, dtype=jnp.int32)) # Dummy action 0 for others
            for i, agent_id in enumerate(env.agents)
        }

        # Step the environment
        rng, step_rng = jax.random.split(rng)
        last_state = state
        last_obs_dict = obs_dict

        try:
            obs_dict, state, reward_dict, done_dict, info_dict = env.step(
                step_rng, state, actions_for_step
            )
        except Exception as e:
            logger.error(
                "--- ERROR DURING ENV STEP (Game %s, Turn %d) ---",
                game_id, turn, exc_info=True
            )
            termination_reason = "error_env_step"
            done = True # End the game on error
            continue

        best_score = max(best_score, int(state.score))
        step_reward = float(reward_dict["__all__"])
        cumulative_reward += step_reward

        try:
            recorder.update_game_progress(
                game_id=game_id,
                nonzero_score=best_score,
                num_actions=len(actions_taken),
            )
        except Exception:
            logger.warning(
                "Could not update meta.json during game %s", game_id, exc_info=True
            )
        try:
            recorder.update_replay_actions(
                game_id=game_id,
                actions=actions_taken,
            )
        except Exception:
            logger.warning(
                "Could not update replay.json during game %s", game_id, exc_info=True
            )

        if not done:
            done = bool(done_dict["__all__"])
            if done and termination_reason == "in_progress":
                termination_reason = "done_flag_raised"

        turn_end_time = datetime.datetime.now(datetime.timezone.utc)
        recorder.record_turn_timing(
            game_id = game_id,
            turn_number = turn,
            player_index = current_player_idx,
            agent_name = agent_names[current_player_idx],
            start_time = turn_start_time,
            end_time = turn_end_time,
        )

        logger.debug(
            "Game %s Turn %d End: StepReward=%.1f, CumulReward=%.1f, Score=%d, Done=%s",
            game_id, turn, step_reward, cumulative_reward, int(state.score), done
        )
        logger.info("\n" + "=" * 40 + "\n")

        turn += 1

    logger.info("Game %s loop finished. Termination reason: %s", game_id, termination_reason)

    game_end_time = datetime.datetime.now(datetime.timezone.utc)

    # Finalize game recording
    final_score = int(state.score)
    if termination_reason not in ["live_zero", "deck_empty_finished", "max_score"]:
        final_score = 0

    if termination_reason == "in_progress":
        logger.warning("Game %s loop finished but termination reason not set. Assuming 'unknown'.", game_id)
        termination_reason = "unknown"

    recorder.finalize_game(
        game_id=game_id,
        start_time=game_start_time,
        end_time=game_end_time,
        score=final_score,
        nonzero_score=best_score,
        num_actions=len(actions_taken),
        termination_reason=termination_reason,
        actions=actions_taken,
        deck=initial_deck_list,
    )

    logger.info("--- Game %d (%s) Finished. Final Score: %d, Nonzero Score: %d ---", game_index, game_id, final_score, best_score)

    return game_index, final_score, best_score, game_end_time - game_start_time
