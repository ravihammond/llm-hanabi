# -*- coding: utf-8 -*-
"""Shared Hanabi helpers extracted to break circular‑imports.

Any function used by BOTH run_game.py and parallel_runner.py should live here.
"""

from __future__ import annotations

import argparse
import datetime
import logging
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl import make
from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from agents import AgentBuilder
from persistence import GameRecorder
from utils.logging_utils import setup_logging

PRNGKey = jax.Array
AgentList = List[Any]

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
    "google/gemini-2.5-pro-exp-03-25": "gemini25",
    "anthropic/claude-3-opus": "claude3",
    "anthropic/claude-2": "claude2",
    "anthropic/claude-3.7-sonnet:thinking": "claude37",
    "mistralai/mixtral-8x22b": "mix22b",
    "mistralai/mistral-7b-instruct": "mistral7b",
    "meta-llama/llama-3-70b-instruct": "llama3",
    "meta-llama/llama-2-70b-chat": "llama2",
    "perplexity/pplx-70b-chat": "pplx70b",
    "deepseek/deepseek-r1": "deepseekr1",
}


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
    logging.getLogger(__name__).info(f"Hanabi environment created (rng={rng})")
    return env, env_params


def create_agents(
    args: argparse.Namespace,
    env: HanabiEnv,
    recorder: GameRecorder,
) -> Tuple[AgentList, List[str]]:
    """Instantiate Agent objects for each player."""
    agents: AgentList = []
    names: List[str] = []
    for i in range(len(env.agents)):
        llm_parms = {
            "model": getattr(args, f"model{i}"),
            "recorder": recorder,
            "llm_mode": getattr(args, f"llm_mode{i}"),
            "stub": getattr(args, f"llm_stub{i}"),
        }
        builder = AgentBuilder(
            env=env,
            player_idx=i,
            agent_name=f"{getattr(args, f'agent{i}')}_{getattr(args, f'llm_mode{i}')}", 
            h_group=getattr(args, f"h_group{i}"),
            llm_params=llm_parms,
        )
        agent = builder.build(getattr(args, f"agent{i}"))
        agents.append(agent)
        names.append(getattr(agent, "_agent_name", f"agent_{i}"))
    return agents, names


def run_single_game(
    args: argparse.Namespace,
    game_index: int,
    game_rng: PRNGKey,
    recorder: GameRecorder,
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
    logger = logging.getLogger(__name__)

    env, env_params = setup_environment(args, rng=game_rng)
    agents, agent_names = create_agents(args, env, recorder)

    rng, reset_rng = jax.random.split(game_rng)

    game_id = recorder.start_game(
        game_index_in_run=game_index,
        num_players=len(agents),
        agent_names=agent_names,
    )

    obs_dict, env_state = env.reset(reset_rng)
    last_obs_dict = None
    last_state = None
    action = len(env.get_legal_moves(env_state)[env.agents[0]]) - 1
    game_start_time = datetime.datetime.now(datetime.timezone.utc)

    try:
        initial_deck_list = np.array(env_state.deck)
        num_starting_hand_cards = env.hand_size * env.num_agents
        initial_hands = np.asarray(env_state.player_hands).reshape(
            num_starting_hand_cards, env.num_colors, env.num_ranks
        )
        initial_deck_list[:num_starting_hand_cards] = initial_hands
        initial_deck_list = initial_deck_list.reshape(initial_deck_list.shape[0], -1)
        initial_deck_list = np.argmax(initial_deck_list, axis=1)
        initial_deck_list = initial_deck_list.tolist()
    except Exception as e:
        logger.error("Failed to get initial deck for game %s: %s", game_id, e)
        initial_deck_list = []
    actions_taken: List[int] = []

    cumulative_reward = 0.0
    best_score = int(env_state.score)
    turn = 0
    done = False
    termination_reason = "in_progress"

    logger.info("--- Starting Game %d (%s) ---", game_index, game_id)
    logger.info("\n" + "=" * 40 + "\n")

    while not done:
        logger.info("\n%s", env.get_obs_str(
            env_state,
            old_state=last_state,
            action=action,
        ))
        # Check game ending conditions before taking action
        deck_empty = env_state.num_cards_dealt >= env.deck_size
        last_round_count = env_state.last_round_count + deck_empty
        last_round_done = last_round_count == env.num_agents + 1
        if sum(env_state.life_tokens) == 0:
            termination_reason = "lives_zero"
            done = True
        elif last_round_done:
            termination_reason = "deck_empty_finished"
            done = True
        elif int(env_state.score) == env_params["num_colors"] * env_params["num_ranks"]:
             termination_reason = "max_score"
             done = True

        if done:
            logger.info("Game %s ending turn %d. Reason: %s", game_id, turn, termination_reason)
            break

        # Identify current player
        current_player_idx = np.where(env_state.cur_player_idx == 1)[0][0]
        current_agent_id_str = env.agents[current_player_idx]

        current_obs = obs_dict[current_agent_id_str]
        last_obs = last_obs_dict[current_agent_id_str] if last_obs_dict else None
        legal_moves_dict = env.get_legal_moves(env_state)
        current_legal_moves = legal_moves_dict[current_agent_id_str]

        action = agents[current_player_idx].act(
            obs_vector=current_obs,
            last_obs_vector=last_obs,
            curr_player=current_player_idx,
            turn=turn,
            score=int(env_state.score),
            legal_moves=current_legal_moves,
            game_id=game_id,
        )

        # Ensure it's a Python int for recording and logging
        actions_taken.append(int(action))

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
        try:
            last_state = env_state
            last_obs_dict = obs_dict
            obs_dict, env_state, reward_dict, done_dict, info_dict = env.step(
                step_rng, env_state, actions_for_step
            )
            best_score = max(best_score, int(env_state.score))
            step_reward = float(reward_dict["__all__"])
            cumulative_reward += step_reward
            # Check __all__ done flag AFTER checking specific conditions above
            if not done: # Only update done flag if not already terminated by specific condition
                done = bool(done_dict["__all__"])
                if done and termination_reason == "in_progress":
                    termination_reason = "done_flag_raised" # Env signaled done

            turn += 1 # Increment turn only after successful step

            logger.debug(
                "Game %s Turn %d End: StepReward=%.1f, CumulReward=%.1f, Score=%d, Done=%s",
                game_id, turn - 1, step_reward, cumulative_reward, int(env_state.score), done
            )
            logger.info("\n" + "=" * 40 + "\n")

        except Exception as e:
            logger.error(
                "--- ERROR DURING ENV STEP (Game %s, Turn %d) ---",
                game_id, turn, exc_info=True
            )
            termination_reason = "error_env_step"
            done = True # End the game on error

    game_end_time = datetime.datetime.now(datetime.timezone.utc)

    # Finalize game recording
    final_score = int(env_state.score)
    if termination_reason == "in_progress": # Should not happen if loop terminates correctly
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

