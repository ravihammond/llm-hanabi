# TODO write new code to run games with ah2ac2 api
# -*- coding: utf-8 -*-
"""Runs Hanabi game simulations using jaxmarl with configurable agents,
supporting both serial and parallel execution in a single file.
"""
from __future__ import annotations

import os
import argparse
import copy
import datetime
import logging
import random
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context, Queue as MPQueue
from pathlib import Path
from typing import Any, Optional
from pprint import pprint
from dotenv import find_dotenv, load_dotenv

import jax
import jax.numpy as jnp
from jaxmarl.environments import MultiAgentEnv
from logging.handlers import QueueListener

from jaxmarl.environments.hanabi.hanabi import HanabiEnv

from game_core import (
    # run_single_game,
    short_name,
)
from llm_hanabi.environment.environment import Environment
from llm_hanabi.environment.environment_factory import EnvironmentFactory
from llm_hanabi.persistence import GameRecorder, RunMetadata
from llm_hanabi.utils.logging_utils import (
    setup_logging,
    build_per_game_handler,
    build_summary_queue_handler,
)
from llm_hanabi.agent import AgentFactory
from llm_hanabi.agent.agent import Agent
from llm_hanabi.persistence import GameRecorder

load_dotenv(find_dotenv())

PRNGKey = jax.Array

logger = logging.getLogger(__name__)


def parse_arguments() -> tuple[argparse.Namespace, argparse.Namespace]:
    """Parse and validate command-line arguments for Hanabi simulation runs.

    Returns:
        args: Parsed and expanded arguments (multi-value flags are replicated per num_agents).
        raw_args: Original namespace before expansion.
    """
    parser = argparse.ArgumentParser(
        description="Run Hanabi game simulations with configurable agents, LLM settings, and environment parameters.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Agent configuration
    parser.add_argument("--agent", type=str, default="llm",
        help=(
            "Comma-separated list of agent types to assign to each player. "
            "Supported types: 'manual', 'llm', 'random', 'play_0'. "
            "If only one value is provided, it applies to all players."
        ))
    parser.add_argument("--model", type=str, default="deepseek/deepseek-r1:free",
        help=(
            "Comma-separated list of LLM model identifiers for each LLM agent, "
            "e.g. 'openai/gpt-4o', 'google/palm-2-chat-bison'. "
            "If only one value is provided, it applies to all players."
        ))
    parser.add_argument(
        "--llm_mode", type=str, choices=["single_turn", "full_chat"], default="single_turn",
        help=(
            "Comma-separated list of LLM history modes per agent: "
            "'single_turn' (only current prompt) or 'full_chat' (preserve conversation history). "
            "If only one value is provided, it applies to all players."
        ))
    parser.add_argument(
        "--h_group", type=str, choices=["0", "1"], default="0",
        help=(
            "Comma-separated list indicating whether to enable convention-based prompts (1) "
            "or not (0) for each LLM agent. "
            "If only one value is provided, it applies to all players."
        ))
    parser.add_argument("--llm_stub", type=str, choices=["0", "1"], default="0",
        help=(
            "Comma-separated list to toggle stub LLM provider (1) for testing or real API (0) per agent. "
            "If only one value is provided, it applies to all players."
        ))
    parser.add_argument("--max_retries", type=int, default=10,
        help="Maximum number of retry attempts for LLM API calls on transient errors.")

    # Simulation settings
    parser.add_argument("--num_games", type=int, default=1,
        help="Total number of Hanabi games to simulate in this run.")
    parser.add_argument("--seed", type=str, default="None",
        help="Base random seed. Use 'None' to auto-generate a random seed.")
    parser.add_argument("--start_idx", type=int, default=0,
        help="Starting index for game numbering, useful when resuming partial runs.")
    parser.add_argument("--workers", type=int, default=1,
        help="Number of parallel worker processes to use for simulations.")

    # Recording and logging
    parser.add_argument("--output_dir", type=str, default="data_output",
        help="Root directory for saving simulation outputs and logs.")
    parser.add_argument("--run_group", type=str, default=None,
        help=(
            "If provided, use this as the subdirectory name under --output-dir; "
            "otherwise auto-generate based on num_agents and agent configs."
        ))
    parser.add_argument("--run_id", type=str, default=None,
        help="Optional identifier for the run; if omitted, only a timestamp-based ID is used.")
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=2,
        help="Verbosity level for logging: 0=WARNING, 1=INFO, 2=DEBUG.")
    parser.add_argument("--save", type=int, choices=[0, 1], default=1,
        help="Enable (1) or disable (0) saving of simulation data to disk.")
    parser.add_argument("--console_log", type=int, choices=[0, 1], default=0,
        help="Enable (1) or disable (0) console logging of per-game output.")

    # Hanabi environment parameters
    parser.add_argument("--num_agents", type=int, choices=[2, 3, 4, 5], default=2,
        help="Number of players in the Hanabi game (2–5).")
    parser.add_argument( "--num_colors", type=int, default=5,
        help="Number of distinct card colors in the game.")
    parser.add_argument( "--num_ranks", type=int, default=5,
        help="Number of ranks per color (e.g., 1 through N).")
    parser.add_argument( "--hand_size", type=str, default="None",
        help="Hand size per player; use 'None' to auto-select based on num_agents.")
    parser.add_argument( "--max_info_tokens", type=int, default=8,
        help="Maximum number of clue tokens at the start of the game.")
    parser.add_argument("--max_life_tokens", type=int, default=3,
        help="Maximum number of life tokens (mistakes allowed) before game over.")
    parser.add_argument( "--num_cards_of_rank", type=str, default="3,2,2,2,1",
        help="Comma-separated counts of cards per rank (from rank 1 to num_ranks).")

    # AH2AC2 specific parameters
    parser.add_argument("--environment_type", type=str, choices=["local", "ah2ac2"], default="local",
        help="Enable (1) or disable (0) saving of simulation data to disk.")
    parser.add_argument("--ah2ac2_test", type=int, default=1)

    raw_args = parser.parse_args()
    args = copy.deepcopy(raw_args)

    # Expand multi-value arguments to match num_agents
    multi_args = ["agent", "model", "llm_mode", "h_group", "llm_stub"]
    for flag in multi_args:
        raw_value = getattr(args, flag)
        items = [v.strip() for v in raw_value.split(",") if v.strip()]
        if len(items) == 1:
            items = items * args.num_agents
        elif len(items) != args.num_agents:
            parser.error(f"--{flag} requires either 1 or {args.num_agents} values (got {len(items)})")
        setattr(args, flag, items)

    return args, raw_args


def main():
    args, raw_args = parse_arguments()

    run_meta, run_recorder, base_rng, agent_names = prepare_run(args, raw_args)
    run_id = run_meta.run_id
    run_group = run_meta.run_group
    setup_logging(args, run_group, run_id)
    logger.info(vars(raw_args))

    logger.info("=== Hanabi Simulation: %s/%s ===", run_group, run_id)

    t_start = time.time()

    completed = total_score = total_nonzero = 0
    try:
        if args.workers == 1 or args.num_games == 1:
            completed, total_score, total_nonzero = run_serial(
                args, run_recorder, run_group, run_id, agent_names
            )
        else:
            completed, total_score, total_nonzero = run_parallel(
                args, base_rng, run_group, run_id, agent_names
            )

    except Exception:
        logging.getLogger(__name__).critical("Run failed during execution.", exc_info=True)
        completed = total_score = total_nonzero = 0
    finally:
        run_recorder.finalize_run(
            end_time = datetime.datetime.now(datetime.timezone.utc),
            completed_games=completed,
        )

        duration = time.time() - t_start
        avg = total_score / completed if completed else 0.0
        avg_nz = total_nonzero / completed if completed else 0.0

        logger.info(
            "\n%s\nSimulation %s/%s finished\nGames: %d/%d\nAvg score: %.2f\n"
                "Avg non‑zero: %.2f\nDuration: %.1fs\nCost: $%.4f\nOutput: %s\n%s",
            "=" * 60,
            run_group,
            run_id,
            completed,
            args.num_games,
            avg,
            avg_nz,
            duration,
            run_recorder.run_metadata.total_cost_usd,
            run_recorder.run_dir if args.save else "(not saved)",
            "=" * 60,
        )

def prepare_run(
    args: argparse.Namespace,
    raw_args: argparse.Namespace
) -> tuple[RunMetadata, GameRecorder, jax.Array, list[str]]:
    """One-off initialisation executed **once** in the parent process."""
    # Build per-agent slugs
    agent_slugs: list[str] = []
    for player_index in range(args.num_agents):
        agent_type = args.agent[player_index]
        if agent_type != "llm":
            agent_slugs.append(agent_type)
        else:
            full_model_identifier = args.model[player_index]
            model_slug = short_name(full_model_identifier)
            if int(args.h_group[player_index]) == 1:
                model_slug += "-hgroup"
            agent_slugs.append(model_slug)

    # Auto-generate run_group if none provided
    run_group = args.run_group
    if args.run_group is None:
        first_slug = agent_slugs[0]
        all_same = all(slug == first_slug for slug in agent_slugs)
        if args.environment_type == "ah2ac2":
            group_core = f"{agent_slugs[0]}_vs_ah2ac2"
        elif all_same:
            group_core = f"{first_slug}_sp"
        else:
            group_core = "_vs_".join(agent_slugs)
        run_group = f"{args.num_agents}p_{group_core}"

    base_seed = (
        random.randint(0, 2**31 - 1)
        if args.seed == "None"
        else int(args.seed)
    )
    logging.getLogger(__name__).info("Base seed: %d", base_seed)
    base_rng = jax.random.PRNGKey(base_seed)

    # Build run_id from timestamp, optionally appending user’s --run_id
    start_timestamp = datetime.datetime.now(datetime.timezone.utc)
    timestamp = start_timestamp.strftime("%Y-%m-%d_%H-%M-%S")
    run_id = f"{timestamp}_{args.run_id}" if args.run_id else timestamp
    if args.run_id is None:
        run_info = f"{base_seed}seed_{args.start_idx}start_{args.num_games}games"
        run_id = f"{timestamp}_{run_info}"

    # Recorder setup
    project_root = Path(__file__).resolve().parent.parent
    run_meta = RunMetadata(
        run_group=run_group,
        run_id=run_id,
        base_seed=base_seed,
        start_time=start_timestamp,
        git_commit_hash=_get_git_commit_hash(project_root),
        config_args=vars(raw_args),
        total_games_planned=args.num_games,
        total_games_completed=0,
        total_cost_usd=0.0,
    )
    output_root = Path(args.output_dir).expanduser().resolve()
    run_recorder = GameRecorder(
        output_dir=str(output_root / run_group),
        run_id=run_id,
        run_metadata=run_meta,
        save_enabled=bool(args.save),
    )

    return run_meta, run_recorder, base_rng, agent_slugs

def _get_git_commit_hash(project_root: Path) -> Optional[str]:
    """Return current Git commit hash, appending '-dirty'; if no Git metadata,
    read from COMMIT_HASH file."""
    # Try real Git first
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=project_root,
                stderr=subprocess.DEVNULL,
            )
            .strip()
            .decode("utf-8")
        )
        dirty = (
            subprocess.run(
                ["git", "diff-index", "--quiet", "HEAD", "--"],
                cwd=project_root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            != 0
        )
        return f"{commit}-dirty" if dirty else commit
    except (FileNotFoundError, subprocess.CalledProcessError):
        # Fallback: read COMMIT_HASH if present
        commit_file = project_root / "COMMIT_HASH"
        if commit_file.is_file():
            return commit_file.read_text().strip()
        logger.info("Using git git has from COMMIT_HASH file.")
        return None

def run_serial(args, recorder, run_group, run_id, agent_names):
    total_score = total_nonzero = completed = 0

    for idx in range(args.num_games):
        game_idx = args.start_idx + idx
        try:
            game_idx, score, nonzero_score, duration = _run_game(
                (args, game_idx, run_group, run_id, recorder, agent_names)
            )
            logger.info(
                "Game %d done. Score: %d, Nonzero score: %d, Duration: %s",
                game_idx, score, nonzero_score, duration
            )
            total_score  += score
            total_nonzero += nonzero_score
            completed    += 1
        except Exception:
            logger.error("Game %d crashed.", game_idx, exc_info=True)
            if recorder.current_game_id:
                recorder.current_game_id = None

    return completed, total_score, total_nonzero

def run_parallel(args, base_rng, run_group, run_id, agent_names):
    summary_q = MPQueue()
    listener = QueueListener(summary_q, *logging.getLogger().handlers)
    listener.start()

    logger = logging.getLogger(__name__)
    log_level = {0: logging.WARNING, 1: logging.INFO, 2: logging.DEBUG}[args.verbose]
    completed = total_score = total_nonzero = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
        initargs=(summary_q, log_level),
    ) as executor:
        futures = [
            executor.submit(
                _run_game,
                (args, args.start_idx + idx, run_group, run_id, None, agent_names)
            )
            for idx in range(args.num_games)
        ]

        for fut in as_completed(futures):
            try:
                game_idx, score, nonzero_score, duration = fut.result()
            except Exception:
                logger = logging.getLogger(__name__)
                logger.error("A game crashed.", exc_info=True)
                continue

            logger.info(
                "Game %d done. Score: %d, Non-zero score: %d, Duration: %s",
                game_idx, score, nonzero_score, duration
            )
            total_score  += score
            total_nonzero += nonzero_score
            completed += 1

    listener.stop()
    return completed, total_score, total_nonzero


def _init_worker(summary_q: MPQueue, log_level: int = logging.INFO):
    build_summary_queue_handler(summary_q, log_level)


def _run_game(
    params: tuple[argparse.Namespace, int, str, str, GameRecorder | None, list[str]]
) -> tuple[int, int, int, datetime.timedelta]:
    args, game_idx, run_group, run_id, recorder, agent_names = params
    root = logging.getLogger()

    old_handlers: list[logging.Handler] = root.handlers[:]  
    old_level: int = root.level
    per_game_handler: logging.Handler | None = None

    env: Environment = EnvironmentFactory.create(args, game_idx)

    if args.save and not args.console_log:
        per_game_handler = build_per_game_handler(env.game_id, args, run_group, run_id)
        old_handlers = root.handlers[:]
        old_level    = root.level
        root.handlers[:] = [per_game_handler]

    root.setLevel(logging.DEBUG)

    try:
        if recorder is None:
            recorder = GameRecorder(
                output_dir=os.path.join(args.output_dir, run_group),
                run_id=run_id,
                run_metadata=None,
                save_enabled=bool(args.save),
            )

        game_results = run_single_game(
            args,
            env,
            game_index=game_idx,
            recorder=recorder,
            agent_names=agent_names
        )
    finally:
        if args.save and not args.console_log:
            root.handlers[:] = old_handlers
            root.setLevel(old_level)
            if per_game_handler is not None:
                per_game_handler.flush()
                per_game_handler.close()

    return game_results


def run_single_game(
    args: argparse.Namespace,
    env: Environment,
    game_index: int,
    recorder: GameRecorder,
    agent_names: list[str],
) -> tuple[int, int, int, datetime.timedelta]:
    agents = create_agents(args, env, recorder)

    game_id = recorder.start_game(
        game_index_in_run=env.game_id,
        num_players=env.hanabi_env.num_agents,
        agent_names=agent_names,
    )

    obs, legal_moves = env.initial_obs()
    last_obs = None
    game_start_time = datetime.datetime.now(datetime.timezone.utc)

    recorder.start_replay(game_id=game_id, deck=[])

    score = 0
    turn = 0
    done = False
    termination_reason = "in_progress"
    current_player_idx = 0

    logger.info("--- Starting Game %d (%s) ---", game_index, game_id)

    while not done:
        logger.info("\n" + "=" * 40 + "\n")
        logger.info("Turn %d", turn)
        turn_start_time = datetime.datetime.now(datetime.timezone.utc)

        if done:
            logger.info("Game %s ending turn %d. Reason: %s", game_id, turn, termination_reason)
            break

        env_act = {}
        action = env.hanabi_env.num_actions - 1
        for c in env.controlling_agents:
            env_act[c] = int(agents[c].act(
                obs_vector = obs[c],
                last_obs_vector=last_obs[c] if last_obs else None,
                turn = turn,
                score = int(score),
                legal_moves=legal_moves[c],
                game_id = game_id,
            ))
            if env_act[c] != action:
                action = env_act[c]

        action_str = getattr(env.hanabi_env, 'action_encoding', {}).get(action, f"ID:{action}")
        logger.info("Player %d (%s) chose action: %s (%d)",
                    current_player_idx, agent_names[current_player_idx], action_str, action)

        last_obs = obs
        obs, score, done, legal_moves = env.step(env_act)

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
            "Game %s Turn %d End: Score=%d, Done=%s",
            game_id, turn, int(score), done
        )
        logger.info("\n" + "=" * 40 + "\n")

        turn += 1
        current_player_idx = turn % env.hanabi_env.num_agents

    logger.info("Game %s loop finished. Termination reason: %s", game_id, termination_reason)

    game_end_time = datetime.datetime.now(datetime.timezone.utc)

    final_score = int(score)
    if termination_reason not in ["live_zero", "deck_empty_finished", "max_score"]:
        final_score = 0

    if termination_reason == "in_progress":
        logger.warning("Game %s loop finished but termination reason not set. Assuming 'unknown'.", game_id)
        termination_reason = "unknown"

    deck = [[-1, -1]]
    actions_taken = [[-1] * env.hanabi_env.num_agents]

    recorder.finalize_game(
        game_id=game_id,
        start_time=game_start_time,
        end_time=game_end_time,
        score=final_score,
        nonzero_score=score,
        num_actions=len(actions_taken),
        termination_reason=termination_reason,
        actions=actions_taken,
        deck=deck,
    )

    logger.info("--- Game %d (%s) Finished. Final Score: %d, Nonzero Score: %d ---", game_index, game_id, final_score, score)

    return game_index, final_score, score, game_end_time - game_start_time

def create_agents(
    args: argparse.Namespace,
    env: Environment,
    recorder: GameRecorder,
) -> dict[str, Agent]:
    """Instantiate Agent objects for each player."""
    num_agents: int = env.hanabi_env.num_agents

    agent_types: list[str] = [
        args.agent[i] if env.hanabi_env.agents[i]
        in env.controlling_agents else f"{num_agents}p_ah2ac2"
        for i in range(num_agents)
    ]

    agents: dict[str, Agent] =  {}

    for i, agent_name in enumerate(env.hanabi_env.agents):
        if agent_name not in env.controlling_agents:
            continue
        agent: Agent = AgentFactory.create(
            args = args,
            agent_type = agent_types[i],
            env = env.hanabi_env,
            recorder = recorder,
            player_idx = i,
            agent_name = f"Agent_{i}_{agent_types[i]}",
            h_group = int(args.h_group[i]),
        )
        agents[agent_name] = agent

    return agents

if __name__ == "__main__":
    main()
