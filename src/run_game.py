# -*- coding: utf-8 -*-
"""Runs Hanabi game simulations using jaxmarl with configurable agents,
supporting both serial and parallel execution in a single file.
"""
from __future__ import annotations

import argparse
import datetime
import logging
import random
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context, Queue as MPQueue
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from pprint import pprint

import jax
import jax.numpy as jnp
from logging.handlers import QueueListener

from game_core import (
    run_single_game,
    short_name,
)
from persistence import GameRecorder, RunMetadata
from utils.logging_utils import (
    setup_logging,
    build_per_game_handler,
    build_summary_queue_handler,
)

PRNGKey = jax.Array
Action = jnp.ndarray
Reward = Dict[str, jnp.ndarray]
Done = Dict[str, jnp.ndarray]
Info = Dict[str, Any]
LegalMovesArray = jnp.ndarray
LegalMovesDict = Dict[str, LegalMovesArray]

VALID_LLM_MODES: List[str] = ["full_chat", "single_turn"]

logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run Hanabi game simulations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Agent configuration
    # parser.add_argument("--agent0", default="llm")
    # parser.add_argument("--agent1", default="llm")
    # parser.add_argument("--agent2", default="llm")
    # parser.add_argument("--model0", default="deepseek/deepseek")
    # parser.add_argument("--model1", default="google/palm-2-chat-bison")
    # parser.add_argument("--model2", default="google/palm-2-chat-bison")
    # parser.add_argument("--llm_mode0", default="single_turn", choices=VALID_LLM_MODES)
    # parser.add_argument("--llm_mode1", default="single_turn", choices=VALID_LLM_MODES)
    # parser.add_argument("--llm_mode2", default="single_turn", choices=VALID_LLM_MODES)
    # parser.add_argument("--h_group0", type=int, default=0)
    # parser.add_argument("--h_group1", type=int, default=0)
    # parser.add_argument("--h_group2", type=int, default=0)
    # parser.add_argument("--llm_stub0", type=int, default=0)
    # parser.add_argument("--llm_stub1", type=int, default=0)
    # parser.add_argument("--llm_stub2", type=int, default=0)
    parser.add_argument("--agent", default="llm")
    parser.add_argument("--model", default="deepseek/deepseek")
    parser.add_argument("--llm_mode", default="single_turn")
    parser.add_argument("--h_group", type=int, default=0)
    parser.add_argument("--llm_stub", type=int, default=0)

    # Simulation
    parser.add_argument("--num_games", type=int, default=1)
    parser.add_argument("--seed", default="None")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--use_jit", type=int, choices=[0, 1], default=0)

    # Recording
    parser.add_argument("--output_dir", default="data_output")
    parser.add_argument("--run_group", default="default_group")
    parser.add_argument("--run_title", default="None")
    parser.add_argument("--run_id", default="None")
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=2)
    parser.add_argument("--save", type=int, choices=[0, 1], default=1)

    # Hanabi environment
    parser.add_argument("--num_agents", type=int, default=2, choices=[2, 3, 4, 5])
    parser.add_argument("--num_colors", type=int, default=5)
    parser.add_argument("--num_ranks", type=int, default=5)
    parser.add_argument("--hand_size", default="None")
    parser.add_argument("--max_info_tokens", type=int, default=8)
    parser.add_argument("--max_life_tokens", type=int, default=3)
    parser.add_argument("--num_cards_of_rank", default="3,2,2,2,1")

    args = parser.parse_args()
    logger.info(vars(args))

    for arg in ["agent", "model", "llm_mode", "h_group", "llm_stub"]:
        args[arg] = args[arg].split(",")
    args.agent = args.agent.split(",")
    if len(args.agent) == 1:
        args.agent = [args.agent[0]] * args.num_agents

    return args

def main():
    args = parse_arguments()

    run_meta, run_recorder, base_rng, agent_names, meta_agent_names = prepare_run(args)
    run_id = run_meta.run_id

    logger.info("=== Hanabi Simulation: %s ===", run_id)

    t_start = time.time()

    completed = total_score = total_nonzero = 0
    try:
        if args.workers == 1 or args.num_games == 1:
            completed, total_score, total_nonzero = run_serial(
                args, base_rng, run_recorder, run_id
            )
        else:
            completed, total_score, total_nonzero = run_parallel(
                args, base_rng, run_id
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
            "\n%s\nSimulation %s finished\nGames: %d/%d\nAvg score: %.2f\n"
                "Avg non‑zero: %.2f\nDuration: %.1fs\nCost: $%.4f\nOutput: %s\n%s",
            "=" * 60,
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


def prepare_run(args: argparse.Namespace) -> tuple[
    RunMetadata, GameRecorder, jax.Array, List[str], List[str]
]:
    """One‑off initialisation executed **once** in the parent process."""
    # Derive agent slugs
    agent_slugs, meta_names = [], []
    for idx in (0, 1):
        a_type, mode, model, h_group = (
            getattr(args, f"agent{idx}"),
            getattr(args, f"llm_mode{idx}"),
            getattr(args, f"model{idx}"),
            getattr(args, f"h_group{idx}"),
        )
        h_group_str = "-hgroup" if h_group else ""
        if "llm" in a_type:
            slug = f"{a_type}-{mode}{h_group_str}-{short_name(model)}".replace("_", "-")
            meta = f"{a_type}_{mode}{h_group_str}_{model}"
        else:
            slug = meta = a_type
        agent_slugs.append(slug)
        meta_names.append(meta)

    run_tag = (
        f"{agent_slugs[0]}_selfplay"
        if agent_slugs[0] == agent_slugs[1]
        else f"{agent_slugs[0]}_vs_{agent_slugs[1]}"
    )

    start_ts = datetime.datetime.now(datetime.timezone.utc)
    run_ts = start_ts.strftime("%Y-%m-%d_%H-%M-%S")
    run_id = f"{run_ts}_{args.run_id}" if args.run_id != "None" else f"{run_ts}_{run_tag}"

    # Logging
    log_level = {0: logging.WARNING, 1: logging.INFO, 2: logging.DEBUG}[args.verbose]
    output_root = Path(args.output_dir).expanduser().resolve()
    log_file = output_root / args.run_group / run_id / "run.log" if args.save else None
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(log_level, log_file_path=log_file)

    # RNG / seeds
    base_seed = random.randint(0, 2**31 - 1) if args.seed == "None" else int(args.seed)
    logging.getLogger(__name__).info("Base seed: %d", base_seed)
    base_rng = jax.random.PRNGKey(base_seed)

    # Recorder (parent only)
    project_root = Path(__file__).resolve().parent.parent
    run_meta = RunMetadata(
        run_id=run_id,
        run_title=args.run_title,
        base_seed=base_seed,
        start_time=start_ts,
        git_commit_hash=_get_git_commit_hash(project_root),
        config_args=vars(args),
        total_games_planned=args.num_games,
        total_games_completed=0,
        total_cost_usd=0.0,
    )
    run_recorder = GameRecorder(
        output_dir=str(output_root / args.run_group),
        run_id=run_id,
        run_metadata=run_meta,
        save_enabled=bool(args.save),
    )

    return run_meta, run_recorder, base_rng, agent_slugs, meta_names

def _get_git_commit_hash(project_root: Path) -> Optional[str]:
    """Return current Git commit hash, appending '-dirty'; if no Git metadata,
    read from COMMIT_HASH file."""
    # 1) Try real Git first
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
        # 2) Fallback: read COMMIT_HASH if present
        commit_file = project_root / "COMMIT_HASH"
        if commit_file.is_file():
            return commit_file.read_text().strip()
        logger.info("Using git git has from COMMIT_HASH file.")
        return None

def run_serial(args, base_rng, recorder, run_id):
    total_score = total_nonzero = completed = 0

    for game_idx in range(args.num_games):
        try:
            game_idx, score, nonzero_score, duration = _run_game(
                (args, base_rng, game_idx, run_id, recorder)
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


def run_parallel(args, base_rng, run_id):
    summary_q: MPQueue = MPQueue()
    listener = QueueListener(summary_q, *logging.getLogger().handlers)
    listener.start()

    log_level = {0: logging.WARNING, 1: logging.INFO, 2: logging.DEBUG}[args.verbose]

    completed = total_score = total_nonzero = 0

    run_game_params = [
        (args, base_rng, game_idx, run_id, None)
        for game_idx in range(args.num_games)
    ]

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
        initargs=(summary_q, log_level),
    ) as pool:
        for game_idx, score, nonzero_score, duration in pool.map(_run_game, run_game_params):
            logger.info(
                "Game %d done. Score: %d, Non-zero score: %d, Duration: %s",
                game_idx, score, nonzero_score, duration
            )

            total_score += score
            total_nonzero += nonzero_score
            completed += 1

    listener.stop()

    return completed, total_score, total_nonzero


def _init_worker(summary_q: MPQueue, log_level: int = logging.INFO):
    build_summary_queue_handler(summary_q, log_level)


def _run_game(
    params: Tuple[argparse.Namespace, PRNGKey, int, str, GameRecorder | None]
) -> Tuple[int, int, int, datetime.timedelta]:
    args, base_rng, game_idx, run_id, recorder = params
    root = logging.getLogger()

    old_handlers: list[logging.Handler] = root.handlers[:]  
    old_level: int                     = root.level
    per_game_handler: logging.Handler | None = None

    if args.save:
        per_game_handler = build_per_game_handler(game_idx, args, run_id)
        old_handlers = root.handlers[:]
        old_level    = root.level
        root.handlers[:] = [per_game_handler]

    root.setLevel(logging.DEBUG)
    logger = logging.getLogger(__name__)
    logger.info(f"Starting Game: {game_idx:04d}")

    try:
        game_rng = jax.random.fold_in(base_rng, game_idx)

        if recorder is None:
            recorder = GameRecorder(
                output_dir=Path(args.output_dir) / args.run_group,
                run_id=run_id,
                run_metadata=None,
                save_enabled=bool(args.save),
            )

        game_results = run_single_game(
            args,
            game_index=game_idx,
            game_rng=game_rng,
            recorder=recorder,
        )
    finally:
        if args.save:
            root.handlers[:] = old_handlers
            root.setLevel(old_level)
            if per_game_handler is not None:
                per_game_handler.flush()
                per_game_handler.close()

    return game_results


if __name__ == "__main__":
    main()
