# -*- coding: utf-8 -*-
"""Runs Hanabi game simulations using jaxmarl with configurable agents,
supporting both serial and parallel execution in a single file.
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
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context, Queue
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from logging.handlers import QueueListener

from game_core import (
    create_agents,
    run_single_game,
    setup_environment,
    short_name,
)
from persistence import GameRecorder, RunMetadata
from utils.logging_utils import (
    setup_logging,
    build_per_game_logger,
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


def _parse_arguments() -> argparse.Namespace:
    """CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run Hanabi game simulations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Agent configuration
    parser.add_argument("--agent0", default="llm")
    parser.add_argument("--agent1", default="llm")
    parser.add_argument("--model0", default="google/palm-2-chat-bison")
    parser.add_argument("--model1", default="google/palm-2-chat-bison")
    parser.add_argument("--llm_mode0", default="single_turn", choices=VALID_LLM_MODES)
    parser.add_argument("--llm_mode1", default="single_turn", choices=VALID_LLM_MODES)

    # Simulation
    parser.add_argument("--num_games", type=int, default=1)
    parser.add_argument("--seed", default="None")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--use_jit", type=int, choices=[0, 1], default=0)

    # Recording
    parser.add_argument("--output_dir", default="data_output")
    parser.add_argument("--run_group", default="default_group")
    parser.add_argument("--run_title", default="None")
    parser.add_argument("--run_id", default="None")
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=1)
    parser.add_argument("--save", type=int, choices=[0, 1], default=1)

    # Hanabi environment
    parser.add_argument("--num_agents", type=int, default=2, choices=[2, 3, 4, 5])
    parser.add_argument("--num_colors", type=int, default=5)
    parser.add_argument("--num_ranks", type=int, default=5)
    parser.add_argument("--hand_size", default="None")
    parser.add_argument("--max_info_tokens", type=int, default=8)
    parser.add_argument("--max_life_tokens", type=int, default=3)
    parser.add_argument("--num_cards_of_rank", default="3,2,2,2,1")

    return parser.parse_args()


def main():
    args = _parse_arguments()

    # Derive human‑readable agent slugs
    agent_names = []
    meta_agent_names = []
    for idx in (0, 1):
        agent_type = getattr(args, f"agent{idx}")
        llm_mode = getattr(args, f"llm_mode{idx}")
        model = getattr(args, f"model{idx}")
        if "llm" in agent_type:
            slug = f"{agent_type}-{llm_mode}-{short_name(model)}".replace("_", "-")
            meta = f"{agent_type}_{llm_mode}_{model}"
        else:
            slug = meta = agent_type
        agent_names.append(slug)
        meta_agent_names.append(meta)

    run_tag = (
        f"{agent_names[0]}_selfplay"
        if agent_names[0] == agent_names[1]
        else f"{agent_names[0]}_vs_{agent_names[1]}"
    )

    start_ts = datetime.datetime.now(datetime.timezone.utc)
    run_ts = start_ts.strftime("%Y-%m-%d_%H-%M-%S")
    run_id = (
        f"{run_ts}_{args.run_id}"
        if args.run_id != "None"
        else f"{run_ts}_{run_tag}"
    )

    output_root = Path(args.output_dir).expanduser().resolve()
    project_root = Path(__file__).resolve().parent.parent
    git_hash = _get_git_commit_hash(project_root)

    log_level = {0: logging.WARNING, 1: logging.INFO, 2: logging.DEBUG}[args.verbose]
    log_file = (
        output_root / args.run_group / run_id / "run.log" if args.save else None
    )
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    setup_logging(log_level, log_file_path=log_file)

    # Base RNG
    base_seed = (
        random.randint(0, 2**31 - 1) if args.seed == "None" else int(args.seed)
    )
    logger.info("Base seed: %d", base_seed)
    base_rng = jax.random.PRNGKey(base_seed)

    # Ensure output directories
    if args.save:
        (output_root / args.run_group / run_id).mkdir(parents=True, exist_ok=True)

    # Recorder for the parent process
    run_meta = RunMetadata(
        run_id=run_id,
        run_title=args.run_title,
        base_seed=base_seed,
        start_time=start_ts,
        git_commit_hash=git_hash,
        config_args=vars(args),
        total_games_planned=args.num_games,
        total_games_completed=0,
        total_cost_usd=0.0,
    )
    recorder = GameRecorder(
        output_dir=str(output_root / args.run_group),
        run_id=run_id,
        run_metadata=run_meta,
        save_enabled=bool(args.save),
    )

    logger.info("=== Hanabi Simulation: %s ===", run_id)

    completed = 0
    total_score = 0.0
    total_nonzero = 0.0
    t_start = time.time()

    try:
        # Prepare environment once in the parent for serial execution
        env, env_params, _ = setup_environment(args, seed=base_seed)
        agents, parent_agent_names = create_agents(args, env, recorder)

        if args.jobs == 1:
            # Serial execution
            for i in range(args.num_games):
                per_game_logger = build_per_game_logger(i, args, run_id)
                try:
                    score, nz = run_single_game(
                        game_index=i,
                        env=env,
                        env_params=env_params,
                        agents=agents,
                        agent_names=parent_agent_names,
                        meta_agent_names=meta_agent_names,
                        base_rng=jax.random.fold_in(base_rng, i),
                        recorder=recorder,
                    )
                    total_score += score
                    total_nonzero += nz
                    completed += 1
                except Exception:
                    logger.error("Game %d crashed.", i, exc_info=True)
                    if recorder.current_game_id:
                        recorder.current_game_id = None
                finally:
                    root = logging.getLogger()
                    for h in per_game_logger.handlers:
                        h.close()
                        root.removeHandler(h)
        else:
            # Parallel execution
            params_iter = [
                _create_game_params(i, base_seed, args, run_id) 
                for i in range(args.num_games)
            ]
            for score, nz in _parallel_run(params_iter, args.jobs, log_level):
                total_score += score
                total_nonzero += nz
                completed += 1

    except Exception:
        logger.critical("Run failed during setup.", exc_info=True)

    finally:
        recorder.finalize_run(
            end_time=datetime.datetime.utcnow(),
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
            recorder.run_metadata.total_cost_usd,
            recorder.run_dir if args.save else "(not saved)",
            "=" * 60,
        )


def _get_git_commit_hash(project_root: Path) -> Optional[str]:
    """Return current git commit hash, appending '-dirty' if repo has changes."""
    try:
        commit_hash = (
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
                stderr=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
            ).returncode
            != 0
        )
        return f"{commit_hash}-dirty" if dirty else commit_hash
    except (FileNotFoundError, subprocess.CalledProcessError):
        logger.warning("Could not determine git commit hash.")
        return None


def _create_game_params(idx: int, base_seed: int, args, run_id: str) -> Dict[str, Any]:
    """Return a JSON‑serialisable dict with all information required for one game."""
    return {
        "index": idx,
        "seed": int(base_seed + idx * 9973) & 0x7FFFFFFF,
        "args": args,
        "run_id": run_id,
    }


def _parallel_run(
    game_params: Iterable[Dict[str, Any]],
    max_workers: int,
    log_level: int = logging.INFO,
):
    """Yield (score, nonzero_score) tuples from games executed in parallel."""
    summary_q: Queue = Queue()
    listener = QueueListener(summary_q, *logging.getLogger().handlers)
    listener.start()

    with ProcessPoolExecutor(
        max_workers=max_workers, mp_context=get_context("spawn")
    ) as pool:
        # Give each new process its logging setup
        pool.map(lambda _: _init_worker(summary_q, log_level), range(max_workers))
        for res in pool.map(_run_game_worker, game_params):
            yield res

    listener.stop()


def _init_worker(summary_q: Queue, log_level: int = logging.INFO):
    """Initialise logging and random seeds *inside* each worker process."""
    root = logging.getLogger()
    root.setLevel(log_level)
    build_summary_queue_handler(summary_q, log_level)

    pid = os.getpid() & 0xFFFF
    np.random.seed(pid)
    jax_key = jax.random.PRNGKey(pid)
    jax.random.fold_in(jax_key, pid)  # noqa: F841 – reserve for future use


def _run_game_worker(param: Dict[str, Any]) -> Tuple[int, int]:
    """Worker entry‑point executed in a separate process."""
    idx: int = param["index"]
    seed: int = param["seed"]
    args = param["args"]

    per_game_logger = build_per_game_logger(idx, args, param["run_id"])

    try:
        env, env_params, _ = setup_environment(args, seed=seed)

        recorder = GameRecorder(
            output_dir=Path(args.output_dir) / args.run_group,
            run_id=param["run_id"],
            run_metadata=None,  # Worker recorder logs only LLM interactions
            save_enabled=bool(args.save),
        )

        agents, agent_names = create_agents(args, env, recorder)

        score, nonzero = run_single_game(
            game_index=idx,
            env=env,
            env_params=env_params,
            agents=agents,
            agent_names=agent_names,
            meta_agent_names=agent_names,
            base_rng=jax.random.PRNGKey(seed),
            recorder=recorder,
        )

    finally:
        root = logging.getLogger()
        for h in per_game_logger.handlers:
            h.close()
            root.removeHandler(h)

    logging.getLogger(__name__).info(
        "Game %04d finished. score=%d best=%d", idx, score, nonzero
    )
    return score, nonzero


if __name__ == "__main__":
    main()

