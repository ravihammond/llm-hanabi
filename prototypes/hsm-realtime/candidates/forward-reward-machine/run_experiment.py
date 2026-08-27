"""Run the complete exploratory forward reward-machine experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax

from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    PRESET_GAME_CORPUS_ID,
    PRESET_GAME_CORPUS_VERSION,
    load_trusted_preset_games,
)
from rollout import execute_scalar_rollouts, execute_width_two_rollout


def _arguments() -> argparse.Namespace:
    """Parse the intentionally small exploratory runner interface."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path(__file__).with_name("evidence"),
    )
    parser.add_argument("--route-capacity", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    """Execute raw measurements first, then save their derived summaries."""

    args = _arguments()
    if jax.default_backend() != "cpu":
        raise RuntimeError("The exploratory measurement is defined on JAX CPU")
    if args.route_capacity < 1:
        raise ValueError("Route capacity must be positive")
    raw_directory = args.output_directory / "raw"
    games = load_trusted_preset_games(10)
    scalar = execute_scalar_rollouts(
        games,
        csv_path=raw_directory / "scalar_turns.csv",
        route_capacity=args.route_capacity,
    )
    parallel = execute_width_two_rollout(
        games[:2],
        csv_path=raw_directory / "parallel_width_two_turns.csv",
        route_capacity=args.route_capacity,
    )
    report = {
        "prototype": {
            "name": "HGroupRewardMachine",
            "status": "exploratory prototype",
            "purpose": "bounded forward convention reward for training experiments",
            "route_capacity": args.route_capacity,
            "not_claimed": [
                "exact protected-HSM equivalence",
                "production readiness",
                "complete convention coverage",
                "1,000-game GPU performance",
            ],
        },
        "environment": {
            "jax_backend": jax.default_backend(),
            "jax_version": jax.__version__,
            "corpus_id": PRESET_GAME_CORPUS_ID,
            "corpus_version": PRESET_GAME_CORPUS_VERSION,
        },
        "scalar": {
            "reward_update_compilation_seconds": scalar.compilation_seconds,
            "reward_summary_logical_bytes_per_lane": (
                scalar.reward_summary_logical_bytes_per_lane
            ),
            **scalar.summary,
        },
        "parallel_width_two": {
            "reward_update_compilation_seconds": parallel.compilation_seconds,
            **parallel.summary,
        },
    }
    args.output_directory.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_directory / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()
