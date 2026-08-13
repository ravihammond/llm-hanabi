"""Parse and validate installed profiler command coordinates."""

from __future__ import annotations

import argparse
import math
import sys

from .model import ProfileConfig
from .supervision_models import (
    DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
    DEFAULT_SAMPLE_INTERVAL_SECONDS,
    DEFAULT_TERMINATION_GRACE_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
)


def _non_negative(value: str) -> int:
    """Parse a command-line integer constrained to non-negative values."""

    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _positive_float(value: str) -> float:
    """Parse a command-line finite float constrained to positive values."""

    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive and finite")
    return parsed


def _preset_actions(value: str) -> tuple[int, ...]:
    """Parse one comma-separated Canonical Action ID sequence."""

    if not value:
        return ()
    try:
        return tuple(int(action_id) for action_id in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "preset actions must be comma-separated integer IDs"
        ) from error


def parse_profile_args(
    argv: tuple[str, ...] | list[str] | None = None,
) -> ProfileConfig:
    """Parse the installed standard-Hanabi profiler command."""

    arguments = tuple(sys.argv[1:] if argv is None else argv)
    # Preserve coordinate spellings that remain part of the command contract.
    argv = tuple(
        {
            "--run-seed": "--seed",
            "--replay-boundary": "--turn",
            "--preset-action-ids": "--preset-actions",
        }.get(argument, argument)
        for argument in arguments
    )

    parser = argparse.ArgumentParser(
        prog="hsm-profiler",
        description=(
            "Explain one Hanabi turn: what the observer believes, how every "
            "action is classified, and how much work the calculation required."
        ),
    )
    parser.add_argument(
        "--seed",
        dest="run_seed",
        type=_non_negative,
        default=0,
        metavar="NUMBER",
        help="number used to reproduce a series of games (default: 0)",
    )
    parser.add_argument(
        "--game-index",
        type=_non_negative,
        default=0,
        metavar="NUMBER",
        help="game within that reproducible series (default: 0)",
    )
    parser.add_argument(
        "--turn",
        type=_non_negative,
        default=0,
        metavar="NUMBER",
        help="number of earlier actions to replay before the explained turn",
    )
    parser.add_argument(
        "--preset-actions",
        dest="preset_action_ids",
        type=_preset_actions,
        required=True,
        metavar="ACTIONS",
        help=(
            "comma-separated action IDs for earlier turns; pass an empty value "
            "for the first turn"
        ),
    )
    parser.add_argument(
        "--num-players",
        type=int,
        choices=(2, 3, 4, 5),
        default=2,
        metavar="COUNT",
        help="number of players; this command supports 2 through 5",
    )
    parser.add_argument(
        "--show-search-choices",
        dest="hsm_detail",
        action="store_const",
        const="decisions",
        default=None,
        help="Show how uncertain choices were explored.",
    )
    parser.add_argument(
        "--json-output",
        default=None,
        metavar="PATH",
        help="write the versioned report envelope as JSON",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=_positive_float,
        default=DEFAULT_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=(
            "maximum time allowed for the whole command "
            f"(default: {DEFAULT_TIMEOUT_SECONDS:g} seconds)"
        ),
    )
    parser.add_argument(
        "--heartbeat-interval-seconds",
        type=_positive_float,
        default=DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
        metavar="SECONDS",
        help="time between redirected progress updates (default: 5 seconds)",
    )
    parser.add_argument(
        "--sample-interval-seconds",
        type=_positive_float,
        default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
        metavar="SECONDS",
        help="time between memory-use checks (default: 0.25 seconds)",
    )
    parser.add_argument(
        "--termination-grace-seconds",
        type=_positive_float,
        default=DEFAULT_TERMINATION_GRACE_SECONDS,
        metavar="SECONDS",
        help="time allowed for a clean stop (default: 2 seconds)",
    )
    args = parser.parse_args(argv)
    try:
        return ProfileConfig(
            run_seed=args.run_seed,
            game_index=args.game_index,
            replay_boundary=args.turn,
            preset_action_ids=args.preset_action_ids,
            num_players=args.num_players,
            hsm_detail=args.hsm_detail,
            json_output=args.json_output,
            timeout_seconds=args.timeout_seconds,
            heartbeat_interval_seconds=args.heartbeat_interval_seconds,
            sample_interval_seconds=args.sample_interval_seconds,
            termination_grace_seconds=args.termination_grace_seconds,
        )
    except ValueError as error:
        parser.error(str(error))
