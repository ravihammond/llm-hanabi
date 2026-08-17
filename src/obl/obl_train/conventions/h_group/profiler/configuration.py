"""Parse the installed profiler command into workload and shared ownership."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass

from .boundary_catalogue import BoundaryCatalogueInspectionConfig

DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 5.0
DEFAULT_SAMPLE_INTERVAL_SECONDS = 0.25
DEFAULT_TERMINATION_GRACE_SECONDS = 2.0

_ALIASES = (
    ("--seed", "--run-seed"),
    ("--turn", "--replay-boundary"),
    ("--preset-actions", "--preset-action-ids"),
)


@dataclass(frozen=True)
class SharedCommandOptions:
    """Output and supervision controls shared by profiler workloads."""

    json_output: str | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    heartbeat_interval_seconds: float = DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    sample_interval_seconds: float = DEFAULT_SAMPLE_INTERVAL_SECONDS
    termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS

    def __post_init__(self) -> None:
        """Reject operational limits outside the command contract."""

        timing_limits = (
            self.timeout_seconds,
            self.heartbeat_interval_seconds,
            self.sample_interval_seconds,
            self.termination_grace_seconds,
        )
        if not all(
            type(value) in (int, float) and math.isfinite(value) and value > 0
            for value in timing_limits
        ):
            raise ValueError("profiler timing limits must be positive and finite")


@dataclass(frozen=True)
class ProfilerCommandConfig:
    """Command-private envelope around one closed workload configuration."""

    workload: BoundaryCatalogueInspectionConfig
    shared: SharedCommandOptions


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


def _option_was_supplied(arguments: tuple[str, ...], names: tuple[str, ...]) -> bool:
    """Return whether any spelling of one logical option was supplied."""

    return any(
        argument == name or argument.startswith(f"{name}=")
        for argument in arguments
        for name in names
    )


def _reject_duplicate_aliases(
    parser: argparse.ArgumentParser,
    arguments: tuple[str, ...],
) -> None:
    """Reject duplicate logical options instead of applying precedence."""

    for names in _ALIASES:
        supplied = sum(
            argument == name or argument.startswith(f"{name}=")
            for argument in arguments
            for name in names
        )
        if supplied > 1:
            parser.error(f"{names[0]} was supplied more than once through aliases")


def _add_boundary_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the Boundary Catalogue Inspection coordinates to the parser."""

    parser.add_argument(
        "--inspect-boundary",
        action="store_true",
        help="inspect one unchanged Replay Boundary and catalogue legal actions",
    )
    parser.add_argument(
        "--seed", "--run-seed", dest="run_seed", type=_non_negative, default=0,
        metavar="NUMBER",
    )
    parser.add_argument(
        "--game-index", type=_non_negative, default=0, metavar="NUMBER"
    )
    parser.add_argument(
        "--turn", "--replay-boundary", dest="replay_boundary", type=_non_negative,
        default=0, metavar="NUMBER",
    )
    parser.add_argument(
        "--preset-actions",
        "--preset-action-ids",
        dest="preset_action_ids",
        type=_preset_actions,
        required=True,
        metavar="ACTIONS",
        help=(
            "comma-separated action IDs; only the requested Replay Boundary "
            "prefix is replayed; pass an empty value for boundary zero"
        ),
    )
    parser.add_argument(
        "--num-players", type=int, choices=(2, 3, 4, 5), default=2,
        metavar="COUNT",
    )
    parser.add_argument(
        "--show-search-choices",
        action="store_true",
        help="Show how uncertain choices were explored.",
    )


def _add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    """Add output and supervision controls to the parser."""

    parser.add_argument(
        "--json-output",
        default=None,
        metavar="PATH",
        help="write the versioned report envelope as JSON",
    )
    parser.add_argument(
        "--timeout-seconds", type=_positive_float, default=DEFAULT_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help="maximum time allowed for the whole command (default: 120 seconds)",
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


def _parser() -> argparse.ArgumentParser:
    """Build the installed Boundary Catalogue Inspection parser."""

    parser = argparse.ArgumentParser(
        prog="hsm-profiler",
        description=(
            "Explain one Hanabi turn by inspecting its Replay Boundary: show "
            "observer beliefs, catalogue every legal action, and report work."
        ),
    )
    _add_boundary_arguments(parser)
    _add_shared_arguments(parser)
    return parser


def parse_profile_args(
    argv: tuple[str, ...] | list[str] | None = None,
) -> ProfilerCommandConfig:
    """Parse one explicit or compatibility boundary command invocation."""

    arguments = tuple(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    _reject_duplicate_aliases(parser, arguments)
    args = parser.parse_args(arguments)
    if not args.inspect_boundary and not _option_was_supplied(
        arguments, _ALIASES[2]
    ):
        parser.error("choose --inspect-boundary and supply --preset-actions")
    try:
        workload = BoundaryCatalogueInspectionConfig(
            run_seed=args.run_seed,
            game_index=args.game_index,
            replay_boundary=args.replay_boundary,
            preset_action_ids=args.preset_action_ids[: args.replay_boundary],
            num_players=args.num_players,
            include_search_choices=args.show_search_choices,
        )
        shared = SharedCommandOptions(
            json_output=args.json_output,
            timeout_seconds=args.timeout_seconds,
            heartbeat_interval_seconds=args.heartbeat_interval_seconds,
            sample_interval_seconds=args.sample_interval_seconds,
            termination_grace_seconds=args.termination_grace_seconds,
        )
    except ValueError as error:
        parser.error(str(error))
    return ProfilerCommandConfig(workload=workload, shared=shared)
