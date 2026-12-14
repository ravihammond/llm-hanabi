"""Command-line configuration for the forward HSM profiler."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from rl.game.action_prefix import parse_action_prefix


@dataclass(frozen=True)
class ProfilerConfig:
    """One timing, inspection, worker, or explicit game-capture invocation."""

    inspect_boundary: bool
    num_games: int
    num_players: int
    disable_hsm: bool
    seed: int
    game_index: int
    turn: int
    preset_actions: tuple[int, ...]
    json_output: str | None
    serve: bool = False
    socket: str | None = None
    capture_game: bool = False
    capture_all: bool = False
    regenerate: bool = False


def _non_negative(value: str) -> int:
    """Parse a non-negative command-line integer.

    Args:
        value: Integer text supplied on the command line.

    Returns:
        The parsed non-negative integer.

    Raises:
        argparse.ArgumentTypeError: The integer is negative.
        ValueError: The text is not an integer.
    """
    # Convert the input before checking that it describes a valid coordinate.
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _positive(value: str) -> int:
    """Parse a positive command-line integer.

    Args:
        value: Integer text supplied on the command line.

    Returns:
        The parsed positive integer.

    Raises:
        argparse.ArgumentTypeError: The integer is zero or negative.
        ValueError: The text is not an integer.
    """
    # A workload must contain at least one game after parsing its size.
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _player_count(value: str) -> int:
    """Parse a supported standard-Hanabi player count.

    Args:
        value: Integer text supplied on the command line.

    Returns:
        A player count supported by the semantic runtime.

    Raises:
        argparse.ArgumentTypeError: The player count is unsupported.
        ValueError: The text is not an integer.
    """
    # Choose a supported topology before any runtime is constructed.
    parsed = int(value)
    if parsed not in (2, 3, 4, 5):
        raise argparse.ArgumentTypeError("num players must be between 2 and 5")
    return parsed


def _parser() -> argparse.ArgumentParser:
    """Build the shared parser for each distinct profiler workload.

    Returns:
        A parser with mutually exclusive modes and shared game coordinates.
    """
    # Select one workload before reading the coordinates that describe its game.
    parser = argparse.ArgumentParser(prog="hsm-profiler")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--time-rollout", action="store_true")
    mode.add_argument("--inspect-boundary", action="store_true")
    mode.add_argument("--serve", action="store_true")
    mode.add_argument(
        "--capture-game",
        action="store_true",
        help="save a reviewed prefix to approved/games/ by default",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="regenerate the matching approved game using its saved actions",
    )
    parser.add_argument(
        "--all",
        dest="capture_all",
        action="store_true",
        help="regenerate every approved game after one confirmation (implies --regenerate)",
    )
    parser.add_argument("--socket")
    parser.add_argument("--num-games", type=_positive)
    parser.add_argument("--num-players", type=_player_count)
    parser.add_argument("--disable-hsm", action="store_true")
    parser.add_argument(
        "--seed",
        type=_non_negative,
        help="Game Seed (rollout: starting corpus seed; default: 0)",
    )
    parser.add_argument("--game-index", type=_non_negative)
    parser.add_argument(
        "--turn",
        type=_non_negative,
        help="completed actions (capture defaults to the action count; otherwise 0)",
    )
    parser.add_argument("--preset-actions", type=parse_action_prefix)
    parser.add_argument(
        "--json-output",
        help="output file; capture confirms replacement outside approved/",
    )
    return parser


def _validate_regeneration(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Reject regeneration options that would override saved game inputs.

    Args:
        parser: Command parser used to report argument errors.
        args: Parsed arguments before ordinary defaults have been restored.

    Raises:
        SystemExit: Regeneration is combined with another mode or input override.
    """
    # Explicit defaults must not silently override the saved action history.
    if not (args.regenerate or args.capture_all):
        return
    option = "--all" if args.capture_all else "--regenerate"
    if not args.capture_game:
        parser.error(f"{option} requires --capture-game")
    selectors = (
        "num_games",
        "turn",
        "preset_actions",
        "json_output",
    )
    if args.capture_all:
        selectors += ("num_players", "seed", "game_index")
    conflicts = [
        "--" + name.replace("_", "-")
        for name in selectors
        if getattr(args, name) is not None
    ]
    if conflicts:
        parser.error(f"{option} cannot be combined with " + ", ".join(conflicts))


def parse_args(argv: list[str] | tuple[str, ...] | None = None) -> ProfilerConfig:
    """Parse the workload and require an exact boundary for inspection or capture.

    Args:
        argv: Command arguments, or None to read the current process arguments.

    Returns:
        Validated profiler configuration without performing any computation.
    """
    # Reject incomplete requests before the command loads the semantic runtime.
    parser = _parser()
    args = parser.parse_args(argv)
    _validate_regeneration(parser, args)
    actions = args.preset_actions or ()
    turn = args.turn
    if turn is None:
        turn = len(actions) if args.capture_game else 0
    if (args.inspect_boundary or args.capture_game) and turn != len(actions):
        parser.error("--turn must equal the number of --preset-actions")
    if args.capture_game and args.disable_hsm:
        parser.error("--capture-game requires HSM; remove --disable-hsm")
    if args.serve and not args.socket:
        parser.error("--serve requires --socket")
    if args.socket and not args.serve:
        parser.error("--socket requires --serve")
    return ProfilerConfig(
        inspect_boundary=args.inspect_boundary,
        num_games=args.num_games or 10,
        num_players=args.num_players or 5,
        disable_hsm=args.disable_hsm,
        seed=args.seed or 0,
        game_index=args.game_index or 0,
        turn=turn,
        preset_actions=actions,
        json_output=args.json_output,
        serve=args.serve,
        socket=args.socket,
        capture_game=args.capture_game,
        capture_all=args.capture_all,
        regenerate=args.regenerate or args.capture_all,
    )
