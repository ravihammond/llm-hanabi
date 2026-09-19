"""Parse live play arguments and resolve their configuration overrides."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Sequence

from rl.game.action_prefix import parse_action_prefix

from hanabi_live import timing
from hanabi_live.action_codec import decode_action_prefix
from hanabi_live.config import (
    ConfigError,
    apply_dot_path_override,
    load_config,
    parse_override_value,
    parse_player_override,
    resolve_play_config,
)
from hanabi_live.single_game import DEFAULT_BOT_ACTION_DELAY_SECONDS

_PLAY_DEFAULT_COMMANDS = {"play", "replay", "doctor"}
_DEFAULT_PLAY_CONFIG = {"mode": "single_game", "game": {}}
_UNIFIED_SEAT_NAMES = ("Alice", "Bob", "Cathy", "Donald", "Emily", "Felix")


def _resolve_play_options(args: argparse.Namespace) -> tuple[dict, bool]:
    """Resolve configuration and roster overrides before starting any resources.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Resolved configuration and whether its seed was generated.
    """

    # Resolve overrides before starting any external live-game resources.
    _validate_unified_args(args)
    with timing.span("config.load"):
        config = (
            _unified_play_config(getattr(args, "num_players", None))
            if getattr(args, "unified", False)
            else _load_play_config(args.config)
        )
    named_overrides = {
        "mode": args.mode,
        "anonymous": args.anonymous,
        "game.seed": args.seed,
        "game.game_index": args.game_index,
        "game.identity_display": args.identity_display,
        "game.chat_enabled": args.chat_enabled,
    }
    dot_path_overrides = [_parse_set_override(value) for value in args.set_overrides]
    seed_was_generated = not _has_explicit_seed_after_overrides(
        config,
        named_overrides=named_overrides,
        dot_path_overrides=dot_path_overrides,
    )
    with timing.span("config.resolve"):
        resolved = resolve_play_config(
            config,
            named_overrides=named_overrides,
            dot_path_overrides=dot_path_overrides,
            player_overrides=_parse_player_overrides(
                args, fill_missing_defaults=args.config is None
            ),
        )
        _validate_play_options(args, resolved)
    return resolved, seed_was_generated


def _validate_play_options(args: argparse.Namespace, resolved: dict) -> None:
    """Reject unsupported lifecycle and delay settings before startup.

    Args:
        args: Parsed command-line arguments.
        resolved: Normalized play configuration.
    """

    # Reject lifecycle combinations that cannot support the requested actions.
    if getattr(args, "preset_actions", None) is not None:
        if resolved["mode"] != "single_game" or any(
            player["type"] != "human" for player in resolved["roster_players"]
        ):
            raise ConfigError("--preset-actions requires an all-human Single Game.")
    if getattr(args, "profile", False) and resolved["mode"] != "single_game":
        raise ConfigError("Lifecycle profiling currently requires mode: single_game.")
    if args.bot_action_delay < 0:
        raise ConfigError("--bot-action-delay must be non-negative.")
    if (
        not args.no_start_stack
        and resolved["mode"] != "single_game"
        and args.pregame_games <= 0
    ):
        raise ConfigError("--pregame-games must be a positive integer.")


def _attach_preset_actions(args: argparse.Namespace, payload: dict) -> None:
    """Translate an explicit startup prefix into ordinary authority actions.

    Args:
        args: Parsed command-line arguments.
        payload: Game configuration and authoritative layout payload.
    """

    # Decode against the resolved physical deck and player count.
    action_ids = getattr(args, "preset_actions", None)
    if action_ids is None:
        return
    try:
        payload["initial_actions"] = decode_action_prefix(
            action_ids,
            num_players=len(payload["roster_players"]),
            deck_size=len(payload["seeded_initial_layout"]["deck_order"]),
        )
    except ValueError as error:
        raise ConfigError(str(error)) from error


def _build_parser() -> argparse.ArgumentParser:
    """Build the installed command's lifecycle and diagnostic argument groups.

    Returns:
        Parser containing the supported live command groups.
    """

    # Keep lifecycle commands and replay subcommands under the installed CLI.
    parser = argparse.ArgumentParser(
        prog="hanabi-live",
        epilog="Unified manual game: hanabi-live --unified --num-players 5",
    )
    subparsers = parser.add_subparsers(dest="command")

    play = subparsers.add_parser("play")
    _add_play_arguments(play)

    profile = subparsers.add_parser("profile")
    profile.add_argument("--config", required=True)
    profile.add_argument("--replay-dir", default="artifacts/hanabi-live/replays")
    profile.add_argument("--compose-file", default="docker-compose.hanabi-live.yml")
    profile.add_argument("--control-port", type=int, default=8081)

    replay = subparsers.add_parser("replay")
    replay_subparsers = replay.add_subparsers(dest="replay_command")
    replay_open = replay_subparsers.add_parser("open")
    replay_open.add_argument("path")
    replay_open.add_argument("--compose-file", default="docker-compose.hanabi-live.yml")
    replay_open.add_argument("--control-port", type=int, default=8081)
    replay_open.add_argument("--no-browser", action="store_true")

    build = subparsers.add_parser("build")
    build.add_argument("--compose-file", default="docker-compose.hanabi-live.yml")

    subparsers.add_parser("doctor")
    return parser


def _add_play_arguments(play: argparse.ArgumentParser) -> None:
    """Add configuration overrides and resource options for live play.

    Args:
        play: Argument parser for the live play command.
    """

    # Retain option names and defaults used by existing live launch commands.
    play.add_argument("--unified", action="store_true")
    play.add_argument("--num-players", type=int)
    play.add_argument("--config")
    play.add_argument("--mode", choices=["single_game", "pregame_table"])
    play.add_argument("--seed", type=int)
    play.add_argument("--preset-actions", type=parse_action_prefix)
    play.add_argument("--game-index", type=int)
    play.add_argument(
        "--identity-display",
        choices=["anonymous", "seat_names", "show_display_names"],
    )
    play.add_argument(
        "--anonymous",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    play.add_argument(
        "--chat-enabled", dest="chat_enabled", action="store_true", default=None
    )
    play.add_argument("--no-chat-enabled", dest="chat_enabled", action="store_false")
    play.add_argument("--set", dest="set_overrides", action="append", default=[])
    for player_number in range(1, 7):
        play.add_argument(f"--player{player_number}")
    play.add_argument("--write-artifact")
    play.add_argument("--replay-dir", default="artifacts/hanabi-live/replays")
    play.add_argument("--pregame-games", type=int, default=2)
    play.add_argument("--compose-file", default="docker-compose.hanabi-live.yml")
    play.add_argument("--control-port", type=int, default=8081)
    play.add_argument("--no-start-stack", action="store_true")
    play.add_argument("--no-browser", action="store_true")
    play.add_argument("--game-timeout", type=float)
    play.add_argument(
        "--bot-action-delay",
        type=float,
        default=DEFAULT_BOT_ACTION_DELAY_SECONDS,
    )


def _normalize_argv(argv: Sequence[str] | None) -> list[str] | None:
    """Insert the default play command for top-level options.

    Args:
        argv: Explicit command arguments, or None to use process arguments.

    Returns:
        Argument list with the default play command inserted when needed.
    """

    # Top-level option flags imply play while explicit commands pass through.
    if argv is None:
        raw_args = sys.argv[1:]
    else:
        raw_args = list(argv)
    if not raw_args:
        return raw_args
    if raw_args[0] in _PLAY_DEFAULT_COMMANDS or raw_args[0] in {"-h", "--help"}:
        return raw_args
    if raw_args[0].startswith("-"):
        return ["play", *raw_args]
    return raw_args


def _load_play_config(config_path: str | None) -> dict:
    """Read the requested configuration or return the default Single Game.

    Args:
        config_path: Optional model configuration path.

    Returns:
        Loaded play configuration or a fresh copy of the default.
    """

    # Return an independent default mapping for each config-free invocation.
    if config_path is None:
        return copy.deepcopy(_DEFAULT_PLAY_CONFIG)
    return load_config(Path(config_path))


def _unified_play_config(num_players: int | None) -> dict:
    """Build the fixed local-human roster used by unified manual play.

    Args:
        num_players: Number of physical player seats.

    Returns:
        Unified single-game configuration with fixed local-human seats.
    """

    # Bind each local human to its named physical seat.
    if num_players is None:
        raise ConfigError("--unified requires --num-players.")
    if not 2 <= num_players <= len(_UNIFIED_SEAT_NAMES):
        raise ConfigError("--num-players must be between 2 and 6.")
    return {
        "mode": "single_game",
        "unified": True,
        "game": {
            "identity_display": "seat_names",
            "seat_display_names": list(_UNIFIED_SEAT_NAMES[:num_players]),
        },
        "players": [
            {"human": {"location": "local", "required_seat": seat}}
            for seat in range(num_players)
        ],
    }


def _validate_unified_args(args: argparse.Namespace) -> None:
    """Reject incompatible overrides before constructing a unified roster.

    Args:
        args: Parsed command-line arguments.
    """

    # Unified play constructs its own roster and forbids conflicting overrides.
    if not getattr(args, "unified", False):
        if getattr(args, "num_players", None) is not None:
            raise ConfigError("--num-players requires --unified.")
        return
    has_player_override = any(
        getattr(args, f"player{player_number}") is not None
        for player_number in range(1, 7)
    )
    if any(
        (
            args.config is not None,
            args.mode is not None,
            args.identity_display is not None,
            args.anonymous is not None,
            bool(args.set_overrides),
            has_player_override,
        )
    ):
        raise ConfigError(
            "--unified constructs its game without configuration overrides."
        )


def _parse_set_override(raw_override: str) -> tuple[str, object]:
    """Parse one dot-path configuration override.

    Args:
        raw_override: Dot-path assignment in key=value form.

    Returns:
        Configuration path and its parsed replacement value.
    """

    # Split once so replacement values may themselves contain equals signs.
    if "=" not in raw_override:
        raise ConfigError("--set overrides must use dot.path=value syntax.")
    path, raw_value = raw_override.split("=", 1)
    return path, parse_override_value(raw_value)


def _parse_player_overrides(
    args: argparse.Namespace, *, fill_missing_defaults: bool = False
) -> dict[int, object]:
    """Resolve player flags and fill omitted preceding human seats.

    Args:
        args: Parsed command-line arguments.
        fill_missing_defaults: Whether omitted preceding roster slots become humans.

    Returns:
        Replacement player definitions keyed by zero-based roster index.
    """

    # Fill only preceding omitted slots when configuration-free play requires it.
    overrides = {}
    highest_index = -1
    for player_number in range(1, 7):
        raw_value = getattr(args, f"player{player_number}", None)
        if raw_value is not None:
            index = player_number - 1
            overrides[index] = parse_player_override(raw_value)
            highest_index = index
    if fill_missing_defaults and highest_index >= 0:
        for index in range(highest_index + 1):
            overrides.setdefault(index, parse_player_override("human"))
    return overrides


def _has_explicit_seed_after_overrides(
    config: dict,
    *,
    named_overrides: dict[str, object],
    dot_path_overrides: list[tuple[str, object]],
) -> bool:
    """Determine whether the resolved seed was supplied by the user.

    Args:
        config: Play configuration before normalization.
        named_overrides: Named CLI override values by configuration path.
        dot_path_overrides: Ordered dot-path override assignments.

    Returns:
        Whether a non-None seed remains after applying the overrides.
    """

    # Replay override precedence on a copy before deciding to generate a seed.
    config_after_overrides = copy.deepcopy(config)
    for path, value in named_overrides.items():
        if value is not None:
            apply_dot_path_override(config_after_overrides, path, value)
    for path, value in dot_path_overrides:
        apply_dot_path_override(config_after_overrides, path, value)

    raw_game = config_after_overrides.get("game")
    return isinstance(raw_game, dict) and raw_game.get("seed") is not None
