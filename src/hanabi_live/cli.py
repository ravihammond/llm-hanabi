from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Sequence

from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
from hanabi_live.config import (
    ConfigError,
    apply_dot_path_override,
    attach_layout,
    load_config,
    parse_override_value,
    resolve_play_config,
)
from hanabi_live.doctor import run_doctor


def main(argv: Sequence[str] | None = None) -> int:
    """Run the hanabi-live command."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "play":
            return _run_play(args)
        if args.command == "doctor":
            return _run_doctor()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2


def _run_play(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    named_overrides = {
        "mode": args.mode,
        "game.seed": args.seed,
        "game.game_index": args.game_index,
        "game.identity_display": args.identity_display,
        "game.chat_enabled": args.chat_enabled,
    }
    dot_path_overrides = [
        _parse_set_override(raw_override) for raw_override in args.set_overrides
    ]
    seed_was_generated = not _has_explicit_seed_after_overrides(
        config,
        named_overrides=named_overrides,
        dot_path_overrides=dot_path_overrides,
    )
    resolved = resolve_play_config(
        config,
        named_overrides=named_overrides,
        dot_path_overrides=dot_path_overrides,
    )
    game = resolved["game"]
    if seed_was_generated:
        print(f"generated seed: {game['seed']}")
    print(f"resolved Game Seed: {game['game_seed']}")

    layout = resolve_seeded_initial_layout(
        game["game_seed"],
        num_players=len(resolved["roster_players"]),
    )
    payload = attach_layout(resolved, layout)
    if args.write_artifact:
        artifact_path = Path(args.write_artifact)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return 0


def _run_doctor() -> int:
    result = run_doctor()
    for line in result.lines:
        print(line)
    return 0 if result.ok else 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hanabi-live")
    subparsers = parser.add_subparsers(dest="command")

    play = subparsers.add_parser("play")
    play.add_argument("--config", required=True)
    play.add_argument("--mode", choices=["single_game", "pregame_table"])
    play.add_argument("--seed", type=int)
    play.add_argument("--game-index", type=int)
    play.add_argument("--identity-display", choices=["anonymous", "show_display_names"])
    play.add_argument(
        "--chat-enabled", dest="chat_enabled", action="store_true", default=None
    )
    play.add_argument("--no-chat-enabled", dest="chat_enabled", action="store_false")
    play.add_argument("--set", dest="set_overrides", action="append", default=[])
    play.add_argument("--write-artifact")

    subparsers.add_parser("doctor")
    return parser


def _parse_set_override(raw_override: str) -> tuple[str, object]:
    if "=" not in raw_override:
        raise ConfigError("--set overrides must use dot.path=value syntax.")
    path, raw_value = raw_override.split("=", 1)
    return path, parse_override_value(raw_value)


def _has_explicit_seed_after_overrides(
    config: dict,
    *,
    named_overrides: dict[str, object],
    dot_path_overrides: list[tuple[str, object]],
) -> bool:
    config_after_overrides = copy.deepcopy(config)
    for path, value in named_overrides.items():
        if value is not None:
            apply_dot_path_override(config_after_overrides, path, value)
    for path, value in dot_path_overrides:
        apply_dot_path_override(config_after_overrides, path, value)

    raw_game = config_after_overrides.get("game")
    return isinstance(raw_game, dict) and raw_game.get("seed") is not None


if __name__ == "__main__":
    raise SystemExit(main())
