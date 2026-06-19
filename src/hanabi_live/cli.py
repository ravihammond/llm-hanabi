from __future__ import annotations

import argparse
import copy
import json
import os
import secrets
import sys
import webbrowser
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
from hanabi_live.control_api import (
    ControlApiError,
    CreatedSingleGame,
    OpenedReplay,
    ResearchControlClient,
)
from hanabi_live.doctor import run_doctor
from hanabi_live.replay import ReplayOpenError, load_saved_replay
from hanabi_live.single_game import run_single_game_acceptance_slice
from hanabi_live.stack import DockerComposeStack


def main(argv: Sequence[str] | None = None) -> int:
    """Run the hanabi-live command."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "play":
            return _run_play(args)
        if args.command == "doctor":
            return _run_doctor()
        if args.command == "replay" and args.replay_command == "open":
            return _run_replay_open(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ReplayOpenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ControlApiError as exc:
        print(
            f"error: failed to import/open Saved Replay via local control API: {exc}",
            file=sys.stderr,
        )
        return 1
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
    if not args.no_start_stack:
        created_game = _start_stack_and_create_single_game(args, payload)
        print(f"created single_game: {created_game.game_id}")
        for roster_player_id, join_link in sorted(created_game.join_links.items()):
            print(f"join {roster_player_id}: {join_link}")
        replay_path = run_single_game_acceptance_slice(
            created_game=created_game,
            payload=payload,
            replay_dir=Path(args.replay_dir),
        )
        print(f"replay written: {replay_path}")
    return 0


def _run_doctor() -> int:
    result = run_doctor()
    for line in result.lines:
        print(line)
    return 0 if result.ok else 1


def _run_replay_open(args: argparse.Namespace) -> int:
    replay = load_saved_replay(Path(args.path))
    opened = _start_stack_and_open_replay(args, replay)
    print(f"replay url: {opened.replay_url}")
    if not args.no_browser:
        webbrowser.open(opened.replay_url)
    return 0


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
    play.add_argument("--replay-dir", default="artifacts/hanabi-live/replays")
    play.add_argument("--compose-file", default="docker-compose.hanabi-live.yml")
    play.add_argument("--control-port", type=int, default=8765)
    play.add_argument("--no-start-stack", action="store_true")

    replay = subparsers.add_parser("replay")
    replay_subparsers = replay.add_subparsers(dest="replay_command")
    replay_open = replay_subparsers.add_parser("open")
    replay_open.add_argument("path")
    replay_open.add_argument("--compose-file", default="docker-compose.hanabi-live.yml")
    replay_open.add_argument("--control-port", type=int, default=8765)
    replay_open.add_argument("--no-browser", action="store_true")

    subparsers.add_parser("doctor")
    return parser


def _start_stack_and_create_single_game(
    args: argparse.Namespace, payload: dict
) -> CreatedSingleGame:
    stack, admin_token = _prepare_control_api_stack(args)
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    return client.create_single_game(payload)


def _start_stack_and_open_replay(
    args: argparse.Namespace, replay: dict
) -> OpenedReplay:
    stack, admin_token = _prepare_control_api_stack(args)
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    return client.open_replay(replay)


def _prepare_control_api_stack(
    args: argparse.Namespace,
) -> tuple[DockerComposeStack, str]:
    stack = DockerComposeStack(
        compose_file=Path(args.compose_file),
        control_port=args.control_port,
    )
    existing_token = os.environ.get("HANABI_LIVE_ADMIN_TOKEN")
    if _stack_is_running(stack):
        if not existing_token:
            raise RuntimeError(
                "Local Hanabi.live control API is already running; set "
                "HANABI_LIVE_ADMIN_TOKEN to that stack's admin token before reusing it."
            )
        return stack, existing_token

    admin_token = secrets.token_urlsafe(32)
    prior_token = os.environ.get("HANABI_LIVE_ADMIN_TOKEN")
    prior_port = os.environ.get("HANABI_LIVE_CONTROL_PORT")
    os.environ["HANABI_LIVE_ADMIN_TOKEN"] = admin_token
    os.environ["HANABI_LIVE_CONTROL_PORT"] = str(args.control_port)
    try:
        stack.start()
    finally:
        _restore_env_var("HANABI_LIVE_ADMIN_TOKEN", prior_token)
        _restore_env_var("HANABI_LIVE_CONTROL_PORT", prior_port)
    return stack, admin_token


def _stack_is_running(stack: DockerComposeStack) -> bool:
    return bool(getattr(stack, "is_control_api_running", lambda: False)())


def _restore_env_var(name: str, prior_value: str | None) -> None:
    if prior_value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = prior_value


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
