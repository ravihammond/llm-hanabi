from __future__ import annotations

import argparse
import copy
import json
import os
import secrets
import signal
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from hanabi_live.adapters.jaxmarl_layout import resolve_seeded_initial_layout
from hanabi_live.cloudflare import CloudflareQuickTunnel
from hanabi_live.config import (
    ConfigError,
    apply_dot_path_override,
    attach_layout,
    load_config,
    parse_player_override,
    parse_override_value,
    resolve_play_config,
)
from hanabi_live.control_api import (
    CreatedBotJoinSession,
    ControlApiError,
    CreatedPregameTable,
    CreatedSingleGame,
    OpenedReplay,
    ResearchControlClient,
)
from hanabi_live.doctor import check_hanabi_live_stack, run_doctor
from hanabi_live.pregame_table import run_pregame_table_acceptance_slice
from hanabi_live.replay import ReplayOpenError, load_saved_replay
from hanabi_live.single_game import (
    DEFAULT_BOT_ACTION_DELAY_SECONDS,
    run_single_game_live_slice,
)
from hanabi_live.stack import DockerComposeStack, NativeHanabiLiveStack
from hanabi_live.willflame import (
    DockerComposeWillflameRuntime,
    NativeWillflameRuntime,
    WillflameRuntimeSpec,
)

_PLAY_DEFAULT_COMMANDS = {"play", "replay", "doctor"}
_DEFAULT_PLAY_CONFIG = {"mode": "single_game", "game": {}}
_ACTIVE_SETUP_REPORTER = None
_ACTIVE_SETUP_REPORTER_LOCK = threading.RLock()
_SETUP_RUNNING_FRAMES = (": ", "..", " :", "\u02d9\u02d9")
_SETUP_ANIMATION_INTERVAL_SECONDS = 0.16


@dataclass
class RemoteJoinAccess:
    """Remote join access resources for one play session."""

    tunnel: CloudflareQuickTunnel

    @property
    def public_base_url(self) -> str | None:
        """Return the verified public join base URL."""

        return self.tunnel.public_base_url

    def shutdown(self) -> None:
        """Stop remote join resources."""

        self.tunnel.shutdown()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the hanabi-live command."""

    parser = _build_parser()
    args = parser.parse_args(_normalize_argv(argv))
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
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 2


def _run_play(args: argparse.Namespace) -> int:
    config = _load_play_config(args.config)
    named_overrides = {
        "mode": args.mode,
        "anonymous": args.anonymous,
        "game.seed": args.seed,
        "game.game_index": args.game_index,
        "game.identity_display": args.identity_display,
        "game.chat_enabled": args.chat_enabled,
    }
    dot_path_overrides = [
        _parse_set_override(raw_override) for raw_override in args.set_overrides
    ]
    player_overrides = _parse_player_overrides(
        args,
        fill_missing_defaults=args.config is None,
    )
    seed_was_generated = not _has_explicit_seed_after_overrides(
        config,
        named_overrides=named_overrides,
        dot_path_overrides=dot_path_overrides,
    )
    resolved = resolve_play_config(
        config,
        named_overrides=named_overrides,
        dot_path_overrides=dot_path_overrides,
        player_overrides=player_overrides,
    )
    game = resolved["game"]
    if args.bot_action_delay < 0:
        raise ConfigError("--bot-action-delay must be non-negative.")

    layout = resolve_seeded_initial_layout(
        game["game_seed"],
        num_players=len(resolved["roster_players"]),
    )
    payload = attach_layout(resolved, layout)
    _print_play_overview(payload, seed_was_generated=seed_was_generated)
    has_remote_human = _has_remote_human(payload)
    if args.write_artifact:
        artifact_path = Path(args.write_artifact)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _print_done("Wrote resolved play artifact", str(artifact_path))
    if not args.no_start_stack and payload["mode"] == "single_game":
        _print_section("Setup")
        with _setup_reporter_for_payload(payload):
            if has_remote_human:
                created_game, control_client, tunnel, stack, owns_stack = (
                    _start_stack_create_game_and_maybe_tunnel(
                        args,
                        payload,
                    )
                )
            else:
                created_game, control_client, stack, owns_stack = (
                    _start_stack_and_create_single_game(args, payload)
                )
                tunnel = None
        interrupted = False
        try:
            if has_remote_human:
                assert tunnel is not None
                _print_remote_setup_summary(created_game, payload, tunnel)
                if not args.no_browser:
                    _open_local_human_links(created_game, payload)
            else:
                _print_section("Ready")
                _print_join_links(created_game, payload, tunnel=None, locations={"local"})
                if not args.no_browser:
                    _open_local_human_links(created_game, payload)
            if not _has_bot_player(payload):
                _wait_for_manual_single_game()
                return 0
            willflame_specs = _mint_willflame_specs(
                control_client,
                session_id=created_game.game_id,
                payload=payload,
            )
            live_slice_kwargs = {
                "created_game": created_game,
                "payload": payload,
                "replay_dir": Path(args.replay_dir),
                "control_client": control_client,
                "timeout_seconds": args.game_timeout,
                "bot_action_delay_seconds": args.bot_action_delay,
            }
            if willflame_specs:
                live_slice_kwargs["willflame_runtime"] = _build_willflame_runtime(
                    args,
                    replay_dir=Path(args.replay_dir),
                )
                live_slice_kwargs["willflame_specs"] = willflame_specs
            replay_path = run_single_game_live_slice(**live_slice_kwargs)
            _print_done("replay written", str(replay_path))
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            _cleanup_play_session(
                tunnel=tunnel,
                stack=stack,
                interrupted=interrupted,
                owns_stack=owns_stack,
            )
    elif not args.no_start_stack:
        _print_section("Setup")
        if args.pregame_games <= 0:
            raise ConfigError("--pregame-games must be a positive integer.")
        with _setup_reporter_for_payload(payload):
            if has_remote_human:
                created_table, control_client, tunnel, stack, owns_stack = (
                    _start_stack_create_table_and_maybe_tunnel(
                        args,
                        payload,
                    )
                )
            else:
                created_table, control_client, stack, owns_stack = (
                    _start_stack_and_create_pregame_table(args, payload)
                )
                tunnel = None
        interrupted = False
        try:
            if has_remote_human:
                assert tunnel is not None
                _print_remote_setup_summary(created_table, payload, tunnel)
                if not args.no_browser:
                    _open_local_human_links(created_table, payload)
            else:
                _print_section("Ready")
                _print_key_value(
                    "current game index", str(created_table.current_game_index)
                )
                _print_join_links(created_table, payload, tunnel=None, locations={"local"})
                if not args.no_browser:
                    _open_local_human_links(created_table, payload)
            willflame_specs = _mint_willflame_specs(
                control_client,
                session_id=created_table.table_id,
                payload=payload,
            )
            pregame_kwargs = {
                "created_table": created_table,
                "payload": payload,
                "replay_dir": Path(args.replay_dir),
                "games_to_complete": args.pregame_games,
                "layout_resolver": resolve_seeded_initial_layout,
                "layout_publisher": lambda layout_payload: control_client.update_pregame_table_layout(
                    created_table.table_id,
                    layout_payload,
                ),
            }
            if willflame_specs:
                pregame_kwargs["willflame_runtime"] = _build_willflame_runtime(
                    args,
                    replay_dir=Path(args.replay_dir),
                )
                pregame_kwargs["willflame_specs"] = willflame_specs
            manifest_path = run_pregame_table_acceptance_slice(**pregame_kwargs)
            _print_done("manifest written", str(manifest_path))
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            _cleanup_play_session(
                tunnel=tunnel,
                stack=stack,
                interrupted=interrupted,
                owns_stack=owns_stack,
            )
    return 0


def _run_doctor() -> int:
    result = run_doctor(stack_checker=check_hanabi_live_stack)
    for line in result.lines:
        print(line)
    return 0 if result.ok else 1


@dataclass
class _SetupTask:
    task_id: str
    label: str
    status: str = "wait"
    detail: str | None = None


class _SetupReporter:
    def __init__(
        self,
        tasks: list[_SetupTask],
        *,
        file=None,
        animation_interval_seconds: float = _SETUP_ANIMATION_INTERVAL_SECONDS,
    ) -> None:
        self._tasks = tasks
        self._task_by_id = {task.task_id: task for task in tasks}
        self._file = file if file is not None else sys.stdout
        self._interactive = _supports_ansi_control(self._file)
        self._rendered = False
        self._rendered_task_count = 0
        self._visible_task_ids: list[str] = []
        self._visible_task_id_set: set[str] = set()
        self._running_frame_index = 0
        self._animation_interval_seconds = animation_interval_seconds
        self._animation_stop = threading.Event()
        self._animation_thread: threading.Thread | None = None
        self._lock = threading.RLock()

    def __enter__(self):
        self.start()
        with _ACTIVE_SETUP_REPORTER_LOCK:
            global _ACTIVE_SETUP_REPORTER
            _ACTIVE_SETUP_REPORTER = self
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        with _ACTIVE_SETUP_REPORTER_LOCK:
            global _ACTIVE_SETUP_REPORTER
            if _ACTIVE_SETUP_REPORTER is self:
                _ACTIVE_SETUP_REPORTER = None
        self.finish()

    def start(self) -> None:
        if self._interactive:
            self._start_animation_loop()

    def finish(self) -> None:
        self._stop_animation_loop()
        if self._interactive and self._rendered:
            self._file.flush()

    def update(
        self, task_id: str, status: str, detail: str | None = None
    ) -> None:
        with self._lock:
            task = self._task_by_id.get(task_id)
            if task is None:
                _print_setup_status(status, task_id, detail, file=self._file)
                return
            is_visible = task_id in self._visible_task_id_set
            if not is_visible and status != "running":
                task.status = status
                task.detail = detail
                return
            if not is_visible:
                self._visible_task_ids.append(task_id)
                self._visible_task_id_set.add(task_id)
            if task.status != "running" and status == "running":
                self._running_frame_index = 0
            task.status = status
            task.detail = detail
            if self._interactive:
                self._render()
            else:
                _print_setup_status(status, task.label, detail, file=self._file)

    def _render(self) -> None:
        with self._lock:
            self._render_locked()

    def _render_locked(self) -> None:
        visible_tasks = [
            self._task_by_id[task_id] for task_id in self._visible_task_ids
        ]
        if not visible_tasks:
            return
        if self._rendered:
            print(f"\033[{self._rendered_task_count}F", end="", file=self._file)
        for task in visible_tasks:
            print("\033[2K" + self._format_task(task), file=self._file)
        self._rendered = True
        self._rendered_task_count = len(visible_tasks)
        self._file.flush()

    def _format_task(self, task: _SetupTask) -> str:
        return _format_setup_status(
            task.status,
            task.label,
            task.detail,
            file=self._file,
            running_frame=self._running_frame_index,
        )

    def _start_animation_loop(self) -> None:
        if self._animation_thread is not None:
            return
        self._animation_thread = threading.Thread(
            target=self._animation_loop,
            name="hanabi-live-setup-reporter",
            daemon=True,
        )
        self._animation_thread.start()

    def _stop_animation_loop(self) -> None:
        self._animation_stop.set()
        thread = self._animation_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def _animation_loop(self) -> None:
        while not self._animation_stop.wait(self._animation_interval_seconds):
            with self._lock:
                if not any(
                    self._task_by_id[task_id].status == "running"
                    for task_id in self._visible_task_ids
                ):
                    continue
                self._running_frame_index = (
                    self._running_frame_index + 1
                ) % len(_SETUP_RUNNING_FRAMES)
                self._render_locked()


def _setup_reporter_for_payload(payload: dict) -> _SetupReporter:
    return _SetupReporter(_setup_tasks_for_payload(payload))


def _setup_tasks_for_payload(payload: dict) -> list[_SetupTask]:
    tasks = []
    tasks.append(_SetupTask("stack", "Start local stack"))
    if _has_remote_human(payload):
        tasks.extend(
            [
                _SetupTask("tunnel", "Start Cloudflare tunnel"),
                _SetupTask("verify_tunnel", "Verify public tunnel"),
            ]
        )
    if payload["mode"] == "single_game":
        tasks.append(_SetupTask("session", "Create single game"))
    else:
        tasks.append(_SetupTask("session", "Create pregame table"))
    return tasks


def _setup_update(task_id: str, status: str, detail: str | None = None) -> None:
    with _ACTIVE_SETUP_REPORTER_LOCK:
        reporter = _ACTIVE_SETUP_REPORTER
    if reporter is None:
        _print_setup_status(status, task_id, detail)
        return
    reporter.update(task_id, status, detail)


def _print_setup_status(
    status: str, label: str, detail: str | None = None, *, file=None
) -> None:
    if file is None:
        file = sys.stdout
    print(_format_setup_status(status, label, detail, file=file), file=file, flush=True)


def _format_setup_status(
    status: str,
    label: str,
    detail: str | None = None,
    *,
    file=None,
    running_frame: int = 0,
) -> str:
    if file is None:
        file = sys.stdout
    status_text = _format_setup_indicator(
        status,
        file=file,
        running_frame=running_frame,
    )
    detail_text = detail or ""
    return f"  {status_text} {label:<24} {detail_text}".rstrip()


def _format_setup_indicator(
    status: str,
    *,
    file=None,
    running_frame: int = 0,
) -> str:
    if file is None:
        file = sys.stdout
    indicator_texts = {
        "wait": "--",
        "done": "OK",
        "failed": "!!",
    }
    colors = {
        "wait": "2",
        "running": "34",
        "done": "32",
        "failed": "31",
    }
    if status == "running":
        raw_status = _SETUP_RUNNING_FRAMES[
            running_frame % len(_SETUP_RUNNING_FRAMES)
        ]
    else:
        raw_status = indicator_texts.get(status, status.upper()[:2].ljust(2))
    return _style_setup_indicator(raw_status, colors.get(status, "0"), file=file)


def _print_play_overview(payload: dict, *, seed_was_generated: bool) -> None:
    game = payload["game"]
    print(_style("Hanabi Live", "1"))
    _print_section("Configuration")
    _print_key_value("mode", payload["mode"])
    if seed_was_generated:
        _print_key_value("generated seed", str(game["seed"]))
    _print_key_value("resolved Game Seed", str(game["game_seed"]))
    _print_key_value("players", _player_summary(payload))


def _player_summary(payload: dict) -> str:
    labels = [
        _player_label(player)
        for player in payload["roster_players"]
    ]
    return ", ".join(labels)


def _player_label(player: dict) -> str:
    runtime = player.get("runtime", {})
    kind = runtime.get("kind")
    if kind == "human":
        location = player.get("location", runtime.get("location", "local"))
        return f"human.{location}"
    if kind == "willflame":
        convention = runtime.get("convention", "h-group")
        level = runtime.get("level", 1)
        return f"willflame.{convention}.level{level}"
    if kind == "model":
        return "model"
    if kind == "random":
        return "random"
    return str(kind or player.get("type", "unknown"))


def _print_section(title: str, *, file=None) -> None:
    if file is None:
        file = sys.stdout
    print("", file=file)
    print(_style(title, "1", file=file), file=file, flush=True)


def _print_key_value(key: str, value: str, *, file=None) -> None:
    if file is None:
        file = sys.stdout
    print(f"  {key}: {value}", file=file, flush=True)


def _print_step(label: str, detail: str | None = None, *, file=None) -> None:
    if file is None:
        file = sys.stdout
    suffix = f" ({detail})" if detail else ""
    print(f"  .. {label}{suffix}", file=file, flush=True)


def _print_done(label: str, detail: str | None = None, *, file=None) -> None:
    if file is None:
        file = sys.stdout
    suffix = f": {detail}" if detail else ""
    print(f"  {_style('OK', '32', file=file)} {label}{suffix}", file=file, flush=True)


def _style(text: str, code: str, *, file=None) -> str:
    if file is None:
        file = sys.stdout
    if not _supports_color(file):
        return text
    return f"\033[{code}m{text}\033[0m"


def _style_setup_indicator(text: str, code: str, *, file=None) -> str:
    if file is None:
        file = sys.stdout
    if not _supports_setup_indicator_color(file):
        return text
    return f"\033[{code}m{text}\033[0m"


def _supports_color(file) -> bool:
    return bool(
        os.environ.get("NO_COLOR") is None
        and hasattr(file, "isatty")
        and file.isatty()
    )


def _supports_setup_indicator_color(file) -> bool:
    return bool(
        hasattr(file, "isatty")
        and file.isatty()
        and os.environ.get("TERM") not in {None, "dumb"}
    )


def _supports_ansi_control(file) -> bool:
    return bool(
        hasattr(file, "isatty")
        and file.isatty()
        and os.environ.get("TERM") not in {None, "dumb"}
    )


def _normalize_argv(argv: Sequence[str] | None) -> list[str] | None:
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
    if config_path is None:
        return copy.deepcopy(_DEFAULT_PLAY_CONFIG)
    return load_config(Path(config_path))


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
    play.add_argument("--config")
    play.add_argument("--mode", choices=["single_game", "pregame_table"])
    play.add_argument("--seed", type=int)
    play.add_argument("--game-index", type=int)
    play.add_argument(
        "--identity-display",
        choices=["anonymous", "show_display_names"],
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
    play.add_argument("--runner", choices=["native", "compose"], default="native")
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

    replay = subparsers.add_parser("replay")
    replay_subparsers = replay.add_subparsers(dest="replay_command")
    replay_open = replay_subparsers.add_parser("open")
    replay_open.add_argument("path")
    replay_open.add_argument("--compose-file", default="docker-compose.hanabi-live.yml")
    replay_open.add_argument("--control-port", type=int, default=8081)
    replay_open.add_argument("--no-browser", action="store_true")

    subparsers.add_parser("doctor")
    return parser


def _start_stack_and_create_single_game(
    args: argparse.Namespace, payload: dict
) -> tuple[
    CreatedSingleGame,
    ResearchControlClient,
    DockerComposeStack | NativeHanabiLiveStack,
    bool,
]:
    stack, admin_token, owns_stack = _prepare_control_api_stack(
        args,
        replace_existing=True,
    )
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    _setup_update("session", "running", "creating")
    created_game = client.create_single_game(payload)
    _setup_update("session", "done", created_game.game_id)
    return created_game, client, stack, owns_stack


def _start_stack_and_create_pregame_table(
    args: argparse.Namespace, payload: dict
) -> tuple[
    CreatedPregameTable,
    ResearchControlClient,
    DockerComposeStack | NativeHanabiLiveStack,
    bool,
]:
    stack, admin_token, owns_stack = _prepare_control_api_stack(
        args,
        replace_existing=True,
    )
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    _setup_update("session", "running", "creating")
    created_table = client.create_pregame_table(payload)
    _setup_update("session", "done", created_table.table_id)
    return created_table, client, stack, owns_stack


def _start_stack_and_open_replay(
    args: argparse.Namespace, replay: dict
) -> OpenedReplay:
    stack, admin_token, _owns_stack = _prepare_control_api_stack(args)
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    return client.open_replay(replay)


def _prepare_control_api_stack(
    args: argparse.Namespace,
    *,
    replace_existing: bool = False,
) -> tuple[DockerComposeStack | NativeHanabiLiveStack, str, bool]:
    stack = _build_stack(args)
    existing_token = os.environ.get("HANABI_LIVE_ADMIN_TOKEN")
    if _stack_is_running(stack):
        if replace_existing:
            _replace_existing_control_api_stack(stack)
        elif existing_token:
            _setup_update("stack", "done", f"reusing {stack.control_base_url}")
            return stack, existing_token, False
        else:
            raise RuntimeError(
                "Local Hanabi.live control API is already running; set "
                "HANABI_LIVE_ADMIN_TOKEN to that stack's admin token before reusing it."
            )

    admin_token = secrets.token_urlsafe(32)
    prior_token = os.environ.get("HANABI_LIVE_ADMIN_TOKEN")
    prior_localhost_port = os.environ.get("HANABI_LIVE_LOCALHOST_PORT")
    prior_fork_localhost_port = os.environ.get("LOCALHOST_PORT")
    os.environ["HANABI_LIVE_ADMIN_TOKEN"] = admin_token
    os.environ["HANABI_LIVE_LOCALHOST_PORT"] = str(args.control_port)
    os.environ["LOCALHOST_PORT"] = str(args.control_port)
    try:
        try:
            _setup_update("stack", "running", "building local server")
            stack.start()
            _setup_update("stack", "done", stack.control_base_url)
        except KeyboardInterrupt:
            _stop_stack_after_interrupt(stack)
            raise
        except Exception:
            _setup_update("stack", "failed", "startup failed")
            _stop_stack_after_setup_failure(stack)
            raise
    finally:
        _restore_env_var("HANABI_LIVE_ADMIN_TOKEN", prior_token)
        _restore_env_var("HANABI_LIVE_LOCALHOST_PORT", prior_localhost_port)
        _restore_env_var("LOCALHOST_PORT", prior_fork_localhost_port)
    return stack, admin_token, True


def _replace_existing_control_api_stack(
    stack: DockerComposeStack | NativeHanabiLiveStack,
) -> None:
    _setup_update("stack", "running", "stopping existing stack")
    stack.stop()
    if _stack_is_running(stack):
        raise RuntimeError(
            "Local Hanabi.live control API is still running after stop; "
            "stop it manually or set HANABI_LIVE_ADMIN_TOKEN to reuse it."
        )


def _build_stack(args: argparse.Namespace) -> DockerComposeStack | NativeHanabiLiveStack:
    if getattr(args, "runner", "compose") == "native":
        return NativeHanabiLiveStack(control_port=args.control_port)
    return DockerComposeStack(
        compose_file=Path(args.compose_file),
        control_port=args.control_port,
    )


def _stack_is_running(stack: DockerComposeStack | NativeHanabiLiveStack) -> bool:
    return bool(getattr(stack, "is_control_api_running", lambda: False)())


def _start_stack_create_game_and_maybe_tunnel(
    args: argparse.Namespace, payload: dict
) -> tuple[
    CreatedSingleGame,
    ResearchControlClient,
    RemoteJoinAccess | None,
    DockerComposeStack | NativeHanabiLiveStack,
    bool,
]:
    if not _has_remote_human(payload):
        created_game, control_client, stack, owns_stack = (
            _start_stack_and_create_single_game(args, payload)
        )
        return created_game, control_client, None, stack, owns_stack
    return _start_remote_human_setup(
        args,
        payload,
        session_kind="single_game",
        session_starter=_start_stack_and_create_single_game,
    )


def _start_stack_create_table_and_maybe_tunnel(
    args: argparse.Namespace, payload: dict
) -> tuple[
    CreatedPregameTable,
    ResearchControlClient,
    RemoteJoinAccess | None,
    DockerComposeStack | NativeHanabiLiveStack,
    bool,
]:
    if not _has_remote_human(payload):
        created_table, control_client, stack, owns_stack = (
            _start_stack_and_create_pregame_table(args, payload)
        )
        return created_table, control_client, None, stack, owns_stack
    return _start_remote_human_setup(
        args,
        payload,
        session_kind="pregame_table",
        session_starter=_start_stack_and_create_pregame_table,
    )


def _start_remote_human_setup(
    args: argparse.Namespace,
    payload: dict,
    *,
    session_kind: str,
    session_starter,
):
    tunnel = _build_remote_join_tunnel(args)
    with ThreadPoolExecutor(max_workers=2) as executor:
        session_future = executor.submit(session_starter, args, payload)
        tunnel_future = executor.submit(_start_remote_join_tunnel, tunnel)
        try:
            created_session, control_client, stack, owns_stack = session_future.result()
            remote_access = tunnel_future.result()
            _verify_remote_join_access(remote_access)
        except BaseException:
            _shutdown_remote_tunnel_future(tunnel_future, tunnel)
            _stop_remote_setup_stack_after_failure(session_future)
            raise

    return created_session, control_client, remote_access, stack, owns_stack


def _shutdown_remote_tunnel_future(
    tunnel_future,
    tunnel: CloudflareQuickTunnel,
) -> None:
    if tunnel_future.cancel():
        return
    tunnel.shutdown()
    try:
        remote_access = tunnel_future.result()
    except BaseException:
        return
    remote_access.shutdown()


def _stop_remote_setup_stack_after_failure(session_future) -> None:
    if session_future.cancel():
        return
    try:
        _created_session, _control_client, stack, owns_stack = session_future.result()
    except BaseException:
        return
    if owns_stack:
        _stop_stack_after_setup_failure(stack)


def _build_remote_join_tunnel(
    args: argparse.Namespace | None = None,
) -> CloudflareQuickTunnel:
    compose_file = Path(getattr(args, "compose_file", "docker-compose.hanabi-live.yml"))
    return CloudflareQuickTunnel(compose_file=compose_file)


def _created_session_id(created_session: CreatedSingleGame | CreatedPregameTable) -> str:
    if isinstance(created_session, CreatedSingleGame):
        return created_session.game_id
    return created_session.table_id


def _stop_stack_after_interrupt(
    stack: DockerComposeStack | NativeHanabiLiveStack,
) -> None:
    prior_sigint_handler = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        _stop_stack_with_shutdown_reporter(
            stack,
            running_detail="Ctrl-C received",
        )
    finally:
        signal.signal(signal.SIGINT, prior_sigint_handler)


def _cleanup_play_session(
    *,
    tunnel: RemoteJoinAccess | None,
    stack: DockerComposeStack | NativeHanabiLiveStack,
    interrupted: bool,
    owns_stack: bool,
) -> None:
    try:
        if tunnel is not None:
            tunnel.shutdown()
    finally:
        if interrupted and owns_stack:
            _stop_stack_after_interrupt(stack)


def _stop_stack_after_setup_failure(
    stack: DockerComposeStack | NativeHanabiLiveStack,
) -> None:
    _stop_stack_with_shutdown_reporter(
        stack,
        running_detail="setup failed",
    )


def _stop_stack_with_shutdown_reporter(
    stack: DockerComposeStack | NativeHanabiLiveStack,
    *,
    running_detail: str,
) -> None:
    _print_section("Shutdown", file=sys.stderr)
    reporter = _SetupReporter(
        [_SetupTask("stack", "Stop local stack")],
        file=sys.stderr,
    )
    reporter.start()
    try:
        reporter.update("stack", "running", running_detail)
        stack.stop()
        reporter.update("stack", "done", "stopped")
    except Exception as exc:
        reporter.update("stack", "failed", "cleanup failed")
        print(f"warning: failed to stop local Hanabi.live stack: {exc}", file=sys.stderr)
    finally:
        reporter.finish()


def _start_remote_join_access(
    tunnel: CloudflareQuickTunnel | None = None,
) -> RemoteJoinAccess:
    remote_access = _start_remote_join_tunnel(tunnel)
    _verify_remote_join_access(remote_access)
    return remote_access


def _start_remote_join_tunnel(
    tunnel: CloudflareQuickTunnel | None = None,
) -> RemoteJoinAccess:
    if tunnel is None:
        tunnel = _build_remote_join_tunnel()
    remote_access = RemoteJoinAccess(tunnel=tunnel)
    try:
        _setup_update("tunnel", "running", "waiting for Cloudflare")
        tunnel.start()
        if remote_access.public_base_url is not None:
            _setup_update(
                "tunnel",
                "done",
                "URL discovered",
            )
    except BaseException:
        _setup_update("tunnel", "failed", "not available")
        remote_access.shutdown()
        raise
    return remote_access


def _verify_remote_join_access(remote_access: RemoteJoinAccess) -> None:
    try:
        _setup_update("verify_tunnel", "running", "checking HTTP/WebSocket")
        remote_access.tunnel.verify()
        _setup_update("verify_tunnel", "done", "reachable")
    except BaseException:
        _setup_update("verify_tunnel", "failed", "not reachable")
        remote_access.shutdown()
        raise


def _has_remote_human(payload: dict) -> bool:
    return any(
        player.get("type") == "human" and player.get("location") == "remote"
        for player in payload["roster_players"]
    )


def _has_bot_player(payload: dict) -> bool:
    return any(player.get("type") == "bot" for player in payload["roster_players"])


def _willflame_players(payload: dict) -> list[dict]:
    return [
        player
        for player in payload["roster_players"]
        if player.get("runtime", {}).get("kind") == "willflame"
    ]


def _mint_willflame_specs(
    control_client: ResearchControlClient,
    *,
    session_id: str,
    payload: dict,
) -> list[WillflameRuntimeSpec]:
    specs = []
    for player in _willflame_players(payload):
        join_session = control_client.create_bot_join_session(
            session_id,
            roster_player_id=player["roster_player_id"],
        )
        specs.append(
            WillflameRuntimeSpec(
                roster_player_id=player["roster_player_id"],
                runtime=copy.deepcopy(player["runtime"]),
                join_session=join_session,
            )
        )
    return specs


def _build_willflame_runtime(
    args: argparse.Namespace, *, replay_dir: Path
) -> NativeWillflameRuntime | DockerComposeWillflameRuntime:
    if getattr(args, "runner", "native") == "native":
        return NativeWillflameRuntime()
    return DockerComposeWillflameRuntime(
        compose_file=Path(args.compose_file),
        override_dir=replay_dir,
    )


def _wait_for_manual_single_game() -> None:
    _print_section("Next steps")
    print("  Press Ctrl-C to stop the local stack when finished.", flush=True)
    while True:
        time.sleep(3600)


def _print_remote_setup_summary(
    created_game: CreatedSingleGame | CreatedPregameTable,
    payload: dict,
    remote_access: RemoteJoinAccess,
    *,
    file=None,
) -> None:
    if file is None:
        file = sys.stdout
    _print_section("Ready", file=file)
    print(
        f"  Status: {_style_cli_accent('ready', '32', file=file)}",
        file=file,
        flush=True,
    )
    local_links = _join_link_rows(
        created_game,
        payload,
        tunnel=None,
        locations={"local"},
    )
    remote_links = _join_link_rows(
        created_game,
        payload,
        tunnel=remote_access,
        locations={"remote"},
    )
    _print_join_link_section("Local human link", local_links, file=file)
    _print_join_link_section("Remote human link", remote_links, file=file)
    _print_remote_next_steps(file=file)


def _print_join_links(
    created_game: CreatedSingleGame | CreatedPregameTable,
    payload: dict,
    *,
    tunnel: RemoteJoinAccess | None,
    locations: set[str] | None = None,
    file=None,
) -> None:
    if file is None:
        file = sys.stdout
    for player_label, join_link in _join_link_rows(
        created_game,
        payload,
        tunnel=tunnel,
        locations=locations,
    ):
        print(
            f"join {player_label}: {_format_cli_link(join_link, file=file)}",
            file=file,
            flush=True,
        )


def _print_join_link_section(
    title: str,
    rows: list[tuple[str, str]],
    *,
    file=None,
) -> None:
    if file is None:
        file = sys.stdout
    if not rows:
        return
    section_title = title + ("s" if len(rows) > 1 else "")
    print("", file=file)
    print(f"  {_style(section_title, '1', file=file)}", file=file, flush=True)
    for player_label, join_link in rows:
        print(
            f"    {player_label:<16} {_format_cli_link(join_link, file=file)}",
            file=file,
            flush=True,
        )


def _print_remote_next_steps(*, file=None) -> None:
    if file is None:
        file = sys.stdout
    print("", file=file)
    print("Keep this terminal open while the session is active.", file=file, flush=True)
    print(
        "Press Ctrl-C when finished to shut down the game.",
        file=file,
        flush=True,
    )


def _format_cli_link(url: str, *, file=None) -> str:
    if file is None:
        file = sys.stdout
    display_url = _style_cli_accent(url, "34;4", file=file)
    if not _supports_ansi_control(file):
        return display_url
    return f"\033]8;;{url}\033\\{display_url}\033]8;;\033\\"


def _style_cli_accent(text: str, code: str, *, file=None) -> str:
    if file is None:
        file = sys.stdout
    if not _supports_ansi_control(file):
        return text
    return f"\033[{code}m{text}\033[0m"


def _join_link_rows(
    created_game: CreatedSingleGame | CreatedPregameTable,
    payload: dict,
    *,
    tunnel: RemoteJoinAccess | None,
    locations: set[str] | None = None,
) -> list[tuple[str, str]]:
    human_players = {
        player["roster_player_id"]: player
        for player in payload["roster_players"]
        if player.get("type") == "human"
    }
    rows = []
    for roster_player_id, join_link in sorted(created_game.join_links.items()):
        player = human_players.get(roster_player_id)
        if player is None:
            continue
        location = player.get("location")
        if locations is not None and location not in locations:
            continue
        player_label = _join_link_player_label(player)
        if location == "remote":
            if tunnel is None or tunnel.public_base_url is None:
                raise RuntimeError(
                    "remote human join links require a verified Cloudflare "
                    "Remote Human Public Tunnel."
                )
            remote_link = _rewrite_join_link(join_link, tunnel.public_base_url)
            rows.append((player_label, remote_link))
        else:
            rows.append((player_label, join_link))
    return rows


def _join_link_player_label(player: dict) -> str:
    display_name = player.get("display_name")
    if isinstance(display_name, str) and display_name:
        return display_name
    return str(player["roster_player_id"])


def _open_local_human_links(
    created_game: CreatedSingleGame | CreatedPregameTable, payload: dict
) -> None:
    local_human_ids = {
        player["roster_player_id"]
        for player in payload["roster_players"]
        if player.get("type") == "human" and player.get("location") == "local"
    }
    for roster_player_id, join_link in sorted(created_game.join_links.items()):
        if roster_player_id in local_human_ids:
            webbrowser.open(join_link)


def _rewrite_join_link(join_link: str, public_base_url: str) -> str:
    local_parts = join_link.split("/join/", 1)
    if len(local_parts) != 2:
        raise RuntimeError("Roster-Player Join Link must contain /join/.")
    return f"{public_base_url.rstrip('/')}/join/{local_parts[1]}"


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


def _parse_player_overrides(
    args: argparse.Namespace, *, fill_missing_defaults: bool = False
) -> dict[int, object]:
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
