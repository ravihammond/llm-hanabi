"""Provide the command-line interface for reproducible Hanabi.live sessions."""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
import secrets
import signal
import sys
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from hanabi_live import timing
from hanabi_live.cloudflare import CloudflareQuickTunnel, CloudflareTunnelError
from hanabi_live.config import (
    ConfigError,
    apply_dot_path_override,
    attach_layout,
    load_config,
    parse_player_override,
    parse_override_value,
    resolve_play_config,
)
from hanabi_live.control_api import (  # noqa: F401 - compatibility re-export.
    CreatedBotJoinSession,
)
from hanabi_live.control_api import (
    ControlApiError,
    CreatedPregameTable,
    CreatedSingleGame,
    OpenedReplay,
    ResearchControlClient,
    UnifiedProtocolError,
    validate_unified_create_response,
)
from hanabi_live.pregame_table import run_pregame_table_acceptance_slice
from hanabi_live.replay import ReplayOpenError, load_saved_replay
from hanabi_live.single_game import (
    DEFAULT_BOT_ACTION_DELAY_SECONDS,
    run_persistent_single_game,
)
from hanabi_live.stack import DockerComposeStack
from hanabi_live.willflame import (
    DockerComposeWillflameRuntime,
    WillflameRuntimeSpec,
)

_PLAY_DEFAULT_COMMANDS = {"play", "replay", "doctor"}
_DEFAULT_PLAY_CONFIG = {"mode": "single_game", "game": {}}
_UNIFIED_SEAT_NAMES = ("Alice", "Bob", "Cathy", "Donald", "Emily", "Felix")
_ACTIVE_SETUP_REPORTER = None
_ACTIVE_SETUP_REPORTER_LOCK = threading.RLock()
# Two-character frames trace left -> top -> right -> bottom.
_SETUP_RUNNING_FRAMES = (": ", "\u02d9\u02d9", " :", "..")
_SETUP_ANIMATION_INTERVAL_SECONDS = 0.16
_REMOTE_JOIN_TUNNEL_ATTEMPTS = 3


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


def resolve_seeded_initial_layout(seed: int, *, num_players: int):
    """Resolve a Seeded Initial Layout, importing JAX/JAXMARL only when needed."""

    from hanabi_live.adapters.jaxmarl_layout import (
        resolve_seeded_initial_layout as resolve_layout,
    )

    return resolve_layout(seed, num_players=num_players)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the hanabi-live command."""

    parser = _build_parser()
    args = parser.parse_args(_normalize_argv(argv))
    try:
        if args.command == "build":
            return _run_build(args)
        if args.command == "play":
            return _run_play(args)
        if args.command == "profile":
            return _run_profile(args)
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
    except UnifiedProtocolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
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
    with timing.span("config.resolve"):
        resolved = resolve_play_config(
            config,
            named_overrides=named_overrides,
            dot_path_overrides=dot_path_overrides,
            player_overrides=player_overrides,
        )
        if getattr(args, "profile", False) and resolved["mode"] != "single_game":
            raise ConfigError(
                "Lifecycle profiling currently requires mode: single_game."
            )
    game = resolved["game"]
    if args.bot_action_delay < 0:
        raise ConfigError("--bot-action-delay must be non-negative.")
    if (
        not args.no_start_stack
        and resolved["mode"] != "single_game"
        and args.pregame_games <= 0
    ):
        raise ConfigError("--pregame-games must be a positive integer.")

    startup_stack = None
    if not args.no_start_stack:
        startup_stack = _build_stack(args)

    _print_play_overview(resolved, seed_was_generated=seed_was_generated)
    if "seeded_initial_layout" in resolved:
        payload = copy.deepcopy(resolved)
    else:
        layout = resolve_seeded_initial_layout(
            game["game_seed"],
            num_players=len(resolved["roster_players"]),
        )
        payload = attach_layout(resolved, layout)
    has_remote_human = _has_remote_human(payload)
    if args.write_artifact:
        artifact_path = Path(args.write_artifact)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        artifact_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _print_done("Wrote resolved play artifact", str(artifact_path))
    if not args.no_start_stack and payload["mode"] == "single_game":
        assert startup_stack is not None
        _print_section("Startup")
        willflame_runtime = None
        willflame_specs = []
        with _setup_reporter_for_payload(payload):
            if has_remote_human:
                created_game, control_client, tunnel, stack, owns_stack = (
                    _start_stack_create_game_and_maybe_tunnel(
                        args,
                        payload,
                        stack=startup_stack,
                    )
                )
            else:
                created_game, control_client, stack, owns_stack = (
                    _start_stack_and_create_single_game(
                        args,
                        payload,
                        stack=startup_stack,
                    )
                )
                tunnel = None
            willflame_runtime, willflame_specs = (
                _start_willflame_runtime_with_session_cleanup(
                    args,
                    control_client=control_client,
                    session_id=created_game.game_id,
                    payload=payload,
                    replay_dir=Path(args.replay_dir),
                    tunnel=tunnel,
                    stack=stack,
                    owns_stack=owns_stack,
                )
            )
        interrupted = False
        try:
            if has_remote_human:
                assert tunnel is not None
                _print_remote_setup_summary(created_game, payload, tunnel)
                if not args.no_browser:
                    _open_local_human_links(created_game, payload)
            else:
                _print_section("Ready")
                _print_join_links(
                    created_game, payload, tunnel=None, locations={"local"}
                )
                _print_remote_next_steps()
                if not args.no_browser:
                    _open_local_human_links(created_game, payload)
            persistent_run_kwargs = {
                "created_game": created_game,
                "payload": payload,
                "replay_dir": Path(args.replay_dir),
                "control_client": control_client,
                "timeout_seconds": args.game_timeout,
                "bot_action_delay_seconds": args.bot_action_delay,
            }
            if willflame_specs:
                persistent_run_kwargs["willflame_runtime"] = willflame_runtime
                persistent_run_kwargs["willflame_specs"] = willflame_specs
                persistent_run_kwargs["willflame_runtime_started"] = True
            if getattr(args, "profile", False):
                persistent_run_kwargs["stop_after_ready"] = True
            run_persistent_single_game(**persistent_run_kwargs)
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            if getattr(args, "profile", False):
                args._profile_cleanup_started = True
                _cleanup_play_session_with_shutdown_reporter(
                    tunnel=tunnel,
                    willflame_runtime=willflame_runtime,
                    stack=stack,
                    owns_stack=owns_stack,
                )
            else:
                _cleanup_play_session(
                    tunnel=tunnel,
                    willflame_runtime=willflame_runtime,
                    stack=stack,
                    interrupted=interrupted,
                    owns_stack=owns_stack,
                )
    elif not args.no_start_stack:
        assert startup_stack is not None
        _print_section("Startup")
        willflame_runtime = None
        willflame_specs = []
        with _setup_reporter_for_payload(payload):
            if has_remote_human:
                created_table, control_client, tunnel, stack, owns_stack = (
                    _start_stack_create_table_and_maybe_tunnel(
                        args,
                        payload,
                        stack=startup_stack,
                    )
                )
            else:
                created_table, control_client, stack, owns_stack = (
                    _start_stack_and_create_pregame_table(
                        args,
                        payload,
                        stack=startup_stack,
                    )
                )
                tunnel = None
            willflame_runtime, willflame_specs = (
                _start_willflame_runtime_with_session_cleanup(
                    args,
                    control_client=control_client,
                    session_id=created_table.table_id,
                    payload=payload,
                    replay_dir=Path(args.replay_dir),
                    tunnel=tunnel,
                    stack=stack,
                    owns_stack=owns_stack,
                )
            )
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
                _print_join_links(
                    created_table, payload, tunnel=None, locations={"local"}
                )
                _print_remote_next_steps()
                if not args.no_browser:
                    _open_local_human_links(created_table, payload)
            pregame_kwargs = {
                "created_table": created_table,
                "payload": payload,
                "replay_dir": Path(args.replay_dir),
                "games_to_complete": args.pregame_games,
                "layout_resolver": resolve_seeded_initial_layout,
                "layout_publisher": lambda layout_payload: (
                    control_client.update_pregame_table_layout(
                        created_table.table_id,
                        layout_payload,
                    )
                ),
            }
            if willflame_specs:
                pregame_kwargs["willflame_runtime"] = willflame_runtime
                pregame_kwargs["willflame_specs"] = willflame_specs
                pregame_kwargs["willflame_runtime_started"] = True
            manifest_path = run_pregame_table_acceptance_slice(**pregame_kwargs)
            _print_done("manifest written", str(manifest_path))
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            _cleanup_play_session(
                tunnel=tunnel,
                willflame_runtime=willflame_runtime,
                stack=stack,
                interrupted=interrupted,
                owns_stack=owns_stack,
            )
    return 0


def _run_profile(args: argparse.Namespace) -> int:
    """Measure one real Single Game startup and its normal teardown path."""

    stack = _build_stack(args)
    timing.enable(initial_state="stack-owned-lifecycle")
    exit_code = 0
    suppressed_output = io.StringIO()
    play_args = _profile_play_args(args)
    try:
        with (
            contextlib.redirect_stdout(suppressed_output),
            contextlib.redirect_stderr(suppressed_output),
        ):
            try:
                _run_play(play_args)
            except BaseException as exc:
                timing.fail("profile.lifecycle", exc)
                exit_code = _profile_failure_exit_code(exc)
                if play_args._stack_started and not play_args._profile_cleanup_started:
                    try:
                        with timing.span("shutdown.stack"):
                            stack.stop()
                    except BaseException:
                        pass
        timing.mark("process.exit")
        if timing.has_failed() and exit_code == 0:
            exit_code = 1
        report = timing.render()
    finally:
        timing.disable()
    print(report)
    return exit_code


def _profile_play_args(args: argparse.Namespace) -> argparse.Namespace:
    values = {
        "command": "play",
        "config": args.config,
        "mode": None,
        "anonymous": None,
        "seed": None,
        "game_index": None,
        "identity_display": None,
        "chat_enabled": None,
        "set_overrides": [],
        "write_artifact": None,
        "replay_dir": args.replay_dir,
        "pregame_games": 2,
        "compose_file": args.compose_file,
        "control_port": args.control_port,
        "no_start_stack": False,
        "no_browser": True,
        "game_timeout": None,
        "bot_action_delay": DEFAULT_BOT_ACTION_DELAY_SECONDS,
        "profile": True,
        "_stack_started": False,
        "_profile_cleanup_started": False,
    }
    values.update({f"player{player_number}": None for player_number in range(1, 7)})
    return argparse.Namespace(**values)


def _profile_failure_exit_code(error: BaseException) -> int:
    if isinstance(error, KeyboardInterrupt):
        return 130
    if isinstance(error, ConfigError):
        return 2
    return 1


def _run_doctor() -> int:
    from hanabi_live.doctor import check_hanabi_live_stack, run_doctor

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


@dataclass(frozen=True)
class _ShutdownTask:
    task: _SetupTask
    running_detail: str
    done_detail: str
    warning: str
    action: Callable[[], None]


class _SetupReporter:
    def __init__(
        self,
        tasks: list[_SetupTask],
        *,
        file=None,
        animation_interval_seconds: float = _SETUP_ANIMATION_INTERVAL_SECONDS,
        interactive: bool | None = None,
    ) -> None:
        self._tasks = tasks
        self._task_by_id = {task.task_id: task for task in tasks}
        self._file = file if file is not None else sys.stdout
        self._interactive = (
            _supports_ansi_control(self._file) if interactive is None else interactive
        )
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

    def update(self, task_id: str, status: str, detail: str | None = None) -> None:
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
            elif status in {"done", "failed"}:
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
                self._running_frame_index = (self._running_frame_index + 1) % len(
                    _SETUP_RUNNING_FRAMES
                )
                self._render_locked()


def _setup_reporter_for_payload(payload: dict) -> _SetupReporter:
    return _SetupReporter(_setup_tasks_for_payload(payload))


def _setup_tasks_for_payload(payload: dict) -> list[_SetupTask]:
    tasks = []
    tasks.append(_SetupTask("stack", "Start Hanabi.live stack"))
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
    if _willflame_players(payload):
        tasks.append(_SetupTask("willflame", "Start Willflame bots"))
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
        raw_status = _SETUP_RUNNING_FRAMES[running_frame % len(_SETUP_RUNNING_FRAMES)]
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
    if game.get("identity_display") == "seat_names":
        seat_names = ", ".join(
            f"{seat} {name}" for seat, name in enumerate(game["seat_display_names"])
        )
        _print_key_value("physical seats", seat_names)


def _player_summary(payload: dict) -> str:
    labels = [_player_label(player) for player in payload["roster_players"]]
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


def _print_shutdown_section(*, file=None) -> None:
    if file is None:
        file = sys.stderr
    print("", file=file)
    _print_section("Shutdown", file=file)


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
        os.environ.get("NO_COLOR") is None and hasattr(file, "isatty") and file.isatty()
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


def _unified_play_config(num_players: int | None) -> dict:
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


def _run_replay_open(args: argparse.Namespace) -> int:
    replay = load_saved_replay(Path(args.path))
    opened = _start_stack_and_open_replay(args, replay)
    print(f"replay url: {opened.replay_url}")
    if not args.no_browser:
        webbrowser.open(opened.replay_url)
    return 0


def _run_build(args: argparse.Namespace) -> int:
    stack = DockerComposeStack(compose_file=Path(args.compose_file))
    stack.build()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hanabi-live",
        epilog="Unified manual game: hanabi-live --unified --num-players 5",
    )
    subparsers = parser.add_subparsers(dest="command")

    play = subparsers.add_parser("play")
    play.add_argument("--unified", action="store_true")
    play.add_argument("--num-players", type=int)
    play.add_argument("--config")
    play.add_argument("--mode", choices=["single_game", "pregame_table"])
    play.add_argument("--seed", type=int)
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


def _start_stack_and_create_single_game(
    args: argparse.Namespace,
    payload: dict,
    *,
    stack: DockerComposeStack | None = None,
) -> tuple[
    CreatedSingleGame,
    ResearchControlClient,
    DockerComposeStack,
    bool,
]:
    stack, admin_token, owns_stack = _prepare_control_api_stack(
        args,
        replace_existing=True,
        stack=stack,
    )
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    _setup_update("session", "running", "creating")
    try:
        with timing.span("session.create"):
            created_game = client.create_single_game(payload)
        if payload.get("unified") is True:
            validate_unified_create_response(created_game)
    except BaseException:
        if owns_stack:
            _mark_profile_cleanup_started(args)
            _stop_stack_after_setup_failure(stack)
        raise
    _setup_update("session", "done", created_game.game_id)
    return created_game, client, stack, owns_stack


def _start_stack_and_create_pregame_table(
    args: argparse.Namespace,
    payload: dict,
    *,
    stack: DockerComposeStack | None = None,
) -> tuple[
    CreatedPregameTable,
    ResearchControlClient,
    DockerComposeStack,
    bool,
]:
    stack, admin_token, owns_stack = _prepare_control_api_stack(
        args,
        replace_existing=True,
        stack=stack,
    )
    client = ResearchControlClient(
        base_url=stack.control_base_url,
        admin_token=admin_token,
    )
    _setup_update("session", "running", "creating")
    try:
        with timing.span("session.create"):
            created_table = client.create_pregame_table(payload)
    except BaseException:
        if owns_stack:
            _mark_profile_cleanup_started(args)
            _stop_stack_after_setup_failure(stack)
        raise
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
    stack: DockerComposeStack | None = None,
) -> tuple[DockerComposeStack, str, bool]:
    if stack is None:
        stack = _build_stack(args)
    existing_token = os.environ.get("HANABI_LIVE_ADMIN_TOKEN")
    if not replace_existing and _stack_is_running(stack):
        if existing_token:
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
            _setup_update("stack", "running", "starting local server")
            stack.start()
            if hasattr(args, "_stack_started"):
                args._stack_started = True
            _setup_update("stack", "done", stack.control_base_url)
        except BaseException:
            _setup_update("stack", "failed", "startup failed")
            raise
    finally:
        _restore_env_var("HANABI_LIVE_ADMIN_TOKEN", prior_token)
        _restore_env_var("HANABI_LIVE_LOCALHOST_PORT", prior_localhost_port)
        _restore_env_var("LOCALHOST_PORT", prior_fork_localhost_port)
    return stack, admin_token, True


def _build_stack(args: argparse.Namespace) -> DockerComposeStack:
    return DockerComposeStack(
        compose_file=Path(args.compose_file),
        control_port=args.control_port,
    )


def _stack_is_running(stack: DockerComposeStack) -> bool:
    return bool(getattr(stack, "is_control_api_running", lambda: False)())


def _start_stack_create_game_and_maybe_tunnel(
    args: argparse.Namespace,
    payload: dict,
    *,
    stack: DockerComposeStack | None = None,
) -> tuple[
    CreatedSingleGame,
    ResearchControlClient,
    RemoteJoinAccess | None,
    DockerComposeStack,
    bool,
]:
    if not _has_remote_human(payload):
        created_game, control_client, stack, owns_stack = (
            _start_stack_and_create_single_game(args, payload, stack=stack)
        )
        return created_game, control_client, None, stack, owns_stack
    return _start_remote_human_setup(
        args,
        payload,
        session_starter=_start_stack_and_create_single_game,
        stack=stack,
    )


def _start_stack_create_table_and_maybe_tunnel(
    args: argparse.Namespace,
    payload: dict,
    *,
    stack: DockerComposeStack | None = None,
) -> tuple[
    CreatedPregameTable,
    ResearchControlClient,
    RemoteJoinAccess | None,
    DockerComposeStack,
    bool,
]:
    if not _has_remote_human(payload):
        created_table, control_client, stack, owns_stack = (
            _start_stack_and_create_pregame_table(args, payload, stack=stack)
        )
        return created_table, control_client, None, stack, owns_stack
    return _start_remote_human_setup(
        args,
        payload,
        session_starter=_start_stack_and_create_pregame_table,
        stack=stack,
    )


def _start_remote_human_setup(
    args: argparse.Namespace,
    payload: dict,
    *,
    session_starter,
    stack: DockerComposeStack | None = None,
):
    tunnel = _build_remote_join_tunnel(args)
    created_session, control_client, stack, owns_stack = session_starter(
        args,
        payload,
        stack=stack,
    )
    try:
        remote_access = _start_remote_join_access(tunnel)
    except BaseException:
        if owns_stack:
            _mark_profile_cleanup_started(args)
            _stop_stack_after_setup_failure(stack)
        raise

    return created_session, control_client, remote_access, stack, owns_stack


def _build_remote_join_tunnel(
    args: argparse.Namespace | None = None,
) -> CloudflareQuickTunnel:
    compose_file = Path(getattr(args, "compose_file", "docker-compose.hanabi-live.yml"))
    return CloudflareQuickTunnel(compose_file=compose_file)


def _created_session_id(
    created_session: CreatedSingleGame | CreatedPregameTable,
) -> str:
    if isinstance(created_session, CreatedSingleGame):
        return created_session.game_id
    return created_session.table_id


def _mark_profile_cleanup_started(args: argparse.Namespace) -> None:
    """Record that an in-profile failure path already owns stack cleanup."""

    if getattr(args, "profile", False):
        args._profile_cleanup_started = True


def _cleanup_play_session(
    *,
    tunnel: RemoteJoinAccess | None,
    willflame_runtime: DockerComposeWillflameRuntime | None = None,
    stack: DockerComposeStack,
    interrupted: bool,
    owns_stack: bool,
) -> None:
    if interrupted:
        _cleanup_play_session_after_interrupt(
            tunnel=tunnel,
            willflame_runtime=willflame_runtime,
            stack=stack,
            owns_stack=owns_stack,
        )
        return

    first_base_exception: BaseException | None = None
    for resource in (tunnel, willflame_runtime):
        if resource is None:
            continue
        try:
            resource.shutdown()
        except BaseException as exc:
            if first_base_exception is None:
                first_base_exception = exc
    if owns_stack:
        try:
            with timing.span("shutdown.stack"):
                stack.stop(
                    include_remote_profile=tunnel is None,
                    remove_orphans=willflame_runtime is None,
                )
        except BaseException as exc:
            if first_base_exception is None:
                first_base_exception = exc
    if first_base_exception is not None:
        raise first_base_exception


def _cleanup_play_session_after_interrupt(
    *,
    tunnel: RemoteJoinAccess | None,
    willflame_runtime: DockerComposeWillflameRuntime | None,
    stack: DockerComposeStack,
    owns_stack: bool,
) -> None:
    prior_sigint_handler = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        _cleanup_play_session_with_shutdown_reporter(
            tunnel=tunnel,
            willflame_runtime=willflame_runtime,
            stack=stack,
            owns_stack=owns_stack,
        )
    finally:
        signal.signal(signal.SIGINT, prior_sigint_handler)


def _cleanup_play_session_with_shutdown_reporter(
    *,
    tunnel: RemoteJoinAccess | None,
    willflame_runtime: DockerComposeWillflameRuntime | None,
    stack: DockerComposeStack,
    owns_stack: bool,
) -> None:
    shutdown_tasks = _shutdown_tasks(
        tunnel=tunnel,
        willflame_runtime=willflame_runtime,
        stack=stack,
        owns_stack=owns_stack,
    )
    if not shutdown_tasks:
        return

    _print_shutdown_section(file=sys.stderr)
    reporter = _SetupReporter(
        [shutdown_task.task for shutdown_task in shutdown_tasks],
        file=sys.stderr,
    )
    reporter.start()
    first_base_exception: BaseException | None = None
    try:
        with ThreadPoolExecutor(max_workers=len(shutdown_tasks)) as executor:
            futures = [
                executor.submit(_run_shutdown_task, reporter, shutdown_task)
                for shutdown_task in shutdown_tasks
            ]
            for future in futures:
                try:
                    task_exception = future.result()
                except BaseException as exc:
                    task_exception = exc
                if first_base_exception is None and task_exception is not None:
                    first_base_exception = task_exception
    finally:
        reporter.finish()
    if first_base_exception is not None:
        raise first_base_exception


def _shutdown_tasks(
    *,
    tunnel: RemoteJoinAccess | None,
    willflame_runtime: DockerComposeWillflameRuntime | None,
    stack: DockerComposeStack,
    owns_stack: bool,
) -> list[_ShutdownTask]:
    tasks = []
    if tunnel is not None:
        tasks.append(
            _ShutdownTask(
                task=_SetupTask("tunnel", "Stop Cloudflare tunnel"),
                running_detail="Ctrl-C received",
                done_detail="stopped",
                warning="failed to stop Cloudflare tunnel",
                action=tunnel.shutdown,
            )
        )
    if willflame_runtime is not None:
        tasks.append(
            _ShutdownTask(
                task=_SetupTask("willflame", "Stop Willflame bots"),
                running_detail="stopping services",
                done_detail="stopped",
                warning="failed to stop Willflame bots",
                action=willflame_runtime.shutdown,
            )
        )
    if owns_stack:

        def stop_stack() -> None:
            # Dedicated cleanup tasks own those services; stack down must avoid
            # racing them through the remote profile or orphan removal.
            with timing.span("shutdown.stack"):
                stack.stop(
                    include_remote_profile=tunnel is None,
                    remove_orphans=willflame_runtime is None,
                )

        tasks.append(
            _ShutdownTask(
                task=_SetupTask("stack", "Stop Hanabi.live stack"),
                running_detail="stopping stack",
                done_detail="stopped",
                warning="failed to stop local Hanabi.live stack",
                action=stop_stack,
            )
        )
    return tasks


def _run_shutdown_task(
    reporter: _SetupReporter,
    shutdown_task: _ShutdownTask,
) -> BaseException | None:
    task_id = shutdown_task.task.task_id
    reporter.update(task_id, "running", shutdown_task.running_detail)
    try:
        shutdown_task.action()
    except KeyboardInterrupt as exc:
        timing.fail(f"shutdown.{task_id}", exc)
        reporter.update(task_id, "failed", "interrupted")
        return exc
    except Exception as exc:
        timing.fail(f"shutdown.{task_id}", exc)
        reporter.update(task_id, "failed", "cleanup failed")
        print(f"warning: {shutdown_task.warning}: {exc}", file=sys.stderr)
        return None
    except BaseException as exc:
        timing.fail(f"shutdown.{task_id}", exc)
        reporter.update(task_id, "failed", "cleanup failed")
        return exc
    reporter.update(task_id, "done", shutdown_task.done_detail)
    return None


def _stop_stack_after_setup_failure(
    stack: DockerComposeStack,
) -> None:
    _stop_stack_with_shutdown_reporter(
        stack,
        running_detail="setup failed",
    )


def _stop_stack_with_shutdown_reporter(
    stack: DockerComposeStack,
    *,
    running_detail: str,
) -> None:
    _print_shutdown_section(file=sys.stderr)
    reporter = _SetupReporter(
        [_SetupTask("stack", "Stop Hanabi.live stack")],
        file=sys.stderr,
    )
    reporter.start()
    try:
        reporter.update("stack", "running", running_detail)
        stack.stop()
        reporter.update("stack", "done", "stopped")
    except Exception as exc:
        reporter.update("stack", "failed", "cleanup failed")
        print(
            f"warning: failed to stop local Hanabi.live stack: {exc}", file=sys.stderr
        )
    finally:
        reporter.finish()


def _start_remote_join_access(
    tunnel: CloudflareQuickTunnel | None = None,
) -> RemoteJoinAccess:
    last_error: CloudflareTunnelError | None = None
    for attempt_index in range(_REMOTE_JOIN_TUNNEL_ATTEMPTS):
        remote_access = _start_remote_join_tunnel(tunnel)
        try:
            _verify_remote_join_access(
                remote_access,
                final_attempt=attempt_index == _REMOTE_JOIN_TUNNEL_ATTEMPTS - 1,
            )
            return remote_access
        except CloudflareTunnelError as exc:
            last_error = exc
            if attempt_index == _REMOTE_JOIN_TUNNEL_ATTEMPTS - 1:
                raise
            continue
    assert last_error is not None
    raise last_error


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


def _verify_remote_join_access(
    remote_access: RemoteJoinAccess,
    *,
    final_attempt: bool = True,
) -> None:
    try:
        _setup_update("verify_tunnel", "running", "checking HTTP/WebSocket")
        remote_access.tunnel.verify()
        _setup_update("verify_tunnel", "done", "reachable")
    except CloudflareTunnelError:
        if final_attempt:
            _setup_update("verify_tunnel", "failed", "not reachable")
        else:
            _setup_update("verify_tunnel", "running", "retrying fresh URL")
        remote_access.shutdown()
        raise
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
    with timing.span("willflame.create_join_sessions"):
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


def _start_willflame_runtime_for_session(
    args: argparse.Namespace,
    *,
    control_client: ResearchControlClient,
    session_id: str,
    payload: dict,
    replay_dir: Path,
) -> tuple[DockerComposeWillflameRuntime | None, list[WillflameRuntimeSpec]]:
    if not _willflame_players(payload):
        return None, []
    runtime = None
    try:
        _setup_update("willflame", "running", "minting join sessions")
        specs = _mint_willflame_specs(
            control_client,
            session_id=session_id,
            payload=payload,
        )
        if not specs:
            _setup_update("willflame", "done", "no services")
            return None, []
        runtime = _build_willflame_runtime(
            args,
            replay_dir=replay_dir,
            admin_token=_control_client_admin_token(control_client),
        )
        _setup_update("willflame", "running", "starting services")
        runtime.start(specs)
        runtime.assert_healthy()
        _setup_update(
            "willflame",
            "done",
            _willflame_services_detail(len(specs)),
        )
        return runtime, specs
    except BaseException:
        _setup_update("willflame", "failed", "startup failed")
        if runtime is not None:
            runtime.shutdown()
        raise


def _start_willflame_runtime_with_session_cleanup(
    args: argparse.Namespace,
    *,
    control_client: ResearchControlClient,
    session_id: str,
    payload: dict,
    replay_dir: Path,
    tunnel: RemoteJoinAccess | None,
    stack: DockerComposeStack,
    owns_stack: bool,
) -> tuple[DockerComposeWillflameRuntime | None, list[WillflameRuntimeSpec]]:
    """Start Willflame or release every already-started session resource."""

    try:
        return _start_willflame_runtime_for_session(
            args,
            control_client=control_client,
            session_id=session_id,
            payload=payload,
            replay_dir=replay_dir,
        )
    except BaseException:
        _mark_profile_cleanup_started(args)
        _cleanup_play_session(
            tunnel=tunnel,
            stack=stack,
            interrupted=False,
            owns_stack=owns_stack,
        )
        raise


def _control_client_admin_token(control_client: ResearchControlClient) -> str | None:
    token = getattr(control_client, "admin_token", None)
    if token is None:
        return None
    return str(token)


def _willflame_services_detail(count: int) -> str:
    if count == 1:
        return "1 service"
    return f"{count} services"


def _build_willflame_runtime(
    args: argparse.Namespace, *, replay_dir: Path, admin_token: str | None = None
) -> DockerComposeWillflameRuntime:
    runtime = DockerComposeWillflameRuntime(
        compose_file=Path(args.compose_file),
        override_dir=replay_dir,
    )
    compose_environment = _willflame_compose_environment(args, admin_token=admin_token)
    if compose_environment and hasattr(runtime, "compose_environment"):
        runtime.compose_environment = compose_environment
    return runtime


def _willflame_compose_environment(
    args: argparse.Namespace, *, admin_token: str | None
) -> dict[str, str]:
    if admin_token is None:
        return {}
    control_port = str(args.control_port)
    return {
        "HANABI_LIVE_ADMIN_TOKEN": admin_token,
        "HANABI_LIVE_LOCALHOST_PORT": control_port,
        "LOCALHOST_PORT": control_port,
    }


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
            f"  join {player_label}: {_format_cli_link(join_link, file=file)}",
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
    """Return display labels and reachable URLs for eligible human players.

    Remote links are rewritten through the verified public tunnel. Join links
    for bot players and other server-only identities are omitted.

    Raises:
        RuntimeError: If a remote human needs a link before the public tunnel
            is available.
    """

    unified_join_link = _validated_unified_join_link(created_game, payload)
    if unified_join_link is not None:
        return [("Unified manual game", unified_join_link)]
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
    unified_join_link = _validated_unified_join_link(created_game, payload)
    if unified_join_link is not None:
        webbrowser.open(unified_join_link)
        return
    local_human_ids = {
        player["roster_player_id"]
        for player in payload["roster_players"]
        if player.get("type") == "human" and player.get("location") == "local"
    }
    for roster_player_id, join_link in sorted(created_game.join_links.items()):
        if roster_player_id in local_human_ids:
            webbrowser.open(join_link)


def _validated_unified_join_link(
    created_game: CreatedSingleGame | CreatedPregameTable,
    payload: dict,
) -> str | None:
    """Return the sole unified link, failing closed for incompatible responses."""

    if payload.get("unified") is not True:
        return None
    if not isinstance(created_game, CreatedSingleGame):
        raise UnifiedProtocolError(
            "Unified mode requires a Single Game response; "
            "the running Hanabi.live image or protocol is stale."
        )
    validate_unified_create_response(created_game)
    assert created_game.unified_join_link is not None
    return created_game.unified_join_link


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
