"""Render live lifecycle progress and configuration in the host terminal."""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass

from hanabi_live.cli_roster import _has_remote_human, _willflame_players

_ACTIVE_SETUP_REPORTER = None
_ACTIVE_SETUP_REPORTER_LOCK = threading.RLock()
_SETUP_RUNNING_FRAMES = (": ", "\u02d9\u02d9", " :", "..")
_SETUP_ANIMATION_INTERVAL_SECONDS = 0.16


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
        interactive: bool | None = None,
    ) -> None:
        """Configure lifecycle task rendering and its animation resources."""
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
        """Activate this lifecycle reporter within its context."""
        self.start()
        with _ACTIVE_SETUP_REPORTER_LOCK:
            global _ACTIVE_SETUP_REPORTER
            _ACTIVE_SETUP_REPORTER = self
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        """Release the active reporter and stop its animation."""
        with _ACTIVE_SETUP_REPORTER_LOCK:
            global _ACTIVE_SETUP_REPORTER
            if _ACTIVE_SETUP_REPORTER is self:
                _ACTIVE_SETUP_REPORTER = None
        self.finish()

    def start(self) -> None:
        """Start progress animation when interactive output is available."""
        if self._interactive:
            self._start_animation_loop()

    def finish(self) -> None:
        """Stop progress animation and flush its final output."""
        self._stop_animation_loop()
        if self._interactive and self._rendered:
            self._file.flush()

    def update(self, task_id: str, status: str, detail: str | None = None) -> None:
        """Record task progress and refresh its visible status."""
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
        """Render progress while holding the output lock."""
        with self._lock:
            self._render_locked()

    def _render_locked(self) -> None:
        """Refresh all visible task rows under the output lock."""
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
        """Format one task using the current animation frame."""
        return _format_setup_status(
            task.status,
            task.label,
            task.detail,
            file=self._file,
            running_frame=self._running_frame_index,
        )

    def _start_animation_loop(self) -> None:
        """Start the progress animation thread once."""
        if self._animation_thread is not None:
            return
        self._animation_thread = threading.Thread(
            target=self._animation_loop,
            name="hanabi-live-setup-reporter",
            daemon=True,
        )
        self._animation_thread.start()

    def _stop_animation_loop(self) -> None:
        """Stop and join the progress animation thread."""
        self._animation_stop.set()
        thread = self._animation_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def _animation_loop(self) -> None:
        """Advance animation while a visible task is running."""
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
    """Create the progress reporter for this configured lifecycle."""
    return _SetupReporter(_setup_tasks_for_payload(payload))


def _setup_tasks_for_payload(payload: dict) -> list[_SetupTask]:
    """Select setup tasks required by the lifecycle and roster."""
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
    """Publish progress to the active lifecycle reporter."""
    with _ACTIVE_SETUP_REPORTER_LOCK:
        reporter = _ACTIVE_SETUP_REPORTER
    if reporter is None:
        _print_setup_status(status, task_id, detail)
        return
    reporter.update(task_id, status, detail)


def _print_setup_status(
    status: str, label: str, detail: str | None = None, *, file=None
) -> None:
    """Print one complete setup status line."""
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
    """Format a status indicator, task label, and optional detail."""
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
    """Format the current task status or animation frame."""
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
    """Print the resolved game configuration before startup."""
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
    """Describe the configured roster in seat order."""
    labels = [_player_label(player) for player in payload["roster_players"]]
    return ", ".join(labels)


def _player_label(player: dict) -> str:
    """Format the runtime and location of one roster player."""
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
    """Print a separated lifecycle section title."""
    if file is None:
        file = sys.stdout
    print("", file=file)
    print(_style(title, "1", file=file), file=file, flush=True)


def _print_shutdown_section(*, file=None) -> None:
    """Print the cleanup section to the diagnostic stream."""
    if file is None:
        file = sys.stderr
    print("", file=file)
    _print_section("Shutdown", file=file)


def _print_key_value(key: str, value: str, *, file=None) -> None:
    """Print one labeled configuration value."""
    if file is None:
        file = sys.stdout
    print(f"  {key}: {value}", file=file, flush=True)


def _print_step(label: str, detail: str | None = None, *, file=None) -> None:
    """Print one pending operation and optional detail."""
    if file is None:
        file = sys.stdout
    suffix = f" ({detail})" if detail else ""
    print(f"  .. {label}{suffix}", file=file, flush=True)


def _print_done(label: str, detail: str | None = None, *, file=None) -> None:
    """Print one completed operation and optional detail."""
    if file is None:
        file = sys.stdout
    suffix = f": {detail}" if detail else ""
    print(f"  {_style('OK', '32', file=file)} {label}{suffix}", file=file, flush=True)


def _style(text: str, code: str, *, file=None) -> str:
    """Apply color when the selected output supports it."""
    if file is None:
        file = sys.stdout
    if not _supports_color(file):
        return text
    return f"\033[{code}m{text}\033[0m"


def _style_setup_indicator(text: str, code: str, *, file=None) -> str:
    """Apply setup indicator styling when supported."""
    if file is None:
        file = sys.stdout
    if not _supports_setup_indicator_color(file):
        return text
    return f"\033[{code}m{text}\033[0m"


def _supports_color(file) -> bool:
    """Check whether the output accepts enabled terminal colors."""
    return bool(
        os.environ.get("NO_COLOR") is None and hasattr(file, "isatty") and file.isatty()
    )


def _supports_setup_indicator_color(file) -> bool:
    """Check whether the output supports colored progress indicators."""
    return bool(
        hasattr(file, "isatty")
        and file.isatty()
        and os.environ.get("TERM") not in {None, "dumb"}
    )


def _supports_ansi_control(file) -> bool:
    """Check whether the output supports terminal control sequences."""
    return bool(
        hasattr(file, "isatty")
        and file.isatty()
        and os.environ.get("TERM") not in {None, "dumb"}
    )
