"""Render live lifecycle progress and configuration in the host terminal."""

from __future__ import annotations

import os
import sys
import threading
from llm_hanabi.cli_progress import (
    ProgressReporter,
    ProgressTask as _SetupTask,
    supports_ansi_control as _supports_ansi_control,
    format_indicator as _format_setup_indicator,
    format_status as _format_setup_status,
    print_status as _print_setup_status,
)

from hanabi_live.cli_roster import _has_remote_human, _willflame_players

_ACTIVE_SETUP_REPORTER = None
_ACTIVE_SETUP_REPORTER_LOCK = threading.RLock()


class _SetupReporter(ProgressReporter):
    """Register the shared renderer for Hanabi lifecycle callbacks."""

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


def _supports_color(file) -> bool:
    """Check whether the output accepts enabled terminal colors."""
    return bool(
        os.environ.get("NO_COLOR") is None and hasattr(file, "isatty") and file.isatty()
    )
