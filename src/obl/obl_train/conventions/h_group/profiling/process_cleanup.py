"""Discover and clean the profiler-owned process tree."""

from __future__ import annotations

import contextlib
import math
import os
import queue
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, BinaryIO, TextIO

import psutil

from .protocol import (
    FRAME_HEADER_BYTES,
    PROTOCOL_FD_ENV,
    ProfileWorkerFailureKind,
    ProfileWorkerPhase,
    ProtocolFrameKind,
    decode_header,
    decode_payload,
)

if TYPE_CHECKING:
    from .model import ProfileConfig

DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 5.0
DEFAULT_SAMPLE_INTERVAL_SECONDS = 0.25
DEFAULT_TERMINATION_GRACE_SECONDS = 2.0
DEFAULT_STREAM_CAPTURE_LIMIT_BYTES = 256 * 1024
_SUPERVISOR_EVENT_POLL_INTERVAL_SECONDS = 0.01
_OWNERSHIP_TOKEN_ENV = "HSM_PROFILER_OWNERSHIP_TOKEN"


_PHASE_DISPLAY_NAMES = {
    ProfileWorkerPhase.STARTUP: "Starting the game",
    ProfileWorkerPhase.PREPARATION: "Preparing the game state",
    ProfileWorkerPhase.LOWERING: "Preparing executable game logic",
    ProfileWorkerPhase.COMPILATION: "Compiling the game logic",
    ProfileWorkerPhase.BOUNDARY_ADVANCEMENT: "Replaying earlier actions",
    ProfileWorkerPhase.TARGET_DISPATCH: "Starting inspection",
    ProfileWorkerPhase.TARGET_SYNCHRONIZATION: "Inspecting boundary",
    ProfileWorkerPhase.REPORT_MATERIALIZATION: "Building the explanation",
}


from .supervision_models import ProcessCleanup, TreeSample


def process_group_exists(process_group_id: int) -> bool:
    """Return whether any process remains in the worker-owned process group."""

    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _discover_owned_processes(
    ownership_token: str,
) -> tuple[psutil.Process, ...]:
    """Find worker descendants even after they detach or become orphaned.

    The random token is inherited through the worker environment and is unique
    to one supervision call. Processes that the current user cannot inspect are
    omitted rather than weakening the process-group cleanup path.

    Args:
        ownership_token: Per-run token assigned before worker creation.

    Returns:
        Currently visible processes carrying the per-run ownership token.
    """

    owned: list[psutil.Process] = []
    for candidate in psutil.process_iter():
        try:
            if candidate.environ().get(_OWNERSHIP_TOKEN_ENV) == ownership_token:
                owned.append(candidate)
        except psutil.Error:
            continue
    return tuple(owned)


def terminate_process_group(
    process: subprocess.Popen[bytes],
    observed_processes: tuple[psutil.Process, ...],
    *,
    grace_seconds: float,
    ownership_token: str,
) -> ProcessCleanup:
    """Request graceful group shutdown, then kill and reap every survivor.

    Args:
        process: Direct worker process created by the supervisor.
        observed_processes: Descendants retained from scheduled RSS samples.
        grace_seconds: Time allowed for each graceful or forced cleanup stage.
        ownership_token: Per-run marker inherited by detached descendants.

    Returns:
        Typed cleanup success and privacy-safe actions for failure reporting.
    """

    actions: list[str] = []
    graceful_deadline = time.monotonic() + grace_seconds
    tracked = {member.pid: member for member in observed_processes}
    try:
        root = psutil.Process(process.pid)
        tracked[root.pid] = root
    except psutil.Error:
        root = None
    for owned in _discover_owned_processes(ownership_token):
        tracked[owned.pid] = owned
    _, initial_survivors = psutil.wait_procs(list(tracked.values()), timeout=0)
    if process.poll() is None or initial_survivors or process_group_exists(process.pid):
        try:
            os.killpg(process.pid, signal.SIGTERM)
            actions.append("sent SIGTERM to worker process group")
        except (OSError, ProcessLookupError):
            for member in tracked.values():
                try:
                    member.terminate()
                except psutil.Error:
                    pass
            actions.append("requested graceful termination for observed process tree")

    # Keep discovering descendants while the direct worker handles SIGTERM.
    # The ownership-token scan below also finds children reparented after exit.
    while time.monotonic() < graceful_deadline and process.poll() is None:
        if root is not None:
            try:
                descendants = root.children(recursive=True)
            except psutil.Error:
                descendants = []
            for descendant in descendants:
                if descendant.pid in tracked:
                    continue
                tracked[descendant.pid] = descendant
                try:
                    descendant.terminate()
                except psutil.Error:
                    pass
        time.sleep(min(0.01, max(0.0, graceful_deadline - time.monotonic())))
    for owned in _discover_owned_processes(ownership_token):
        tracked[owned.pid] = owned
        try:
            owned.terminate()
        except psutil.Error:
            pass
    remaining_grace = max(0.0, graceful_deadline - time.monotonic())
    _, survivors = psutil.wait_procs(list(tracked.values()), timeout=remaining_grace)
    if process.poll() is None or survivors or process_group_exists(process.pid):
        try:
            os.killpg(process.pid, signal.SIGKILL)
            actions.append("sent SIGKILL to surviving worker process group")
        except (OSError, ProcessLookupError):
            for member in tracked.values():
                try:
                    member.kill()
                except psutil.Error:
                    pass
            actions.append("force-terminated surviving observed processes")
        if process.poll() is None:
            process.wait()
    for survivor in survivors:
        try:
            survivor.kill()
        except psutil.Error:
            pass
    remaining: list[psutil.Process] = []
    if survivors:
        _, remaining = psutil.wait_procs(survivors, timeout=grace_seconds)
    late_cleanup_deadline = time.monotonic() + grace_seconds
    while late_owned := _discover_owned_processes(ownership_token):
        for owned in late_owned:
            try:
                owned.kill()
            except psutil.Error:
                pass
        _, remaining = psutil.wait_procs(
            list(late_owned),
            timeout=max(0.0, late_cleanup_deadline - time.monotonic()),
        )
        if time.monotonic() >= late_cleanup_deadline:
            break
    cleanup_failed = (
        process.poll() is None
        or bool(remaining)
        or process_group_exists(process.pid)
        or bool(_discover_owned_processes(ownership_token))
    )
    if cleanup_failed:
        actions.append("cleanup failed to stop all observed processes")
    elif survivors:
        actions.append("reaped surviving descendants")
    else:
        actions.append("reaped worker and observed descendants")
    return ProcessCleanup(
        succeeded=not cleanup_failed,
        actions=tuple(actions),
    )


def cleanup_owned_process_group(
    process: subprocess.Popen[bytes],
    observed_processes: dict[int, psutil.Process],
    *,
    grace_seconds: float,
    ownership_token: str,
) -> None:
    """Unconditionally stop the owned group before its pipes are closed.

    Args:
        process: Direct worker process created by the supervisor.
        observed_processes: Mutable descendants retained by resource sampling.
        grace_seconds: Time allowed for each cleanup stage.
        ownership_token: Per-run marker inherited by detached descendants.
    """

    if (
        process.poll() is None
        or process_group_exists(process.pid)
        or _discover_owned_processes(ownership_token)
    ):
        terminate_process_group(
            process,
            tuple(observed_processes.values()),
            grace_seconds=grace_seconds,
            ownership_token=ownership_token,
        )


def exit_state(exit_code: int) -> str:
    if exit_code < 0:
        return f"stopped by the operating system (signal {-exit_code})"
    return f"finished with status {exit_code}"


def plain_termination_actions(actions: tuple[str, ...]) -> str:
    """Translate cleanup evidence without exposing command-level names."""

    translations = {
        "sent SIGTERM to worker process group": (
            "asked all calculation processes to stop"
        ),
        "requested graceful termination for observed process tree": (
            "asked all calculation processes to stop"
        ),
        "sent SIGKILL to surviving worker process group": (
            "forced the remaining calculation processes to stop"
        ),
        "force-terminated surviving observed processes": (
            "forced the remaining calculation processes to stop"
        ),
        "reaped surviving descendants": (
            "confirmed that no calculation process remained"
        ),
        "reaped worker and observed descendants": (
            "confirmed that no calculation process remained"
        ),
        "cleanup failed to stop all observed processes": (
            "could not confirm that every calculation process stopped"
        ),
    }
    return "; ".join(translations.get(action, action) for action in actions)
