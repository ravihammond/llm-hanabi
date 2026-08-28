"""Discover, terminate, and reap the profiler-owned process tree."""

from __future__ import annotations

import os
import signal
import subprocess
import time

import psutil

from .resources import OWNERSHIP_TOKEN_ENV, ProcessCleanup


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
            if candidate.environ().get(OWNERSHIP_TOKEN_ENV) == ownership_token:
                owned.append(candidate)
        except psutil.Error:
            continue
    return tuple(owned)


def _wait_for_descendants(
    tracked: tuple[psutil.Process, ...] | list[psutil.Process],
    *,
    direct_worker_pid: int,
    timeout: float,
) -> tuple[list[psutil.Process], list[psutil.Process]]:
    """Wait without letting psutil reap the direct subprocess child."""

    descendants = [member for member in tracked if member.pid != direct_worker_pid]
    return psutil.wait_procs(descendants, timeout=timeout)


def _kill_late_owned_processes(
    ownership_token: str,
    *,
    direct_worker_pid: int,
    deadline: float,
) -> list[psutil.Process]:
    """Kill owned processes discovered after the main cleanup pass."""

    remaining: list[psutil.Process] = []
    while late_owned := _discover_owned_processes(ownership_token):
        for owned in late_owned:
            try:
                owned.kill()
            except psutil.Error:
                pass
        _, remaining = _wait_for_descendants(
            list(late_owned),
            direct_worker_pid=direct_worker_pid,
            timeout=max(0.0, deadline - time.monotonic()),
        )
        if time.monotonic() >= deadline:
            break
    return remaining


def _discover_during_grace(
    process: subprocess.Popen[bytes],
    root: psutil.Process | None,
    tracked: dict[int, psutil.Process],
    *,
    deadline: float,
) -> None:
    """Discover and terminate descendants during the graceful shutdown window."""

    while time.monotonic() < deadline and process.poll() is None:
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
        time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))


def terminate_process_group(
    process: subprocess.Popen[bytes],
    observed_processes: tuple[psutil.Process, ...],
    *,
    grace_seconds: float,
    ownership_token: str,
) -> ProcessCleanup:
    """Request graceful group shutdown, then kill and reap every survivor."""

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
    _, initial_survivors = _wait_for_descendants(
        list(tracked.values()),
        direct_worker_pid=process.pid,
        timeout=0,
    )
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

    _discover_during_grace(process, root, tracked, deadline=graceful_deadline)
    for owned in _discover_owned_processes(ownership_token):
        tracked[owned.pid] = owned
        try:
            owned.terminate()
        except psutil.Error:
            pass
    remaining_grace = max(0.0, graceful_deadline - time.monotonic())
    _, survivors = _wait_for_descendants(
        list(tracked.values()),
        direct_worker_pid=process.pid,
        timeout=remaining_grace,
    )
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
    late_remaining = _kill_late_owned_processes(
        ownership_token,
        direct_worker_pid=process.pid,
        deadline=time.monotonic() + grace_seconds,
    )
    remaining = late_remaining or remaining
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
