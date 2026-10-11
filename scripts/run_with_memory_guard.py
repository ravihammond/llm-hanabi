"""Run one command under a combined process-tree resident-memory ceiling."""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

import psutil

DEFAULT_SAMPLE_SECONDS = 0.1
DEFAULT_GRACE_SECONDS = 2.0


@dataclass(frozen=True)
class TreeSample:
    """One combined process-tree memory observation.

    Attributes:
        rss_bytes: Sum of the observed processes' resident-memory readings.
        processes: Processes with successfully measured live identities.
    """

    rss_bytes: int
    processes: tuple[psutil.Process, ...]


def _sample_tree(
    root_pid: int,
    observed: dict[tuple[int, float], psutil.Process],
) -> TreeSample:
    """Sample the root and every descendant whose identity has been observed.

    Args:
        root_pid: Owned command's process identifier.
        observed: Previously discovered process identities, updated in place.

    Returns:
        Combined resident bytes and the live processes contributing to them.

    Raises:
        psutil.Error: A process cannot be inspected for a reason other than exit.
    """
    # Exited processes are expected. Denied readings must reach the caller.
    try:
        root = psutil.Process(root_pid)
        candidates = (root, *root.children(recursive=True))
    except psutil.NoSuchProcess:
        candidates = ()

    for process in candidates:
        try:
            observed[(process.pid, process.create_time())] = process
        except psutil.NoSuchProcess:
            continue

    rss_bytes = 0
    live: list[psutil.Process] = []
    for identity, process in tuple(observed.items()):
        try:
            if (
                process.create_time() != identity[1]
                or not process.is_running()
                or process.status() == psutil.STATUS_ZOMBIE
            ):
                continue
            rss_bytes += process.memory_info().rss
            live.append(process)
        except psutil.NoSuchProcess:
            continue
    return TreeSample(rss_bytes=rss_bytes, processes=tuple(live))


def _terminate_tree(
    process: subprocess.Popen[bytes],
    observed: dict[tuple[int, float], psutil.Process],
    *,
    grace_seconds: float,
) -> None:
    """Terminate the isolated process group and all observed descendants.

    Args:
        process: Owned command created in an isolated process group.
        observed: Process identities discovered while observing this command.
        grace_seconds: Maximum wait before and after forced termination.
    """
    # Ask the owned group to stop, allowing a short interval for cleanup.
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.terminate()

    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        pass

    # The parent can exit while an undiscovered child ignores TERM. Always finish
    # the owned group, even when the parent's wait returned successfully.
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.kill()
    process.wait(timeout=grace_seconds)

    # Cleanup must still work when memory inspection itself caused the failure.
    # Known process objects retain identity checks before sending a signal.
    known = tuple(observed.values())
    for survivor in known:
        try:
            survivor.kill()
        except psutil.NoSuchProcess:
            continue
    if known:
        _, alive = psutil.wait_procs(known, timeout=grace_seconds)
        if alive:
            raise RuntimeError(
                "memory guard: could not confirm workload termination"
            )


def _parser() -> argparse.ArgumentParser:
    """Build the guarded-command argument parser.

    Returns:
        Parser requiring a deliberate budget before the requested command.
    """
    # A budget must be selected for this machine, rather than inherited silently.
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-gib", type=float, required=True)
    parser.add_argument(
        "--sample-seconds",
        type=float,
        default=DEFAULT_SAMPLE_SECONDS,
    )
    parser.add_argument(
        "--grace-seconds",
        type=float,
        default=DEFAULT_GRACE_SECONDS,
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def _can_monitor(limit_bytes: int) -> bool:
    """Check for usable process readings before starting any workload.

    Args:
        limit_bytes: Chosen workload budget and the minimum system reserve.

    Returns:
        Whether the guard can measure its own process and discover descendants.
    """
    # A missing reading cannot establish that a future workload fits its budget.
    try:
        sample = _sample_tree(os.getpid(), {})
        available = psutil.virtual_memory().available
    except (psutil.Error, OSError) as error:
        print(
            f"memory guard: cannot monitor memory: {error}; refusing to start command",
            file=sys.stderr,
            flush=True,
        )
        return False
    if sample.rss_bytes <= 0 or not sample.processes:
        print(
            "memory guard: cannot monitor memory; refusing to start command",
            file=sys.stderr,
            flush=True,
        )
        return False
    if available < 2 * limit_bytes:
        print(
            f"memory guard: insufficient system headroom ({available} available bytes); "
            f"need {2 * limit_bytes} bytes for the workload and reserve",
            file=sys.stderr,
            flush=True,
        )
        return False
    return True


def _wait_with_budget(process, args, observed):
    """Observe the command until it exits or exceeds its resident-memory budget.

    Args:
        process: Owned command running in its isolated process group.
        args: Validated command-line memory and timing settings.
        observed: Known process identities retained for final cleanup.

    Returns:
        Whether the budget was exceeded and the highest sampled resident bytes.
    """
    # Every observation includes known descendants, even if they are reparented.
    peak_rss_bytes = 0
    limit_bytes = int(args.limit_gib * 1024**3)
    while process.poll() is None:
        sample = _sample_tree(process.pid, observed)
        peak_rss_bytes = max(peak_rss_bytes, sample.rss_bytes)
        available = psutil.virtual_memory().available
        if sample.rss_bytes > limit_bytes or available < limit_bytes:
            print(
                "memory guard: stopping workload for RSS or system headroom limit; "
                f"RSS {sample.rss_bytes}, available {available}, budget {limit_bytes} bytes",
                file=sys.stderr,
                flush=True,
            )
            return True, peak_rss_bytes
        time.sleep(args.sample_seconds)
    return False, peak_rss_bytes


def _finish_command(process, args) -> int:
    """Monitor the owned command and clean it up on every exit path.

    Args:
        process: Owned command running in its isolated process group.
        args: Validated command-line memory and timing settings.

    Returns:
        The command status, 137 for excessive memory, or 2 for lost monitoring.
    """
    # A lost reading aborts the workload and cannot be presented as a zero peak.
    observed: dict[tuple[int, float], psutil.Process] = {}
    try:
        breached, peak_rss_bytes = _wait_with_budget(process, args, observed)
        return_code = (
            137 if breached else process.wait(timeout=args.grace_seconds)
        )
        if not breached:
            final_sample = _sample_tree(process.pid, observed)
            peak_rss_bytes = max(peak_rss_bytes, final_sample.rss_bytes)
        peak = (
            f"{peak_rss_bytes} bytes"
            if peak_rss_bytes
            else "unknown (no live samples)"
        )
        print(
            f"memory guard: peak combined RSS {peak}",
            file=sys.stderr,
            flush=True,
        )
        return int(return_code)
    except (psutil.Error, OSError) as error:
        print(
            f"memory guard: cannot monitor memory: {error}; peak RAM is unknown",
            file=sys.stderr,
            flush=True,
        )
        return 2
    finally:
        _terminate_tree(process, observed, grace_seconds=args.grace_seconds)


def main(argv: list[str] | None = None) -> int:
    """Run a command only with usable monitoring, then enforce its RSS budget.

    Args:
        argv: Command-line options, or None to read the actual invocation.

    Returns:
        Command exit status, 137 for excessive memory, or 2 for unavailable monitoring.
    """
    # Validate the request and check observation before starting the real command.
    parser = _parser()
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("a command is required after --")
    limits = (args.limit_gib, args.sample_seconds, args.grace_seconds)
    if any(not math.isfinite(value) or value <= 0 for value in limits):
        parser.error("memory and timing limits must be positive and finite")
    if not _can_monitor(int(args.limit_gib * 1024**3)):
        return 2

    process = subprocess.Popen(
        command,
        stdin=None,
        stdout=None,
        stderr=None,
        start_new_session=os.name == "posix",
    )
    return _finish_command(process, args)


if __name__ == "__main__":
    raise SystemExit(main())
