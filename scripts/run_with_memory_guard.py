"""Run one command under a combined process-tree resident-memory ceiling."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

import psutil

DEFAULT_LIMIT_GIB = 8.0
DEFAULT_SAMPLE_SECONDS = 0.1
DEFAULT_GRACE_SECONDS = 2.0


@dataclass(frozen=True)
class TreeSample:
    """One combined process-tree memory observation."""

    rss_bytes: int
    processes: tuple[psutil.Process, ...]


def _sample_tree(
    root_pid: int,
    observed: dict[tuple[int, float], psutil.Process],
) -> TreeSample:
    """Sample the root and every descendant whose identity has been observed."""

    try:
        root = psutil.Process(root_pid)
        candidates = (root, *root.children(recursive=True))
    except psutil.Error:
        candidates = ()

    for process in candidates:
        try:
            observed[(process.pid, process.create_time())] = process
        except psutil.Error:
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
        except psutil.Error:
            continue
    return TreeSample(rss_bytes=rss_bytes, processes=tuple(live))


def _terminate_tree(
    process: subprocess.Popen[bytes],
    observed: dict[tuple[int, float], psutil.Process],
    *,
    grace_seconds: float,
) -> None:
    """Terminate the isolated process group and all observed descendants."""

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
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif process.poll() is None:
            process.kill()

    survivors = _sample_tree(process.pid, observed).processes
    for survivor in survivors:
        try:
            survivor.kill()
        except psutil.Error:
            continue
    if survivors:
        psutil.wait_procs(survivors, timeout=grace_seconds)


def _parser() -> argparse.ArgumentParser:
    """Build the guarded-command argument parser."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-gib", type=float, default=DEFAULT_LIMIT_GIB)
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


def main(argv: list[str] | None = None) -> int:
    """Run a command and kill its process tree if combined RSS exceeds the limit."""

    args = _parser().parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise SystemExit("a command is required after --")
    if args.limit_gib <= 0 or args.sample_seconds <= 0 or args.grace_seconds <= 0:
        raise SystemExit("memory and timing limits must be positive")

    limit_bytes = int(args.limit_gib * 1024**3)
    process = subprocess.Popen(
        command,
        stdin=None,
        stdout=None,
        stderr=None,
        start_new_session=os.name == "posix",
    )
    observed: dict[tuple[int, float], psutil.Process] = {}
    peak_rss_bytes = 0
    breached = False
    while process.poll() is None:
        sample = _sample_tree(process.pid, observed)
        peak_rss_bytes = max(peak_rss_bytes, sample.rss_bytes)
        if sample.rss_bytes > limit_bytes:
            breached = True
            print(
                "memory guard: terminating process tree after combined RSS "
                f"exceeded {limit_bytes} bytes ({sample.rss_bytes} bytes)",
                file=sys.stderr,
                flush=True,
            )
            _terminate_tree(
                process,
                observed,
                grace_seconds=args.grace_seconds,
            )
            break
        time.sleep(args.sample_seconds)

    return_code = process.poll()
    if return_code is None:
        return_code = process.wait(timeout=args.grace_seconds)
    final_sample = _sample_tree(process.pid, observed)
    peak_rss_bytes = max(peak_rss_bytes, final_sample.rss_bytes)
    if final_sample.processes:
        _terminate_tree(
            process,
            observed,
            grace_seconds=args.grace_seconds,
        )
    print(
        f"memory guard: peak combined RSS {peak_rss_bytes} bytes",
        file=sys.stderr,
        flush=True,
    )
    return 137 if breached else int(return_code)


if __name__ == "__main__":
    raise SystemExit(main())
