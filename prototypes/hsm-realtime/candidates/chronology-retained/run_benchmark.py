"""Launch one retained benchmark worker with startup timing and timeout."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_WORKER = _HERE / "benchmark.py"


def _parse() -> tuple[argparse.Namespace, list[str]]:
    """Separate launcher controls from arguments forwarded to the worker."""

    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--help", action="store_true")
    return parser.parse_known_args()


def _rss_children() -> dict[str, int | str]:
    """Normalize the launcher's observed child-process high-water RSS."""

    raw = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    multiplier = 1 if platform.system() == "Darwin" else 1024
    return {
        "ru_maxrss_raw": raw,
        "source_unit": "bytes" if multiplier == 1 else "KiB",
        "bytes": raw * multiplier,
    }


def _tail(value: str | bytes | None) -> str:
    """Return a bounded diagnostic tail from subprocess output."""

    if value is None:
        return ""
    text = value.decode(errors="replace") if isinstance(value, bytes) else value
    return text[-8000:]


def _write(path: Path, payload: dict[str, Any]) -> None:
    """Write one compact machine-readable evidence line."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    path.write_text(rendered + "\n", encoding="utf-8")


def _failure(kind: str, message: str, args, elapsed: float, **extra) -> dict:
    """Build launcher-side timeout or process-failure evidence."""

    return {
        "schema_version": 2,
        "status": "FAILED_DIAGNOSTIC",
        "candidate": "chronology-retained",
        "funnel_status": "CONCEPTUAL",
        "launcher": {
            "fresh_worker_process": True,
            "whole_worker_timeout_enforced": True,
            "whole_worker_timeout_seconds": args.timeout_seconds,
            "worker_wall_seconds": elapsed,
            "timed_out": kind == "WorkerTimeout",
            "observed_child_peak_rss": _rss_children(),
        },
        "failure": {"type": kind, "message": message, **extra},
    }


def _help() -> int:
    """Show launcher controls and the worker's workload controls."""

    subprocess.run([sys.executable, str(_WORKER), "--help"], check=False)
    print("\nLauncher-only: --timeout-seconds FLOAT (default: 3600)")
    return 0


def main() -> int:
    """Run, time, and annotate exactly one isolated benchmark worker."""

    args, forwarded = _parse()
    if args.help:
        return _help()
    if args.output is None:
        raise ValueError("--output is required")
    if args.timeout_seconds <= 0:
        raise ValueError("timeout-seconds must be positive")
    environment = os.environ.copy()
    environment["CHRONOLOGY_RETAINED_LAUNCH_EPOCH_NS"] = str(time.time_ns())
    command = [
        sys.executable,
        str(_WORKER),
        *forwarded,
        "--output",
        str(args.output),
    ]
    started = time.perf_counter_ns()
    try:
        completed = subprocess.run(
            command,
            env=environment,
            capture_output=True,
            text=True,
            timeout=args.timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        elapsed = (time.perf_counter_ns() - started) / 1e9
        payload = _failure(
            "WorkerTimeout",
            f"worker exceeded {args.timeout_seconds} seconds and was killed",
            args,
            elapsed,
            stdout_tail=_tail(error.stdout),
            stderr_tail=_tail(error.stderr),
        )
        _write(args.output, payload)
        print(json.dumps({"output": str(args.output), "status": payload["status"]}))
        return 124
    elapsed = (time.perf_counter_ns() - started) / 1e9
    try:
        payload = json.loads(args.output.read_text(encoding="utf-8"))
    except Exception as error:
        payload = _failure(
            "WorkerOutputFailure",
            str(error),
            args,
            elapsed,
            returncode=completed.returncode,
            stdout_tail=_tail(completed.stdout),
            stderr_tail=_tail(completed.stderr),
        )
    payload["launcher"] = {
        "fresh_worker_process": True,
        "whole_worker_timeout_enforced": True,
        "whole_worker_timeout_seconds": args.timeout_seconds,
        "worker_wall_seconds": elapsed,
        "worker_returncode": completed.returncode,
        "timed_out": False,
        "observed_child_peak_rss": _rss_children(),
        "stdout_tail": _tail(completed.stdout),
        "stderr_tail": _tail(completed.stderr),
    }
    if completed.returncode != 0 and payload.get("status") != "FAILED_DIAGNOSTIC":
        payload["status"] = "FAILED_DIAGNOSTIC"
        payload["failure"] = {
            "type": "WorkerExitFailure",
            "message": f"worker exited {completed.returncode}",
        }
    _write(args.output, payload)
    print(json.dumps({"output": str(args.output), "status": payload["status"]}))
    return 0 if payload["status"].startswith("MEASURED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
