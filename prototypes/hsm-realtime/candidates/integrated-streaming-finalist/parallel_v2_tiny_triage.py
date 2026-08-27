"""Fixed launcher and import-light verifier for parallel-v2 tiny triage.

The only public operations are ``run --output ABS`` and ``verify ABS``.  Run
always publishes ``NONQUALIFYING_TRIAGE`` evidence, including on worker
failure; it exposes no workload, width, profile, warmup, sample, or threshold
controls.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from typing import Any

import parallel_v2_tiny_triage_contract as contract


WORKER_PATH = Path(__file__).resolve().with_name("parallel_v2_tiny_triage_worker.py")
TERMINATION_GRACE_SECONDS = 2


def _parser() -> argparse.ArgumentParser:
    """Build the two-operation public process interface."""

    parser = argparse.ArgumentParser(
        description="parallel-v2 tiny B0 triage", allow_abbrev=False
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "run", help="run the fixed two-coordinate triage", allow_abbrev=False
    )
    run.add_argument("--output", required=True, type=Path, metavar="ABS")
    verify = commands.add_parser(
        "verify", help="verify one existing result", allow_abbrev=False
    )
    verify.add_argument("result", type=Path, metavar="ABS")
    return parser


def _parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse only fixed run and import-light verify forms."""

    return _parser().parse_args(argv)


def _terminate_process_group(process: subprocess.Popen[Any]) -> None:
    """Terminate then kill the exact fresh worker process group."""

    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=TERMINATION_GRACE_SECONDS)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        process.wait()
        return
    process.wait()


def _read_progress(path: Path) -> list[dict[str, Any]]:
    """Retain only complete canonical JSONL phase records after worker exit."""

    if not path.is_file():
        return []
    rows = []
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            break
        rows.append(row)
    return rows


def _read_worker_result(path: Path) -> dict[str, Any] | None:
    """Decode canonical worker JSON without trusting it as final evidence."""

    if not path.is_file():
        return None
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
        encoded = contract.canonical_bytes(value) + b"\n"
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    if type(value) is not dict or raw != encoded:
        return None
    return value


def _log_tail(path: Path) -> str:
    """Return a bounded diagnostic suffix from the private worker log."""

    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(0, size - contract.FAILURE_LOG_TAIL_MAX_BYTES))
        return stream.read().decode("utf-8", errors="ignore")


def _worker_command(
    coordinate: dict[str, Any],
    result_path: Path,
    progress_path: Path,
    manifest_sha256: str,
) -> tuple[str, ...]:
    """Construct the private fixed worker invocation with no tuning knobs."""

    return (
        sys.executable,
        str(WORKER_PATH),
        "--coordinate",
        coordinate["coordinate_id"],
        "--result",
        str(result_path),
        "--progress",
        str(progress_path),
        "--source-manifest-sha256",
        manifest_sha256,
    )


def _normalized_failure(
    coordinate: dict[str, Any],
    *,
    kind: str,
    message: str,
    returncode: int | None,
    timed_out: bool,
    progress: list[dict[str, Any]],
    log_tail: str,
) -> dict[str, Any]:
    """Build durable supervisor-owned failure evidence for one coordinate."""

    encoded = message.encode("utf-8", errors="replace")
    message = encoded[: contract.FAILURE_MESSAGE_MAX_BYTES].decode(
        "utf-8", errors="ignore"
    )
    return {
        "coordinate": coordinate,
        "status": "FAILED",
        "failure_kind": kind,
        "failure_message": message,
        "returncode": returncode,
        "timed_out": timed_out,
        "progress": progress,
        "progress_available": bool(progress),
        "progress_sha256": contract.canonical_sha256(progress),
        "log_tail": log_tail,
    }


def _accept_complete_worker(
    value: dict[str, Any] | None,
    coordinate: dict[str, Any],
    manifest_sha256: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Accept only a complete, exact, source-bound worker record."""

    if value is None or value.get("status") != "COMPLETE":
        return None, None
    try:
        contract._verify_complete_worker(value, coordinate)
    except (KeyError, TypeError, contract.ContractError) as error:
        detail = str(error) if isinstance(error, contract.ContractError) else type(error).__name__
        digest = contract.canonical_sha256(value)
        size = len(contract.canonical_bytes(value)) + 1
        diagnostic = (
            f"worker result failed validation; verifier_error={type(error).__name__}: "
            f"{detail}; canonical_payload_sha256={digest}; canonical_file_bytes={size}"
        )
        return None, diagnostic
    worker_sha = value["provenance"]["source_manifest_sha256"]
    if worker_sha != manifest_sha256:
        digest = contract.canonical_sha256(value)
        size = len(contract.canonical_bytes(value)) + 1
        return None, (
            "worker result failed validation; verifier_error=source manifest mismatch; "
            f"canonical_payload_sha256={digest}; canonical_file_bytes={size}"
        )
    return value, None


def _run_worker(
    coordinate: dict[str, Any], manifest_sha256: str
) -> dict[str, Any]:
    """Supervise one fresh process group through its fixed absolute timeout."""

    workspace = Path(tempfile.mkdtemp(prefix="parallel-v2-tiny-triage-"))
    result_path = workspace / "worker-result.json"
    progress_path = workspace / "worker-progress.jsonl"
    log_path = workspace / "worker.log"
    process: subprocess.Popen[Any] | None = None
    timed_out = False
    try:
        with log_path.open("xb") as log:
            try:
                process = subprocess.Popen(
                    _worker_command(
                        coordinate, result_path, progress_path, manifest_sha256
                    ),
                    cwd=contract.REPO,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except OSError as error:
                return _normalized_failure(
                    coordinate,
                    kind="SubprocessLaunchError",
                    message=str(error),
                    returncode=None,
                    timed_out=False,
                    progress=[],
                    log_tail="",
                )
            try:
                process.wait(timeout=coordinate["timeout_seconds"])
            except subprocess.TimeoutExpired:
                timed_out = True
                _terminate_process_group(process)
        progress = _read_progress(progress_path)
        tail = _log_tail(log_path)
        value = _read_worker_result(result_path)
        if not timed_out and process.returncode == 0:
            accepted, diagnostic = _accept_complete_worker(
                value, coordinate, manifest_sha256
            )
            if accepted is not None:
                return accepted
            kind = "InvalidWorkerEvidence"
            message = diagnostic or "worker result failed validation"
        elif timed_out:
            kind = "SupervisorTimeout"
            message = f"worker exceeded fixed {coordinate['timeout_seconds']}s timeout"
        elif value is not None and value.get("status") == "FAILED":
            kind = str(value.get("failure_kind", "WorkerFailure"))
            message = str(value.get("failure_message", "worker failed"))
        else:
            kind, message = "WorkerProcessFailure", "worker exited without valid evidence"
        return _normalized_failure(
            coordinate,
            kind=kind,
            message=message,
            returncode=process.returncode,
            timed_out=timed_out,
            progress=progress,
            log_tail=tail,
        )
    finally:
        if process is not None and process.poll() is None:
            _terminate_process_group(process)
        for path in (result_path, progress_path, log_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        try:
            workspace.rmdir()
        except OSError:
            pass


def _failure_summary(worker: dict[str, Any], index: int) -> dict[str, Any]:
    """Bind outer failure status to the exact attempted worker coordinate."""

    return {
        "coordinate_id": worker["coordinate"]["coordinate_id"],
        "failure_kind": worker["failure_kind"],
        "failure_message": worker["failure_message"],
        "g1_stopped_before_g10": index == 0,
    }


def _run(output: Path, argv: list[str]) -> int:
    """Execute the mandatory G1-first plan and atomically publish its evidence."""

    output = contract.validate_new_output_path(output)
    artifact = contract.base_artifact(argv)
    manifest_sha256 = artifact["provenance"]["source_manifest_sha256"]
    for index, fixed in enumerate(contract.COORDINATES):
        coordinate = contract.coordinate(fixed["coordinate_id"])
        worker = _run_worker(coordinate, manifest_sha256)
        artifact["workers"].append(worker)
        if worker["status"] == "FAILED":
            artifact["outcome"] = "FAILED_G1_STOPPED" if index == 0 else "FAILED_G10"
            artifact["failure"] = _failure_summary(worker, index)
            contract.verify_artifact(artifact, check_current_sources=False)
            contract.atomic_publish_json(output, artifact)
            return 2
    missed = any(worker["timing"]["deadline_missed"] for worker in artifact["workers"])
    artifact["outcome"] = (
        "COMPLETE_DEADLINE_MISS" if missed else "COMPLETE_WITHIN_TRIAGE_DEADLINE"
    )
    contract.verify_artifact(artifact, check_current_sources=False)
    contract.atomic_publish_json(output, artifact)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch fixed run or import-light verification."""

    arguments = _parse_arguments(argv)
    effective_argv = list(sys.argv if argv is None else [str(Path(__file__)), *argv])
    try:
        if arguments.command == "run":
            return _run(arguments.output, effective_argv)
        contract.read_artifact(arguments.result)
        return 0
    except (OSError, KeyError, TypeError, contract.ContractError) as error:
        print(f"parallel-v2 tiny triage: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
