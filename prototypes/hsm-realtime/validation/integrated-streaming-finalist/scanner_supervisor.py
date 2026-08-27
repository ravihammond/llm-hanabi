"""Standard-library fresh-worker supervisor for the legal-action scanner."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import secrets
import subprocess
import sys
import tempfile
import uuid


def _corpus_paths(spec: dict) -> list[Path]:
    """Return only corpus files actually selected by the request."""

    paths = []
    if spec["preset_seeds"]:
        paths.append(Path(spec["preset_corpus"]))
    if spec["max_seeds"]:
        paths.append(Path(spec["max_corpus"]))
    return paths


def _progress_record(contract, path: Path) -> dict[str, object]:
    """Return path/hash/status metadata without copying partial rows."""

    if not path.exists():
        return {"path": str(path), "exists": False}
    try:
        status = json.loads(path.read_bytes()).get("status")
    except (OSError, ValueError):
        status = "unreadable"
    return {
        "path": str(path),
        "exists": True,
        "sha256": contract.sha256_file(path),
        "status": status,
    }


def _failure_payload(contract, attempt, phase, error, state):
    """Build bounded supervisor failure evidence with no positive maxima."""

    return {
        "schema": contract.FAILURE_SCHEMA,
        "status": contract.FAILURE_STATUS,
        "attempt_id": attempt,
        "phase": phase,
        "error_type": type(error).__name__,
        "error": str(error),
        "controller_manifest_pre_spawn": state["manifest"],
        "worker_command": state["command"],
        "worker": state["process"],
        "worker_failure": state["worker_failure"],
        "checkpoint_failure": state["checkpoint_failure"],
        "progress": state["failed_progress"],
        "progress_record": _progress_record(contract, state["public_progress"]),
        "progress_relayed": state["failed_progress_relayed"],
        "quarantined_previous_outputs": state["quarantined"],
        "positive_evidence": None,
        "valid_row_maxima": None,
        "summary": None,
        "games": None,
    }


def _worker_command(scanner, spec, spec_digest, manifest_digest, child, progress, fd):
    """Build the exact fresh-process worker invocation."""

    return [
        sys.executable,
        str(scanner),
        "--worker",
        "--spec",
        str(spec),
        "--expected-spec-sha256",
        spec_digest,
        "--expected-manifest-sha256",
        manifest_digest,
        "--child-result",
        str(child),
        "--progress",
        str(progress),
        "--supervisor-fd",
        str(fd),
    ]


def _supervise(command: list[str], timeout_seconds: int, repo: Path, descriptor: int):
    """Run one exact process group and return bounded completion evidence."""

    try:
        process = subprocess.Popen(
            command,
            cwd=repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            pass_fds=(descriptor,),
        )
    finally:
        os.close(descriptor)
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
    return {
        "pid": process.pid,
        "returncode": process.returncode,
        "signal": -process.returncode if process.returncode and process.returncode < 0 else None,
        "timed_out": timed_out,
        "timeout_seconds": timeout_seconds,
        "stdout_tail": stdout[-16_384:],
        "stderr_tail": stderr[-16_384:],
    }


def _spec(args, contract, attempt: str) -> dict[str, object]:
    """Build the immutable worker request and resolve only consumed corpora."""

    preset_seeds = contract.parse_int_csv(args.preset_seeds)
    max_seeds = contract.parse_int_csv(args.max_seeds)
    if not preset_seeds and not max_seeds:
        raise ValueError("at least one preset or maximum-history seed is required")
    preset = args.preset_corpus.resolve(strict=bool(preset_seeds))
    maximum = args.max_corpus.resolve(strict=bool(max_seeds))
    selected = {
        kind: path
        for kind, path, seeds in (
            ("preset", preset, preset_seeds), ("max", maximum, max_seeds)
        )
        if seeds
    }
    return {
        "attempt_id": attempt,
        "preset_seeds": preset_seeds,
        "max_seeds": max_seeds,
        "preset_corpus": str(preset),
        "max_corpus": str(maximum),
        "corpus_inputs": {
            kind: {
                "path": str(path), "label": contract.path_label(path),
                "sha256": contract.sha256_file(path), "size_bytes": path.stat().st_size,
            }
            for kind, path in selected.items()
        },
        "requested_games": [
            {"kind": kind, "seed": seed}
            for kind, seeds in (("preset", preset_seeds), ("max", max_seeds))
            for seed in seeds
        ],
        "inspect_boundaries": (
            None
            if args.inspect_boundaries is None
            else sorted(contract.parse_int_csv(args.inspect_boundaries))
        ),
        "mcvp_enabled": args.mcvp_enabled,
    }


def _publish_failure(contract, validation, output, attempt, phase, error, state):
    """Atomically publish a supervisor failure at the validated output path."""

    payload = _failure_payload(contract, attempt, phase, error, state)
    validation.validate_failure(contract, payload)
    contract.atomic_create_json(output, payload)
    print(json.dumps({"output": str(output), "status": contract.FAILURE_STATUS}, sort_keys=True))


def _validated_paths(args, contract, spec, attempt):
    """Validate targets and quarantine stale outputs before the attempt."""

    corpora = _corpus_paths(spec)
    output = contract.validate_output_path(args.output, corpora)
    progress = contract.validate_output_path(
        output.with_name(f"{output.name}.progress.json"), corpora
    )
    quarantined = contract.quarantine_existing_many((output, progress), attempt)
    return corpora, output, progress, quarantined


def _read_json_object(path: Path, label: str) -> dict[str, object]:
    """Read one required private handoff as a JSON object."""

    if not path.is_file():
        raise RuntimeError(f"worker produced no structured {label}")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise RuntimeError(f"worker {label} is not a JSON object")
    return value


def _verify_result(contract, validation, spec, spec_digest, result, manifest, post, progress):
    """Require every controller/worker manifest coordinate to match."""

    if result.get("schema") != contract.SCHEMA:
        raise RuntimeError("worker result schema mismatch")
    digests = (
        post["coordinate_sha256"],
        result["worker_manifest_pre_import"]["coordinate_sha256"],
        result["worker_manifest_post_scan"]["coordinate_sha256"],
    )
    expected = manifest["coordinate_sha256"]
    if any(value != expected for value in digests):
        raise RuntimeError("controller/worker provenance coordinates differ")
    validation.validate_worker_result(
        contract, spec, result, manifest, spec_digest
    )
    completed = _read_json_object(progress, "completed progress")
    validation.validate_completed_progress(contract, completed, result)
    return completed


def _validated_failure_handoff(contract, validation, spec, manifest, child, progress):
    """Strictly bind a worker failure to its complete failed checkpoint."""

    failure = _read_json_object(child, "failure")
    failed = _read_json_object(progress, "failed progress")
    validation.validate_failure(contract, failure)
    validation.validate_relayed_progress(contract, spec, failed)
    if failed.get("status") != "failed" or failed.get("failure") != failure:
        raise ValueError("worker failure and failed checkpoint differ")
    attempt = spec["attempt_id"]
    if failure.get("attempt_id") != attempt or failed.get("attempt_id") != attempt:
        raise ValueError("worker failure handoff attempt differs")
    if failed.get("manifest_sha256") != manifest["coordinate_sha256"]:
        raise ValueError("worker failure handoff manifest differs")
    partial = failure.get("partial_progress")
    if not isinstance(partial, dict):
        raise ValueError("worker failure has no complete partial checkpoint")
    projected = {key: value for key, value in failed.items() if key != "failure"}
    projected.update({"status": partial.get("status"), "sequence": partial.get("sequence")})
    if projected != partial:
        raise ValueError("failed checkpoint is not the worker partial projection")
    expected_sequence = partial["sequence"] - (partial["status"] == "worker_complete")
    if failed["sequence"] != expected_sequence:
        raise ValueError("failed checkpoint sequence is not canonical")
    return failure, failed


def _private_partial_checkpoint(contract, validation, spec, manifest, path):
    """Return one validated nonfailed checkpoint from a private worker path."""

    checkpoint = _read_json_object(path, "private progress checkpoint")
    validation.validate_relayed_progress(contract, spec, checkpoint)
    if checkpoint["attempt_id"] != spec["attempt_id"]:
        raise ValueError("private checkpoint attempt differs")
    if checkpoint["manifest_sha256"] != manifest["coordinate_sha256"]:
        raise ValueError("private checkpoint manifest differs")
    if checkpoint["status"] == "failed":
        checkpoint = checkpoint["failure"].get("partial_progress")
        if not isinstance(checkpoint, dict):
            raise ValueError("failed private checkpoint has no exact partial")
    if checkpoint["status"] == "failed":
        raise ValueError("private checkpoint projection remains recursive")
    return checkpoint


def _checkpoint_failure(contract, validation, attempt, phase, error, state, partial):
    """Build a non-positive controller wrapper for retained private progress."""

    payload = {
        "schema": contract.FAILURE_SCHEMA,
        "status": contract.FAILURE_STATUS,
        "attempt_id": attempt,
        "phase": phase,
        "error_type": type(error).__name__,
        "error": str(error),
        "controller_manifest_pre_spawn": state["manifest"],
        "worker_command": state["command"],
        "worker": state["process"],
        "partial_progress": partial,
        "positive_evidence": None,
        "valid_row_maxima": None,
        "summary": None,
        "games": None,
    }
    validation.validate_failure(contract, payload)
    return payload


def _relay_private_checkpoint(
    contract, validation, spec, phase, error, worker_progress, state
):
    """Create failed public progress from a validated private checkpoint."""

    partial = _private_partial_checkpoint(
        contract, validation, spec, state["manifest"], worker_progress
    )
    failure = _checkpoint_failure(
        contract, validation, spec["attempt_id"], phase, error, state, partial
    )
    sequence = partial["sequence"] - (partial["status"] == "worker_complete")
    failed = {**partial, "status": "failed", "sequence": sequence, "failure": failure}
    validation.validate_relayed_progress(contract, spec, failed)
    state["checkpoint_failure"] = failure
    state["failed_progress"] = failed
    contract.atomic_create_json(state["public_progress"], failed)
    state["failed_progress_relayed"] = True


def _attempt_private_checkpoint_relay(
    contract, validation, spec, phase, error, worker_progress, state
):
    """Retain valid progress and bound any rejection to diagnostic metadata."""

    if (
        state["failed_progress_relayed"]
        or state["worker_failure"] is not None
        or state["checkpoint_failure"] is not None
        or state["public_progress"].exists()
    ):
        return
    try:
        _relay_private_checkpoint(
            contract, validation, spec, phase, error, worker_progress, state
        )
    except BaseException as checkpoint_error:
        process = state.get("process")
        if isinstance(process, dict):
            process["private_checkpoint_diagnostic"] = {
                "error_type": type(checkpoint_error).__name__,
                "error": str(checkpoint_error),
            }


def _capability_pipe(payload: bytes) -> int:
    """Return a read descriptor containing one complete bounded capability."""

    read_descriptor, write_descriptor = os.pipe()
    try:
        if os.write(write_descriptor, payload) != len(payload):
            raise OSError("incomplete supervisor capability pipe write")
    except BaseException:
        os.close(read_descriptor)
        raise
    finally:
        os.close(write_descriptor)
    return read_descriptor


def _prepare_private_worker(temporary, spec, manifest, scanner, contract, guard, validation, corpora):
    """Create the signed private request and exact worker invocation."""

    spec_path = temporary / "spec.json"
    child_path = temporary / "worker-result.json"
    worker_progress = temporary / "worker-progress.json"
    capability = secrets.token_bytes(32)
    spec["worker_protocol"] = {
        "supervisor_pid": os.getpid(),
        "capability_sha256": contract.sha256_bytes(capability),
        "temporary_root": str(temporary.resolve()),
        "spec_path": str(spec_path.resolve()),
        "child_result": str(child_path.resolve()),
        "progress": str(worker_progress.resolve()),
    }
    validation.validate_signed_spec(contract, spec)
    contract.atomic_create_json(spec_path, spec)
    guard.validate_worker_paths(
        contract, spec_path, child_path, worker_progress, spec, corpora
    )
    spec_digest = contract.sha256_file(spec_path)
    descriptor = _capability_pipe(capability)
    command = _worker_command(
        scanner, spec_path, spec_digest, manifest["coordinate_sha256"],
        child_path, worker_progress, descriptor,
    )
    return command, descriptor, child_path, worker_progress, spec_digest


def _run_private_attempt(
    args, contract, guard, validation, scanner_path, spec, manifest, corpora,
    output, progress, quarantined, temporary, state,
):
    """Execute and publish one private attempt while its checkpoint remains."""

    prepared = _prepare_private_worker(
        temporary, spec, manifest, scanner_path, contract, guard, validation,
        corpora,
    )
    command, descriptor, child_path, worker_progress, spec_digest = prepared
    state["command"] = command
    try:
        state["phase"] = "worker_execution"
        process = _supervise(command, args.timeout_seconds, contract.REPO, descriptor)
        state["process"] = process
        state["phase"] = "controller_post_worker_manifest"
        post = contract.build_manifest(
            corpora, invocation=sys.argv, role="controller_post_worker"
        )
        if process["timed_out"]:
            raise TimeoutError(f"worker exceeded {args.timeout_seconds} seconds")
        if process["returncode"] != 0:
            state["phase"] = "controller_validate_worker_failure"
            try:
                failure, failed = _validated_failure_handoff(
                    contract, validation, spec, manifest, child_path,
                    worker_progress,
                )
            except BaseException as handoff_error:
                process["worker_handoff_diagnostic"] = {
                    "error_type": type(handoff_error).__name__,
                    "error": str(handoff_error),
                }
                raise RuntimeError(
                    "worker failure handoff is malformed"
                ) from handoff_error
            state["worker_failure"], state["failed_progress"] = failure, failed
            state["phase"] = "controller_relay_failed_progress"
            contract.atomic_create_json(progress, failed)
            state["failed_progress_relayed"] = True
            raise RuntimeError("worker returned nonzero status")
        result = _read_json_object(child_path, "result")
        completed = _verify_result(
            contract, validation, spec, spec_digest, result, manifest, post,
            worker_progress,
        )
        state["phase"] = "controller_relay_completed_progress"
        contract.atomic_create_json(progress, completed)
        expected = manifest["coordinate_sha256"]
        state["phase"] = "controller_pre_replace_manifest"
        final = contract.build_manifest(
            corpora, invocation=sys.argv, role="controller_pre_replace"
        )
        if final["coordinate_sha256"] != expected:
            raise RuntimeError("source/corpus/Git/environment drift before replace")
        result["supervisor"] = {
            "controller_manifest_pre_spawn": manifest,
            "controller_manifest_post_worker": post,
            "controller_manifest_pre_replace": final,
            "worker_process": process,
            "worker_command": command,
            "progress": _progress_record(contract, progress),
            "quarantined_previous_outputs": quarantined,
        }
        contract.atomic_create_json(output, result)
        return result
    except BaseException as worker_error:
        _attempt_private_checkpoint_relay(
            contract, validation, spec, state["phase"], worker_error,
            worker_progress, state,
        )
        raise


def run_controller(args, *, contract, guard, validation, scanner_path: Path) -> int:
    """Hash before spawn, supervise, rehash, and atomically publish."""

    attempt = uuid.uuid4().hex
    spec = _spec(args, contract, attempt)
    corpora, output, progress, quarantined = _validated_paths(
        args, contract, spec, attempt
    )
    state = {
        "manifest": None,
        "command": [],
        "process": None,
        "public_progress": progress,
        "worker_failure": None,
        "checkpoint_failure": None,
        "failed_progress": None,
        "failed_progress_relayed": False,
        "quarantined": quarantined,
        "phase": "controller_pre_manifest",
    }
    try:
        manifest = contract.build_manifest(
            corpora,
            invocation=[sys.executable, str(scanner_path), *sys.argv[1:]],
            role="controller_pre_spawn",
        )
        state["manifest"] = manifest
        with tempfile.TemporaryDirectory(prefix="hsm-legal-envelope-") as directory:
            result = _run_private_attempt(
                args, contract, guard, validation, scanner_path, spec, manifest,
                corpora, output, progress, quarantined, Path(directory), state,
            )
        print(json.dumps({"output": str(output), "status": result["status"]}, sort_keys=True))
        return 0 if result["status"] == contract.SUCCESS_STATUS else 2
    except BaseException as error:
        _publish_failure(
            contract, validation, output, attempt, state["phase"], error, state
        )
        return 1
