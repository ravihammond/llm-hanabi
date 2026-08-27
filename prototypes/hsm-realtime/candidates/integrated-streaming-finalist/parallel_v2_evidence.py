"""Public run/verify interface for isolated parallel-v2 component evidence.

The external surface has exactly two operations.  ``run`` selects one fixed
campaign and a new output path; ``verify`` performs import-light validation of
an existing artifact.  Hidden workers live in a separately capability-gated
module and are not public operations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_provenance as provenance
import parallel_v2_evidence_schema as schema
import parallel_v2_evidence_security as security
import parallel_v2_evidence_statistics as statistics


HERE = Path(__file__).resolve().parent
WORKER = HERE / "parallel_v2_evidence_worker.py"


def _parser(arguments: list[str]) -> argparse.Namespace:
    """Parse only the two documented external operations."""

    parser = argparse.ArgumentParser(
        description="Parallel-v2 synchronized whole-call component evidence"
    )
    commands = parser.add_subparsers(dest="operation", required=True)
    run = commands.add_parser("run")
    run.add_argument("--campaign", required=True, choices=contract.CAMPAIGNS)
    run.add_argument("--output", required=True, type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("path", type=Path)
    return parser.parse_args(arguments)


def _tail(value: str | None) -> str:
    """Retain bounded launcher diagnostics without bloating evidence."""

    return (value or "")[-8000:]


def _group_rss_bytes(process_group: int) -> tuple[int | None, str | None]:
    """Sample summed RSS for one isolated process group on the reference host."""

    result = subprocess.run(
        ("ps", "-axo", "pgid=,rss="),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        return None, result.stderr.strip() or f"ps_exit_{result.returncode}"
    total = 0
    try:
        for line in result.stdout.splitlines():
            fields = line.split()
            if len(fields) == 2 and int(fields[0]) == process_group:
                rss_kib = int(fields[1])
                if rss_kib < 0:
                    raise ValueError("negative RSS")
                total += rss_kib * 1024
    except ValueError:
        return None, "ps_parse_failure"
    if total == 0:
        return None, "process_group_not_observed_or_exited"
    return total, None


def _communicate(
    process: subprocess.Popen,
    timeout: int,
    *,
    poll_rss: bool,
    interval: float,
) -> tuple[str, str, bool, dict[str, Any]]:
    """Collect one worker, killing its process group on timeout/interruption."""

    started = time.monotonic()
    samples, failures = [], []
    consecutive_over_budget = 0
    try:
        if not poll_rss:
            stdout, stderr = process.communicate(timeout=timeout)
            return stdout, stderr, False, {
                "enabled": False,
                "sample_interval_seconds": None,
                "samples_bytes": [],
                "maximum_process_group_rss_bytes": None,
                "poll_failures": [],
                "explicitly_disabled_for_latency_workers": True,
                "resource_terminated_after_two_over_budget_samples": False,
            }
        while process.poll() is None:
            if time.monotonic() - started >= timeout:
                raise subprocess.TimeoutExpired(process.args, timeout)
            value, error = _group_rss_bytes(process.pid)
            if value is not None:
                samples.append(value)
                consecutive_over_budget = (
                    consecutive_over_budget + 1
                    if value > contract.MEMORY_BUDGET_BYTES
                    else 0
                )
                if consecutive_over_budget >= 2:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    stdout, stderr = process.communicate()
                    return stdout, stderr, False, {
                        "enabled": True,
                        "sample_interval_seconds": interval,
                        "samples_bytes": samples,
                        "maximum_process_group_rss_bytes": max(samples),
                        "poll_failures": failures,
                        "explicitly_disabled_for_latency_workers": False,
                        "resource_terminated_after_two_over_budget_samples": True,
                    }
            if error is not None:
                failures.append(error)
            time.sleep(interval)
        stdout, stderr = process.communicate()
        return stdout, stderr, False, {
            "enabled": True,
            "sample_interval_seconds": interval,
            "samples_bytes": samples,
            "maximum_process_group_rss_bytes": max(samples) if samples else None,
            "poll_failures": failures,
            "explicitly_disabled_for_latency_workers": False,
            "resource_terminated_after_two_over_budget_samples": False,
        }
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        return stdout, stderr, True, {
            "enabled": poll_rss,
            "sample_interval_seconds": interval if poll_rss else None,
            "samples_bytes": samples,
            "maximum_process_group_rss_bytes": max(samples) if samples else None,
            "poll_failures": failures,
            "explicitly_disabled_for_latency_workers": not poll_rss,
            "resource_terminated_after_two_over_budget_samples": False,
        }
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate()
        raise


def _worker_failure(identity: dict, kind: str, message: str) -> dict[str, Any]:
    """Build a supervisor-owned failure that cannot look measured."""

    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": contract.WORKER_FAILED,
        "worker_role": identity["worker_role"],
        "identity": identity,
        "result": {
            "status": contract.WORKER_FAILED,
            "worker_role": identity["worker_role"],
            "failures": [f"{kind}: {message}"],
        },
        "source_provenance_before": None,
        "source_provenance_after": None,
        "source_provenance_unchanged": False,
        "runtime_environment": None,
        "worker_lifetime_ru_maxrss_native_units": None,
        "supervisor_generated_failure": True,
    }


def _operational_evidence(identity: dict[str, Any]) -> dict[str, Any]:
    """Authenticate a bounded progress prefix without promoting it to evidence."""

    path = Path(identity["worker_progress_path"])
    rows, errors = schema.validate_operational_progress(path, identity)
    expected = (
        1
        if identity["worker_role"] == "fixture"
        else identity["worker_plan"]["selected_call_coordinate_count"]
    )
    regular = path.is_file() and not path.is_symlink()
    data = path.read_bytes() if regular else None
    artifact_state = (
        "CANONICAL_VALIDATED_PROGRESS_JSONL"
        if regular and not errors
        else "REJECTED_RETAINED_PROGRESS_JSONL"
        if regular
        else "ABSENT_PROGRESS_JSONL"
    )
    terminal_failure = bool(rows) and rows[-1]["phase"].endswith("_failed")
    successful = len(rows) - int(terminal_failure)
    return {
        "status": "VALIDATED_OPERATIONAL_PROGRESS_ONLY" if not errors else "REJECTED_OPERATIONAL_PROGRESS",
        "validated_rows": rows,
        "validation_errors": errors,
        "validated_checkpoint_count": len(rows),
        "successful_checkpoint_count": successful,
        "terminal_failure_checkpoint": terminal_failure,
        "expected_complete_checkpoint_count": expected,
        "complete_prefix": (
            not errors and not terminal_failure and successful == expected
        ),
        "artifact_state": artifact_state,
        "artifact_sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
        "artifact_byte_length": len(data) if data is not None else None,
        "cannot_satisfy_worker_success_schema": True,
    }


def _launch_worker(
    args: argparse.Namespace, identity: dict[str, Any], cache: Path
) -> subprocess.Popen:
    """Launch one authenticated worker in a fresh process group."""

    command = [
        sys.executable,
        str(WORKER),
        "--role",
        identity["worker_role"],
        "--identity-json",
        contract.canonical_bytes(identity).decode(),
    ]
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "JAX_ENABLE_COMPILATION_CACHE": "false",
            "JAX_COMPILATION_CACHE_DIR": str(cache),
            security.CAPABILITY_ENV: args.worker_capability,
        }
    )
    return subprocess.Popen(
        command,
        cwd=provenance.REPO,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def _launch_failure(identity: dict[str, Any], error: OSError) -> dict[str, Any]:
    """Wrap a worker process launch failure before an artifact can exist."""

    return {
        "identity": identity,
        "payload": _worker_failure(identity, "WorkerLaunchFailure", str(error)),
        "worker_artifact_state": "ABSENT_WORKER_OUTPUT",
        "worker_artifact_sha256": None,
        "worker_artifact_byte_length": None,
        "operational_progress": _operational_evidence(identity),
        "durable_artifacts": None,
        "supervisor": {
            "returncode": None,
            "timed_out": False,
            "wall_seconds": 0.0,
            "whole_process_group_timeout_enforced": True,
            "persistent_compilation_cache_disabled": True,
            "rss": None,
            "stdout_tail": "",
            "stderr_tail": _tail(str(error)),
        },
    }


def _supervise(args: argparse.Namespace, base: dict, fixture: Path) -> dict[str, Any]:
    """Run one fresh serialized worker with role-specific RSS supervision."""

    role = base["worker_role"]
    stem = f"{base['sequence_index']:04d}-{role}-{base['coordinate_id']}"
    output = args.artifact_directory / f"{stem}.json"
    worker_progress = args.artifact_directory / f"{stem}.progress.jsonl"
    cache = args.artifact_directory / f"xla-cache-{stem}"
    identity = security.bind_identity(
        base,
        repo=provenance.REPO,
        root=args.artifact_directory,
        output=output,
        progress=worker_progress,
        cache=cache,
        fixture=fixture,
        capability=args.worker_capability,
    )
    cache.mkdir(mode=0o700)
    security.authorize(args.capability_marker, args.worker_capability, identity)
    started = time.perf_counter_ns()
    try:
        process = _launch_worker(args, identity, cache)
    except OSError as error:
        return _launch_failure(identity, error)
    poll_rss = role == "memory"
    stdout, stderr, timed_out, rss = _communicate(
        process,
        args.controls["worker_timeout_seconds"],
        poll_rss=poll_rss,
        interval=args.controls["rss_memory_worker_sample_interval_seconds"],
    )
    wall = (time.perf_counter_ns() - started) / 1e9
    artifact_state = "ABSENT_WORKER_OUTPUT"
    if rss["resource_terminated_after_two_over_budget_samples"]:
        payload = _worker_failure(
            identity,
            "MemoryBudgetTermination",
            "two consecutive process-group RSS samples exceeded 12 GiB",
        )
    elif timed_out:
        payload = _worker_failure(identity, "WorkerTimeout", str(wall))
    else:
        try:
            payload = json.loads(output.read_text(encoding="utf-8"))
            artifact_state = "CANONICAL_WORKER_PAYLOAD"
        except Exception as error:
            payload = _worker_failure(identity, "WorkerOutputFailure", str(error))
            if output.is_file():
                artifact_state = "UNPARSEABLE_RETAINED_WORKER_OUTPUT"
    if artifact_state == "ABSENT_WORKER_OUTPUT" and output.is_file():
        try:
            rejected = json.loads(output.read_text(encoding="utf-8"))
            payload["rejected_worker_payload"] = rejected
            artifact_state = "CANONICAL_REJECTED_WORKER_PAYLOAD"
        except Exception:
            artifact_state = "UNPARSEABLE_RETAINED_WORKER_OUTPUT"
    validation = schema.validate_worker_payload(payload, identity)
    operational = _operational_evidence(identity)
    if payload.get("status") == contract.WORKER_COMPLETE and not operational["complete_prefix"]:
        validation.append("worker.operational_progress_incomplete")
    if validation:
        rejected = payload
        payload = _worker_failure(identity, "WorkerSchemaFailure", ",".join(validation))
        payload["rejected_worker_payload"] = rejected
        payload["worker_schema_errors"] = validation
        if artifact_state == "CANONICAL_WORKER_PAYLOAD":
            artifact_state = "CANONICAL_REJECTED_WORKER_PAYLOAD"
    if process.returncode != 0 and payload["status"] != contract.WORKER_FAILED:
        rejected = payload
        payload = _worker_failure(identity, "WorkerExitFailure", str(process.returncode))
        payload["rejected_worker_payload"] = rejected
        if artifact_state == "CANONICAL_WORKER_PAYLOAD":
            artifact_state = "CANONICAL_REJECTED_WORKER_PAYLOAD"
    artifact_sha = hashlib.sha256(output.read_bytes()).hexdigest() if output.is_file() else None
    artifact_length = output.stat().st_size if output.is_file() else None
    return {
        "identity": identity,
        "payload": payload,
        "worker_artifact_state": artifact_state,
        "worker_artifact_sha256": artifact_sha,
        "worker_artifact_byte_length": artifact_length,
        "operational_progress": operational,
        "durable_artifacts": None,
        "supervisor": {
            "returncode": process.returncode,
            "timed_out": timed_out,
            "wall_seconds": wall,
            "whole_process_group_timeout_enforced": True,
            "persistent_compilation_cache_disabled": True,
            "rss": rss,
            "stdout_tail": _tail(stdout),
            "stderr_tail": _tail(stderr),
        },
    }


def _checkpoint(args: argparse.Namespace, phase: str) -> None:
    """Durably retain the frozen plan and every completed supervisor return."""

    payload = {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": contract.RUNNING,
        "attempt_id": args.attempt_id,
        "campaign": args.campaign,
        "phase": phase,
        "plan": args.plan,
        "plan_sha256": args.plan["plan_sha256"],
        "artifact_directory": str(args.artifact_directory),
        "progress": args.progress,
        "completed_supervisor_return_count": sum(
            len(rows) for rows in args.progress.values()
        ),
        "partial_progress_is_not_measurement_evidence": True,
        "screen_cannot_be_resumed_or_upgraded": args.campaign == "screen",
    }
    provenance.atomic_replace_owned(args.progress_output, payload)


def _copy_raw_source(source: Path, staging: Path, files: dict) -> str | None:
    """Copy and fsync one deduplicated regular raw artifact into staging."""

    if not source.is_file() or source.is_symlink():
        return None
    name = source.name
    target = staging / name
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    row = {"sha256": digest, "byte_length": len(data)}
    if name in files:
        if files[name] != row:
            raise ValueError(f"raw artifact basename collision: {name}")
        return name
    with target.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(target, 0o600)
    files[name] = row
    return name


def _stage_raw_projection(
    wrapper: dict[str, Any], staging: Path, files: dict[str, dict[str, Any]]
) -> dict[str, str | None]:
    """Stage one wrapper's raw names without mutating its public projection."""

    identity = wrapper["identity"]
    result = wrapper["payload"].get("result", {})
    fixture_bound = (
        result.get("fixture_sha256")
        if identity["worker_role"] == "fixture"
        else identity.get("fixture_sha256")
    )
    return {
        "worker_output": _copy_raw_source(
            Path(identity["worker_output_path"]), staging, files
        ),
        "worker_progress": _copy_raw_source(
            Path(identity["worker_progress_path"]), staging, files
        ),
        "fixture": (
            _copy_raw_source(Path(identity["fixture_path"]), staging, files)
            if fixture_bound is not None
            else None
        ),
    }


def _append_raw_projection(
    projections: list[tuple[dict[str, Any], dict[str, str | None]]],
    wrapper: dict[str, Any],
    staging: Path,
    files: dict[str, dict[str, Any]],
) -> None:
    """Append one complete private projection before durable publication."""

    projections.append((wrapper, _stage_raw_projection(wrapper, staging, files)))


def _publish_raw(args: argparse.Namespace) -> dict[str, Any]:
    """Publish raw bytes before atomically committing wrapper projections."""

    if args.raw_output.exists():
        raise ValueError("durable raw artifact directory already exists")
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.raw_output.name}.", dir=args.output.parent)
    ).resolve()
    files: dict[str, dict[str, Any]] = {}
    projections: list[tuple[dict[str, Any], dict[str, str | None]]] = []
    linked = False
    try:
        wrappers = [
            wrapper for rows in args.progress.values() for wrapper in rows
        ]
        if any(wrapper.get("durable_artifacts") is not None for wrapper in wrappers):
            raise ValueError("durable wrapper projection was already committed")
        for wrapper in wrappers:
            _append_raw_projection(projections, wrapper, staging, files)
        manifest = {"files": files, "file_count": len(files)}
        manifest["manifest_sha256"] = contract.canonical_sha256(manifest)
        temporary = args.raw_output.with_name(
            f".{args.raw_output.name}.{os.getpid()}.tmp"
        )
        with tarfile.open(temporary, mode="x") as archive:
            for name in sorted(files):
                archive.add(staging / name, arcname=name, recursive=False)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.link(temporary, args.raw_output)
        linked = True
        parent_descriptor = os.open(args.raw_output.parent, os.O_RDONLY)
        try:
            os.fsync(parent_descriptor)
        finally:
            os.close(parent_descriptor)
        for wrapper, projection in projections:
            wrapper["durable_artifacts"] = projection
        args.raw_manifest = manifest
    except BaseException:
        for wrapper, _ in projections:
            wrapper["durable_artifacts"] = None
        if hasattr(args, "raw_manifest"):
            delattr(args, "raw_manifest")
        if linked and args.raw_output.exists():
            args.raw_output.unlink()
            parent_descriptor = os.open(args.raw_output.parent, os.O_RDONLY)
            try:
                os.fsync(parent_descriptor)
            finally:
                os.close(parent_descriptor)
        raise
    finally:
        if "temporary" in locals() and temporary.exists():
            temporary.unlink()
        if staging.exists():
            shutil.rmtree(staging)
    return manifest


def _identity_base(
    args: argparse.Namespace,
    worker_plan: dict[str, Any],
    role: str,
    sequence_index: int,
    fixture_result: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build one complete planned identity before security binds its paths."""

    coordinate = worker_plan["coordinate"]
    coordinate_id = (
        f"{coordinate['profile']}-g{coordinate['logical_games']}"
        f"-n{coordinate['outer_width']}"
    )
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "attempt_id": args.attempt_id,
        "campaign": args.campaign,
        "plan_sha256": args.plan["plan_sha256"],
        "source_manifest_sha256": args.launcher_provenance["manifest_sha256"],
        "sequence_index": sequence_index,
        "coordinate_sequence_index": worker_plan["sequence_index"],
        "coordinate_id": coordinate_id,
        "worker_role": role,
        "worker_plan": worker_plan,
        "worker_plan_controls": args.controls,
        "fixture_manifest_sha256": (
            fixture_result.get("fixture_manifest_sha256")
            if fixture_result is not None
            else None
        ),
        "fixture_sha256": (
            fixture_result.get("fixture_sha256")
            if fixture_result is not None
            else None
        ),
        "fixture_byte_length": (
            fixture_result.get("fixture_byte_length")
            if fixture_result is not None
            else None
        ),
    }


def _run_role(
    args: argparse.Namespace,
    role: str,
    fixtures: dict[int, dict[str, Any]],
    sequence: int,
) -> int:
    """Run one complete role phase in immutable worker-plan order."""

    for worker_plan in args.plan["workers"]:
        index = worker_plan["sequence_index"]
        fixture_path = args.artifact_directory / f"fixture-{index:02d}.npz"
        fixture_result = fixtures.get(index)
        base = _identity_base(args, worker_plan, role, sequence, fixture_result)
        row = _supervise(args, base, fixture_path)
        args.progress[role].append(row)
        _checkpoint(args, f"{role}_worker_returned")
        sequence += 1
        if row["payload"]["status"] != contract.WORKER_COMPLETE:
            return -sequence
        if role == "fixture":
            fixtures[index] = row["payload"]["result"]
    return sequence


def _observations(args: argparse.Namespace) -> dict[str, Any]:
    """Recompute descriptive latency, concurrency, memory, and host observations."""

    return statistics.aggregate_observations(args.progress)


def _reference_host_gate(args: argparse.Namespace) -> bool:
    """Require the exact declared Apple M3/16-GiB/JAX CPU reference coordinate."""

    host = args.launcher_provenance["host"]["darwin_sysctl"]
    runtime_rows = [
        row["payload"]["runtime_environment"]
        for role in security.WORKER_ROLES
        for row in args.progress[role]
    ]
    host_exact = (
        host["cpu_brand_string"] == {"available": True, "value": "Apple M3", "error": None}
        and host["physical_memory_bytes"]
        == {"available": True, "value": 16 * 1024**3, "error": None}
        and host["physical_cpu_count"]
        == {"available": True, "value": 8, "error": None}
        and host["logical_cpu_count"]
        == {"available": True, "value": 8, "error": None}
    )
    runtime_exact = all(
        row["jax_version"] == "0.4.33"
        and row["jaxlib_version"] == "0.4.33"
        and row["jax_enable_x64"] is False
        and row["backend"] == "cpu"
        and row["device_count"] == 1
        and row["devices"] == [{
            "platform": "cpu", "device_kind": "cpu", "id": 0,
            "device_repr": "TFRT_CPU_0",
        }]
        for row in runtime_rows
    )
    return host_exact and runtime_exact


def _aggregate(args: argparse.Namespace, before: dict, after: dict) -> dict[str, Any]:
    """Build the complete measured component artifact without self-approval."""

    if before != after:
        raise ValueError("launcher source provenance changed during campaign")
    observations = _observations(args)
    reference = _reference_host_gate(args)
    component_gate = (
        observations["all_observed_calls_below_one_second"]
        and observations["useful_concurrency_exact_gate"]
        and observations["all_memory_workers_sampled_without_poll_failure"]
        and observations["all_memory_workers_within_12_gib"]
        and reference
    )
    qualification = args.campaign == "qualification"
    status = (
        contract.QUALIFICATION_COMPLETE if qualification else contract.SCREEN_COMPLETE
    )
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": status,
        "attempt_id": args.attempt_id,
        "campaign": args.campaign,
        "plan": args.plan,
        "plan_sha256": args.plan["plan_sha256"],
        "artifact_directory": str(args.artifact_directory),
        "progress_artifact": str(args.progress_output),
        **_raw_aggregate_fields(args),
        "worker_progress": args.progress,
        "launcher_provenance_before": before,
        "launcher_provenance_after": after,
        "launcher_source_provenance_unchanged": before == after,
        "observations": observations,
        "gates": {
            "reference_hardware_exact": reference if qualification else False,
            "observed_sub_second_component_calls": (
                observations["all_observed_calls_below_one_second"]
                if qualification
                else False
            ),
            "observed_preferred_half_second_component_calls": (
                observations["all_observed_calls_below_half_second"]
                if qualification
                else False
            ),
            "useful_concurrency_observed": (
                observations["useful_concurrency_exact_gate"]
                if qualification
                else False
            ),
            "runtime_memory_within_budget": (
                observations["all_memory_workers_within_12_gib"]
                if qualification
                else False
            ),
            "component_qualification_passed_pending_review": (
                component_gate if qualification else False
            ),
            "compiled_common_caller_qualified": False,
            "project_selected_rollout_timing_qualified": False,
            "finite_latency_guarantee": False,
        },
        "complete_valid_evidence": True,
        "independent_review_pending": True,
        "negative_gate_results_are_complete_evidence": True,
        "failure_variant": None,
        "failures": [],
    }


def _failure_aggregate(args: argparse.Namespace, error: BaseException) -> dict[str, Any]:
    """Preserve partial progress as invalid evidence and require exit one."""

    counts = [len(args.progress[role]) for role in security.WORKER_ROLES]
    width = len(args.plan["workers"])
    failed_worker = any(
        wrapper["payload"].get("status") == contract.WORKER_FAILED
        for rows in args.progress.values()
        for wrapper in rows
    )
    if sum(counts) == 0:
        variant = "LAUNCHER_FAILURE_BEFORE_WORKER_RETURN"
    elif failed_worker or counts != [width] * len(security.WORKER_ROLES):
        variant = "INCOMPLETE_CAMPAIGN_WITH_WORKER_PREFIX"
    else:
        variant = "LAUNCHER_FAILURE_AFTER_COMPLETE_WORKER_RETURNS"
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": contract.FAILED,
        "attempt_id": args.attempt_id,
        "campaign": args.campaign,
        "plan": args.plan,
        "plan_sha256": args.plan["plan_sha256"],
        "artifact_directory": str(args.artifact_directory),
        "progress_artifact": str(args.progress_output),
        **_raw_aggregate_fields(args),
        "worker_progress": args.progress,
        "launcher_provenance_before": getattr(args, "launcher_provenance", None),
        "launcher_provenance_after": None,
        "launcher_source_provenance_unchanged": False,
        "observations": None,
        "gates": None,
        "complete_valid_evidence": False,
        "independent_review_pending": False,
        "negative_gate_results_are_complete_evidence": False,
        "failure_variant": variant,
        "failures": [f"{type(error).__name__}: {error}"],
    }


def _raw_aggregate_fields(args: argparse.Namespace) -> dict[str, Any]:
    """Bind the atomically published durable raw archive into an aggregate."""

    available = args.raw_output.is_file() and not args.raw_output.is_symlink()
    data = args.raw_output.read_bytes() if available else None
    manifest = getattr(args, "raw_manifest", None) if available else None
    return {
        "raw_artifact_archive": str(args.raw_output),
        "raw_artifact_archive_sha256": (
            hashlib.sha256(data).hexdigest() if data is not None else None
        ),
        "raw_artifact_archive_byte_length": len(data) if data is not None else None,
        "raw_artifact_manifest": manifest,
        "raw_artifact_manifest_sha256": (
            manifest.get("manifest_sha256") if isinstance(manifest, dict) else None
        ),
    }


def run(campaign: str, output: Path, arguments: list[str]) -> int:
    """Execute one fixed component campaign through serialized fresh roles."""

    args = argparse.Namespace(campaign=campaign)
    args.output = provenance.validate_output_path(output)
    args.progress_output = args.output.with_name(f"{args.output.stem}.progress.json")
    args.raw_output = args.output.with_name(f"{args.output.stem}.raw.tar")
    if args.output.exists() or args.progress_output.exists() or args.raw_output.exists():
        raise ValueError("final, progress, and raw outputs must all be absent")
    args.plan = contract.campaign_plan(campaign)
    args.controls = args.plan["controls"]
    args.attempt_id = f"{time.time_ns()}-{hashlib.sha256(str(args.output).encode()).hexdigest()[:12]}"
    args.artifact_directory = Path(
        tempfile.mkdtemp(prefix=f"hsm-parallel-v2-{args.attempt_id}-")
    ).resolve()
    args.worker_capability = secrets.token_urlsafe(32)
    args.capability_marker = security.create_marker(
        args.artifact_directory, provenance.REPO, args.attempt_id, args.worker_capability
    )
    args.progress = {role: [] for role in security.WORKER_ROLES}
    running = {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": contract.RUNNING,
        "attempt_id": args.attempt_id,
        "campaign": campaign,
        "phase": "created",
        "plan": args.plan,
        "plan_sha256": args.plan["plan_sha256"],
        "artifact_directory": str(args.artifact_directory),
        "progress": args.progress,
        "completed_supervisor_return_count": 0,
        "partial_progress_is_not_measurement_evidence": True,
        "screen_cannot_be_resumed_or_upgraded": campaign == "screen",
    }
    provenance.atomic_write_new(args.progress_output, running)
    try:
        before = provenance.provenance(arguments)
        args.launcher_provenance = before
        _checkpoint(args, "launcher_provenance_bound")
        fixture_results: dict[int, dict[str, Any]] = {}
        sequence = 0
        for role in security.WORKER_ROLES:
            sequence = _run_role(args, role, fixture_results, sequence)
            if sequence < 0:
                raise RuntimeError(f"{role} phase returned invalid worker evidence")
        after = provenance.provenance(arguments)
        _publish_raw(args)
        payload = _aggregate(args, before, after)
        errors = schema.validate_aggregate_payload(
            payload, verify_files=True, artifact_path=args.output
        )
        if errors:
            raise ValueError("aggregate schema: " + ",".join(errors))
    except (Exception, KeyboardInterrupt) as error:
        if not args.raw_output.exists():
            try:
                _publish_raw(args)
            except Exception as raw_error:
                error = RuntimeError(
                    f"{type(error).__name__}: {error}; "
                    f"RawPublicationFailure: {raw_error}"
                )
        payload = _failure_aggregate(args, error)
        failure_errors = schema.validate_aggregate_payload(
            payload, verify_files=True, artifact_path=args.output
        )
        if failure_errors:
            raise RuntimeError(
                "failure aggregate schema: " + ",".join(failure_errors)
            )
    provenance.atomic_write_new(args.output, payload)
    final_sha = hashlib.sha256(args.output.read_bytes()).hexdigest()
    final_progress = {
        **running,
        "phase": "final_published",
        "progress": args.progress,
        "completed_supervisor_return_count": sum(
            len(rows) for rows in args.progress.values()
        ),
        "final_output": str(args.output),
        "final_output_sha256": final_sha,
        "raw_artifact_archive": str(args.raw_output),
        "raw_artifact_manifest_sha256": (
            args.raw_manifest["manifest_sha256"]
            if hasattr(args, "raw_manifest")
            else None
        ),
    }
    provenance.atomic_replace_owned(args.progress_output, final_progress)
    print(contract.canonical_bytes({"status": payload["status"], "output": str(args.output)}).decode())
    return 0 if payload["status"] in (contract.SCREEN_COMPLETE, contract.QUALIFICATION_COMPLETE) else 1


def verify(path: Path) -> int:
    """Validate one artifact without importing JAX or candidate runtime code."""

    value = path.expanduser().resolve()
    payload = json.loads(value.read_text(encoding="utf-8"))
    errors = schema.validate_aggregate_payload(
        payload, verify_files=True, artifact_path=value
    )
    result = {
        "artifact": str(value),
        "artifact_sha256": hashlib.sha256(value.read_bytes()).hexdigest(),
        "valid": not errors,
        "status": payload.get("status") if isinstance(payload, dict) else None,
        "errors": errors,
        "verification_imports_jax_or_candidate": False,
    }
    print(contract.canonical_bytes(result).decode())
    return 0 if not errors else 1


def main(arguments: list[str] | None = None) -> int:
    """Dispatch exactly one public run or verify operation."""

    values = list(sys.argv[1:] if arguments is None else arguments)
    args = _parser(values)
    if args.operation == "run":
        return run(args.campaign, args.output, values)
    return verify(args.path)


if __name__ == "__main__":
    raise SystemExit(main())
