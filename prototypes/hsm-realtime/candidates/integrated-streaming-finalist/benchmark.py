"""Fresh-process diagnostic benchmark for the integrated streaming finalist.

The launcher builds authority-certified host fixtures in disposable workers,
times every candidate coordinate in a fresh worker, and only then starts fresh
parity and optional protected-public comparator workers.  The current batch
implementation is a serial ``lax.map`` reference and supplies no parallel
execution evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import secrets
import sys
import tempfile
import time
import traceback
from typing import Any, Sequence


_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
_RAW_RESULTS = _HERE.parents[1] / "evidence/raw-results"
_WORKER_MODES = (
    "--fixture-worker",
    "--timing-worker",
    "--parity-worker",
    "--protected-worker",
)


def _load(path: Path, name: str):
    """Load one exact import-light helper without importing JAX."""

    existing = sys.modules.get(name)
    if existing is not None:
        loaded = Path(getattr(existing, "__file__", "")).resolve()
        if loaded != path.resolve():
            raise ImportError(f"module name {name} owns {loaded}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


contract = _load(_HERE / "benchmark_contract.py", "finalist_benchmark_contract")
common = _load(_HERE / "benchmark_common.py", "finalist_benchmark_common")
schema = _load(_HERE / "benchmark_schema.py", "finalist_benchmark_schema")
security = _load(_HERE / "benchmark_security.py", "finalist_benchmark_security")
workers = _load(_HERE / "benchmark_workers.py", "finalist_benchmark_workers")


def _compact(value: Any) -> str:
    """Encode one command-line JSON value canonically."""

    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _coordinate_digest(row: dict[str, Any]) -> str:
    """Hash one exact JSON-safe coordinate for supervisor binding."""

    return hashlib.sha256(_compact(row).encode()).hexdigest()


def _identity(
    role,
    sequence,
    profile,
    attempt_id,
    fixture_contract_sha256,
    coordinate=None,
    fixture_sha256=None,
    fixture_byte_length=None,
    expected_output_sha256=None,
):
    """Build the exact immutable identity expected from one child."""

    value = {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "worker_role": role,
        "sequence_index": sequence,
        "attempt_id": attempt_id,
        "profile": profile,
        "fixture_contract_sha256": fixture_contract_sha256,
        "fixture_sha256": fixture_sha256,
        "fixture_byte_length": fixture_byte_length,
        "expected_output_sha256": expected_output_sha256,
    }
    if coordinate is not None:
        value.update(
            {
                "coordinate_id": contract.coordinate_id(profile, coordinate),
                "coordinate_sha256": _coordinate_digest(coordinate),
                "interface": coordinate["interface"],
                "scenario": coordinate["scenario"],
                "semantic_width": coordinate["width"],
                "parallel_width": None,
            }
        )
    return value


def _worker_parser(arguments: Sequence[str]):
    """Parse and validate one hidden four-role worker invocation."""

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--fixture-worker", action="store_true")
    modes.add_argument("--timing-worker", action="store_true")
    modes.add_argument("--parity-worker", action="store_true")
    modes.add_argument("--protected-worker", action="store_true")
    parser.add_argument("--profile", choices=contract.PROFILES, required=True)
    parser.add_argument("--identity-json", required=True)
    parser.add_argument("--coordinate-json")
    parser.add_argument("--fixture-contract-json", required=True)
    parser.add_argument("--fixture-input", type=Path)
    parser.add_argument("--fixture-output", type=Path)
    parser.add_argument("--fixture-sha256")
    parser.add_argument("--expected-output-sha256")
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--deadline-seconds", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(arguments)
    args.identity = json.loads(args.identity_json)
    args.fixture_contract = json.loads(args.fixture_contract_json)
    role = next(
        name
        for name in contract.WORKER_ROLES
        if getattr(args, f"{name}_worker")
    )
    if args.identity.get("worker_role") != role:
        raise ValueError("worker role and identity disagree")
    if args.identity.get("profile") != args.profile:
        raise ValueError("worker profile and identity disagree")
    if not isinstance(args.identity.get("attempt_id"), str):
        raise ValueError("worker identity has no attempt ID")
    fixture_contract_sha256 = _coordinate_digest(args.fixture_contract)
    if args.identity.get("fixture_contract_sha256") != fixture_contract_sha256:
        raise ValueError("fixture contract digest changed")
    if args.identity.get("fixture_contract") != args.fixture_contract:
        raise ValueError("fixture contract differs from supervisor identity")
    if args.fixture_contract != contract.fixture_contract(
        args.identity.get("campaign")
    ):
        raise ValueError("fixture contract differs from canonical campaign")
    if role == "fixture":
        if (
            args.fixture_output is None
            or args.fixture_input is not None
            or args.coordinate_json is not None
            or args.fixture_sha256 is not None
            or args.expected_output_sha256 is not None
        ):
            raise ValueError("fixture worker needs only a fixture output")
        security.validate_worker_invocation(args, role, _REPO)
        return args
    if (
        args.fixture_input is None
        or args.fixture_sha256 is None
        or args.fixture_output is not None
    ):
        raise ValueError("coordinate worker needs a SHA-bound fixture")
    if args.coordinate_json is None:
        raise ValueError("coordinate worker needs an exact coordinate")
    args.coordinate = json.loads(args.coordinate_json)
    args.width = int(args.coordinate["width"])
    expected_id = contract.coordinate_id(args.profile, args.coordinate)
    if args.identity.get("coordinate_id") != expected_id:
        raise ValueError("coordinate identity changed")
    if args.identity.get("coordinate_sha256") != _coordinate_digest(args.coordinate):
        raise ValueError("coordinate digest changed")
    if args.identity.get("fixture_sha256") != args.fixture_sha256:
        raise ValueError("fixture identity changed")
    if role in ("parity", "protected") and not args.expected_output_sha256:
        raise ValueError("comparator needs the timing-worker output digest")
    if args.identity.get("expected_output_sha256") != args.expected_output_sha256:
        raise ValueError("comparator timing-output digest identity changed")
    if args.warmups < 0 or args.repetitions < 1 or args.deadline_seconds <= 0:
        raise ValueError("invalid timing controls")
    controls = {
        "requested_warmups": args.warmups,
        "requested_repetitions": args.repetitions,
        "requested_deadline_seconds": args.deadline_seconds,
    }
    if role == "timing" and any(
        args.identity.get(name) != value for name, value in controls.items()
    ):
        raise ValueError("timing controls differ from supervisor identity")
    security.validate_worker_invocation(args, role, _REPO)
    return args


def _failure_payload(args, role, before, error, arguments):
    """Preserve worker-side failures with the available complete manifests."""

    try:
        after = common.provenance(_REPO, _HERE, list(arguments))
    except Exception as provenance_error:
        after = {"failure": str(provenance_error)}
    unchanged = before is not None and before == after
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "worker_role": role,
        "identity": getattr(args, "identity", {}),
        "status": contract.FAILED,
        "profile": getattr(args, "profile", None),
        "fixture_sha256": getattr(args, "fixture_sha256", None),
        "source_provenance_before": before,
        "source_provenance_after": after,
        "source_manifest_sha256_before": (
            None if before is None else before.get("manifest_sha256")
        ),
        "source_manifest_sha256_after": after.get("manifest_sha256"),
        "source_provenance_unchanged": unchanged,
        "failure": {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        },
        "process_lifetime_high_water_rss": common.rss(resource.RUSAGE_SELF),
    }


def _worker_main(arguments: Sequence[str]) -> int:
    """Run one role and atomically persist positive or negative evidence."""

    args, before, role = None, None, "unknown"
    try:
        args = _worker_parser(arguments)
        role = args.identity["worker_role"]
        before = common.provenance(_REPO, _HERE, list(arguments))
        if before["manifest_sha256"] != args.source_manifest:
            raise RuntimeError("worker source differs from launcher manifest")
        functions = {
            "fixture": workers.run_fixture,
            "timing": workers.run_timing,
            "parity": workers.run_parity,
            "protected": workers.run_protected,
        }
        payload = functions[role](args, before, list(arguments))
    except Exception as error:
        payload = _failure_payload(args, role, before, error, arguments)
    output = getattr(args, "output", None)
    if output is None:
        raise RuntimeError("worker failure occurred before output was parsed")
    common.atomic_write_new(output, payload)
    print(_compact({"status": payload["status"], "output": str(output)}))
    return 0 if payload["status"] != contract.FAILED else 1


def _launcher_parser(arguments: Sequence[str]):
    """Parse a deterministic profile/campaign diagnostic launch."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaign", choices=("smoke", "selected", "canonical"), default="smoke"
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=contract.PROFILES,
        default=list(contract.PROFILES),
    )
    parser.add_argument("--protected-comparator", action="store_true")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--deadline-seconds", type=float, default=1.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(arguments)
    if args.profiles != list(dict.fromkeys(args.profiles)):
        raise ValueError("profiles must be unique")
    canonical_order = [value for value in contract.PROFILES if value in args.profiles]
    if args.profiles != canonical_order:
        raise ValueError("profiles must use canonical off/on order")
    if args.warmups < 0 or args.repetitions < 2:
        raise ValueError("warmups must be nonnegative and repetitions at least two")
    if args.deadline_seconds <= 0 or args.timeout_seconds <= 0:
        raise ValueError("deadline and timeout must be positive")
    target = args.output.resolve()
    if target.exists():
        raise ValueError("aggregate output already exists; stale output rejected")
    try:
        target.relative_to(_REPO)
    except ValueError:
        pass
    else:
        try:
            target.relative_to(_RAW_RESULTS.resolve())
        except ValueError as error:
            raise ValueError(
                "repository output must be below evidence/raw-results"
            ) from error
    if target.suffix != ".json":
        raise ValueError("aggregate output must have a .json suffix")
    args.output = target
    args.coordinates = contract.coordinates(args.campaign)
    args.fixture_contract = contract.fixture_contract(args.campaign)
    args.fixture_contract_sha256 = _coordinate_digest(args.fixture_contract)
    return args


def _child_command(role, args, output, identity, fixture=None, expected=None):
    """Build one explicit shell-free child command."""

    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        f"--{role}-worker",
        "--profile",
        identity["profile"],
        "--identity-json",
        _compact(identity),
        "--fixture-contract-json",
        _compact(args.fixture_contract),
        "--source-manifest",
        args.source_manifest,
        "--output",
        str(output),
    ]
    if role == "fixture":
        command.extend(("--fixture-output", str(fixture)))
        return command
    coordinate = args.coordinate_by_id[identity["coordinate_id"]]
    command.extend(
        (
            "--coordinate-json",
            _compact(coordinate),
            "--fixture-input",
            str(fixture),
            "--fixture-sha256",
            identity["fixture_sha256"],
        )
    )
    if expected is not None:
        command.extend(("--expected-output-sha256", expected))
    if role == "timing":
        command.extend(
            (
                "--warmups",
                str(args.warmups),
                "--repetitions",
                str(args.repetitions),
                "--deadline-seconds",
                str(args.deadline_seconds),
            )
        )
    return command


def _supervise(role, args, directory, identity, fixture=None, expected=None):
    """Launch one identity-bound child with a hard process-group timeout."""

    stem = identity.get("coordinate_id", identity["profile"])
    output = directory / f"{identity['sequence_index']:04d}-{role}-{stem}.json"
    cache = directory / f"xla-cache-{output.stem}"
    identity = {
        **identity,
        "campaign": args.campaign,
        "fixture_contract": args.fixture_contract,
        "requested_warmups": args.warmups,
        "requested_repetitions": args.repetitions,
        "requested_deadline_seconds": args.deadline_seconds,
        "whole_worker_timeout_seconds": args.timeout_seconds,
    }
    identity = security.bind_identity(
        identity,
        repo=_REPO,
        attempt_root=directory,
        output=output,
        cache=cache,
        fixture=fixture,
        fixture_is_output=role == "fixture",
        fixture_byte_length=identity.get("fixture_byte_length"),
        capability=args.worker_capability,
    )
    security.authorize_identity(
        args.capability_marker, args.worker_capability, identity
    )
    command = _child_command(role, args, output, identity, fixture, expected)
    return common.supervise(
        command,
        output,
        args.timeout_seconds,
        identity,
        args.launcher_provenance,
        _REPO,
        contract,
        schema,
        security,
        cache,
        args.worker_capability,
    )


def _checkpoint(args, phase):
    """Atomically retain the frozen plan and every completed worker row."""

    progress = args.progress
    payload = {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": contract.RUNNING,
        "attempt_id": args.attempt_id,
        "campaign": args.campaign,
        "profiles": args.profiles,
        "phase": phase,
        "requested_coordinates": args.coordinates,
        "fixture_contract": args.fixture_contract,
        "fixture_contract_sha256": args.fixture_contract_sha256,
        "protected_comparator_requested": args.protected_comparator,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "deadline_seconds": args.deadline_seconds,
        "whole_worker_timeout_seconds": args.timeout_seconds,
        "artifact_directory": str(args.artifact_directory),
        "artifact_directory_is_persistent_after_failure": True,
        "launcher_source_provenance": getattr(
            args, "launcher_provenance", None
        ),
        "worker_progress": progress,
        "completed_supervisor_return_count": sum(
            len(rows) for rows in progress.values()
        ),
        "partial_or_stale_success_must_not_be_inferred": True,
        "running_checkpoint_is_not_measurement_evidence": True,
    }
    common.atomic_write(args.output, payload)


def _record_progress(args, role, row):
    """Append one supervisor result and durably checkpoint it immediately."""

    args.progress[role].append(row)
    _checkpoint(args, f"{role}_worker_returned")


def _run_fixtures(args, directory, sequence):
    """Build each profile bundle in a disposable authority-owned process."""

    evidence, fixtures = args.progress["fixture"], {}
    for profile in args.profiles:
        path = directory / f"fixture-{profile}.pkl"
        identity = _identity(
            "fixture",
            sequence,
            profile,
            args.attempt_id,
            args.fixture_contract_sha256,
        )
        row = _supervise("fixture", args, directory, identity, fixture=path)
        sequence += 1
        _record_progress(args, "fixture", row)
        if row.get("status") != contract.FIXTURE_READY:
            break
        fixtures[profile] = {"path": path, "sha256": row["fixture_sha256"]}
        fixtures[profile]["byte_length"] = row["fixture_byte_length"]
    return evidence, fixtures, sequence


def _run_timing(args, directory, fixtures, sequence):
    """Complete every fresh candidate timing before any comparator begins."""

    rows = args.progress["timing"]
    for profile in args.profiles:
        fixture = fixtures[profile]
        for coordinate in args.coordinates:
            identity = _identity(
                "timing",
                sequence,
                profile,
                args.attempt_id,
                args.fixture_contract_sha256,
                coordinate,
                fixture["sha256"],
                fixture["byte_length"],
            )
            row = _supervise(
                "timing", args, directory, identity, fixture=fixture["path"]
            )
            _record_progress(args, "timing", row)
            sequence += 1
            if row.get("status") != contract.TIMING_MEASURED:
                return rows, sequence
    return rows, sequence


def _timing_digest(row):
    """Return the complete-output digest from a successful timing child."""

    return row["measurement"]["post_timing_validation_output_sha256"]


def _run_comparators(role, args, directory, fixtures, timing, sequence):
    """Run fresh parity/protected children after the complete timing phase."""

    rows = args.progress[role]
    for timed in timing:
        coordinate = timed["coordinate"]
        if role == "protected" and not contract.requires_protected(coordinate):
            continue
        profile = timed["profile"]
        fixture = fixtures[profile]
        expected = _timing_digest(timed)
        identity = _identity(
            role,
            sequence,
            profile,
            args.attempt_id,
            args.fixture_contract_sha256,
            coordinate,
            fixture["sha256"],
            fixture["byte_length"],
            expected,
        )
        row = _supervise(
            role,
            args,
            directory,
            identity,
            fixture=fixture["path"],
            expected=expected,
        )
        _record_progress(args, role, row)
        sequence += 1
        expected_status = (
            contract.PARITY_CONFIRMED
            if role == "parity"
            else contract.PROTECTED_CONFIRMED
        )
        if row.get("status") != expected_status:
            break
    return rows, sequence


def _role_summary(planned, rows, success_status, applicable=True):
    """Summarize planned, attempted, successful, failed, and timed-out roles."""

    return {
        "planned": planned,
        "attempted": len(rows),
        "successful": sum(row.get("status") == success_status for row in rows),
        "failed": sum(row.get("status") == contract.FAILED for row in rows),
        "hard_timeouts": sum(
            row.get("launcher", {}).get("timed_out") is True for row in rows
        ),
        "applicable": applicable,
        "complete": (
            planned > 0
            and len(rows) == planned
            and all(row.get("status") == success_status for row in rows)
            if applicable
            else None
        ),
    }


def _measurement_summary(timing):
    """Aggregate deadline counts without hiding raw coordinate measurements."""

    measurements = [
        row.get("measurement", {})
        for row in timing
        if row.get("status") == contract.TIMING_MEASURED
    ]
    maxima = [
        value["warmed_whole_call_maximum_seconds"]
        for value in measurements
        if isinstance(value.get("warmed_whole_call_maximum_seconds"), (int, float))
    ]
    return {
        "successful_timing_coordinate_count": len(measurements),
        "first_postcompile_deadline_exceedance_count": sum(
            value.get("first_postcompile_deadline_exceeded") is True
            for value in measurements
        ),
        "warmup_deadline_exceedance_count": sum(
            int(value.get("warmup_deadline_exceedance_count", 0))
            for value in measurements
        ),
        "measured_deadline_exceedance_count": sum(
            int(value.get("measured_deadline_exceedance_count", 0))
            for value in measurements
        ),
        "observed_maximum_warmed_whole_call_seconds": max(maxima, default=None),
        "serial_reference_only": True,
        "parallel_execution_evidence": False,
    }


def _coordinate_records(timing, parity, protected):
    """Attach later comparator evidence to its exact timing coordinate."""

    parity_by_id = {
        row["identity"]["coordinate_id"]: row for row in parity
    }
    protected_by_id = {
        row["identity"]["coordinate_id"]: row for row in protected
    }
    return [
        {
            "identity": row["identity"],
            "timing": row,
            "post_timing_parity": parity_by_id.get(
                row["identity"]["coordinate_id"]
            ),
            "post_parity_protected_public": protected_by_id.get(
                row["identity"]["coordinate_id"]
            ),
        }
        for row in timing
    ]


def _completion_fields(args, summaries, complete):
    """Build mutually consistent campaign/profile/protected completion fields."""

    canonical_set = args.campaign == "canonical" and (
        args.coordinates == contract.coordinates("canonical")
    )
    both_profiles = args.profiles == list(contract.PROFILES) and complete
    protected_status = (
        "NOT_REQUESTED"
        if not args.protected_comparator
        else "COMPLETE" if summaries["protected"]["complete"] else "INCOMPLETE"
    )
    return {
        "campaign_execution_complete": complete,
        "canonical_campaign_requested": args.campaign == "canonical",
        "canonical_coordinate_set_complete": canonical_set,
        "canonical_both_profiles_complete": canonical_set and both_profiles,
        "canonical_campaign_complete": canonical_set and both_profiles,
        "both_static_profiles_complete": both_profiles,
        "protected_scope_status": protected_status,
        "protected_scope_complete": (
            summaries["protected"]["complete"]
            if args.protected_comparator
            else None
        ),
        "candidate_timing_completed_before_any_comparator": summaries[
            "timing"
        ]["complete"],
    }


def _build_aggregate(args, before, after, fixture, timing, parity, protected):
    """Build a complete nonqualifying aggregate with exact completion gates."""

    planned_timing = len(args.profiles) * len(args.coordinates)
    planned_protected = (
        sum(contract.requires_protected(row) for row in args.coordinates)
        * len(args.profiles)
        if args.protected_comparator
        else 0
    )
    summaries = {
        "fixture": _role_summary(len(args.profiles), fixture, contract.FIXTURE_READY),
        "timing": _role_summary(planned_timing, timing, contract.TIMING_MEASURED),
        "parity": _role_summary(planned_timing, parity, contract.PARITY_CONFIRMED),
        "protected": _role_summary(
            planned_protected,
            protected,
            contract.PROTECTED_CONFIRMED,
            args.protected_comparator,
        ),
    }
    unchanged = before == after
    ordinary_complete = unchanged and all(
        summaries[role]["complete"] for role in ("fixture", "timing", "parity")
    )
    complete = ordinary_complete and (
        not args.protected_comparator or summaries["protected"]["complete"]
    )
    worker_failures = sum(value["failed"] for value in summaries.values())
    worker_timeouts = sum(value["hard_timeouts"] for value in summaries.values())
    unattempted = sum(
        value["planned"] - value["attempted"] for value in summaries.values()
    )
    payload = {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": contract.FAILED,
        "attempt_id": args.attempt_id,
        "funnel_status": "CONCEPTUAL",
        "qualification_status": "NONQUALIFYING_SERIAL_REFERENCE",
        "campaign": args.campaign,
        "profiles": args.profiles,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "deadline_seconds": args.deadline_seconds,
        "whole_worker_timeout_seconds": args.timeout_seconds,
        "protected_comparator_requested": args.protected_comparator,
        "artifact_directory": str(args.artifact_directory),
        "artifact_directory_retained": True,
        "canonical_contract": contract.canonical_contract(),
        "requested_coordinates": args.coordinates,
        "fixture_contract": args.fixture_contract,
        "fixture_contract_sha256": args.fixture_contract_sha256,
        "role_completion": summaries,
        "worker_failure_count": worker_failures,
        "worker_hard_timeout_count": worker_timeouts,
        "planned_but_unattempted_role_count": unattempted,
        "launcher_source_drift_failure_count": int(not unchanged),
        "total_failure_or_incompletion_count": worker_failures
        + unattempted
        + int(not unchanged),
        **_completion_fields(args, summaries, complete),
        "fail_fast_serial_process_schedule": True,
        "semantic_qualification_complete": False,
        "hard_subsecond_gate_met": False,
        "parallel_execution_gate_met": False,
        "finite_coordinate_campaign_not_a_tail_guarantee": True,
        "measurement_summary": _measurement_summary(timing),
        "source_provenance_before": before,
        "source_provenance_after": after,
        "source_provenance_unchanged": unchanged,
        "worker_progress": {
            "fixture": fixture,
            "timing": timing,
            "parity": parity,
            "protected": protected,
        },
        "fixture_workers": fixture,
        "coordinates": _coordinate_records(timing, parity, protected),
        "observed_children_lifetime_high_water_rss": common.rss(
            resource.RUSAGE_CHILDREN
        ),
    }
    errors = contract.validate_measured_aggregate(payload)
    errors.extend(schema.validate_aggregate_payload(payload, contract))
    payload["aggregate_schema_errors"] = errors
    payload["aggregate_schema_valid"] = not errors
    if complete and not errors:
        payload["status"] = contract.AGGREGATE_MEASURED
    return payload


def _run_campaign(args, directory):
    """Execute authority, timing, parity, then optional protected roles."""

    fixture, fixtures, sequence = _run_fixtures(args, directory, 0)
    timing, parity, protected = [], [], []
    if len(fixtures) == len(args.profiles):
        timing, sequence = _run_timing(args, directory, fixtures, sequence)
    planned = len(args.profiles) * len(args.coordinates)
    if len(timing) == planned and all(
        row.get("status") == contract.TIMING_MEASURED for row in timing
    ):
        parity, sequence = _run_comparators(
            "parity", args, directory, fixtures, timing, sequence
        )
    if args.protected_comparator and len(parity) == planned and all(
        row.get("status") == contract.PARITY_CONFIRMED for row in parity
    ):
        protected, _ = _run_comparators(
            "protected", args, directory, fixtures, timing, sequence
        )
    return fixture, timing, parity, protected


def _launcher_failure(args, before, error, arguments):
    """Build a final aggregate when the launcher itself raises unexpectedly."""

    try:
        after = common.provenance(_REPO, _HERE, list(arguments))
    except Exception as provenance_error:
        after = {"failure": str(provenance_error)}
    unchanged = before is not None and before == after
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": contract.FAILED,
        "attempt_id": args.attempt_id,
        "campaign": args.campaign,
        "profiles": args.profiles,
        "requested_coordinates": args.coordinates,
        "fixture_contract": args.fixture_contract,
        "fixture_contract_sha256": args.fixture_contract_sha256,
        "protected_comparator_requested": args.protected_comparator,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "deadline_seconds": args.deadline_seconds,
        "whole_worker_timeout_seconds": args.timeout_seconds,
        "artifact_directory": str(
            getattr(args, "artifact_directory", "not-created")
        ),
        "artifact_directory_is_persistent_after_failure": True,
        "worker_progress": getattr(args, "progress", {}),
        "completed_supervisor_return_count": sum(
            len(rows) for rows in getattr(args, "progress", {}).values()
        ),
        "source_provenance_before": before,
        "source_provenance_after": after,
        "source_provenance_unchanged": unchanged,
        "semantic_qualification_complete": False,
        "hard_subsecond_gate_met": False,
        "parallel_execution_gate_met": False,
        "failure": {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        },
    }


def _launcher_main(arguments: Sequence[str]) -> int:
    """Run the complete fresh-process campaign and atomically write one JSON."""

    args = _launcher_parser(arguments)
    args.attempt_id = (
        f"{time.time_ns()}-"
        f"{hashlib.sha256(str(args.output).encode()).hexdigest()[:12]}"
    )
    args.progress = {role: [] for role in contract.WORKER_ROLES}
    args.artifact_directory = Path(
        tempfile.mkdtemp(prefix=f"hsm-finalist-{args.attempt_id}-")
    ).resolve()
    args.worker_capability = secrets.token_urlsafe(32)
    args.capability_marker = security.create_capability_marker(
        args.artifact_directory, _REPO, args.attempt_id, args.worker_capability
    )
    running = {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": contract.RUNNING,
        "attempt_id": args.attempt_id,
        "campaign": args.campaign,
        "profiles": args.profiles,
        "requested_coordinates": args.coordinates,
        "fixture_contract": args.fixture_contract,
        "fixture_contract_sha256": args.fixture_contract_sha256,
        "protected_comparator_requested": args.protected_comparator,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "deadline_seconds": args.deadline_seconds,
        "whole_worker_timeout_seconds": args.timeout_seconds,
        "artifact_directory": str(args.artifact_directory),
        "artifact_directory_is_persistent_after_failure": True,
        "worker_progress": args.progress,
        "completed_supervisor_return_count": 0,
        "partial_or_stale_success_must_not_be_inferred": True,
        "running_checkpoint_is_not_measurement_evidence": True,
    }
    common.atomic_write_new(args.output, running)
    before = None
    try:
        before = common.provenance(_REPO, _HERE, list(arguments))
        args.source_manifest = before["manifest_sha256"]
        args.launcher_provenance = before
        args.coordinate_by_id = {
            contract.coordinate_id(profile, row): row
            for profile in args.profiles
            for row in args.coordinates
        }
        _checkpoint(args, "launcher_provenance_bound")
        values = _run_campaign(args, args.artifact_directory)
        after = common.provenance(_REPO, _HERE, list(arguments))
        payload = _build_aggregate(args, before, after, *values)
    except (Exception, KeyboardInterrupt) as error:
        payload = _launcher_failure(args, before, error, arguments)
    common.atomic_write(args.output, payload)
    print(
        _compact(
            {
                "status": payload["status"],
                "output": str(args.output),
                "campaign_complete": payload.get(
                    "campaign_execution_complete", False
                ),
            }
        )
    )
    return 0 if payload["status"] == contract.AGGREGATE_MEASURED else 1


def main(arguments: Sequence[str] | None = None) -> int:
    """Dispatch to the import-light launcher or one hidden worker role."""

    values = list(sys.argv[1:] if arguments is None else arguments)
    if any(mode in values for mode in _WORKER_MODES):
        return _worker_main(values)
    return _launcher_main(values)


if __name__ == "__main__":
    raise SystemExit(main())
