"""Hidden authenticated workers for parallel-v2 evidence collection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import sys
import traceback
from typing import Any

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_provenance as provenance
import parallel_v2_evidence_security as security


def _parser(arguments: list[str]) -> argparse.Namespace:
    """Parse the intentionally hidden, capability-gated worker interface."""

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--role", required=True, choices=security.WORKER_ROLES)
    parser.add_argument("--identity-json", required=True)
    values = parser.parse_args(arguments)
    values.identity = json.loads(values.identity_json)
    if not isinstance(values.identity, dict):
        raise ValueError("worker identity must be one JSON object")
    return values


def _runtime_result(
    role: str, identity: dict[str, Any], checkpoint
) -> tuple[dict, dict]:
    """Dispatch one JAX role only after import-light authorization."""

    import parallel_v2_evidence_environment as environment
    import parallel_v2_evidence_roles as roles

    functions = {
        "timing": roles.run_timing,
        "audit": roles.run_audit,
        "memory": roles.run_memory,
    }
    return functions[role](identity, checkpoint), environment.runtime_environment()


def _fixture_result(identity: dict[str, Any], checkpoint) -> tuple[dict, dict]:
    """Build authority inputs in a process isolated from timing and audit."""

    import parallel_v2_evidence_fixtures as fixtures
    import parallel_v2_evidence_environment as environment

    result = fixtures.build_bundle(
        Path(identity["fixture_path"]), identity["worker_plan"]
    )
    checkpoint("fixture_published", case_id=None, rollout_position=None)
    result.update(
        {
            "status": contract.WORKER_COMPLETE,
            "worker_role": "fixture",
            "failures": [],
            "scalar_prefix_construction_isolated_from_timing": True,
        }
    )
    return result, environment.runtime_environment()


def _progress_writer(identity: dict[str, Any]):
    """Create one authenticated append-only operational checkpoint stream."""

    path = Path(identity["worker_progress_path"])
    stream = path.open("x", encoding="utf-8")
    os.chmod(path, 0o600)
    completed = 0

    def checkpoint(phase: str, *, case_id, rollout_position) -> None:
        nonlocal completed
        completed += 1
        payload = {
            "schema_version": contract.SCHEMA_VERSION,
            "candidate": contract.CANDIDATE_ID,
            "operational_status": "OPERATIONAL_PROGRESS_ONLY",
            "worker_role": identity["worker_role"],
            "sequence_index": identity["sequence_index"],
            "completed_checkpoint_count": completed,
            "phase": phase,
            "case_id": case_id,
            "rollout_position": rollout_position,
            "cannot_satisfy_worker_success_schema": True,
        }
        stream.write(contract.canonical_bytes(payload).decode() + "\n")
        stream.flush()
        os.fsync(stream.fileno())

    return stream, checkpoint


def _payload(
    identity: dict[str, Any], before: dict, after: dict, result: dict, environment: dict
) -> dict[str, Any]:
    """Wrap one role result with exact before/after source evidence."""

    unchanged = (
        before["manifest_sha256"] == after["manifest_sha256"]
        == identity["source_manifest_sha256"]
    )
    if not unchanged:
        result = {
            **result,
            "status": contract.WORKER_FAILED,
            "failures": [*result.get("failures", []), "source_provenance_changed"],
        }
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": result["status"],
        "worker_role": identity["worker_role"],
        "identity": identity,
        "result": result,
        "source_provenance_before": before,
        "source_provenance_after": after,
        "source_provenance_unchanged": unchanged,
        "runtime_environment": environment,
        "worker_lifetime_ru_maxrss_native_units": int(usage.ru_maxrss),
    }


def _failure(identity: dict[str, Any], error: BaseException) -> dict[str, Any]:
    """Return a bounded typed failure that cannot be mistaken for measurement."""

    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": contract.WORKER_FAILED,
        "worker_role": identity.get("worker_role"),
        "identity": identity,
        "result": {
            "status": contract.WORKER_FAILED,
            "worker_role": identity.get("worker_role"),
            "failures": [f"{type(error).__name__}: {error}"],
        },
        "source_provenance_before": None,
        "source_provenance_after": None,
        "source_provenance_unchanged": False,
        "runtime_environment": None,
        "worker_lifetime_ru_maxrss_native_units": None,
        "traceback_tail": "\n".join(traceback.format_exc().splitlines()[-20:]),
    }


def main(arguments: list[str] | None = None) -> int:
    """Authenticate, execute, and atomically publish one internal worker."""

    values = list(sys.argv[1:] if arguments is None else arguments)
    args = _parser(values)
    identity = args.identity
    security.validate_invocation(identity, args.role, provenance.REPO)
    output = Path(identity["worker_output_path"])
    progress_stream, checkpoint = _progress_writer(identity)
    try:
        before = provenance.provenance(values)
        if before["manifest_sha256"] != identity["source_manifest_sha256"]:
            raise ValueError("worker source manifest differs before runtime import")
        if args.role == "fixture":
            result, environment = _fixture_result(identity, checkpoint)
        else:
            result, environment = _runtime_result(args.role, identity, checkpoint)
        after = provenance.provenance(values)
        payload = _payload(identity, before, after, result, environment)
    except (Exception, KeyboardInterrupt) as error:
        payload = _failure(identity, error)
    finally:
        progress_stream.close()
    provenance.atomic_write_new(output, payload)
    print(
        contract.canonical_bytes(
            {"status": payload["status"], "worker_role": args.role}
        ).decode()
    )
    return 0 if payload["status"] == contract.WORKER_COMPLETE else 1


if __name__ == "__main__":
    raise SystemExit(main())
