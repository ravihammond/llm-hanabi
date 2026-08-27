"""Import-light cross-binding for supervisor-owned worker identities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_schema_common as common


IDENTITY_KEYS = {
    "schema_version", "candidate", "attempt_id", "campaign", "plan_sha256",
    "source_manifest_sha256", "sequence_index", "coordinate_sequence_index",
    "coordinate_id", "worker_role", "worker_plan", "worker_plan_controls",
    "fixture_manifest_sha256", "authorization_version", "attempt_root",
    "worker_output_path", "worker_progress_path", "compilation_cache_path",
    "fixture_path", "fixture_sha256", "fixture_byte_length", "capability_sha256",
}
ROLES = ("fixture", "timing", "audit", "memory")


def global_sequence(role: str, index: int, width: int) -> int:
    """Return the immutable serialized phase/coordinate sequence index."""

    return ROLES.index(role) * width + index


def coordinate_id(worker_plan: dict) -> str:
    """Derive the public coordinate identifier from the immutable plan."""

    coordinate = worker_plan["coordinate"]
    return (
        f"{coordinate['profile']}-g{coordinate['logical_games']}"
        f"-n{coordinate['outer_width']}"
    )


def _path_contract(
    identity: dict, role: str, index: int, expected_sequence: int, root: Path
) -> bool:
    """Bind all private paths to one exact launcher-owned attempt family."""

    stem = f"{expected_sequence:04d}-{role}-{coordinate_id(identity['worker_plan'])}"
    expected = {
        "attempt_root": str(root),
        "worker_output_path": str(root / f"{stem}.json"),
        "worker_progress_path": str(root / f"{stem}.progress.jsonl"),
        "compilation_cache_path": str(root / f"xla-cache-{stem}"),
        "fixture_path": str(root / f"fixture-{index:02d}.npz"),
    }
    return all(identity.get(name) == value for name, value in expected.items())


def validate_identity(
    value: Any,
    *,
    role: str,
    index: int,
    plan: dict,
    aggregate: dict,
    launcher_source_sha256: str | None,
    capability_sha256: str | None,
) -> tuple[dict, list[str]]:
    """Cross-bind one identity to the immutable plan and aggregate attempt."""

    errors: list[str] = []
    identity = value if isinstance(value, dict) else {}
    path = f"aggregate.identity.{role}.{index}"
    if set(identity) != IDENTITY_KEYS:
        errors.append(f"{path}.exact_keys")
        return identity, errors
    workers = plan.get("workers") if isinstance(plan, dict) else None
    if not isinstance(workers, list) or index >= len(workers):
        errors.append(f"{path}.plan_index")
        return identity, errors
    worker_plan = workers[index]
    width = len(workers)
    expected_sequence = global_sequence(role, index, width)
    attempt = aggregate.get("attempt_id")
    artifact_directory = aggregate.get("artifact_directory")
    root = Path(artifact_directory) if isinstance(artifact_directory, str) else Path()
    exact = (
        common.exact_integer(identity.get("schema_version"))
        and identity.get("schema_version") == contract.SCHEMA_VERSION
        and identity.get("candidate") == contract.CANDIDATE_ID
        and isinstance(attempt, str) and bool(attempt)
        and identity.get("attempt_id") == attempt
        and identity.get("campaign") == aggregate.get("campaign") == plan.get("campaign")
        and identity.get("plan_sha256") == aggregate.get("plan_sha256")
        == plan.get("plan_sha256")
        and identity.get("source_manifest_sha256") == launcher_source_sha256
        and common.exact_integer(identity.get("sequence_index"))
        and identity.get("sequence_index") == expected_sequence
        and common.exact_integer(identity.get("coordinate_sequence_index"))
        and identity.get("coordinate_sequence_index") == index
        and identity.get("coordinate_id") == coordinate_id(worker_plan)
        and identity.get("worker_role") == role
        and common.json_exact(identity.get("worker_plan"), worker_plan)
        and common.json_exact(identity.get("worker_plan_controls"), plan.get("controls"))
        and common.exact_integer(identity.get("authorization_version"))
        and identity.get("authorization_version") == 1
        and isinstance(artifact_directory, str) and root.is_absolute()
        and root.name.startswith(f"hsm-parallel-v2-{attempt}-")
        and _path_contract(identity, role, index, expected_sequence, root)
        and common.sha256_digest(identity.get("capability_sha256"))
        and (
            capability_sha256 is None
            or identity.get("capability_sha256") == capability_sha256
        )
    )
    if not exact:
        errors.append(f"{path}.aggregate_binding")
    if role == "fixture" and any(
        identity.get(name) is not None
        for name in (
            "fixture_manifest_sha256", "fixture_sha256", "fixture_byte_length"
        )
    ):
        errors.append(f"{path}.fixture_unbound")
    return identity, errors


def validate_progress_identities(
    progress: dict,
    plan: dict,
    aggregate: dict,
    launcher_source_sha256: str | None,
) -> list[str]:
    """Bind every successful wrapper to one attempt, source, and capability."""

    errors: list[str] = []
    capability = None
    paths: list[str] = []
    width = len(plan.get("workers", []))
    for role in ROLES:
        wrappers = progress.get(role)
        if not isinstance(wrappers, list) or len(wrappers) != width:
            errors.append(f"aggregate.{role}.count")
            continue
        for index, wrapper in enumerate(wrappers):
            raw_identity = wrapper.get("identity") if isinstance(wrapper, dict) else None
            identity, nested = validate_identity(
                raw_identity,
                role=role,
                index=index,
                plan=plan,
                aggregate=aggregate,
                launcher_source_sha256=launcher_source_sha256,
                capability_sha256=capability,
            )
            errors.extend(nested)
            if capability is None and common.sha256_digest(
                identity.get("capability_sha256")
            ):
                capability = identity["capability_sha256"]
            for name in (
                "worker_output_path", "worker_progress_path",
                "compilation_cache_path",
            ):
                if isinstance(identity.get(name), str):
                    paths.append(identity[name])
    if capability is None:
        errors.append("aggregate.identity.capability_absent")
    if len(paths) != len(set(paths)):
        errors.append("aggregate.identity.paths_not_unique")
    return errors


def validate_progress_totals(progress: dict, plan: dict) -> list[str]:
    """Recompute warmup, sample, and paired-probe totals from raw worker rows."""

    errors: list[str] = []
    timing_rows = [
        measurement
        for wrapper in progress.get("timing", [])
        for measurement in wrapper.get("payload", {}).get("result", {}).get(
            "measurements", []
        )
    ]
    probes = [
        probe
        for wrapper in progress.get("audit", [])
        for probe in wrapper.get("payload", {}).get("result", {}).get(
            "paired_useful_concurrency_probes", []
        )
    ]
    observed = {
        "selected_call_coordinate_count": len(timing_rows),
        "warmup_call_count": sum(
            len(row.get("warmup_duration_ns", [])) for row in timing_rows
        ),
        "measured_call_count": sum(
            len(row.get("sample_duration_ns", [])) for row in timing_rows
        ),
        "paired_probe_coordinate_count": len(probes),
        "paired_probe_pair_count": sum(len(row.get("rows", [])) for row in probes),
    }
    expected = {name: plan.get(name) for name in observed}
    if not common.json_exact(observed, expected):
        errors.append("aggregate.raw_plan_totals")
    return errors
