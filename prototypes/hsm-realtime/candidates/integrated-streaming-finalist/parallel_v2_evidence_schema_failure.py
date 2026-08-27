"""Import-light validation for incomplete-campaign worker prefixes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_schema_common as common
import parallel_v2_evidence_schema_identity as identity_schema
import parallel_v2_evidence_schema_progress as progress_schema


ROLES = ("fixture", "timing", "audit", "memory")
WRAPPER_KEYS = {
    "identity", "payload", "worker_artifact_state", "worker_artifact_sha256",
    "worker_artifact_byte_length",
    "operational_progress", "durable_artifacts", "supervisor",
}
OPERATIONAL_KEYS = {
    "status", "validated_rows", "validation_errors", "validated_checkpoint_count",
    "successful_checkpoint_count", "terminal_failure_checkpoint",
    "expected_complete_checkpoint_count", "complete_prefix", "artifact_sha256",
    "artifact_byte_length", "artifact_state",
    "cannot_satisfy_worker_success_schema",
}
SUPERVISOR_KEYS = {
    "returncode", "timed_out", "wall_seconds", "whole_process_group_timeout_enforced",
    "persistent_compilation_cache_disabled", "rss", "stdout_tail", "stderr_tail",
}
RSS_KEYS = {
    "enabled", "sample_interval_seconds", "samples_bytes",
    "maximum_process_group_rss_bytes", "poll_failures",
    "explicitly_disabled_for_latency_workers",
    "resource_terminated_after_two_over_budget_samples",
}


def _integer(value: Any, *, positive: bool = False) -> bool:
    """Recognize exact integers while rejecting Booleans."""

    return common.exact_integer(value, positive=positive)


def _number(value: Any) -> bool:
    """Recognize finite JSON numbers while rejecting Booleans."""

    return common.finite_number(value, nonnegative=True)


def _sha(value: Any) -> bool:
    """Recognize one lowercase SHA-256 digest."""

    return common.sha256_digest(value)


def _validate_artifacts(wrapper: dict, role: str, index: int, errors: list[str]) -> None:
    """Validate optional failed-worker and durable-member projections."""

    state = wrapper.get("worker_artifact_state")
    digest = wrapper.get("worker_artifact_sha256")
    length = wrapper.get("worker_artifact_byte_length")
    if state == "CANONICAL_WORKER_PAYLOAD":
        rendered = common.rendered_json(wrapper.get("payload"))
    elif state == "CANONICAL_REJECTED_WORKER_PAYLOAD":
        payload = wrapper.get("payload")
        rendered = common.rendered_json(
            payload.get("rejected_worker_payload")
            if isinstance(payload, dict) else None
        )
    else:
        rendered = None
    expected_digest, expected_length = common.digest_and_length(rendered)
    valid = (
        state in {
            "CANONICAL_WORKER_PAYLOAD",
            "CANONICAL_REJECTED_WORKER_PAYLOAD",
        }
        and digest == expected_digest
        and length == expected_length
        and _sha(digest)
        and _integer(length, positive=True)
        and (
            state != "CANONICAL_REJECTED_WORKER_PAYLOAD"
            or (
                isinstance(wrapper.get("payload"), dict)
                and wrapper["payload"].get("supervisor_generated_failure") is True
            )
        )
    ) or (
        state == "UNPARSEABLE_RETAINED_WORKER_OUTPUT"
        and _sha(digest)
        and _integer(length, positive=True)
        and isinstance(wrapper.get("payload"), dict)
        and wrapper["payload"].get("supervisor_generated_failure") is True
    ) or (
        state == "ABSENT_WORKER_OUTPUT"
        and digest is None and length is None
        and isinstance(wrapper.get("payload"), dict)
        and wrapper["payload"].get("supervisor_generated_failure") is True
    )
    if not valid:
        errors.append(f"aggregate.failure.{role}.{index}.worker_artifact")
    durable = wrapper.get("durable_artifacts")
    if durable is None:
        return
    if not isinstance(durable, dict) or set(durable) != {
        "worker_output", "worker_progress", "fixture"
    }:
        errors.append(f"aggregate.failure.{role}.{index}.durable")
        return
    if any(
        value is not None
        and (not isinstance(value, str) or Path(value).name != value)
        for value in durable.values()
    ):
        errors.append(f"aggregate.failure.{role}.{index}.durable_name")


def _validate_operational(
    value: Any, identity: dict, role: str, index: int, errors: list[str]
) -> None:
    """Recompute a validated complete or terminal partial checkpoint prefix."""

    if not isinstance(value, dict) or set(value) != OPERATIONAL_KEYS:
        errors.append("aggregate.failure.operational.keys")
        return
    rows = value.get("validated_rows")
    row_values = rows if isinstance(rows, list) else []
    emitted_errors = value.get("validation_errors")
    valid_errors = isinstance(emitted_errors, list) and all(
        isinstance(item, str) and item for item in emitted_errors
    )
    identity_role = identity.get("worker_role") if isinstance(identity, dict) else None
    worker_plan = identity.get("worker_plan", {}) if isinstance(identity, dict) else {}
    valid_identity = identity_role == "fixture" or (
        identity_role in ROLES
        and isinstance(worker_plan, dict)
        and isinstance(worker_plan.get("cases"), list)
        and _integer(worker_plan.get("selected_call_coordinate_count"))
    )
    row_errors = (
        progress_schema.validate_rows(rows, identity, require_complete=False)
        if valid_identity
        else ["operational_progress.identity"]
    )
    expected = 1 if identity_role == "fixture" else worker_plan.get(
        "selected_call_coordinate_count"
    )
    terminal = bool(row_values) and isinstance(row_values[-1], dict) and str(
        row_values[-1].get("phase", "")
    ).endswith("_failed")
    successful = len(row_values) - int(terminal)
    state = value.get("artifact_state")
    rendered = common.rendered_jsonl(rows)
    expected_digest, expected_length = common.digest_and_length(rendered)
    artifact_pair = (
        state == "CANONICAL_VALIDATED_PROGRESS_JSONL"
        and not emitted_errors
        and value.get("artifact_sha256") == expected_digest
        and value.get("artifact_byte_length") == expected_length
        and _sha(value.get("artifact_sha256"))
        and _integer(value.get("artifact_byte_length"))
    ) or (
        state == "REJECTED_RETAINED_PROGRESS_JSONL"
        and bool(emitted_errors)
        and row_values == []
        and _sha(value.get("artifact_sha256"))
        and _integer(value.get("artifact_byte_length"))
    ) or (
        state == "ABSENT_PROGRESS_JSONL"
        and value.get("artifact_sha256") is None
        and value.get("artifact_byte_length") is None
    )
    valid = (
        not row_errors
        and valid_errors
        and value.get("status") == (
            "VALIDATED_OPERATIONAL_PROGRESS_ONLY"
            if not emitted_errors else "REJECTED_OPERATIONAL_PROGRESS"
        )
        and _integer(value.get("validated_checkpoint_count"))
        and value.get("validated_checkpoint_count") == len(row_values)
        and _integer(value.get("successful_checkpoint_count"))
        and value.get("successful_checkpoint_count") == successful
        and value.get("terminal_failure_checkpoint") is terminal
        and _integer(value.get("expected_complete_checkpoint_count"), positive=True)
        and value.get("expected_complete_checkpoint_count") == expected
        and value.get("complete_prefix") is (
            not emitted_errors and not terminal and successful == expected
        )
        and artifact_pair
        and value.get("cannot_satisfy_worker_success_schema") is True
    )
    errors.extend(
        f"aggregate.failure.{role}.{index}.{item}" for item in row_errors
    )
    if not valid:
        errors.append("aggregate.failure.operational.contract")


def _validate_supervisor(
    value: Any, role: str, identity: dict, payload: Any, errors: list[str]
) -> None:
    """Validate bounded process/RSS facts retained for a failed campaign."""

    if not isinstance(value, dict) or set(value) != SUPERVISOR_KEYS:
        errors.append(f"aggregate.failure.{role}.supervisor.keys")
        return
    valid = (
        (value.get("returncode") is None or _integer(value.get("returncode")))
        and type(value.get("timed_out")) is bool
        and type(value.get("wall_seconds")) is float
        and _number(value.get("wall_seconds"))
        and value.get("whole_process_group_timeout_enforced") is True
        and value.get("persistent_compilation_cache_disabled") is True
        and isinstance(value.get("stdout_tail"), str)
        and isinstance(value.get("stderr_tail"), str)
    )
    rss = value.get("rss")
    if rss is None:
        valid = valid and value.get("returncode") is None
    elif not isinstance(rss, dict) or set(rss) != RSS_KEYS:
        valid = False
    elif rss.get("enabled") is False:
        valid = valid and common.json_exact(rss, {
            "enabled": False, "sample_interval_seconds": None,
            "samples_bytes": [], "maximum_process_group_rss_bytes": None,
            "poll_failures": [], "explicitly_disabled_for_latency_workers": True,
            "resource_terminated_after_two_over_budget_samples": False,
        })
    else:
        samples = rss.get("samples_bytes")
        valid_samples = isinstance(samples, list) and all(
            _integer(item, positive=True) for item in samples
        )
        maximum = max(samples) if valid_samples and samples else None
        valid_maximum = (
            bool(samples)
            and _integer(rss.get("maximum_process_group_rss_bytes"), positive=True)
        ) or (
            samples == []
            and rss.get("maximum_process_group_rss_bytes") is None
        )
        controls = identity.get("worker_plan_controls", {})
        derived = common.adjacent_over_budget(
            samples, controls.get("memory_budget_bytes")
        )
        failure_rows = (
            payload.get("result", {}).get("failures", [])
            if isinstance(payload, dict) else []
        )
        claimed_resource_failure = any(
            isinstance(item, str) and item.startswith("MemoryBudgetTermination:")
            for item in failure_rows
        )
        valid = valid and (
            role == "memory"
            and rss.get("enabled") is True
            and common.json_exact(
                rss.get("sample_interval_seconds"),
                controls.get("rss_memory_worker_sample_interval_seconds"),
            )
            and valid_samples
            and valid_maximum
            and rss.get("maximum_process_group_rss_bytes") == maximum
            and isinstance(rss.get("poll_failures"), list)
            and all(
                isinstance(item, str) and bool(item)
                for item in rss.get("poll_failures", [])
            )
            and rss.get("explicitly_disabled_for_latency_workers") is False
            and rss.get("resource_terminated_after_two_over_budget_samples")
            is derived
            and (
                not derived
                or (
                    len(samples) >= 2
                    and samples[-2] > controls.get("memory_budget_bytes")
                    and samples[-1] > controls.get("memory_budget_bytes")
                    and _integer(value.get("returncode"))
                    and value.get("returncode") < 0
                    and value.get("timed_out") is False
                    and claimed_resource_failure
                    and isinstance(payload, dict)
                    and payload.get("supervisor_generated_failure") is True
                )
            )
            and (derived or not claimed_resource_failure)
        )
    if not valid:
        errors.append(f"aggregate.failure.{role}.supervisor.contract")


def validate_failure_progress(
    value: Any,
    plan: dict,
    aggregate: dict,
    launcher_source_sha256: str | None,
    worker_validator: Callable[[Any, dict], list[str]],
) -> tuple[dict, list[str]]:
    """Validate one global serialized worker prefix and nested failure evidence."""

    errors: list[str] = []
    if not isinstance(value, dict) or set(value) != set(ROLES):
        return (value if isinstance(value, dict) else {}), [
            "aggregate.failure.worker_roles"
        ]
    failed_seen, partial_role_seen = False, False
    capability_sha256 = None
    paths: list[str] = []
    width = len(plan["workers"])
    for role in ROLES:
        wrappers = value[role]
        if not isinstance(wrappers, list) or len(wrappers) > width:
            errors.append(f"aggregate.failure.{role}.sequence")
            continue
        if partial_role_seen and wrappers:
            errors.append(f"aggregate.failure.{role}.phase_gap")
        for index, wrapper in enumerate(wrappers):
            if not isinstance(wrapper, dict) or set(wrapper) != WRAPPER_KEYS:
                errors.append(f"aggregate.failure.{role}.{index}.keys")
                continue
            identity = wrapper.get("identity")
            _, identity_errors = identity_schema.validate_identity(
                identity,
                role=role,
                index=index,
                plan=plan,
                aggregate=aggregate,
                launcher_source_sha256=launcher_source_sha256,
                capability_sha256=capability_sha256,
            )
            errors.extend(identity_errors)
            if (
                capability_sha256 is None
                and isinstance(identity, dict)
                and _sha(identity.get("capability_sha256"))
            ):
                capability_sha256 = identity["capability_sha256"]
            if isinstance(identity, dict):
                paths.extend(
                    identity[name]
                    for name in (
                        "worker_output_path", "worker_progress_path",
                        "compilation_cache_path",
                    )
                    if isinstance(identity.get(name), str)
                )
            valid_order = not failed_seen and not identity_errors
            if not valid_order:
                errors.append(f"aggregate.failure.{role}.{index}.order")
            payload = wrapper.get("payload")
            errors.extend(
                f"aggregate.failure.{role}.{index}.{item}"
                for item in worker_validator(payload, identity if isinstance(identity, dict) else {})
            )
            failed_seen = failed_seen or (
                isinstance(payload, dict)
                and payload.get("status") == contract.WORKER_FAILED
            )
            _validate_artifacts(wrapper, role, index, errors)
            safe_identity = identity if isinstance(identity, dict) else {}
            _validate_operational(
                wrapper.get("operational_progress"), safe_identity, role, index, errors
            )
            _validate_supervisor(
                wrapper.get("supervisor"), role, safe_identity, payload, errors
            )
        partial_role_seen = partial_role_seen or len(wrappers) < width
    if len(paths) != len(set(paths)):
        errors.append("aggregate.failure.identity.paths_not_unique")
    return value, errors


def validate_failure_top(
    value: dict,
    plan: dict,
    artifact_path: Path | None,
    provenance_validator: Callable[[Any, list[str], str], dict],
) -> tuple[str | None, list[str]]:
    """Validate exact invalid-evidence labels, paths, variant, and provenance."""

    errors: list[str] = []
    progress = value.get("worker_progress")
    progress = progress if isinstance(progress, dict) else {}
    counts = [len(progress.get(role, [])) for role in ROLES]
    width = len(plan.get("workers", []))
    failed_worker = any(
        isinstance(wrapper, dict)
        and isinstance(wrapper.get("payload"), dict)
        and wrapper["payload"].get("status") == contract.WORKER_FAILED
        for role in ROLES
        for wrapper in progress.get(role, [])
    )
    expected_variant = (
        "LAUNCHER_FAILURE_BEFORE_WORKER_RETURN"
        if sum(counts) == 0
        else "INCOMPLETE_CAMPAIGN_WITH_WORKER_PREFIX"
        if failed_worker or counts != [width] * len(ROLES)
        else "LAUNCHER_FAILURE_AFTER_COMPLETE_WORKER_RETURNS"
    )
    attempt = value.get("attempt_id")
    artifact_directory = value.get("artifact_directory")
    root = Path(artifact_directory) if isinstance(artifact_directory, str) else Path()
    expected_progress = (
        artifact_path.with_name(f"{artifact_path.stem}.progress.json")
        if artifact_path is not None else None
    )
    failures = value.get("failures")
    labels_valid = (
        isinstance(attempt, str) and bool(attempt)
        and isinstance(artifact_directory, str) and root.is_absolute()
        and root.name.startswith(f"hsm-parallel-v2-{attempt}-")
        and value.get("failure_variant") == expected_variant
        and value.get("complete_valid_evidence") is False
        and value.get("independent_review_pending") is False
        and value.get("negative_gate_results_are_complete_evidence") is False
        and value.get("launcher_source_provenance_unchanged") is False
        and value.get("observations") is None and value.get("gates") is None
        and isinstance(failures, list) and bool(failures)
        and all(isinstance(item, str) and bool(item) for item in failures)
        and isinstance(value.get("progress_artifact"), str)
        and Path(value["progress_artifact"]).is_absolute()
        and (
            expected_progress is None
            or Path(value["progress_artifact"]) == expected_progress
        )
        and value.get("launcher_provenance_after") is None
    )
    if not labels_valid:
        errors.append("aggregate.failure.top_contract")
    before_value = value.get("launcher_provenance_before")
    if before_value is None:
        if sum(counts) != 0:
            errors.append("aggregate.failure.launcher_provenance_absent")
        return None, errors
    before = provenance_validator(
        before_value, errors, "aggregate.failure.provenance_before"
    )
    return before.get("manifest_sha256"), errors
