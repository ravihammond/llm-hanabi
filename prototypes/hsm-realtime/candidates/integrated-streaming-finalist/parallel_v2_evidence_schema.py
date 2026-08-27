"""Import-light total validators for parallel-v2 evidence artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_schema_archive as archive_schema
import parallel_v2_evidence_schema_binding as binding_schema
import parallel_v2_evidence_schema_common as common
import parallel_v2_evidence_schema_environment as environment_schema
import parallel_v2_evidence_schema_failure as failure_schema
import parallel_v2_evidence_schema_fixture as fixture_schema
import parallel_v2_evidence_schema_identity as identity_schema
import parallel_v2_evidence_schema_progress as progress_schema
import parallel_v2_evidence_schema_runtime as runtime_schema
import parallel_v2_evidence_statistics as statistics


WORKER_TOP_KEYS = {
    "schema_version",
    "candidate",
    "status",
    "worker_role",
    "identity",
    "result",
    "source_provenance_before",
    "source_provenance_after",
    "source_provenance_unchanged",
    "runtime_environment",
    "worker_lifetime_ru_maxrss_native_units",
}
IDENTITY_KEYS = identity_schema.IDENTITY_KEYS
AGGREGATE_KEYS = {
    "schema_version",
    "candidate",
    "status",
    "attempt_id",
    "campaign",
    "plan",
    "plan_sha256",
    "artifact_directory",
    "progress_artifact",
    "raw_artifact_archive",
    "raw_artifact_archive_sha256",
    "raw_artifact_archive_byte_length",
    "raw_artifact_manifest",
    "raw_artifact_manifest_sha256",
    "worker_progress",
    "launcher_provenance_before",
    "launcher_provenance_after",
    "launcher_source_provenance_unchanged",
    "observations",
    "gates",
    "complete_valid_evidence",
    "independent_review_pending",
    "negative_gate_results_are_complete_evidence",
    "failure_variant",
    "failures",
}


def _mapping(value: Any) -> dict[str, Any]:
    """Return a mapping or an empty sentinel for total validation."""

    return value if isinstance(value, dict) else {}


def _sequence(value: Any) -> list[Any]:
    """Return a JSON array or an empty sentinel for total validation."""

    return value if isinstance(value, list) else []


def _integer(value: Any, *, positive: bool = False) -> bool:
    """Reject bool-as-int and optionally require strict positivity."""

    return common.exact_integer(value, positive=positive)


def _number(value: Any, *, nonnegative: bool = False) -> bool:
    """Require one finite JSON number while rejecting Booleans."""

    return common.finite_number(value, nonnegative=nonnegative)


def _sha(value: Any) -> bool:
    """Recognize one lowercase SHA-256 hex digest."""

    return common.sha256_digest(value)


def _exact_keys(
    errors: list[str], path: str, value: Any, expected: set[str]
) -> dict[str, Any]:
    """Require exactly one mapping field set and report a stable path."""

    if not isinstance(value, dict):
        errors.append(f"{path}.mapping")
        return {}
    if set(value) != expected:
        errors.append(f"{path}.exact_keys")
    return value


def _validate_plan(value: Any, errors: list[str], path: str = "plan") -> dict:
    """Require byte-domain equality to the generated immutable catalogue."""

    plan = _mapping(value)
    campaign = plan.get("campaign")
    if campaign not in contract.CAMPAIGNS:
        errors.append(f"{path}.campaign")
        return plan
    if not common.json_exact(plan, contract.campaign_plan(campaign)):
        errors.append(f"{path}.exact_catalogue")
    return plan


def _validate_manifest(value: Any, errors: list[str], path: str) -> None:
    """Recompute one source manifest digest and every file-row type."""

    manifest = _mapping(value)
    expected = {
        "files",
        "file_count",
        "git_commit",
        "git_branch",
        "manifested_source_status",
        "manifest_sha256",
    }
    _exact_keys(errors, path, manifest, expected)
    files = _mapping(manifest.get("files"))
    if (
        not files
        or not _integer(manifest.get("file_count"), positive=True)
        or manifest.get("file_count") != len(files)
    ):
        errors.append(f"{path}.file_count")
    for name, row_value in files.items():
        row = _mapping(row_value)
        if not isinstance(name, str) or set(row) != {"sha256", "byte_length"}:
            errors.append(f"{path}.files.row")
            continue
        if not _sha(row.get("sha256")) or not _integer(
            row.get("byte_length"), positive=True
        ):
            errors.append(f"{path}.files.value")
    digest_value = dict(manifest)
    observed = digest_value.pop("manifest_sha256", None)
    if observed != contract.canonical_sha256(digest_value):
        errors.append(f"{path}.manifest_sha256")
    if not all(
        isinstance(manifest.get(name), str)
        for name in ("git_commit", "git_branch", "manifested_source_status")
    ):
        errors.append(f"{path}.repository_identity")


def _validate_provenance(value: Any, errors: list[str], path: str) -> dict:
    """Validate import-light provenance without importing a runtime package."""

    expected = {
        "source_manifest",
        "manifest_sha256",
        "argv",
        "cwd",
        "python_executable",
        "python_version",
        "dependency_versions",
        "relevant_environment",
        "host",
    }
    row = _exact_keys(errors, path, value, expected)
    _validate_manifest(row.get("source_manifest"), errors, f"{path}.source_manifest")
    manifest = _mapping(row.get("source_manifest"))
    if row.get("manifest_sha256") != manifest.get("manifest_sha256"):
        errors.append(f"{path}.manifest_binding")
    if (
        not isinstance(row.get("argv"), list)
        or not row.get("argv")
        or not all(isinstance(item, str) for item in row.get("argv", []))
        or not isinstance(row.get("cwd"), str)
        or not isinstance(row.get("python_executable"), str)
        or not isinstance(row.get("python_version"), str)
        or not isinstance(row.get("dependency_versions"), dict)
        or not isinstance(row.get("relevant_environment"), dict)
        or not isinstance(row.get("host"), dict)
    ):
        errors.append(f"{path}.process_identity")
    dependencies = row.get("dependency_versions")
    environment = row.get("relevant_environment")
    if not (
        isinstance(dependencies, dict)
        and set(dependencies) == {"jax", "jaxlib", "jaxmarl", "numpy"}
        and all(
            value is None or isinstance(value, str)
            for value in dependencies.values()
        )
        and isinstance(environment, dict)
        and set(environment) == {
            "JAX_PLATFORM_NAME", "JAX_PLATFORMS", "JAX_ENABLE_X64",
            "XLA_FLAGS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        }
        and all(
            value is None or isinstance(value, str)
            for value in environment.values()
        )
    ):
        errors.append(f"{path}.dependencies_or_environment")
    errors.extend(
        f"{path}.{item}"
        for item in environment_schema.validate_host_context(row.get("host"))
    )
    return row


def _validate_identity(value: Any, expected: dict, errors: list[str]) -> dict:
    """Require the worker to echo the entire supervisor-owned identity."""

    identity = _exact_keys(errors, "worker.identity", value, IDENTITY_KEYS)
    if not common.json_exact(identity, expected):
        errors.append("worker.identity.exact_supervisor_binding")
    if not _sha(identity.get("capability_sha256")):
        errors.append("worker.identity.capability_sha256")
    return identity


def _validate_fixture_result(result: dict, identity: dict, errors: list[str]) -> None:
    """Validate numeric-only fixture publication and authority certificates."""

    errors.extend(fixture_schema.validate_fixture_result(result, identity))


def _validate_compilation(value: Any, errors: list[str], path: str) -> None:
    """Require exactly one candidate lower/compile and finite diagnostics."""

    row = _mapping(value)
    required = {
        "candidate_lower_count",
        "candidate_compile_count",
        "lower_seconds",
        "compile_seconds",
        "memory_analysis",
    }
    _exact_keys(errors, path, row, required)
    if (
        not _integer(row.get("candidate_lower_count"))
        or row.get("candidate_lower_count") != 1
        or not _integer(row.get("candidate_compile_count"))
        or row.get("candidate_compile_count") != 1
        or type(row.get("lower_seconds")) is not float
        or not _number(row.get("lower_seconds"), nonnegative=True)
        or type(row.get("compile_seconds")) is not float
        or not _number(row.get("compile_seconds"), nonnegative=True)
    ):
        errors.append(f"{path}.counts_or_time")


def _validate_measurement(
    row: Any,
    case: dict,
    position: int,
    controls: dict,
    coordinate: dict,
    errors: list[str],
    index: int,
) -> None:
    """Recompute one primary timing row from raw integer durations."""

    keys = {
        "case_id",
        "rollout_position",
        "active_lane_count",
        "distinct_authority_game_count",
        "synthetic_peer_count",
        "authority_coordinates",
        "selected_action_ids",
        "active_mask",
        "outer_width",
        "semantic_width",
        "warmup_duration_ns",
        "sample_duration_ns",
        "summary",
        "whole_batch_makespan_was_not_divided_by_width",
    }
    value = _exact_keys(errors, f"timing.measurement.{index}", row, keys)
    expected_counts = statistics.peer_counts(case, position)
    warmups = _sequence(value.get("warmup_duration_ns"))
    samples = _sequence(value.get("sample_duration_ns"))
    valid_durations = all(_integer(item, positive=True) for item in warmups + samples)
    valid = (
        value.get("case_id") == case["case_id"]
        and _integer(value.get("rollout_position"))
        and value.get("rollout_position") == position
        and all(
            _integer(value.get(name)) and value.get(name) == count
            for name, count in expected_counts.items()
        )
        and _integer(value.get("outer_width"))
        and value.get("outer_width") == coordinate["outer_width"]
        and _integer(value.get("semantic_width"))
        and value.get("semantic_width") == coordinate["semantic_width"]
        and isinstance(value.get("authority_coordinates"), list)
        and len(value.get("authority_coordinates"))
        == expected_counts["active_lane_count"]
        and isinstance(value.get("selected_action_ids"), list)
        and len(value.get("selected_action_ids")) == coordinate["outer_width"]
        and all(
            _integer(action) and 0 <= action < 48
            for action in value.get("selected_action_ids")
        )
        and common.json_exact(
            value.get("active_mask"),
            [
                lane in statistics.active_lane_ids(case, position)
                for lane in range(coordinate["outer_width"])
            ],
        )
        and len(warmups) == controls["warmups"]
        and len(samples) == controls["repetitions"]
        and valid_durations
        and value.get("whole_batch_makespan_was_not_divided_by_width") is True
    )
    if not valid:
        errors.append(f"timing.measurement.{index}.contract")
        return
    if not common.json_exact(
        value.get("summary"),
        statistics.sample_summary(samples, controls["deadline_seconds"]),
    ):
        errors.append(f"timing.measurement.{index}.summary")


def _validate_timing_result(result: dict, identity: dict, errors: list[str]) -> None:
    """Validate complete raw timing rows and two-call deterministic evidence."""

    keys = {
        "status",
        "worker_role",
        "compilation",
        "first_postcompile",
        "measurements",
        "excluded_output_validations",
        "selected_call_coordinate_count",
        "candidate_timing_boundary",
        "project_selected_rollout_timing_claim",
        "host_transfer_or_device_get_inside_timer",
        "outputs_dropped_between_samples",
        "rss_polling_during_timing",
        "failures",
    }
    _exact_keys(errors, "timing.result", result, keys)
    _validate_compilation(result.get("compilation"), errors, "timing.compilation")
    expected = statistics.case_rows(identity["worker_plan"])
    rows = _sequence(result.get("measurements"))
    validations = _sequence(result.get("excluded_output_validations"))
    if len(rows) != len(expected) or len(validations) != len(expected):
        errors.append("timing.coordinate_count")
        return
    controls = identity["worker_plan_controls"]
    coordinate = identity["worker_plan"]["coordinate"]
    for index, ((case, position), row) in enumerate(zip(expected, rows, strict=True)):
        _validate_measurement(row, case, position, controls, coordinate, errors, index)
        validation = _mapping(validations[index])
        digest = validation.get("validation_output_sha256")
        valid_validation = (
            validation.get("case_id") == case["case_id"]
            and _integer(validation.get("rollout_position"))
            and validation.get("rollout_position") == position
            and validation.get("matches") is True
            and validation.get("deterministic_output_digest_exact") is True
            and _sha(digest)
            and _mapping(validation.get("first")).get("output_sha256") == digest
            and _mapping(validation.get("second")).get("output_sha256") == digest
        )
        if not valid_validation:
            errors.append(f"timing.validation.{index}")
    first = _mapping(result.get("first_postcompile"))
    if (
        not _integer(first.get("duration_ns"), positive=True)
        or first.get("excluded_from_warmup_and_samples") is not True
    ):
        errors.append("timing.first_postcompile")
    if (
        not _integer(result.get("selected_call_coordinate_count"))
        or result.get("selected_call_coordinate_count") != len(expected)
        or result.get("candidate_timing_boundary")
        != "synchronized selected-action whole-call makespan"
        or result.get("project_selected_rollout_timing_claim") is not False
        or result.get("host_transfer_or_device_get_inside_timer") is not False
        or result.get("outputs_dropped_between_samples") is not True
        or result.get("rss_polling_during_timing") is not False
    ):
        errors.append("timing.labels")


def _validate_probe(row: Any, case: dict, position: int, controls: dict, errors, index):
    """Recompute raw AB/BA pair ratios and median for one Adapter probe."""

    value = _mapping(row)
    expected_counts = statistics.peer_counts(case, position)
    if (
        value.get("case_id") != case["case_id"]
        or value.get("rollout_position") != position
        or any(
            not _integer(value.get(name)) or value.get(name) != count
            for name, count in expected_counts.items()
        )
        or _mapping(value.get("adapter_parity")).get("matches") is not True
        or value.get("source_serial_adapter_skipped_inactive_lanes") is not True
        or value.get("host_loop_baseline_used_for_gate") is not False
        or value.get("baseline_was_parity_checked_before_probe") is not True
        or value.get("ab_ba_ordering_used") is not True
    ):
        errors.append(f"audit.probe.{index}.contract")
    pairs = _sequence(value.get("rows"))
    if len(pairs) != controls["probe_pairs"]:
        errors.append(f"audit.probe.{index}.pair_count")
        return
    speedups = []
    for repetition, pair in enumerate(pairs):
        batch = pair.get("batch_duration_ns")
        serial = pair.get("source_serial_adapter_duration_ns")
        order = "batch_then_adapter" if repetition % 2 == 0 else "adapter_then_batch"
        if (
            not _integer(pair.get("repetition"))
            or pair.get("repetition") != repetition
            or pair.get("order") != order
            or not _integer(batch, positive=True)
            or not _integer(serial, positive=True)
            or type(pair.get("speedup")) is not float
            or not _number(pair.get("speedup"), nonnegative=True)
            or pair.get("speedup") != serial / batch
        ):
            errors.append(f"audit.probe.{index}.pair.{repetition}")
            continue
        speedups.append(serial / batch)
    if speedups and not common.json_exact(
        value.get("median_speedup"), statistics.percentile(speedups, 0.5)
    ):
        errors.append(f"audit.probe.{index}.median")


def _validate_audit_result(result: dict, identity: dict, errors: list[str]) -> None:
    """Validate per-coordinate parity and every fixed Adapter probe."""

    keys = {
        "status",
        "worker_role",
        "excluded_candidate_compilation",
        "source_serial_adapter_compilation",
        "parity_rows",
        "paired_useful_concurrency_probes",
        "parity_coordinate_count",
        "every_turn_every_scalar_field_and_state_leaf_required",
        "comparators_started_only_after_all_timing_workers",
        "paired_timing_boundary",
        "project_selected_rollout_timing_claim",
        "failures",
    }
    _exact_keys(errors, "audit.result", result, keys)
    expected = statistics.case_rows(identity["worker_plan"])
    parity = _sequence(result.get("parity_rows"))
    if len(parity) != len(expected):
        errors.append("audit.parity_count")
    for index, ((case, position), row) in enumerate(zip(expected, parity)):
        counts = statistics.peer_counts(case, position)
        valid = (
            row.get("case_id") == case["case_id"]
            and row.get("rollout_position") == position
            and all(
                _integer(row.get(name)) and row.get(name) == count
                for name, count in counts.items()
            )
            and row.get("matches") is True
            and _mapping(row.get("scalar")).get("matches") is True
            and _mapping(row.get("schedule")).get("matches") is True
            and row.get("candidate_scalar_next_state_exact") is True
            and _sha(row.get("audit_candidate_output_sha256"))
        )
        if not valid:
            errors.append(f"audit.parity.{index}")
    expected_probes = [
        (case, position)
        for case in identity["worker_plan"]["cases"]
        for position in sorted(statistics.probe_positions(case))
    ]
    probes = _sequence(result.get("paired_useful_concurrency_probes"))
    if len(probes) != len(expected_probes):
        errors.append("audit.probe_count")
    for index, ((case, position), row) in enumerate(zip(expected_probes, probes)):
        _validate_probe(row, case, position, identity["worker_plan_controls"], errors, index)
    adapter = _mapping(result.get("source_serial_adapter_compilation"))
    if (
        not _integer(adapter.get("adapter_lower_count"))
        or adapter.get("adapter_lower_count") != 1
        or not _integer(adapter.get("adapter_compile_count"))
        or adapter.get("adapter_compile_count") != 1
        or adapter.get("one_synchronized_dispatch_per_probe_sample") is not True
        or not _integer(result.get("parity_coordinate_count"))
        or result.get("parity_coordinate_count") != len(expected)
        or result.get("paired_timing_boundary")
        != "synchronized selected-action whole-call makespan"
        or result.get("project_selected_rollout_timing_claim") is not False
    ):
        errors.append("audit.adapter_compilation")


def _validate_memory_result(result: dict, identity: dict, errors: list[str]) -> None:
    """Validate complete memory-only coordinate exercise."""

    keys = {
        "status",
        "worker_role",
        "memory_only_candidate_compilation",
        "exercised_coordinate_count",
        "worker_lifetime_ru_maxrss_native_units",
        "qualification_latency_samples_recorded",
        "supervisor_rss_polling_required",
        "failures",
    }
    _exact_keys(errors, "memory.result", result, keys)
    if (
        not _integer(result.get("exercised_coordinate_count"))
        or result.get("exercised_coordinate_count")
        != identity["worker_plan"]["selected_call_coordinate_count"]
        or result.get("qualification_latency_samples_recorded") is not False
        or result.get("supervisor_rss_polling_required") is not True
    ):
        errors.append("memory.result.contract")


def _validate_failure_worker(payload: dict, identity: dict, errors: list[str]) -> None:
    """Validate a typed worker/supervisor failure without promoting its result."""

    extras = set(payload) - WORKER_TOP_KEYS
    allowed = {
        "traceback_tail", "supervisor_generated_failure",
        "rejected_worker_payload", "worker_schema_errors",
    }
    result = _mapping(payload.get("result"))
    valid = (
        WORKER_TOP_KEYS.issubset(payload)
        and extras.issubset(allowed)
        and _integer(payload.get("schema_version"))
        and payload.get("schema_version") == contract.SCHEMA_VERSION
        and payload.get("candidate") == contract.CANDIDATE_ID
        and payload.get("status") == contract.WORKER_FAILED
        and payload.get("worker_role") == identity.get("worker_role")
        and common.json_exact(payload.get("identity"), identity)
        and result.get("status") == contract.WORKER_FAILED
        and result.get("worker_role") == identity.get("worker_role")
        and isinstance(result.get("failures"), list)
        and bool(result.get("failures"))
        and all(isinstance(item, str) and item for item in result.get("failures", []))
        and payload.get("source_provenance_unchanged") is False
    )
    if not valid:
        errors.append("worker.failure.contract")


def validate_worker_payload(payload: Any, identity: dict) -> list[str]:
    """Return total schema errors for one arbitrary hidden-worker payload."""

    errors: list[str] = []
    try:
        if not isinstance(payload, dict):
            return ["worker.root_object"]
        if payload.get("status") == contract.WORKER_FAILED:
            _validate_failure_worker(payload, identity, errors)
            return errors
        _exact_keys(errors, "worker", payload, WORKER_TOP_KEYS)
        _validate_identity(payload.get("identity"), identity, errors)
        valid_header = (
            _integer(payload.get("schema_version"))
            and payload.get("schema_version") == contract.SCHEMA_VERSION
            and payload.get("candidate") == contract.CANDIDATE_ID
            and payload.get("status") == contract.WORKER_COMPLETE
            and payload.get("worker_role") == identity["worker_role"]
            and payload.get("source_provenance_unchanged") is True
        )
        if not valid_header:
            errors.append("worker.header")
        before = _validate_provenance(
            payload.get("source_provenance_before"), errors, "worker.provenance_before"
        )
        after = _validate_provenance(
            payload.get("source_provenance_after"), errors, "worker.provenance_after"
        )
        if (
            not common.json_exact(before, after)
            or before.get("manifest_sha256") != identity["source_manifest_sha256"]
        ):
            errors.append("worker.provenance_exact")
        errors.extend(
            environment_schema.validate_runtime_environment(
                payload.get("runtime_environment"), before
            )
        )
        if not _integer(
            payload.get("worker_lifetime_ru_maxrss_native_units"), positive=True
        ):
            errors.append("worker.ru_maxrss")
        result = _mapping(payload.get("result"))
        role = identity["worker_role"]
        if (
            result.get("status") != contract.WORKER_COMPLETE
            or not common.json_exact(result.get("failures"), [])
        ):
            errors.append("worker.result_status")
        if role == "fixture":
            _validate_fixture_result(result, identity, errors)
        elif role == "timing":
            _validate_timing_result(result, identity, errors)
        elif role == "audit":
            _validate_audit_result(result, identity, errors)
        elif role == "memory":
            _validate_memory_result(result, identity, errors)
        else:
            errors.append("worker.role")
        if role in ("timing", "audit", "memory"):
            errors.extend(runtime_schema.validate_role_result(result, identity))
        if role == "memory" and result.get(
            "worker_lifetime_ru_maxrss_native_units"
        ) != payload.get("worker_lifetime_ru_maxrss_native_units"):
            errors.append("memory.ru_maxrss_binding")
        return errors
    except Exception as error:
        return [*errors, f"worker.validator_exception.{type(error).__name__}"]


def validate_operational_progress(path: Path, identity: dict) -> tuple[list, list[str]]:
    """Validate append-only partial metadata that can never satisfy success."""

    return progress_schema.read_validated(path, identity)


def _validate_wrapper(row: Any, role: str, index: int, errors: list[str]) -> dict:
    """Validate one supervisor wrapper and its nested worker payload."""

    value = _mapping(row)
    keys = {
        "identity",
        "payload",
        "worker_artifact_state",
        "worker_artifact_sha256",
        "worker_artifact_byte_length",
        "operational_progress",
        "durable_artifacts",
        "supervisor",
    }
    if set(value) != keys:
        errors.append(f"aggregate.{role}.{index}.keys")
    identity = _mapping(value.get("identity"))
    if identity.get("worker_role") != role:
        errors.append(f"aggregate.{role}.{index}.role")
    errors.extend(
        f"aggregate.{role}.{index}.{item}"
        for item in validate_worker_payload(value.get("payload"), identity)
    )
    rendered = common.rendered_json(value.get("payload"))
    expected_sha, expected_length = common.digest_and_length(rendered)
    if (
        value.get("worker_artifact_state") != "CANONICAL_WORKER_PAYLOAD"
        or not _sha(value.get("worker_artifact_sha256"))
        or not _integer(value.get("worker_artifact_byte_length"), positive=True)
        or value.get("worker_artifact_sha256") != expected_sha
        or value.get("worker_artifact_byte_length") != expected_length
    ):
        errors.append(f"aggregate.{role}.{index}.artifact_sha")
    _validate_operational_wrapper(value.get("operational_progress"), role, identity, errors)
    _validate_supervisor(value.get("supervisor"), role, identity, errors)
    return value


def _validate_operational_wrapper(value: Any, role: str, identity: dict, errors) -> None:
    """Require a complete authenticated operational prefix for success."""

    keys = {
        "status", "validated_rows", "validation_errors", "validated_checkpoint_count",
        "successful_checkpoint_count", "terminal_failure_checkpoint",
        "expected_complete_checkpoint_count", "complete_prefix", "artifact_sha256",
        "artifact_byte_length", "artifact_state",
        "cannot_satisfy_worker_success_schema",
    }
    row = _exact_keys(errors, f"aggregate.{role}.operational", value, keys)
    rows = row.get("validated_rows")
    expected = 1 if role == "fixture" else identity["worker_plan"][
        "selected_call_coordinate_count"
    ]
    valid = (
        row.get("status") == "VALIDATED_OPERATIONAL_PROGRESS_ONLY"
        and isinstance(rows, list)
        and len(rows) == expected
        and common.json_exact(row.get("validation_errors"), [])
        and _integer(row.get("validated_checkpoint_count"), positive=True)
        and row.get("validated_checkpoint_count") == expected
        and _integer(row.get("successful_checkpoint_count"), positive=True)
        and row.get("successful_checkpoint_count") == expected
        and row.get("terminal_failure_checkpoint") is False
        and _integer(row.get("expected_complete_checkpoint_count"), positive=True)
        and row.get("expected_complete_checkpoint_count") == expected
        and row.get("complete_prefix") is True
        and row.get("artifact_state") == "CANONICAL_VALIDATED_PROGRESS_JSONL"
        and _sha(row.get("artifact_sha256"))
        and _integer(row.get("artifact_byte_length"), positive=True)
        and row.get("cannot_satisfy_worker_success_schema") is True
    )
    rendered = common.rendered_jsonl(rows)
    expected_sha, expected_length = common.digest_and_length(rendered)
    valid = valid and (
        row.get("artifact_sha256") == expected_sha
        and row.get("artifact_byte_length") == expected_length
    )
    if not valid:
        errors.append(f"aggregate.{role}.operational.contract")
    errors.extend(
        f"aggregate.{role}.{item}"
        for item in progress_schema.validate_rows(
            rows, identity, require_complete=True
        )
    )


def _validate_supervisor(value: Any, role: str, identity: dict, errors) -> None:
    """Validate role-specific process and RSS supervision evidence."""

    keys = {
        "returncode", "timed_out", "wall_seconds",
        "whole_process_group_timeout_enforced", "persistent_compilation_cache_disabled",
        "rss", "stdout_tail", "stderr_tail",
    }
    row = _exact_keys(errors, f"aggregate.{role}.supervisor", value, keys)
    valid = (
        _integer(row.get("returncode"))
        and row.get("returncode") == 0
        and row.get("timed_out") is False
        and type(row.get("wall_seconds")) is float
        and _number(row.get("wall_seconds"), nonnegative=True)
        and row.get("whole_process_group_timeout_enforced") is True
        and row.get("persistent_compilation_cache_disabled") is True
        and isinstance(row.get("stdout_tail"), str)
        and isinstance(row.get("stderr_tail"), str)
    )
    rss_keys = {
        "enabled", "sample_interval_seconds", "samples_bytes",
        "maximum_process_group_rss_bytes", "poll_failures",
        "explicitly_disabled_for_latency_workers",
        "resource_terminated_after_two_over_budget_samples",
    }
    rss = _exact_keys(errors, f"aggregate.{role}.supervisor.rss", row.get("rss"), rss_keys)
    samples = rss.get("samples_bytes")
    if role == "memory":
        derived_termination = common.adjacent_over_budget(
            samples, identity["worker_plan_controls"]["memory_budget_bytes"]
        )
        valid_rss = (
            rss.get("enabled") is True
            and common.json_exact(
                rss.get("sample_interval_seconds"),
                identity["worker_plan_controls"][
                    "rss_memory_worker_sample_interval_seconds"
                ],
            )
            and isinstance(samples, list)
            and bool(samples)
            and all(_integer(item, positive=True) for item in samples)
            and _integer(rss.get("maximum_process_group_rss_bytes"), positive=True)
            and rss.get("maximum_process_group_rss_bytes") == max(samples)
            and common.json_exact(rss.get("poll_failures"), [])
            and rss.get("explicitly_disabled_for_latency_workers") is False
            and rss.get("resource_terminated_after_two_over_budget_samples") is False
            and derived_termination is False
        )
    else:
        valid_rss = common.json_exact(
            rss,
            {
                "enabled": False, "sample_interval_seconds": None,
                "samples_bytes": [], "maximum_process_group_rss_bytes": None,
                "poll_failures": [],
                "explicitly_disabled_for_latency_workers": True,
                "resource_terminated_after_two_over_budget_samples": False,
            },
        )
    if not valid or not valid_rss:
        errors.append(f"aggregate.{role}.supervisor.contract")


def _expected_gates(observations: dict, reference: bool, qualification: bool) -> dict:
    """Derive component gates while preserving all workflow non-claims."""

    component = (
        observations["all_observed_calls_below_one_second"]
        and observations["useful_concurrency_exact_gate"]
        and observations["all_memory_workers_sampled_without_poll_failure"]
        and observations["all_memory_workers_within_12_gib"]
        and reference
    )
    return {
        "reference_hardware_exact": reference if qualification else False,
        "observed_sub_second_component_calls": observations[
            "all_observed_calls_below_one_second"
        ] if qualification else False,
        "observed_preferred_half_second_component_calls": observations[
            "all_observed_calls_below_half_second"
        ] if qualification else False,
        "useful_concurrency_observed": observations[
            "useful_concurrency_exact_gate"
        ] if qualification else False,
        "runtime_memory_within_budget": observations[
            "all_memory_workers_within_12_gib"
        ] if qualification else False,
        "component_qualification_passed_pending_review": (
            component if qualification else False
        ),
        "compiled_common_caller_qualified": False,
        "project_selected_rollout_timing_qualified": False,
        "finite_latency_guarantee": False,
    }


def _validate_success(
    payload: dict,
    plan: dict,
    errors: list[str],
    verify_files: bool,
    artifact_path: Path | None,
) -> None:
    """Validate a complete screen or component-qualification artifact."""

    progress = _mapping(payload.get("worker_progress"))
    if set(progress) != {"fixture", "timing", "audit", "memory"}:
        errors.append("aggregate.worker_roles")
        return
    expected_progress = (
        artifact_path.with_name(f"{artifact_path.stem}.progress.json")
        if artifact_path is not None else None
    )
    if (
        not isinstance(payload.get("attempt_id"), str)
        or not payload.get("attempt_id")
        or not isinstance(payload.get("artifact_directory"), str)
        or not Path(payload["artifact_directory"]).is_absolute()
        or not isinstance(payload.get("progress_artifact"), str)
        or not Path(payload["progress_artifact"]).is_absolute()
        or (
            expected_progress is not None
            and Path(payload["progress_artifact"]) != expected_progress
        )
    ):
        errors.append("aggregate.success_paths")
    before = _validate_provenance(
        payload.get("launcher_provenance_before"), errors,
        "aggregate.provenance_before",
    )
    after = _validate_provenance(
        payload.get("launcher_provenance_after"), errors,
        "aggregate.provenance_after",
    )
    if (
        not common.json_exact(before, after)
        or payload.get("launcher_source_provenance_unchanged") is not True
    ):
        errors.append("aggregate.provenance_unchanged")
    errors.extend(
        identity_schema.validate_progress_identities(
            progress, plan, payload, before.get("manifest_sha256")
        )
    )
    for role in identity_schema.ROLES:
        rows = _sequence(progress.get(role))
        for index, row in enumerate(rows):
            _validate_wrapper(row, role, index, errors)
    errors.extend(identity_schema.validate_progress_totals(progress, plan))
    binding_schema.bind_fixture_coordinates(progress, errors)
    binding_schema.bind_timing_audit_digests(progress, errors)
    observations = statistics.aggregate_observations(progress)
    if not common.json_exact(payload.get("observations"), observations):
        errors.append("aggregate.observations")
    if (
        not _integer(observations.get("sample_count"))
        or observations.get("sample_count") != plan["measured_call_count"]
    ):
        errors.append("aggregate.measured_sample_count")
    reference = environment_schema.reference_host(progress, before)
    qualification = payload["campaign"] == "qualification"
    gates = _expected_gates(observations, reference, qualification)
    if not common.json_exact(payload.get("gates"), gates):
        errors.append("aggregate.gates")
    expected_status = (
        contract.QUALIFICATION_COMPLETE if qualification else contract.SCREEN_COMPLETE
    )
    if (
        payload.get("status") != expected_status
        or payload.get("complete_valid_evidence") is not True
        or payload.get("independent_review_pending") is not True
        or payload.get("negative_gate_results_are_complete_evidence") is not True
        or payload.get("failure_variant") is not None
        or not common.json_exact(payload.get("failures"), [])
    ):
        errors.append("aggregate.success_labels")
    errors.extend(
        archive_schema.validate_archive(
            payload, progress, verify_files, artifact_path=artifact_path
        )
    )


def _validate_failure_progress(
    value: Any,
    plan: dict,
    aggregate: dict,
    launcher_source_sha256: str | None,
    errors: list[str],
) -> dict:
    """Validate ordered completed workers and one optional terminal failure wrapper."""

    progress, nested = failure_schema.validate_failure_progress(
        value, plan, aggregate, launcher_source_sha256, validate_worker_payload
    )
    errors.extend(nested)
    return progress


def validate_aggregate_payload(
    payload: Any,
    verify_files: bool = False,
    artifact_path: Path | None = None,
) -> list[str]:
    """Return total import-light errors for any final aggregate JSON value."""

    errors: list[str] = []
    try:
        row = _exact_keys(errors, "aggregate", payload, AGGREGATE_KEYS)
        if (
            not _integer(row.get("schema_version"))
            or row.get("schema_version") != contract.SCHEMA_VERSION
            or row.get("candidate") != contract.CANDIDATE_ID
        ):
            errors.append("aggregate.header")
        plan = _validate_plan(row.get("plan"), errors)
        if (
            row.get("campaign") != plan.get("campaign")
            or row.get("plan_sha256") != plan.get("plan_sha256")
        ):
            errors.append("aggregate.plan_binding")
        if row.get("status") == contract.FAILED:
            source_sha, top_errors = failure_schema.validate_failure_top(
                row, plan, artifact_path, _validate_provenance
            )
            errors.extend(top_errors)
            progress = _validate_failure_progress(
                row.get("worker_progress"), plan, row, source_sha, errors
            )
            errors.extend(
                archive_schema.validate_optional_failure_archive(
                    row, progress, verify_files, artifact_path=artifact_path
                )
            )
            return errors
        _validate_success(row, plan, errors, verify_files, artifact_path)
        return errors
    except Exception as error:
        return [*errors, f"aggregate.validator_exception.{type(error).__name__}"]
