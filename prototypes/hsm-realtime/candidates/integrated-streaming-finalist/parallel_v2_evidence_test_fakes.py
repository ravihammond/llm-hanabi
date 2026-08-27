"""Import-light source-shaped fakes for parallel-v2 evidence mutation tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_schema_common as common
import parallel_v2_evidence_schema_runtime as runtime_schema
import parallel_v2_evidence_statistics as statistics


SHA = "a" * 64
OTHER_SHA = "b" * 64


def certificate(boundary: int, action: int, actor: int) -> dict[str, Any]:
    """Return one exact singleton authority-mask certificate."""

    mask = [int(index == action) for index in range(48)] + [0]
    return {
        "boundary": boundary,
        "action_id": action,
        "actor": actor,
        "raw_legal_count": 1,
        "raw_authority_mask_0_48_sha256": contract.canonical_sha256(mask),
        "raw_authority_legal_ids_numeric_order": [action],
        "raw_authority_noop_48_false": True,
        "prevalidation_passed": True,
    }


def worker_plan() -> dict[str, Any]:
    """Return one small source-shaped two-game snapshot worker plan."""

    case = {
        "case_id": "preset-b0",
        "kind": "snapshot",
        "corpus": "preset",
        "seeds": [0, 1],
        "boundaries": [0, 0],
        "repair_roles": [],
        "logical_games": 2,
        "active_lanes": 2,
        "outer_width": 2,
        "selected_call_count": 1,
        "measured": True,
        "paired_probe": True,
        "synthetic_peer_stress": False,
    }
    return {
        "sequence_index": 0,
        "campaign": "screen",
        "coordinate": {
            "profile": "off",
            "logical_games": 2,
            "outer_width": 2,
            "lane_chunk_width": 2,
            "semantic_width": 2,
            "history_axis_width": 2,
            "current_axis_width": 2,
        },
        "cases": [case],
        "selected_call_coordinate_count": 1,
        "paired_probe_coordinate_count": 1,
    }


def turn_row() -> dict[str, Any]:
    """Return the exact authority projection for the fake B0 snapshot."""

    first, second = certificate(0, 4, 0), certificate(0, 5, 1)
    coordinates = [
        {
            "corpus": "preset",
            "seed": 0,
            "boundary": 0,
            "lane_index": 0,
            "authority_certificate": first,
        },
        {
            "corpus": "preset",
            "seed": 1,
            "boundary": 0,
            "lane_index": 1,
            "authority_certificate": second,
        },
    ]
    return {
        "rollout_position": 0,
        "active_count": 2,
        "active_lane_ids": [0, 1],
        "active_mask": [True, True],
        "selected_action_ids": [4, 5],
        "coordinates": coordinates,
        "lane_leaf_count": 1,
        "state_leaf_count": 1,
        "prefix": "c0.t0",
    }


def fixture_manifest() -> dict[str, Any]:
    """Return a complete minimal numeric-fixture manifest."""

    plan, turn = worker_plan(), turn_row()
    table = sorted(
        [row["authority_certificate"] for row in turn["coordinates"]],
        key=contract.canonical_sha256,
    )
    arrays = {
        "c0.t0.lanes.0": {"dtype": "int32", "shape": [2], "sha256": SHA},
        "c0.t0.states.0": {"dtype": "int32", "shape": [2], "sha256": SHA},
        "c0.t0.actions": {"dtype": "int8", "shape": [2], "sha256": SHA},
        "c0.t0.active": {"dtype": "bool", "shape": [2], "sha256": SHA},
    }
    traces = [
        {
            "corpus": "preset",
            "seed": seed,
            "action_count": contract.PRESET_LENGTHS[seed],
            "actions_sha256": SHA,
            "every_prevalidation_passed": True,
            "terminal_selected_action_was_active": True,
            "terminal_acceptance_passed": True,
        }
        for seed in (0, 1)
    ]
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "campaign": "screen",
        "worker_plan": plan,
        "cases": [{"case": plan["cases"][0], "turns": [turn]}],
        "selected_call_coordinate_count": 1,
        "authority_traces": traces,
        "array_contract": arrays,
        "dynamic_module_objects_serialized": False,
        "numeric_npz_allow_pickle_required": False,
        "active_masks_owned_by_authority_corpus": True,
        "authority_certificate_table": table,
        "authority_certificate_table_sha256": contract.canonical_sha256(table),
    }


def fixture_result() -> dict[str, Any]:
    """Return a complete fixture-worker result around the embedded manifest."""

    manifest = fixture_manifest()
    manifest_sha = hashlib.sha256(contract.canonical_bytes(manifest)).hexdigest()
    return {
        "fixture_sha256": SHA,
        "fixture_byte_length": 100,
        "fixture_manifest_sha256": manifest_sha,
        "fixture_manifest": manifest,
        "fixture_array_count": len(manifest["array_contract"]),
        "selected_call_coordinate_count": 1,
        "authority_trace_summaries": manifest["authority_traces"],
        "authority_certificate_table": manifest["authority_certificate_table"],
        "authority_certificate_table_sha256": manifest[
            "authority_certificate_table_sha256"
        ],
        "dynamic_module_objects_serialized": False,
        "numeric_npz_allow_pickle_required": False,
        "status": contract.WORKER_COMPLETE,
        "worker_role": "fixture",
        "failures": [],
        "scalar_prefix_construction_isolated_from_timing": True,
    }


def identity(role: str, root: Path | None = None) -> dict[str, Any]:
    """Return one complete worker identity for the small fake plan."""

    base = (root or Path("/tmp/hsm-parallel-v2-fake-attempt-static")).resolve()
    result = fixture_result()
    sequence = {"fixture": 0, "timing": 1, "audit": 2, "memory": 3}[role]
    stem = f"{sequence:04d}-{role}-off-g2-n2"
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "attempt_id": "fake-attempt",
        "campaign": "screen",
        "plan_sha256": SHA,
        "source_manifest_sha256": SHA,
        "sequence_index": sequence,
        "coordinate_sequence_index": 0,
        "coordinate_id": "off-g2-n2",
        "worker_role": role,
        "worker_plan": worker_plan(),
        "worker_plan_controls": contract.controls("screen"),
        "fixture_manifest_sha256": (
            None if role == "fixture" else result["fixture_manifest_sha256"]
        ),
        "authorization_version": 1,
        "attempt_root": str(base),
        "worker_output_path": str(base / f"{stem}.json"),
        "worker_progress_path": str(base / f"{stem}.progress.jsonl"),
        "compilation_cache_path": str(base / f"xla-cache-{stem}"),
        "fixture_path": str(base / "fixture-00.npz"),
        "fixture_sha256": None if role == "fixture" else SHA,
        "fixture_byte_length": None if role == "fixture" else 100,
        "capability_sha256": SHA,
    }


def compilation() -> dict[str, Any]:
    """Return a complete source-shaped candidate compilation projection."""

    return {
        "candidate_lower_count": 1,
        "candidate_compile_count": 1,
        "lower_seconds": 0.1,
        "compile_seconds": 0.2,
        "memory_analysis": {
            "available": True,
            "argument_size_in_bytes": 1,
            "output_size_in_bytes": 1,
            "alias_size_in_bytes": 0,
            "temp_size_in_bytes": 1,
            "generated_code_size_in_bytes": 1,
            "observed_runtime_peak_measurement": False,
        },
    }


def schedule() -> dict[str, Any]:
    """Return exact B0 schedule counts and the explicitly narrowed claims."""

    counts = {name: 0 for name in runtime_schema.SCHEDULE_COUNT_FIELDS}
    counts.update(
        {
            "lane_chunks": 1,
            "chronology_ordinary_lanes": 2,
            "chronology_ordinary_roots": 2,
            "semantic_lanes": 2,
            "semantic_groups": 1,
            "literal_plan_builds": 2,
            "atomic_input_builds": 2,
            "no_positive_lanes": 2,
            "current_program_builds": 2,
            "current_scalar_lanes": 2,
        }
    )
    expected = {
        "active": 2, "ready": 0, "ordinary": 2, "full": 0,
        "ordinary_roots": 2, "full_roots": 0, "full_root_chunks": 0,
    }
    workload = runtime_schema._workload_equal(
        counts, expected, 1, worker_plan()["coordinate"]
    )
    conservation = runtime_schema._conservation(counts, 2, 2)
    config = runtime_schema._schedule_config(worker_plan()["coordinate"])
    diagnostic = [
        name for name in runtime_schema.SCHEDULE_COUNT_FIELDS
        if name not in runtime_schema.WORKLOAD_FIELDS
        and name not in runtime_schema.CONSERVATION_FIELDS
    ]
    return {
        "matches": True,
        "workload_owned_expected": expected,
        "workload_owned_equality": workload,
        "candidate_derived_conservation": conservation,
        "workload_owned_count_fields": list(runtime_schema.WORKLOAD_FIELDS),
        "candidate_conservation_count_fields": list(
            runtime_schema.CONSERVATION_FIELDS
        ),
        "diagnostic_only_unqualified_count_fields": diagnostic,
        "all_emitted_schedule_counts_independently_qualified": False,
        "observed_schedule_config": config,
        "expected_schedule_config": config,
        "schedule_config_matches": True,
        "observed_schedule_counts": counts,
        "observed_downstream_slot_count": 2,
    }


def excluded_validation() -> dict[str, Any]:
    """Return one deeply recomputable excluded candidate call."""

    checks = {
        "all_active_valid": True,
        "all_active_request_actions_valid": True,
        "all_active_failure_bits_zero": True,
        "all_inactive_invalid": True,
        "all_inactive_failure_bits_zero": True,
        "final_complete_equals_valid_input": True,
        "call_next_lanes_remain_pretransition": True,
        "inactive_raw_output_equals_substituted_call_input": True,
        "inactive_public_carry_restored_exactly": True,
        "schedule_matches": True,
    }
    return {
        "matches": True,
        "checks": checks,
        "schedule": schedule(),
        "observed_lane_vectors": {
            "valid_input": [True, True],
            "failure_bits": [0, 0],
            "final_complete": [True, True],
            "request_action_valid": [True, True],
            "execution_active": [True, True],
        },
        "tree_digest_pairs": {
            "next_lanes_and_call_input": [SHA, SHA],
            "raw_inactive_output_and_substituted_input": [SHA, SHA],
            "restored_inactive_and_original_public": [SHA, SHA],
        },
        "output_sha256": SHA,
        "next_carry_lanes_were_not_fed_to_next_turn": True,
        "authority_archive_advance_is_external_to_candidate": True,
    }


def timing_result() -> dict[str, Any]:
    """Return one complete deep timing result."""

    turn = turn_row()
    durations = [100] * contract.SCREEN_REPETITIONS
    validation = excluded_validation()
    return {
        "status": contract.WORKER_COMPLETE,
        "worker_role": "timing",
        "compilation": compilation(),
        "first_postcompile": {
            "case_id": "preset-b0", "rollout_position": 0,
            "duration_ns": 100, "excluded_from_warmup_and_samples": True,
        },
        "measurements": [{
            "case_id": "preset-b0", "rollout_position": 0,
            "active_lane_count": 2, "distinct_authority_game_count": 2,
            "synthetic_peer_count": 0,
            "authority_coordinates": turn["coordinates"],
            "selected_action_ids": turn["selected_action_ids"],
            "active_mask": turn["active_mask"], "outer_width": 2,
            "semantic_width": 2, "warmup_duration_ns": [100, 100],
            "sample_duration_ns": durations,
            "summary": statistics.sample_summary(durations, 1.0),
            "whole_batch_makespan_was_not_divided_by_width": True,
        }],
        "excluded_output_validations": [{
            "case_id": "preset-b0", "rollout_position": 0, "matches": True,
            "first": validation, "second": excluded_validation(),
            "deterministic_output_digest_exact": True,
            "validation_output_sha256": SHA,
        }],
        "selected_call_coordinate_count": 1,
        "candidate_timing_boundary": "synchronized selected-action whole-call makespan",
        "project_selected_rollout_timing_claim": False,
        "host_transfer_or_device_get_inside_timer": False,
        "outputs_dropped_between_samples": True,
        "rss_polling_during_timing": False,
        "failures": [],
    }


def _scalar_equality(adapter: bool = False) -> dict[str, Any]:
    """Return exact per-field and retained-state digest pairs for two lanes."""

    names = (
        runtime_schema.SCALAR_ADAPTER_FIELDS
        if adapter else runtime_schema.SCALAR_BATCH_FIELDS
    )
    pairs = {
        str(lane): {name: [SHA, SHA] for name in names} for lane in (0, 1)
    }
    value = {
        "matches": True,
        "all_scalar_fields": {
            str(lane): {name: True for name in names} for lane in (0, 1)
        },
        "all_scalar_field_digest_pairs": pairs,
        "all_retained_state_leaves": [True, True],
        "all_retained_state_digest_pairs": {
            str(lane): [SHA, SHA] for lane in (0, 1)
        },
    }
    if not adapter:
        value["incoming_state_digest_pair"] = [SHA, SHA]
    return value


def audit_result() -> dict[str, Any]:
    """Return one complete parity row and source-serial paired probe."""

    pairs = [
        {
            "repetition": index,
            "order": "batch_then_adapter" if index % 2 == 0 else "adapter_then_batch",
            "batch_duration_ns": 100,
            "source_serial_adapter_duration_ns": 200,
            "speedup": 2.0,
        }
        for index in range(contract.controls("screen")["probe_pairs"])
    ]
    return {
        "status": contract.WORKER_COMPLETE,
        "worker_role": "audit",
        "excluded_candidate_compilation": compilation(),
        "source_serial_adapter_compilation": {
            "adapter_lower_count": 1, "adapter_compile_count": 1,
            "lower_duration_ns": 1, "compile_duration_ns": 1,
            "source_serial_primitive": "jax.lax.map_with_inactive_lax.cond",
            "one_synchronized_dispatch_per_probe_sample": True,
        },
        "parity_rows": [{
            "case_id": "preset-b0", "rollout_position": 0,
            "active_lane_count": 2, "distinct_authority_game_count": 2,
            "synthetic_peer_count": 0, "matches": True,
            "scalar": _scalar_equality(), "schedule": schedule(),
            "candidate_scalar_next_state_exact": True,
            "audit_candidate_output_sha256": SHA,
        }],
        "paired_useful_concurrency_probes": [{
            "case_id": "preset-b0", "rollout_position": 0,
            "adapter_parity": _scalar_equality(adapter=True),
            "active_lane_count": 2, "distinct_authority_game_count": 2,
            "synthetic_peer_count": 0, "rows": pairs, "median_speedup": 2.0,
            "source_serial_adapter_skipped_inactive_lanes": True,
            "host_loop_baseline_used_for_gate": False,
            "baseline_was_parity_checked_before_probe": True,
            "ab_ba_ordering_used": True,
        }],
        "parity_coordinate_count": 1,
        "every_turn_every_scalar_field_and_state_leaf_required": True,
        "comparators_started_only_after_all_timing_workers": True,
        "paired_timing_boundary": (
            "synchronized selected-action whole-call makespan"
        ),
        "project_selected_rollout_timing_claim": False,
        "failures": [],
    }


def memory_result() -> dict[str, Any]:
    """Return one complete memory-only worker result."""

    return {
        "status": contract.WORKER_COMPLETE,
        "worker_role": "memory",
        "memory_only_candidate_compilation": compilation(),
        "exercised_coordinate_count": 1,
        "worker_lifetime_ru_maxrss_native_units": 100,
        "qualification_latency_samples_recorded": False,
        "supervisor_rss_polling_required": True,
        "failures": [],
    }


def source_provenance() -> dict[str, Any]:
    """Return one internally digest-bound import-light provenance record."""

    manifest = {
        "files": {"fake.py": {"sha256": SHA, "byte_length": 1}},
        "file_count": 1,
        "git_commit": "fake-commit",
        "git_branch": "fake-branch",
        "manifested_source_status": "",
    }
    manifest["manifest_sha256"] = contract.canonical_sha256(manifest)
    return {
        "source_manifest": manifest,
        "manifest_sha256": manifest["manifest_sha256"],
        "argv": ["parallel_v2_evidence_worker.py"],
        "cwd": "/tmp",
        "python_executable": "/usr/bin/python3",
        "python_version": "3.12.0",
        "dependency_versions": {
            "jax": "0.4.33", "jaxlib": "0.4.33",
            "jaxmarl": "0.0.1", "numpy": "1.26.4",
        },
        "relevant_environment": {
            "JAX_PLATFORM_NAME": None, "JAX_PLATFORMS": None,
            "JAX_ENABLE_X64": None, "XLA_FLAGS": None,
            "OMP_NUM_THREADS": None, "VECLIB_MAXIMUM_THREADS": None,
        },
        "host": {
            "platform": "macOS", "machine": "arm64", "processor": "arm",
            "logical_cpu_count": 8,
            "darwin_sysctl": {
                "cpu_brand_string": {
                    "available": True, "value": "Apple M3", "error": None,
                },
                "physical_memory_bytes": {
                    "available": True, "value": 16 * 1024**3, "error": None,
                },
                "physical_cpu_count": {
                    "available": True, "value": 8, "error": None,
                },
                "logical_cpu_count": {
                    "available": True, "value": 8, "error": None,
                },
            },
            "contextual_portable_physical_memory_bytes": 16 * 1024**3,
            "facts_are_self_reported_not_independently_certified": True,
        },
    }


def runtime_environment() -> dict[str, Any]:
    """Return one exact import-light runtime-environment projection."""

    return {
        "jax_version": "0.4.33",
        "jaxlib_version": "0.4.33",
        "jax_enable_x64": False,
        "backend": "cpu",
        "devices": [{
            "platform": "cpu",
            "device_kind": "cpu",
            "id": 0,
            "device_repr": "TFRT_CPU_0",
        }],
        "device_count": 1,
    }


def worker_payload(role: str, root: Path | None = None) -> tuple[dict, dict]:
    """Return a schema-valid complete worker payload and bound identity."""

    provenance = source_provenance()
    worker_identity = identity(role, root)
    worker_identity["source_manifest_sha256"] = provenance["manifest_sha256"]
    results = {
        "fixture": fixture_result,
        "timing": timing_result,
        "audit": audit_result,
        "memory": memory_result,
    }
    payload = {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "status": contract.WORKER_COMPLETE,
        "worker_role": role,
        "identity": worker_identity,
        "result": results[role](),
        "source_provenance_before": provenance,
        "source_provenance_after": provenance,
        "source_provenance_unchanged": True,
        "runtime_environment": runtime_environment(),
        "worker_lifetime_ru_maxrss_native_units": 100,
    }
    return payload, worker_identity


def binding_progress(root: Path | None = None) -> dict[str, list[dict]]:
    """Return the minimal four-role wrappers needed by aggregate joins."""

    fixture_payload, fixture_identity = worker_payload("fixture", root)
    timing_payload, timing_identity = worker_payload("timing", root)
    audit_payload, audit_identity = worker_payload("audit", root)
    memory_payload, memory_identity = worker_payload("memory", root)

    def wrapper(payload: dict, worker_identity: dict) -> dict:
        return {"payload": payload, "identity": worker_identity}

    return {
        "fixture": [wrapper(fixture_payload, fixture_identity)],
        "timing": [wrapper(timing_payload, timing_identity)],
        "audit": [wrapper(audit_payload, audit_identity)],
        "memory": [wrapper(memory_payload, memory_identity)],
    }


def operational_row(
    role: str, *, failed: bool = False, root: Path | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return one authenticated success or terminal-failure checkpoint row."""

    worker_identity = identity(role, root)
    success = {
        "fixture": "fixture_published",
        "timing": "selected_call_validated",
        "audit": "selected_call_audited",
        "memory": "selected_call_memory_exercised",
    }
    failure = {
        "timing": "selected_call_validation_failed",
        "audit": "selected_call_audit_failed",
        "memory": "memory_coordinate_validation_failed",
    }
    case_id = None if role == "fixture" else "preset-b0"
    position = None if role == "fixture" else 0
    phase = failure[role] if failed else success[role]
    row = {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "operational_status": "OPERATIONAL_PROGRESS_ONLY",
        "worker_role": role,
        "sequence_index": worker_identity["sequence_index"],
        "completed_checkpoint_count": 1,
        "phase": phase,
        "case_id": case_id,
        "rollout_position": position,
        "cannot_satisfy_worker_success_schema": True,
    }
    return row, worker_identity


def mini_plan() -> dict[str, Any]:
    """Return the identity validator's minimal immutable-plan projection."""

    return {
        "campaign": "screen",
        "plan_sha256": SHA,
        "controls": contract.controls("screen"),
        "workers": [worker_plan()],
        "selected_call_coordinate_count": 1,
        "warmup_call_count": 2,
        "measured_call_count": 5,
        "paired_probe_coordinate_count": 1,
        "paired_probe_pair_count": 5,
    }


def aggregate_identity_context(root: Path | None = None) -> dict[str, Any]:
    """Return aggregate fields that own every fake worker identity."""

    base = (root or Path("/tmp/hsm-parallel-v2-fake-attempt-static")).resolve()
    return {
        "attempt_id": "fake-attempt",
        "campaign": "screen",
        "plan_sha256": SHA,
        "artifact_directory": str(base),
    }


def complete_wrapper(role: str, root: Path | None = None) -> dict[str, Any]:
    """Return one raw-byte-bound successful supervisor wrapper."""

    payload, worker_identity = worker_payload(role, root)
    checkpoint, _ = operational_row(role, root=root)
    progress_bytes = common.rendered_jsonl([checkpoint])
    worker_bytes = common.rendered_json(payload)
    progress_sha, progress_length = common.digest_and_length(progress_bytes)
    worker_sha, worker_length = common.digest_and_length(worker_bytes)
    rss = (
        {
            "enabled": True, "sample_interval_seconds": 0.1,
            "samples_bytes": [100, 200],
            "maximum_process_group_rss_bytes": 200, "poll_failures": [],
            "explicitly_disabled_for_latency_workers": False,
            "resource_terminated_after_two_over_budget_samples": False,
        }
        if role == "memory"
        else {
            "enabled": False, "sample_interval_seconds": None,
            "samples_bytes": [], "maximum_process_group_rss_bytes": None,
            "poll_failures": [],
            "explicitly_disabled_for_latency_workers": True,
            "resource_terminated_after_two_over_budget_samples": False,
        }
    )
    return {
        "identity": worker_identity, "payload": payload,
        "worker_artifact_state": "CANONICAL_WORKER_PAYLOAD",
        "worker_artifact_sha256": worker_sha,
        "worker_artifact_byte_length": worker_length,
        "operational_progress": {
            "status": "VALIDATED_OPERATIONAL_PROGRESS_ONLY",
            "validated_rows": [checkpoint], "validation_errors": [],
            "validated_checkpoint_count": 1,
            "successful_checkpoint_count": 1,
            "terminal_failure_checkpoint": False,
            "expected_complete_checkpoint_count": 1,
            "complete_prefix": True,
            "artifact_state": "CANONICAL_VALIDATED_PROGRESS_JSONL",
            "artifact_sha256": progress_sha,
            "artifact_byte_length": progress_length,
            "cannot_satisfy_worker_success_schema": True,
        },
        "durable_artifacts": None,
        "supervisor": {
            "returncode": 0, "timed_out": False, "wall_seconds": 1.0,
            "whole_process_group_timeout_enforced": True,
            "persistent_compilation_cache_disabled": True, "rss": rss,
            "stdout_tail": "", "stderr_tail": "",
        },
    }
