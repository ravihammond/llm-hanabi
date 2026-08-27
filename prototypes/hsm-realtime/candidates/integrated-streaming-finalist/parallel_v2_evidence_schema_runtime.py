"""Import-light deep validation for timing, audit, and memory worker rows."""

from __future__ import annotations

from typing import Any

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_schema_common as common
import parallel_v2_evidence_statistics as statistics


SCHEDULE_COUNT_FIELDS = (
    "lane_chunks", "chronology_ready_lanes", "chronology_ordinary_lanes",
    "chronology_full_lanes", "chronology_ordinary_roots", "chronology_full_roots",
    "chronology_full_root_chunks", "semantic_lanes", "semantic_groups",
    "literal_plan_builds", "atomic_input_builds", "no_positive_lanes",
    "positive_lanes", "factor_ir_builds", "history_assembly_scans",
    "history_empty_roots", "history_axis_roots", "history_pair_rank2_roots",
    "history_pair_rank8_roots", "history_pair_rank16_roots",
    "history_pair_rank42_roots", "history_axis_chunks", "history_pair_chunks",
    "history_second_passes", "current_program_builds", "current_scalar_lanes",
    "current_axis_lanes", "current_pair_lanes", "current_axis_chunks",
    "current_pair_chunks",
)
WORKLOAD_FIELDS = (
    "lane_chunks", "chronology_ready_lanes", "chronology_ordinary_lanes",
    "chronology_full_lanes", "chronology_ordinary_roots", "chronology_full_roots",
    "chronology_full_root_chunks", "semantic_groups",
)
CONSERVATION_FIELDS = (
    "semantic_lanes", "literal_plan_builds", "atomic_input_builds",
    "no_positive_lanes", "positive_lanes", "factor_ir_builds",
    "current_program_builds", "current_scalar_lanes", "current_axis_lanes",
    "current_pair_lanes", "history_second_passes", "current_axis_chunks",
    "current_pair_chunks",
)
SCALAR_BATCH_FIELDS = (
    "follows", "violates", "valid_input", "protocol_valid", "chronology_exact",
    "direct_context_valid", "accepted_complete", "historical_valid",
    "historical_complete", "current_complete", "compact_complete", "plan_complete",
    "used_full_rebuild", "solved_root_count", "historical_pass_count",
    "current_rectangle_count", "current_scan_cost", "current_backend_id",
    "request_action_valid",
)
SCALAR_ADAPTER_FIELDS = tuple(
    "action_valid" if name == "request_action_valid" else name
    for name in SCALAR_BATCH_FIELDS
)


def _integer(value: Any, *, positive: bool = False) -> bool:
    """Recognize exact JSON integers while rejecting Booleans."""

    return common.exact_integer(value, positive=positive)


def _number(value: Any, *, nonnegative: bool = False) -> bool:
    """Recognize finite JSON numbers while rejecting Booleans."""

    return common.finite_number(value, nonnegative=nonnegative)


def _sha(value: Any) -> bool:
    """Recognize one lowercase SHA-256 digest."""

    return common.sha256_digest(value)


def _exact(value: Any, keys: set[str], errors: list[str], path: str) -> dict:
    """Require one exact mapping without malformed-value normalization."""

    if not isinstance(value, dict) or set(value) != keys:
        errors.append(f"{path}.exact_mapping")
        return value if isinstance(value, dict) else {}
    return value


def _schedule_config(coordinate: dict) -> dict[str, int]:
    """Derive the immutable static schedule-config projection."""

    return {
        "outer_width": coordinate["outer_width"],
        "lane_chunk_width": coordinate["lane_chunk_width"],
        "semantic_width": coordinate["semantic_width"],
        "repair_root_width": 8,
        "history_axis_width": coordinate["history_axis_width"],
        "history_pair_width": 1,
        "current_axis_width": coordinate["current_axis_width"],
        "current_pair_width": 1,
        "history_axis_limit": contract.HISTORY_AXIS_SCAN_COST_LIMIT,
        "current_axis_limit": contract.CURRENT_AXIS_SCAN_COST_LIMIT,
    }


def _schedule_expected(case: dict, position: int) -> dict[str, int]:
    """Derive workload-owned chronology facts from the immutable catalogue."""

    active_ids = statistics.active_lane_ids(case, position)
    active = len(active_ids)
    if case["corpus"] == "repair":
        roles = [case["repair_roles"][lane] for lane in active_ids]
        full_roles = [role for role in roles if role != "ordinary"]
        ordinary = active - len(full_roles)
        full_roots = sum(contract.REPAIR_ROOTS[role] for role in full_roles)
        full_chunks = sum((contract.REPAIR_ROOTS[role] + 7) // 8 for role in full_roles)
        ordinary_roots = ordinary * contract.REPAIR_ROOTS["ordinary"]
    else:
        ordinary, full_roots, full_chunks = active, 0, 0
        boundaries = (
            [case["boundaries"][lane] for lane in active_ids]
            if case["kind"] == "snapshot"
            else [position] * active
        )
        ordinary_roots = sum(min(boundary + 1, 5) for boundary in boundaries)
        full_roles = []
    return {
        "active": active,
        "ready": 0,
        "ordinary": ordinary,
        "full": len(full_roles),
        "ordinary_roots": ordinary_roots,
        "full_roots": full_roots,
        "full_root_chunks": full_chunks,
    }


def _semantic_groups(case: dict, position: int, coordinate: dict) -> int:
    """Count nonempty semantic groups independently inside each C chunk."""

    active = statistics.active_lane_ids(case, position)
    total = 0
    chunk, semantic = coordinate["lane_chunk_width"], coordinate["semantic_width"]
    for start in range(0, coordinate["outer_width"], chunk):
        live = sum(start <= lane < start + chunk for lane in active)
        total += (live + semantic - 1) // semantic
    return total


def _workload_equal(counts: dict, expected: dict, groups: int, coordinate: dict) -> dict:
    """Recompute every workload-owned schedule equality from raw counts."""

    return {
        "lane_chunks": counts.get("lane_chunks")
        == coordinate["outer_width"] // coordinate["lane_chunk_width"],
        "ready_lanes": counts.get("chronology_ready_lanes") == expected["ready"],
        "ordinary_lanes": counts.get("chronology_ordinary_lanes")
        == expected["ordinary"],
        "full_lanes": counts.get("chronology_full_lanes") == expected["full"],
        "ordinary_roots": counts.get("chronology_ordinary_roots")
        == expected["ordinary_roots"],
        "full_roots": counts.get("chronology_full_roots") == expected["full_roots"],
        "full_root_chunks": counts.get("chronology_full_root_chunks")
        == expected["full_root_chunks"],
        "semantic_groups": counts.get("semantic_groups") == groups,
    }


def _conservation(counts: dict, active: int, downstream: Any) -> dict[str, bool]:
    """Recompute explicitly candidate-derived conservation equations."""

    semantic = counts.get("semantic_lanes")
    return {
        "chronology_partition": counts.get("chronology_ready_lanes", -1)
        + counts.get("chronology_ordinary_lanes", -1)
        + counts.get("chronology_full_lanes", -1) == active,
        "semantic_and_downstream": semantic == active == downstream,
        "compiler_builds": semantic
        == counts.get("literal_plan_builds")
        == counts.get("atomic_input_builds")
        == counts.get("current_program_builds"),
        "positive_partition": counts.get("positive_lanes", -1)
        + counts.get("no_positive_lanes", -1) == semantic,
        "factor_builds": counts.get("factor_ir_builds")
        == counts.get("positive_lanes"),
        "current_route_partition": counts.get("current_scalar_lanes", -1)
        + counts.get("current_axis_lanes", -1)
        + counts.get("current_pair_lanes", -1) == semantic,
        "history_second_pass_bound": counts.get("history_second_passes", -1)
        <= counts.get("positive_lanes", -2),
        "current_axis_chunk_bound": counts.get("current_axis_chunks", -1)
        <= counts.get("current_axis_lanes", -2),
        "current_pair_chunk_bound": counts.get("current_pair_chunks", -1)
        <= counts.get("current_pair_lanes", -2),
    }


def _validate_schedule(value: Any, case: dict, position: int, coordinate: dict, errors, path):
    """Validate config, every emitted count, and the explicitly narrowed claims."""

    keys = {
        "matches", "workload_owned_expected", "workload_owned_equality",
        "candidate_derived_conservation", "workload_owned_count_fields",
        "candidate_conservation_count_fields", "diagnostic_only_unqualified_count_fields",
        "all_emitted_schedule_counts_independently_qualified",
        "observed_schedule_config", "expected_schedule_config", "schedule_config_matches",
        "observed_schedule_counts", "observed_downstream_slot_count",
    }
    row = _exact(value, keys, errors, path)
    counts = row.get("observed_schedule_counts")
    valid_counts = (
        isinstance(counts, dict)
        and set(counts) == set(SCHEDULE_COUNT_FIELDS)
        and all(_integer(item) and item >= 0 for item in counts.values())
    )
    if not valid_counts:
        errors.append(f"{path}.counts")
        return
    expected = _schedule_expected(case, position)
    workload = _workload_equal(
        counts, expected, _semantic_groups(case, position, coordinate), coordinate
    )
    conservation = _conservation(
        counts, expected["active"], row.get("observed_downstream_slot_count")
    )
    expected_config = _schedule_config(coordinate)
    diagnostic = [
        name for name in SCHEDULE_COUNT_FIELDS
        if name not in WORKLOAD_FIELDS and name not in CONSERVATION_FIELDS
    ]
    valid = (
        common.json_exact(row.get("workload_owned_expected"), expected)
        and common.json_exact(row.get("workload_owned_equality"), workload)
        and common.json_exact(
            row.get("candidate_derived_conservation"), conservation
        )
        and common.json_exact(
            row.get("workload_owned_count_fields"), list(WORKLOAD_FIELDS)
        )
        and common.json_exact(
            row.get("candidate_conservation_count_fields"),
            list(CONSERVATION_FIELDS),
        )
        and common.json_exact(
            row.get("diagnostic_only_unqualified_count_fields"), diagnostic
        )
        and row.get("all_emitted_schedule_counts_independently_qualified") is False
        and common.json_exact(row.get("observed_schedule_config"), expected_config)
        and common.json_exact(row.get("expected_schedule_config"), expected_config)
        and row.get("schedule_config_matches") is True
        and _integer(row.get("observed_downstream_slot_count"))
        and row.get("matches")
        is (all(workload.values()) and all(conservation.values()))
    )
    if not valid:
        errors.append(f"{path}.derived_contract")


def _validate_compilation(value: Any, errors: list[str], path: str) -> None:
    """Validate one exact candidate compilation and XLA memory projection."""

    keys = {
        "candidate_lower_count", "candidate_compile_count", "lower_seconds",
        "compile_seconds", "memory_analysis",
    }
    row = _exact(value, keys, errors, path)
    valid = (
        _integer(row.get("candidate_lower_count"))
        and row.get("candidate_lower_count") == 1
        and _integer(row.get("candidate_compile_count"))
        and row.get("candidate_compile_count") == 1
        and type(row.get("lower_seconds")) is float
        and _number(row.get("lower_seconds"), nonnegative=True)
        and type(row.get("compile_seconds")) is float
        and _number(row.get("compile_seconds"), nonnegative=True)
    )
    memory = row.get("memory_analysis")
    if isinstance(memory, dict) and memory.get("available") is False:
        valid_memory = set(memory) == {"available", "error_type"} and isinstance(
            memory.get("error_type"), str
        )
    else:
        fields = {
            "available", "argument_size_in_bytes", "output_size_in_bytes",
            "alias_size_in_bytes", "temp_size_in_bytes", "generated_code_size_in_bytes",
            "observed_runtime_peak_measurement",
        }
        valid_memory = (
            isinstance(memory, dict)
            and set(memory) == fields
            and memory.get("available") is True
            and memory.get("observed_runtime_peak_measurement") is False
            and all(
                _integer(memory.get(name)) and memory.get(name) >= 0
                for name in fields - {"available", "observed_runtime_peak_measurement"}
            )
        )
    if not valid or not valid_memory:
        errors.append(f"{path}.contract")


def _validate_excluded(value: Any, case: dict, position: int, coordinate: dict, errors, path):
    """Recompute lane checks and tree-digest equalities from raw projections."""

    keys = {
        "matches", "checks", "schedule", "observed_lane_vectors", "tree_digest_pairs",
        "output_sha256", "next_carry_lanes_were_not_fed_to_next_turn",
        "authority_archive_advance_is_external_to_candidate",
    }
    row = _exact(value, keys, errors, path)
    _validate_schedule(row.get("schedule"), case, position, coordinate, errors, f"{path}.schedule")
    vectors = _exact(
        row.get("observed_lane_vectors"),
        {"valid_input", "failure_bits", "final_complete", "request_action_valid", "execution_active"},
        errors, f"{path}.vectors",
    )
    width = coordinate["outer_width"]
    active = [lane in statistics.active_lane_ids(case, position) for lane in range(width)]
    valid_vectors = (
        all(isinstance(vectors.get(name), list) and len(vectors.get(name)) == width for name in vectors)
        and all(type(item) is bool for name in ("valid_input", "final_complete", "request_action_valid", "execution_active") for item in vectors.get(name, []))
        and all(_integer(item) for item in vectors.get("failure_bits", []))
        and common.json_exact(vectors.get("execution_active"), active)
    )
    pairs = row.get("tree_digest_pairs")
    pair_keys = {
        "next_lanes_and_call_input", "raw_inactive_output_and_substituted_input",
        "restored_inactive_and_original_public",
    }
    valid_pairs = isinstance(pairs, dict) and set(pairs) == pair_keys and all(
        isinstance(pair, list) and len(pair) == 2 and all(_sha(item) for item in pair)
        and pair[0] == pair[1] for pair in pairs.values()
    )
    if not valid_vectors:
        errors.append(f"{path}.vectors.contract")
        return
    valid_input = vectors["valid_input"]
    failures = vectors["failure_bits"]
    requested = vectors["request_action_valid"]
    checks = {
        "all_active_valid": all(value for value, enabled in zip(valid_input, active) if enabled),
        "all_active_request_actions_valid": all(value for value, enabled in zip(requested, active) if enabled),
        "all_active_failure_bits_zero": all(value == 0 for value, enabled in zip(failures, active) if enabled),
        "all_inactive_invalid": all(not value for value, enabled in zip(valid_input, active) if not enabled),
        "all_inactive_failure_bits_zero": all(value == 0 for value, enabled in zip(failures, active) if not enabled),
        "final_complete_equals_valid_input": vectors["final_complete"] == valid_input,
        "call_next_lanes_remain_pretransition": valid_pairs,
        "inactive_raw_output_equals_substituted_call_input": valid_pairs,
        "inactive_public_carry_restored_exactly": valid_pairs,
        "schedule_matches": isinstance(row.get("schedule"), dict) and row["schedule"].get("matches") is True,
    }
    valid = (
        common.json_exact(row.get("checks"), checks)
        and row.get("matches") is all(checks.values())
        and _sha(row.get("output_sha256"))
        and row.get("next_carry_lanes_were_not_fed_to_next_turn") is True
        and row.get("authority_archive_advance_is_external_to_candidate") is True
    )
    if not valid:
        errors.append(f"{path}.derived_contract")


def _validate_timing(result: dict, identity: dict, errors: list[str]) -> None:
    """Validate two excluded calls per coordinate and exact first-postcompile row."""

    plan, coordinate = identity["worker_plan"], identity["worker_plan"]["coordinate"]
    expected = statistics.case_rows(plan)
    first = _exact(
        result.get("first_postcompile"),
        {"case_id", "rollout_position", "duration_ns", "excluded_from_warmup_and_samples"},
        errors, "timing.first_postcompile",
    )
    if not (
        first.get("case_id") == expected[0][0]["case_id"]
        and _integer(first.get("rollout_position"))
        and first.get("rollout_position") == expected[0][1]
        and _integer(first.get("duration_ns"), positive=True)
        and first.get("excluded_from_warmup_and_samples") is True
    ):
        errors.append("timing.first_postcompile.contract")
    _validate_compilation(result.get("compilation"), errors, "timing.compilation.deep")
    validations = result.get("excluded_output_validations")
    if not isinstance(validations, list) or len(validations) != len(expected):
        errors.append("timing.validations.count")
        return
    keys = {
        "case_id", "rollout_position", "matches", "first", "second",
        "deterministic_output_digest_exact", "validation_output_sha256",
    }
    for index, ((case, position), item) in enumerate(zip(expected, validations, strict=True)):
        row = _exact(item, keys, errors, f"timing.validation.{index}")
        _validate_excluded(row.get("first"), case, position, coordinate, errors, f"timing.validation.{index}.first")
        _validate_excluded(row.get("second"), case, position, coordinate, errors, f"timing.validation.{index}.second")
        first_digest = row.get("first", {}).get("output_sha256") if isinstance(row.get("first"), dict) else None
        second_digest = row.get("second", {}).get("output_sha256") if isinstance(row.get("second"), dict) else None
        valid = (
            row.get("case_id") == case["case_id"]
            and _integer(row.get("rollout_position"))
            and row.get("rollout_position") == position
            and _sha(first_digest)
            and first_digest == second_digest == row.get("validation_output_sha256")
            and row.get("deterministic_output_digest_exact") is True
            and row.get("matches") is True
        )
        if not valid:
            errors.append(f"timing.validation.{index}.binding")


def _scalar_map(value: Any, active_ids: list[int], field_names: tuple[str, ...], errors, path):
    """Validate every active lane, scalar field, and retained-state equality."""

    keys = {
        "matches", "all_scalar_fields", "all_scalar_field_digest_pairs",
        "all_retained_state_leaves", "all_retained_state_digest_pairs",
    }
    if "incoming" in path:
        keys.add("incoming_state_digest_pair")
    row = _exact(value, keys, errors, path)
    fields = row.get("all_scalar_fields")
    field_pairs = row.get("all_scalar_field_digest_pairs")
    expected_lanes = {str(lane) for lane in active_ids}
    valid_fields = (
        isinstance(fields, dict) and set(fields) == expected_lanes
        and isinstance(field_pairs, dict) and set(field_pairs) == expected_lanes
    )
    derived_fields = {}
    if valid_fields:
        for lane in expected_lanes:
            pairs = field_pairs[lane]
            valid_fields = valid_fields and isinstance(pairs, dict) and set(pairs) == set(field_names)
            if not valid_fields:
                break
            valid_fields = all(
                isinstance(pair, list) and len(pair) == 2
                and all(_sha(item) for item in pair) for pair in pairs.values()
            )
            derived_fields[lane] = {
                name: pair[0] == pair[1] for name, pair in pairs.items()
            }
        valid_fields = valid_fields and common.json_exact(fields, derived_fields)
    states = row.get("all_retained_state_leaves")
    state_pairs = row.get("all_retained_state_digest_pairs")
    valid_state_pairs = (
        isinstance(state_pairs, dict) and set(state_pairs) == expected_lanes
        and all(
            isinstance(pair, list) and len(pair) == 2
            and all(_sha(item) for item in pair)
            for pair in state_pairs.values()
        )
    )
    derived_states = [
        state_pairs[str(lane)][0] == state_pairs[str(lane)][1]
        for lane in active_ids
    ] if valid_state_pairs else []
    valid = (
        valid_fields
        and isinstance(states, list)
        and common.json_exact(states, derived_states)
        and all(derived_states)
    )
    if "incoming" in path:
        incoming = row.get("incoming_state_digest_pair")
        valid = valid and (
            isinstance(incoming, list) and len(incoming) == 2
            and all(_sha(item) for item in incoming) and incoming[0] == incoming[1]
        )
    valid = valid and row.get("matches") is (
        all(all(lane.values()) for lane in derived_fields.values())
        and all(derived_states)
    )
    if not valid:
        errors.append(f"{path}.contract")


def _validate_adapter_compilation(value: Any, errors: list[str]) -> None:
    """Validate the one source-serial Adapter executable compilation."""

    keys = {
        "adapter_lower_count", "adapter_compile_count", "lower_duration_ns",
        "compile_duration_ns", "source_serial_primitive",
        "one_synchronized_dispatch_per_probe_sample",
    }
    row = _exact(value, keys, errors, "audit.adapter_compilation.deep")
    valid = (
        _integer(row.get("adapter_lower_count"))
        and row.get("adapter_lower_count") == 1
        and _integer(row.get("adapter_compile_count"))
        and row.get("adapter_compile_count") == 1
        and _integer(row.get("lower_duration_ns"), positive=True)
        and _integer(row.get("compile_duration_ns"), positive=True)
        and row.get("source_serial_primitive") == "jax.lax.map_with_inactive_lax.cond"
        and row.get("one_synchronized_dispatch_per_probe_sample") is True
    )
    if not valid:
        errors.append("audit.adapter_compilation.deep.contract")


def _validate_probe(value: Any, case: dict, position: int, identity: dict, errors, index):
    """Deep-validate Adapter parity and every alternating raw pair."""

    keys = {
        "case_id", "rollout_position", "adapter_parity", "active_lane_count",
        "distinct_authority_game_count", "synthetic_peer_count", "rows",
        "median_speedup", "source_serial_adapter_skipped_inactive_lanes",
        "host_loop_baseline_used_for_gate", "baseline_was_parity_checked_before_probe",
        "ab_ba_ordering_used",
    }
    row = _exact(value, keys, errors, f"audit.probe.{index}.deep")
    active_ids = statistics.active_lane_ids(case, position)
    _scalar_map(row.get("adapter_parity"), active_ids, SCALAR_ADAPTER_FIELDS, errors, f"audit.probe.{index}.adapter")
    pairs = row.get("rows")
    controls = identity["worker_plan_controls"]
    speedups = []
    if not isinstance(pairs, list) or len(pairs) != controls["probe_pairs"]:
        errors.append(f"audit.probe.{index}.pairs.count")
        return
    for repetition, item in enumerate(pairs):
        pair = _exact(
            item,
            {"repetition", "order", "batch_duration_ns", "source_serial_adapter_duration_ns", "speedup"},
            errors, f"audit.probe.{index}.pair.{repetition}.deep",
        )
        batch, adapter = pair.get("batch_duration_ns"), pair.get("source_serial_adapter_duration_ns")
        order = "batch_then_adapter" if repetition % 2 == 0 else "adapter_then_batch"
        valid = (
            _integer(pair.get("repetition"))
            and pair.get("repetition") == repetition and pair.get("order") == order
            and _integer(batch, positive=True) and _integer(adapter, positive=True)
            and type(pair.get("speedup")) is float
            and _number(pair.get("speedup"))
            and pair.get("speedup") == adapter / batch
        )
        if not valid:
            errors.append(f"audit.probe.{index}.pair.{repetition}.derived")
        else:
            speedups.append(adapter / batch)
    counts = statistics.peer_counts(case, position)
    valid = (
        row.get("case_id") == case["case_id"]
        and _integer(row.get("rollout_position"))
        and row.get("rollout_position") == position
        and all(
            _integer(row.get(name)) and row.get(name) == count
            for name, count in counts.items()
        )
        and common.json_exact(
            row.get("median_speedup"), statistics.percentile(speedups, 0.5)
        )
        and row.get("source_serial_adapter_skipped_inactive_lanes") is True
        and row.get("host_loop_baseline_used_for_gate") is False
        and row.get("baseline_was_parity_checked_before_probe") is True
        and row.get("ab_ba_ordering_used") is True
    )
    if not valid:
        errors.append(f"audit.probe.{index}.deep.contract")


def _validate_audit(result: dict, identity: dict, errors: list[str]) -> None:
    """Deep-validate every scalar/state/work row and fixed paired probe."""

    if (
        result.get("paired_timing_boundary")
        != "synchronized selected-action whole-call makespan"
        or result.get("project_selected_rollout_timing_claim") is not False
    ):
        errors.append("audit.paired_timing_labels")
    _validate_compilation(
        result.get("excluded_candidate_compilation"), errors, "audit.compilation.deep"
    )
    _validate_adapter_compilation(result.get("source_serial_adapter_compilation"), errors)
    expected = statistics.case_rows(identity["worker_plan"])
    coordinate = identity["worker_plan"]["coordinate"]
    parity = result.get("parity_rows")
    if not isinstance(parity, list) or len(parity) != len(expected):
        errors.append("audit.parity.deep.count")
        return
    keys = {
        "case_id", "rollout_position", "active_lane_count",
        "distinct_authority_game_count", "synthetic_peer_count", "matches", "scalar",
        "schedule", "candidate_scalar_next_state_exact", "audit_candidate_output_sha256",
    }
    for index, ((case, position), item) in enumerate(zip(expected, parity, strict=True)):
        row = _exact(item, keys, errors, f"audit.parity.{index}.deep")
        active_ids = statistics.active_lane_ids(case, position)
        _scalar_map(row.get("scalar"), active_ids, SCALAR_BATCH_FIELDS, errors, f"audit.parity.{index}.incoming")
        _validate_schedule(row.get("schedule"), case, position, coordinate, errors, f"audit.parity.{index}.schedule")
        counts = statistics.peer_counts(case, position)
        valid = (
            row.get("case_id") == case["case_id"]
            and _integer(row.get("rollout_position"))
            and row.get("rollout_position") == position
            and all(
                _integer(row.get(name)) and row.get(name) == count
                for name, count in counts.items()
            )
            and row.get("matches") is True
            and row.get("candidate_scalar_next_state_exact") is True
            and _sha(row.get("audit_candidate_output_sha256"))
        )
        if not valid:
            errors.append(f"audit.parity.{index}.deep.contract")
    expected_probes = [
        (case, position) for case in identity["worker_plan"]["cases"]
        for position in sorted(statistics.probe_positions(case))
    ]
    probes = result.get("paired_useful_concurrency_probes")
    if not isinstance(probes, list) or len(probes) != len(expected_probes):
        errors.append("audit.probes.deep.count")
        return
    for index, ((case, position), probe) in enumerate(zip(expected_probes, probes, strict=True)):
        _validate_probe(probe, case, position, identity, errors, index)


def validate_role_result(result: Any, identity: dict) -> list[str]:
    """Return deep runtime-role errors without importing JAX or candidate code."""

    errors: list[str] = []
    if not isinstance(result, dict):
        return ["runtime.result.mapping"]
    role = identity["worker_role"]
    if (
        result.get("status") != contract.WORKER_COMPLETE
        or result.get("worker_role") != role
        or not common.json_exact(result.get("failures"), [])
    ):
        errors.append("runtime.result.status")
    if role == "timing":
        _validate_timing(result, identity, errors)
    elif role == "audit":
        _validate_audit(result, identity, errors)
    elif role == "memory":
        _validate_compilation(
            result.get("memory_only_candidate_compilation"), errors, "memory.compilation.deep"
        )
        if (
            not _integer(result.get("exercised_coordinate_count"))
            or result.get("exercised_coordinate_count")
            != identity["worker_plan"]["selected_call_coordinate_count"]
            or not _integer(
                result.get("worker_lifetime_ru_maxrss_native_units"), positive=True
            )
            or result.get("qualification_latency_samples_recorded") is not False
            or result.get("supervisor_rss_polling_required") is not True
        ):
            errors.append("memory.result.deep.contract")
    return errors
