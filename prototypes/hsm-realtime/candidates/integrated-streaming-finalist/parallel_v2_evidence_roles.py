"""Heavy isolated execution roles composed over the deep runtime machinery."""

from __future__ import annotations

import resource
from typing import Any, Callable

import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_runtime as runtime
import parallel_v2_evidence_statistics as statistics


def _time_one(
    executable: Any,
    bundle: dict,
    controls: dict,
    case: dict,
    turn_row: dict,
    public_states: Any,
    checkpoint: Callable[..., None],
) -> tuple[dict, dict, Any]:
    """Measure and validate one coordinate, failing before state adoption."""

    turn = runtime._turn(bundle, turn_row)
    inputs = runtime._call_inputs(turn, public_states)
    warmups = [
        runtime._timed_call(executable, inputs)
        for _ in range(controls["warmups"])
    ]
    samples = [
        runtime._timed_call(executable, inputs)
        for _ in range(controls["repetitions"])
    ]
    output_a = runtime.sync(executable(*inputs))
    output_b = runtime.sync(executable(*inputs))
    validation_a, adopted = runtime._excluded_validation(
        output_a, inputs, public_states, case, turn_row, bundle["coordinate"]
    )
    validation_b, _ = runtime._excluded_validation(
        output_b, inputs, public_states, case, turn_row, bundle["coordinate"]
    )
    deterministic = validation_a["output_sha256"] == validation_b["output_sha256"]
    passed = validation_a["matches"] and validation_b["matches"] and deterministic
    measurement = {
        "case_id": case["case_id"],
        "rollout_position": turn_row["rollout_position"],
        **runtime._peer_counts(turn_row),
        "authority_coordinates": turn_row["coordinates"],
        "selected_action_ids": turn_row["selected_action_ids"],
        "active_mask": turn_row["active_mask"],
        "outer_width": bundle["coordinate"]["outer_width"],
        "semantic_width": bundle["coordinate"]["semantic_width"],
        "warmup_duration_ns": warmups,
        "sample_duration_ns": samples,
        "summary": statistics.sample_summary(samples, controls["deadline_seconds"]),
        "whole_batch_makespan_was_not_divided_by_width": True,
    }
    validation = {
        "case_id": case["case_id"],
        "rollout_position": turn_row["rollout_position"],
        "matches": passed,
        "first": validation_a,
        "second": validation_b,
        "deterministic_output_digest_exact": deterministic,
        "validation_output_sha256": validation_a["output_sha256"],
    }
    del output_a, output_b
    phase = "selected_call_validated" if passed else "selected_call_validation_failed"
    checkpoint(
        phase,
        case_id=case["case_id"],
        rollout_position=turn_row["rollout_position"],
    )
    if not passed:
        raise ValueError(
            f"excluded validation failed at {case['case_id']}.{turn_row['rollout_position']}"
        )
    return measurement, validation, adopted


def run_timing(identity: dict[str, Any], checkpoint: Callable[..., None]) -> dict[str, Any]:
    """Run candidate-only timing with one compile and per-coordinate warmups."""

    bundle = runtime._load(identity)
    executable, compilation = runtime._compile(bundle)
    controls = identity["worker_plan_controls"]
    first_case = bundle["manifest"]["cases"][0]
    first_turn_row = first_case["turns"][0]
    first_turn = runtime._turn(bundle, first_turn_row)
    first_states = runtime._initial_states(first_turn)
    first_inputs = runtime._call_inputs(first_turn, first_states)
    first_postcompile = runtime._timed_call(executable, first_inputs)
    measured, validations = [], []
    for case_row in bundle["manifest"]["cases"]:
        case, public_states = case_row["case"], None
        for turn_row in case_row["turns"]:
            turn = runtime._turn(bundle, turn_row)
            if public_states is None or case["kind"] == "snapshot":
                public_states = runtime._initial_states(turn)
            measurement, validation, public_states = _time_one(
                executable, bundle, controls, case, turn_row, public_states, checkpoint
            )
            measured.append(measurement)
            validations.append(validation)
    return {
        "status": contract.WORKER_COMPLETE,
        "worker_role": "timing",
        "compilation": compilation,
        "first_postcompile": {
            "case_id": first_case["case"]["case_id"],
            "rollout_position": first_turn_row["rollout_position"],
            "duration_ns": first_postcompile,
            "excluded_from_warmup_and_samples": True,
        },
        "measurements": measured,
        "excluded_output_validations": validations,
        "selected_call_coordinate_count": len(measured),
        "candidate_timing_boundary": "synchronized selected-action whole-call makespan",
        "project_selected_rollout_timing_claim": False,
        "host_transfer_or_device_get_inside_timer": False,
        "outputs_dropped_between_samples": True,
        "rss_polling_during_timing": False,
        "failures": [],
    }


def _audit_one(
    executable: Any,
    adapter: Any,
    bundle: dict,
    controls: dict,
    case: dict,
    turn_row: dict,
    candidate_states: Any,
    scalar_states: Any,
    checkpoint: Callable[..., None],
) -> tuple[dict, dict | None, Any, Any]:
    """Validate and optionally probe one exact post-timing coordinate."""

    if not runtime._trees_equal(candidate_states, scalar_states):
        raise ValueError("candidate/scalar incoming retained state diverged")
    turn = runtime._turn(bundle, turn_row)
    inputs = runtime._call_inputs(turn, candidate_states)
    output = runtime.sync(executable(*inputs))
    candidate_digest = runtime._tree_digest(output)
    scalars = runtime._scalar_results(
        turn, scalar_states, bundle["coordinate"]["profile"]
    )
    scalar_match = runtime._compare_scalar(
        output, scalars, candidate_states, scalar_states
    )
    schedule = runtime._schedule_validation(
        output, case, turn_row, bundle["coordinate"]
    )
    candidate_next = runtime._tree_where(
        turn["active"], output.next_carry.retained, candidate_states
    )
    scalar_next = runtime._adopt_scalar(scalar_states, scalars)
    state_match = runtime._trees_equal(candidate_next, scalar_next)
    matches = scalar_match["matches"] and schedule["matches"] and state_match
    parity = {
        "case_id": case["case_id"],
        "rollout_position": turn_row["rollout_position"],
        **runtime._peer_counts(turn_row),
        "matches": matches,
        "scalar": scalar_match,
        "schedule": schedule,
        "candidate_scalar_next_state_exact": state_match,
        "audit_candidate_output_sha256": candidate_digest,
    }
    probe = None
    if matches and runtime._is_probe(case, turn_row):
        adapter_output = runtime.sync(adapter(*inputs))
        adapter_parity = runtime._adapter_match(adapter_output, scalars)
        if adapter_parity["matches"]:
            probe = {
                "case_id": case["case_id"],
                "rollout_position": turn_row["rollout_position"],
                "adapter_parity": adapter_parity,
                **runtime._paired_probe(executable, adapter, inputs, turn, controls),
            }
        del adapter_output
        matches = matches and adapter_parity["matches"]
    del output, scalars
    phase = "selected_call_audited" if matches else "selected_call_audit_failed"
    checkpoint(
        phase,
        case_id=case["case_id"],
        rollout_position=turn_row["rollout_position"],
    )
    if not matches:
        raise ValueError(
            f"scalar/state/work parity failed at {case['case_id']}.{turn_row['rollout_position']}"
        )
    return parity, probe, candidate_next, scalar_next


def run_audit(identity: dict[str, Any], checkpoint: Callable[..., None]) -> dict[str, Any]:
    """Run post-timing scalar/state/work parity and paired concurrency probes."""

    bundle = runtime._load(identity)
    executable, compilation = runtime._compile(bundle)
    adapter, adapter_compilation = runtime._compile_scalar_adapter(bundle)
    controls = identity["worker_plan_controls"]
    parity_rows, probes = [], []
    for case_row in bundle["manifest"]["cases"]:
        case = case_row["case"]
        candidate_states = scalar_states = None
        for turn_row in case_row["turns"]:
            turn = runtime._turn(bundle, turn_row)
            if candidate_states is None or case["kind"] == "snapshot":
                candidate_states = scalar_states = runtime._initial_states(turn)
            parity, probe, candidate_states, scalar_states = _audit_one(
                executable, adapter, bundle, controls, case, turn_row,
                candidate_states, scalar_states, checkpoint,
            )
            parity_rows.append(parity)
            if probe is not None:
                probes.append(probe)
    return {
        "status": contract.WORKER_COMPLETE,
        "worker_role": "audit",
        "excluded_candidate_compilation": compilation,
        "source_serial_adapter_compilation": adapter_compilation,
        "parity_rows": parity_rows,
        "paired_useful_concurrency_probes": probes,
        "parity_coordinate_count": len(parity_rows),
        "every_turn_every_scalar_field_and_state_leaf_required": True,
        "comparators_started_only_after_all_timing_workers": True,
        "paired_timing_boundary": (
            "synchronized selected-action whole-call makespan"
        ),
        "project_selected_rollout_timing_claim": False,
        "failures": [],
    }


def run_memory(identity: dict[str, Any], checkpoint: Callable[..., None]) -> dict[str, Any]:
    """Exercise every coordinate once under separate supervisor RSS polling."""

    bundle = runtime._load(identity)
    executable, compilation = runtime._compile(bundle)
    count = 0
    for case_row in bundle["manifest"]["cases"]:
        case, public_states = case_row["case"], None
        for turn_row in case_row["turns"]:
            turn = runtime._turn(bundle, turn_row)
            if public_states is None or case["kind"] == "snapshot":
                public_states = runtime._initial_states(turn)
            inputs = runtime._call_inputs(turn, public_states)
            output = runtime.sync(executable(*inputs))
            validation, adopted = runtime._excluded_validation(
                output, inputs, public_states, case, turn_row, bundle["coordinate"]
            )
            passed = validation["matches"]
            phase = (
                "selected_call_memory_exercised"
                if passed else "memory_coordinate_validation_failed"
            )
            checkpoint(
                phase,
                case_id=case["case_id"],
                rollout_position=turn_row["rollout_position"],
            )
            del output
            if not passed:
                raise ValueError(
                    f"memory validation failed at {case['case_id']}.{turn_row['rollout_position']}"
                )
            public_states, count = adopted, count + 1
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "status": contract.WORKER_COMPLETE,
        "worker_role": "memory",
        "memory_only_candidate_compilation": compilation,
        "exercised_coordinate_count": count,
        "worker_lifetime_ru_maxrss_native_units": int(usage.ru_maxrss),
        "qualification_latency_samples_recorded": False,
        "supervisor_rss_polling_required": True,
        "failures": [],
    }
