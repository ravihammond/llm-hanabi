"""JAX-heavy execution roles for the isolated parallel-v2 evidence harness."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

import parallel_batch_v2 as parallel
import parallel_v2_evidence_contract as contract
import parallel_v2_evidence_fixtures as fixtures
import parallel_v2_evidence_statistics as statistics


def sync(value: Any) -> Any:
    """Synchronize every result leaf without transferring it to the host."""

    jax.block_until_ready(value)
    return value


def _tree_digest(value: Any) -> str:
    """Digest a synchronized tree after timing has ended."""

    digest = hashlib.sha256()
    paths, definition = jax.tree_util.tree_flatten_with_path(jax.device_get(value))
    digest.update(str(definition).encode())
    for path, leaf in paths:
        array = np.asarray(leaf)
        digest.update(repr(path).encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _masked_tree_digest(mask: np.ndarray, value: Any) -> str:
    """Digest exact structure and selected leading-axis bytes after timing."""

    digest = hashlib.sha256()
    paths, definition = jax.tree_util.tree_flatten_with_path(jax.device_get(value))
    digest.update(str(definition).encode())
    digest.update(np.asarray(mask, dtype=np.bool_).tobytes())
    for path, leaf in paths:
        array = np.asarray(leaf)[mask]
        digest.update(repr(path).encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _trees_equal(left: Any, right: Any) -> bool:
    """Compare every corresponding tree leaf exactly on the host."""

    left_values, left_tree = jax.tree_util.tree_flatten(jax.device_get(left))
    right_values, right_tree = jax.tree_util.tree_flatten(jax.device_get(right))
    return left_tree == right_tree and all(
        np.array_equal(np.asarray(a), np.asarray(b))
        for a, b in zip(left_values, right_values, strict=True)
    )


def _masked_trees_equal(mask: np.ndarray, left: Any, right: Any) -> bool:
    """Compare only selected leading-axis lanes across every tree leaf."""

    left_values, left_tree = jax.tree_util.tree_flatten(jax.device_get(left))
    right_values, right_tree = jax.tree_util.tree_flatten(jax.device_get(right))
    return left_tree == right_tree and all(
        np.array_equal(np.asarray(a)[mask], np.asarray(b)[mask])
        for a, b in zip(left_values, right_values, strict=True)
    )


def _tree_where(mask: Any, selected: Any, fallback: Any) -> Any:
    """Select active lane leaves while preserving the public inactive carry."""

    return jax.tree.map(
        lambda new, old: jnp.where(
            mask.reshape(mask.shape + (1,) * (new.ndim - mask.ndim)), new, old
        ),
        selected,
        fallback,
    )


def _substitute(values: Any, active: Any) -> Any:
    """Replace inactive inputs with the same first-active representative."""

    representative = jnp.argmax(active.astype(jnp.int32))
    return jax.tree.map(
        lambda leaf: jnp.where(
            active.reshape(active.shape + (1,) * (leaf.ndim - 1)),
            leaf,
            jnp.broadcast_to(leaf[representative], leaf.shape),
        ),
        values,
    )


def _call_inputs(turn: dict[str, Any], public_states: Any) -> tuple[Any, Any, Any]:
    """Build valid call-only padding without changing the public inactive state."""

    active = turn["active"]
    representative = jnp.argmax(active.astype(jnp.int32))
    lanes = _substitute(turn["lanes"], active)
    states = _substitute(public_states, active)
    actions = jnp.where(
        active, turn["actions"], turn["actions"][representative]
    )
    return parallel.BatchSelectedCarry(lanes, states), actions, active


def _program(coordinate: dict[str, Any]) -> Callable:
    """Construct the one reviewed static schedule for a profile/width worker."""

    return parallel.make_parallel_batch_program(
        outer_width=coordinate["outer_width"],
        lane_chunk_width=coordinate["lane_chunk_width"],
        semantic_width=coordinate["semantic_width"],
        repair_root_width=8,
        history_axis_width=coordinate["history_axis_width"],
        history_pair_width=1,
        current_axis_width=coordinate["current_axis_width"],
        current_pair_width=1,
        mcvp_enabled=coordinate["profile"] == "on",
    )


def _memory_analysis(executable: Any) -> dict[str, Any]:
    """Serialize XLA buffer analysis as compiler evidence, not observed peak RSS."""

    try:
        analysis = executable.memory_analysis()
    except Exception as error:
        return {"available": False, "error_type": type(error).__name__}
    names = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    return {
        "available": True,
        **{name: int(getattr(analysis, name)) for name in names},
        "observed_runtime_peak_measurement": False,
    }


def _load(identity: dict[str, Any]) -> dict[str, Any]:
    """Validate a numeric fixture and reconstruct fresh canonical tree types."""

    fixture_path = Path(identity["fixture_path"])
    fixture_bytes = fixture_path.read_bytes()
    if len(fixture_bytes) != identity["fixture_byte_length"]:
        raise ValueError("outer fixture byte length differs from worker identity")
    if hashlib.sha256(fixture_bytes).hexdigest() != identity["fixture_sha256"]:
        raise ValueError("outer fixture digest differs from worker identity")
    archive, manifest = fixtures.load_bundle(
        fixture_path, identity["fixture_manifest_sha256"]
    )
    if manifest.get("worker_plan") != identity.get("worker_plan"):
        raise ValueError("fixture plan differs from worker identity")
    coordinate = identity["worker_plan"]["coordinate"]
    lane_template, state_template = fixtures.template_values(
        coordinate["outer_width"]
    )
    return {
        "archive": archive,
        "manifest": manifest,
        "coordinate": coordinate,
        "lane_template": lane_template,
        "state_template": state_template,
    }


def _turn(bundle: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """Materialize and transfer one digest-checked coordinate outside timing."""

    value = fixtures.materialize_turn(
        bundle["archive"], row, bundle["lane_template"], bundle["state_template"]
    )
    return {
        **value,
        "lanes": jax.device_put(value["lanes"]),
        "states": (
            jax.device_put(value["states"]) if value["states"] is not None else None
        ),
        "actions": jax.device_put(value["actions"]),
        "active": jax.device_put(value["active"]),
    }


def _initial_states(turn: dict[str, Any]) -> Any:
    """Select stored snapshot carry or initialize an authentic B0 rollout carry."""

    if turn["states"] is not None:
        return turn["states"]
    return parallel.initialize_batch_carry(turn["lanes"]).retained


def _compile(bundle: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Lower and compile exactly once for this timing-role static coordinate."""

    first_case = bundle["manifest"]["cases"][0]
    first_turn = _turn(bundle, first_case["turns"][0])
    public_states = _initial_states(first_turn)
    inputs = _call_inputs(first_turn, public_states)
    program = _program(bundle["coordinate"])
    started = time.perf_counter_ns()
    lowered = program.lower(*inputs)
    lower_seconds = (time.perf_counter_ns() - started) / 1e9
    started = time.perf_counter_ns()
    executable = lowered.compile()
    compile_seconds = (time.perf_counter_ns() - started) / 1e9
    return executable, {
        "candidate_lower_count": 1,
        "candidate_compile_count": 1,
        "lower_seconds": lower_seconds,
        "compile_seconds": compile_seconds,
        "memory_analysis": _memory_analysis(executable),
    }


def _compile_scalar_adapter(bundle: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Compile one source-serial, inactive-skipping scalar Adapter dispatch."""

    first_case = bundle["manifest"]["cases"][0]
    first_turn = _turn(bundle, first_case["turns"][0])
    states = _initial_states(first_turn)
    carry, actions, active = _call_inputs(first_turn, states)
    profile = bundle["coordinate"]["profile"] == "on"
    lane_zero = _lane_at(carry.lanes, 0)
    state_zero = _lane_at(carry.retained, 0)
    template = jax.eval_shape(
        lambda lane, action, state: parallel.integrated.evaluate_selected_action(
            lane, action, state, mcvp_enabled=profile
        ),
        lane_zero,
        actions[0],
        state_zero,
    )

    def source_serial(batch_carry, selected_actions, execution_active):
        def evaluate_one(values):
            lane, state, action, enabled = values

            def evaluate(args):
                item_lane, item_state, item_action = args
                return parallel.integrated.evaluate_selected_action(
                    item_lane, item_action, item_state, mcvp_enabled=profile
                )

            def skip(args):
                _, item_state, _ = args
                zero = jax.tree.map(
                    lambda spec: jnp.zeros(spec.shape, spec.dtype), template
                )
                return zero._replace(state=item_state)

            return jax.lax.cond(enabled, evaluate, skip, (lane, state, action))

        return jax.lax.map(
            evaluate_one,
            (
                batch_carry.lanes,
                batch_carry.retained,
                selected_actions,
                execution_active,
            ),
        )

    program = jax.jit(source_serial)
    started = time.perf_counter_ns()
    lowered = program.lower(carry, actions, active)
    lower_ns = time.perf_counter_ns() - started
    started = time.perf_counter_ns()
    executable = lowered.compile()
    compile_ns = time.perf_counter_ns() - started
    return executable, {
        "adapter_lower_count": 1,
        "adapter_compile_count": 1,
        "lower_duration_ns": lower_ns,
        "compile_duration_ns": compile_ns,
        "source_serial_primitive": "jax.lax.map_with_inactive_lax.cond",
        "one_synchronized_dispatch_per_probe_sample": True,
    }


def _expected_schedule(case: dict[str, Any], row: dict[str, Any]) -> dict[str, int]:
    """Derive route counts from corpus coordinates, never candidate counters."""

    coordinates = row["coordinates"]
    active = row["active_count"]
    if case["corpus"] == "repair":
        roles = case["repair_roles"][:active]
        full = tuple(role for role in roles if role != "ordinary")
        ordinary = active - len(full)
        full_roots = sum(contract.REPAIR_ROOTS[role] for role in full)
        full_chunks = sum((contract.REPAIR_ROOTS[role] + 7) // 8 for role in full)
        ordinary_roots = ordinary * contract.REPAIR_ROOTS["ordinary"]
    else:
        full, ordinary = (), active
        full_roots, full_chunks = 0, 0
        ordinary_roots = sum(
            min(int(value["boundary"]) + 1, 5) for value in coordinates
        )
    return {
        "active": active,
        "ready": 0,
        "ordinary": ordinary,
        "full": len(full),
        "ordinary_roots": ordinary_roots,
        "full_roots": full_roots,
        "full_root_chunks": full_chunks,
    }


def _peer_counts(row: dict[str, Any]) -> dict[str, int]:
    """Distinguish active lanes from repeated synthetic authority peers."""

    distinct = len(
        {
            (coordinate["corpus"], coordinate["seed"])
            for coordinate in row["coordinates"]
        }
    )
    return {
        "active_lane_count": row["active_count"],
        "distinct_authority_game_count": distinct,
        "synthetic_peer_count": row["active_count"] - distinct,
    }


def _semantic_group_count(active_lane_ids: list[int], coordinate: dict[str, Any]) -> int:
    """Count nonempty S groups independently inside each fixed C scan chunk."""

    width = coordinate["outer_width"]
    chunk = coordinate["lane_chunk_width"]
    semantic = coordinate["semantic_width"]
    total = 0
    for start in range(0, width, chunk):
        live = sum(start <= lane < start + chunk for lane in active_lane_ids)
        total += (live + semantic - 1) // semantic
    return total


def _schedule_projection(output: Any, coordinate: dict[str, Any]) -> dict[str, Any]:
    """Project every emitted schedule value and its immutable static config."""

    counts = {
        name: int(getattr(output.schedule_counts, name))
        for name in output.schedule_counts._fields
    }
    observed_config = {
        name: int(getattr(output.schedule_config, name))
        for name in output.schedule_config._fields
    }
    expected_config = {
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
    return {
        "observed_schedule_config": observed_config,
        "expected_schedule_config": expected_config,
        "schedule_config_matches": observed_config == expected_config,
        "observed_schedule_counts": counts,
        "observed_downstream_slot_count": int(output.downstream_slot_count),
    }


def _schedule_validation(
    output: Any, case: dict[str, Any], row: dict[str, Any], coordinate: dict[str, Any]
) -> dict[str, Any]:
    """Check workload-owned route facts and candidate conservation separately."""
    counts = output.schedule_counts
    projection = _schedule_projection(output, coordinate)
    expected = _expected_schedule(case, row)
    active = expected["active"]
    workload = {
        "lane_chunks": int(counts.lane_chunks)
        == coordinate["outer_width"] // coordinate["lane_chunk_width"],
        "ready_lanes": int(counts.chronology_ready_lanes) == expected["ready"],
        "ordinary_lanes": int(counts.chronology_ordinary_lanes)
        == expected["ordinary"],
        "full_lanes": int(counts.chronology_full_lanes) == expected["full"],
        "ordinary_roots": int(counts.chronology_ordinary_roots)
        == expected["ordinary_roots"],
        "full_roots": int(counts.chronology_full_roots) == expected["full_roots"],
        "full_root_chunks": int(counts.chronology_full_root_chunks)
        == expected["full_root_chunks"],
        "semantic_groups": int(counts.semantic_groups)
        == _semantic_group_count(row["active_lane_ids"], coordinate),
    }
    semantic = int(counts.semantic_lanes)
    conservation = {
        "chronology_partition": (
            int(counts.chronology_ready_lanes)
            + int(counts.chronology_ordinary_lanes)
            + int(counts.chronology_full_lanes)
            == active
        ),
        "semantic_and_downstream": semantic
        == active
        == int(output.downstream_slot_count),
        "compiler_builds": semantic
        == int(counts.literal_plan_builds)
        == int(counts.atomic_input_builds)
        == int(counts.current_program_builds),
        "positive_partition": int(counts.positive_lanes)
        + int(counts.no_positive_lanes)
        == semantic,
        "factor_builds": int(counts.factor_ir_builds) == int(counts.positive_lanes),
        "current_route_partition": (
            int(counts.current_scalar_lanes)
            + int(counts.current_axis_lanes)
            + int(counts.current_pair_lanes)
            == semantic
        ),
        "history_second_pass_bound": int(counts.history_second_passes)
        <= int(counts.positive_lanes),
        "current_axis_chunk_bound": int(counts.current_axis_chunks)
        <= int(counts.current_axis_lanes),
        "current_pair_chunk_bound": int(counts.current_pair_chunks)
        <= int(counts.current_pair_lanes),
    }
    workload_fields = [
        "lane_chunks",
        "chronology_ready_lanes",
        "chronology_ordinary_lanes",
        "chronology_full_lanes",
        "chronology_ordinary_roots",
        "chronology_full_roots",
        "chronology_full_root_chunks",
        "semantic_groups",
    ]
    conservation_fields = [
        "semantic_lanes",
        "literal_plan_builds",
        "atomic_input_builds",
        "no_positive_lanes",
        "positive_lanes",
        "factor_ir_builds",
        "current_program_builds",
        "current_scalar_lanes",
        "current_axis_lanes",
        "current_pair_lanes",
        "history_second_passes",
        "current_axis_chunks",
        "current_pair_chunks",
    ]
    all_fields = list(output.schedule_counts._fields)
    return {
        "matches": all(workload.values())
        and all(conservation.values())
        and projection["schedule_config_matches"],
        "workload_owned_expected": expected,
        "workload_owned_equality": workload,
        "candidate_derived_conservation": conservation,
        "workload_owned_count_fields": workload_fields,
        "candidate_conservation_count_fields": conservation_fields,
        "diagnostic_only_unqualified_count_fields": [
            name
            for name in all_fields
            if name not in workload_fields and name not in conservation_fields
        ],
        "all_emitted_schedule_counts_independently_qualified": False,
        **projection,
    }


def _excluded_validation(
    output: Any,
    inputs: tuple[Any, Any, Any],
    public_states: Any,
    case: dict[str, Any],
    row: dict[str, Any],
    coordinate: dict[str, Any],
) -> tuple[dict[str, Any], Any]:
    """Validate active completion and preserve original inactive public state."""

    _, _, active = inputs
    valid = np.asarray(jax.device_get(output.valid_input), dtype=bool)
    failure = np.asarray(jax.device_get(output.failure_bits))
    final = np.asarray(jax.device_get(output.final_complete), dtype=bool)
    requested = np.asarray(jax.device_get(output.request_action_valid), dtype=bool)
    active_host = np.asarray(jax.device_get(active), dtype=bool)
    adopted = _tree_where(active, output.next_carry.retained, public_states)
    raw_inactive_preserved = _masked_trees_equal(
        ~active_host, output.next_carry.retained, inputs[0].retained
    )
    public_inactive_restored = _masked_trees_equal(
        ~active_host, adopted, public_states
    )
    schedule = _schedule_validation(output, case, row, coordinate)
    digest_pairs = {
        "next_lanes_and_call_input": [
            _tree_digest(output.next_carry.lanes),
            _tree_digest(inputs[0].lanes),
        ],
        "raw_inactive_output_and_substituted_input": [
            _masked_tree_digest(~active_host, output.next_carry.retained),
            _masked_tree_digest(~active_host, inputs[0].retained),
        ],
        "restored_inactive_and_original_public": [
            _masked_tree_digest(~active_host, adopted),
            _masked_tree_digest(~active_host, public_states),
        ],
    }
    checks = {
        "all_active_valid": bool(valid[active_host].all()),
        "all_active_request_actions_valid": bool(requested[active_host].all()),
        "all_active_failure_bits_zero": bool((failure[active_host] == 0).all()),
        "all_inactive_invalid": bool((~valid[~active_host]).all()),
        "all_inactive_failure_bits_zero": bool((failure[~active_host] == 0).all()),
        "final_complete_equals_valid_input": bool(np.array_equal(final, valid)),
        "call_next_lanes_remain_pretransition": _trees_equal(
            output.next_carry.lanes, inputs[0].lanes
        ),
        "inactive_raw_output_equals_substituted_call_input": raw_inactive_preserved,
        "inactive_public_carry_restored_exactly": public_inactive_restored,
        "schedule_matches": schedule["matches"],
    }
    return {
        "matches": all(checks.values()),
        "checks": checks,
        "schedule": schedule,
        "observed_lane_vectors": {
            "valid_input": valid.tolist(),
            "failure_bits": failure.astype(int).tolist(),
            "final_complete": final.tolist(),
            "request_action_valid": requested.tolist(),
            "execution_active": active_host.tolist(),
        },
        "tree_digest_pairs": digest_pairs,
        "output_sha256": _tree_digest(output),
        "next_carry_lanes_were_not_fed_to_next_turn": True,
        "authority_archive_advance_is_external_to_candidate": True,
    }, adopted


def _timed_call(executable: Any, inputs: tuple[Any, Any, Any]) -> int:
    """Measure one synchronized whole call with no host transfer inside timer."""

    started = time.perf_counter_ns()
    output = executable(*inputs)
    sync(output)
    elapsed = time.perf_counter_ns() - started
    del output
    return elapsed


def _lane_at(values: Any, lane: int) -> Any:
    """Gather one scalar lane from a batch tree."""

    return jax.tree.map(lambda leaf: leaf[lane], values)


def _scalar_results(turn: dict[str, Any], states: Any, profile: str) -> list[Any]:
    """Run and synchronize only active lanes through the frozen scalar authority."""

    results = []
    for lane in turn["active_lane_ids"]:
        results.append(
            (
                lane,
                sync(
                    parallel.integrated.evaluate_selected_action_jit(
                        _lane_at(turn["lanes"], lane),
                        turn["actions"][lane],
                        _lane_at(states, lane),
                        mcvp_enabled=profile == "on",
                    ),
                ),
            )
        )
    return results


def _compare_scalar(
    output: Any, results: list[Any], incoming: Any, scalar_incoming: Any
) -> dict[str, Any]:
    """Compare every active scalar field and every adopted retained-state leaf."""

    fields, field_pairs, states, state_pairs = {}, {}, [], {}
    for lane, scalar in results:
        pairs = {
            batch_name: [
                _tree_digest(getattr(output, batch_name)[lane]),
                _tree_digest(getattr(scalar, scalar_name)),
            ]
            for batch_name, scalar_name in fixtures.SCALAR_FIELD_MAP
        }
        lane_fields = {name: pair[0] == pair[1] for name, pair in pairs.items()}
        state_pair = [
            _tree_digest(_lane_at(output.next_carry.retained, lane)),
            _tree_digest(scalar.state),
        ]
        fields[str(lane)] = lane_fields
        field_pairs[str(lane)] = pairs
        states.append(state_pair[0] == state_pair[1])
        state_pairs[str(lane)] = state_pair
    return {
        "matches": all(all(row.values()) for row in fields.values()) and all(states),
        "all_scalar_fields": fields,
        "all_scalar_field_digest_pairs": field_pairs,
        "all_retained_state_leaves": states,
        "all_retained_state_digest_pairs": state_pairs,
        "incoming_state_digest_pair": [
            _tree_digest(incoming),
            _tree_digest(scalar_incoming),
        ],
    }


def _adopt_scalar(states: Any, results: list[Any]) -> Any:
    """Adopt active scalar states while physically skipping every inactive lane."""

    value = states
    for lane, result in results:
        value = jax.tree.map(
            lambda base, update, index=lane: base.at[index].set(update),
            value,
            result.state,
        )
    return value


def _is_probe(case: dict[str, Any], row: dict[str, Any]) -> bool:
    """Select fixed useful-concurrency anchors after full parity succeeds."""

    if case["kind"] == "snapshot":
        return True
    boundary = row["rollout_position"]
    anchors = {0, 1, 3, 18, 25, 46, 51, case["selected_call_count"] - 1}
    return boundary in anchors


def _adapter_match(adapter_output: Any, results: list[Any]) -> dict[str, Any]:
    """Parity-check the source-serial Adapter before any paired measurement."""

    fields, field_pairs, states, state_pairs = {}, {}, [], {}
    for lane, scalar in results:
        pairs = {
            scalar_name: [
                _tree_digest(getattr(adapter_output, scalar_name)[lane]),
                _tree_digest(getattr(scalar, scalar_name)),
            ]
            for _, scalar_name in fixtures.SCALAR_FIELD_MAP
        }
        state_pair = [
            _tree_digest(_lane_at(adapter_output.state, lane)),
            _tree_digest(scalar.state),
        ]
        fields[str(lane)] = {name: pair[0] == pair[1] for name, pair in pairs.items()}
        field_pairs[str(lane)] = pairs
        states.append(state_pair[0] == state_pair[1])
        state_pairs[str(lane)] = state_pair
    return {
        "matches": all(all(row.values()) for row in fields.values()) and all(states),
        "all_scalar_fields": fields,
        "all_scalar_field_digest_pairs": field_pairs,
        "all_retained_state_leaves": states,
        "all_retained_state_digest_pairs": state_pairs,
    }


def _adapter_timed(executable: Any, inputs: tuple[Any, Any, Any]) -> int:
    """Measure one synchronized source-serial Adapter dispatch in nanoseconds."""

    started = time.perf_counter_ns()
    output = executable(*inputs)
    sync(output)
    elapsed = time.perf_counter_ns() - started
    del output
    return elapsed


def _paired_probe(
    executable: Any,
    adapter: Any,
    inputs: tuple[Any, Any, Any],
    turn: dict[str, Any],
    controls: dict[str, Any],
) -> dict[str, Any]:
    """Measure warmed AB/BA batch versus one source-serial Adapter dispatch."""

    for _ in range(controls["probe_warmups"]):
        _timed_call(executable, inputs)
        _adapter_timed(adapter, inputs)
    rows = []
    for repetition in range(controls["probe_pairs"]):
        order = "batch_then_adapter" if repetition % 2 == 0 else "adapter_then_batch"
        if order == "batch_then_adapter":
            batch_ns = _timed_call(executable, inputs)
            scalar_ns = _adapter_timed(adapter, inputs)
        else:
            scalar_ns = _adapter_timed(adapter, inputs)
            batch_ns = _timed_call(executable, inputs)
        rows.append(
            {
                "repetition": repetition,
                "order": order,
                "batch_duration_ns": batch_ns,
                "source_serial_adapter_duration_ns": scalar_ns,
                "speedup": scalar_ns / batch_ns,
            }
        )
    speedups = [row["speedup"] for row in rows]
    return {
        **_peer_counts(turn),
        "rows": rows,
        "median_speedup": statistics.percentile(speedups, 0.5),
        "source_serial_adapter_skipped_inactive_lanes": True,
        "host_loop_baseline_used_for_gate": False,
        "baseline_was_parity_checked_before_probe": True,
        "ab_ba_ordering_used": True,
    }
