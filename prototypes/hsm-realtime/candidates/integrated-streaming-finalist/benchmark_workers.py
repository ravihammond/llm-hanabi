"""Fresh fixture, timing, parity, and protected benchmark worker roles."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any


_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
_CANDIDATES = _HERE.parent
_MAX_CORPUS = _HERE.parents[1] / "validation/max-history-corpus/corpus.json"

jax = None
jnp = None
jaxlib = None
np = None
batch = None
integrated = None
jaxmarl_module = None
_MODULE_READY_NS = None


def _load(path: Path, name: str):
    """Load one exact helper path and reject module-name substitution."""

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
fixture_tools = _load(_HERE / "benchmark_fixtures.py", "finalist_benchmark_fixtures")
authority_tools = _load(
    _HERE / "benchmark_authority.py", "finalist_benchmark_authority"
)
envelope_tools = _load(_HERE / "benchmark_envelopes.py", "finalist_benchmark_envelopes")


def initialize_worker() -> dict[str, Any]:
    """Import authority and finalist code only after worker provenance binding."""

    global jax, jnp, jaxlib, np, batch, integrated, jaxmarl_module, _MODULE_READY_NS
    import jax as imported_jax
    import jax.numpy as imported_jnp
    import jaxlib as imported_jaxlib
    import numpy as imported_np

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl
    import llm_hanabi.game_seed as game_seed
    from obl.obl_train.conventions.h_group.profiler import trusted_preset_games
    from obl.obl_train.conventions.h_group.profiler import transition
    from obl.obl_train.conventions.h_group.replay import CanonicalReplay

    jax, jnp, jaxlib, np = imported_jax, imported_jnp, imported_jaxlib, imported_np
    batch = _load(_HERE / "batch.py", "integrated_streaming_finalist_batch")
    integrated = batch.integrated
    jaxmarl_module = jaxmarl
    _MODULE_READY_NS = time.time_ns()
    return {
        "jax": jax,
        "jnp": jnp,
        "jaxlib": jaxlib,
        "np": np,
        "jaxmarl": jaxmarl,
        "game_seed": game_seed,
        "trusted": trusted_preset_games,
        "transition": transition,
        "CanonicalReplay": CanonicalReplay,
        "batch": batch,
        "integrated": integrated,
    }


def sync(tree: Any) -> Any:
    """Synchronize every device leaf and return the original pytree."""

    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return tree


def _startup_seconds() -> float | None:
    """Return launcher-to-module-ready time for one supervised child."""

    launched = os.environ.get("HSM_FINALIST_BENCH_LAUNCH_NS")
    if launched is None or _MODULE_READY_NS is None:
        return None
    return (_MODULE_READY_NS - int(launched)) / 1e9


def _provenance(argv: list[str]) -> dict:
    """Return the complete declared source/corpus/Git/environment manifest."""

    return common.provenance(_REPO, _HERE, argv)


def _environment() -> dict[str, Any]:
    """Return runtime coordinates including the authority package identity."""

    value = common.runtime_environment(jax, jaxlib)
    value["jaxmarl"] = {
        "version": getattr(jaxmarl_module, "__version__", None),
        "module_path": str(Path(jaxmarl_module.__file__).resolve()),
    }
    return value


def _compile(inputs, coordinate, profile):
    """Lower and compile exactly the candidate interface named by a coordinate."""

    mcvp = profile == "on"
    interface = coordinate["interface"]
    if interface == "scalar":
        lowered_call = lambda: integrated.evaluate_selected_action_jit.lower(
            *inputs, mcvp_enabled=mcvp
        )
    elif interface == "batch":
        lowered_call = lambda: batch.evaluate_selected_action_batch_jit.lower(
            *inputs, mcvp_enabled=mcvp
        )
    elif interface == "current_envelope":
        function = jax.jit(integrated._classify_current)
        lowered_call = lambda: function.lower(*inputs)
    elif interface == "historical_envelope":
        function = jax.jit(
            integrated.historical_streaming.compile_streaming_history_pair
            if coordinate["scenario"].startswith("historical_pair_rank_")
            else integrated.historical_streaming.compile_streaming_history
        )
        lowered_call = lambda: function.lower(*inputs)
    else:
        raise ValueError(f"unsupported interface {interface}")
    started = time.perf_counter_ns()
    lowered = lowered_call()
    lowering = (time.perf_counter_ns() - started) / 1e9
    started = time.perf_counter_ns()
    executable = lowered.compile()
    compilation = (time.perf_counter_ns() - started) / 1e9
    return executable, {
        "lowering_seconds": lowering,
        "compilation_seconds": compilation,
        "xla_memory_analysis": common.memory_analysis(executable),
    }


def _scalar_equal(actual, expected) -> dict[str, Any]:
    """Compare every scalar result field and every retained-state leaf."""

    fields = {
        name: bool(
            np.array_equal(
                np.asarray(getattr(actual, name)), np.asarray(getattr(expected, name))
            )
        )
        for name in contract.SCALAR_FIELDS
    }
    state = common.trees_equal(actual.state, expected.state, jax, np)
    return {
        "matches": all(fields.values()) and state,
        "all_named_fields_exact": all(fields.values()),
        "field_equality": fields,
        "retained_state_exact": state,
    }


def _batch_expected(roles):
    """Stack fresh scalar expectations into the complete batch field contract."""

    scalar = [row["expected_scalar_result"] for row in roles]
    direct = (
        "follows",
        "violates",
        "valid_input",
        "protocol_valid",
        "chronology_exact",
        "direct_context_valid",
        "accepted_complete",
        "historical_valid",
        "historical_complete",
        "current_complete",
        "compact_complete",
        "plan_complete",
        "used_full_rebuild",
        "solved_root_count",
        "historical_pass_count",
        "current_rectangle_count",
        "current_scan_cost",
        "current_backend_id",
    )
    fields = {name: np.stack([getattr(row, name) for row in scalar]) for name in direct}
    fields.update(
        {
            "failure_bits": np.zeros((len(roles),), dtype=np.uint16),
            "execution_active": np.ones((len(roles),), dtype=np.bool_),
            "request_action_valid": np.stack([row.action_valid for row in scalar]),
            "semantic_scheduled": np.ones((len(roles),), dtype=np.bool_),
            "final_complete": np.stack([row.valid_input for row in scalar]),
        }
    )
    state = fixture_tools.stack_host([row.state for row in scalar], jax, np)
    return fields, state


def _batch_equal(actual, inputs, roles, coordinate) -> dict[str, Any]:
    """Compare all batch fields, retained states, lanes, and slot scheduling."""

    expected, state = _batch_expected(roles)
    fields = {
        name: bool(np.array_equal(np.asarray(getattr(actual, name)), value))
        for name, value in expected.items()
    }
    slot_count = int(actual.downstream_slot_count) == len(roles)
    retained = common.trees_equal(actual.next_carry.retained, state, jax, np)
    lanes = common.trees_equal(actual.next_carry.lanes, inputs[0].lanes, jax, np)
    observed_roles = [row.get("role") for row in roles]
    expected_roles = list(coordinate["lane_roles"])
    scatter = coordinate.get("scatter_contract")
    order = observed_roles == expected_roles
    scatter_exact = isinstance(scatter, dict) and (
        scatter.get("expected_lane_roles") == expected_roles
    )
    return {
        "matches": all(fields.values())
        and slot_count
        and retained
        and lanes
        and order
        and scatter_exact,
        "all_named_fields_exact": all(fields.values()),
        "field_equality": fields,
        "downstream_slot_count_exact": slot_count,
        "retained_state_exact": retained,
        "archive_lanes_exactly_unchanged": lanes,
        "per_lane_role_order_exact": order,
        "scatter_contract_exact": scatter_exact,
        "observed_lane_roles": observed_roles,
        "expected_lane_roles": expected_roles,
    }


def _current_equal(actual, expected) -> dict[str, Any]:
    """Compare every current-fold field including work and backend evidence."""

    repeat = common.trees_equal(actual, expected["expected_fold"], jax, np)
    if expected["workload"]["expected_valid"]:
        return {
            "matches": repeat,
            "complete_fold_tree_exact": repeat,
            "literal_invalid_fold_exact": None,
        }
    observed = {
        "valid_input": bool(actual.valid_input),
        "satisfiable": bool(actual.satisfiable),
        "universal_rule_violation_all_false": not bool(
            np.any(np.asarray(actual.universal_rule_violation))
        ),
        "final_follow": bool(actual.final_follow),
        "final_violation": bool(actual.final_violation),
        "universal_final_violation": bool(actual.universal_final_violation),
        "rectangle_count": int(actual.rectangle_count),
        "scan_cost": int(actual.scan_cost),
        "backend_id": int(actual.backend_id),
    }
    literal = {
        "valid_input": False,
        "satisfiable": False,
        "universal_rule_violation_all_false": True,
        "final_follow": False,
        "final_violation": False,
        "universal_final_violation": False,
        "rectangle_count": -1,
        "scan_cost": -1,
        "backend_id": -1,
    }
    exact = observed == literal
    return {
        "matches": exact and repeat,
        "complete_fold_tree_exact": repeat,
        "literal_invalid_fold_exact": exact,
        "literal_invalid_fold_expected": literal,
        "literal_invalid_fold_observed": observed,
        "literal_expectation_not_candidate_generated": True,
    }


def _historical_equal(actual, expected) -> dict[str, Any]:
    """Compare the complete retained historical compilation tree."""

    matches = common.trees_equal(
        actual, expected["expected_compilation"], jax, np
    )
    return {"matches": matches, "complete_compilation_tree_exact": matches}


def validate_output(actual, inputs, expected, coordinate):
    """Validate complete result, state, and workload at the timed interface."""

    interface = coordinate["interface"]
    if interface == "scalar":
        return _scalar_equal(actual, expected[0]["expected_scalar_result"])
    if interface == "batch":
        return _batch_equal(actual, inputs, expected, coordinate)
    if interface == "current_envelope":
        return _current_equal(actual, expected)
    return _historical_equal(actual, expected)


def _projection(actual, coordinate):
    """Return named lossless semantic/state projection for one interface."""

    if coordinate["interface"] == "scalar":
        return common.named_projection(
            actual, contract.SCALAR_FIELDS, actual.state, jax, np
        )
    if coordinate["interface"] == "batch":
        return common.named_projection(
            actual, contract.BATCH_FIELDS, actual.next_carry.retained, jax, np
        )
    return {
        "sha256": common.tree_digest(actual, jax, np),
        "complete_private_output_tree": True,
    }


def run_fixture(args, before, argv):
    """Build one profile bundle with authority and exact fixture evidence."""

    modules = initialize_worker()
    started = time.perf_counter_ns()
    built = fixture_tools.write_bundle(
        args.fixture_output,
        args.profile,
        args.fixture_contract,
        _MAX_CORPUS,
        modules,
        contract,
        common,
        authority_tools,
        envelope_tools,
        sync,
    )
    construction = (time.perf_counter_ns() - started) / 1e9
    after = _provenance(argv)
    unchanged = before == after and before["manifest_sha256"] == args.source_manifest
    failures = [] if unchanged else [{"phase": "source_provenance_changed"}]
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "worker_role": "fixture",
        "identity": args.identity,
        "status": contract.FIXTURE_READY if not failures else contract.FAILED,
        **built,
        "profile": args.profile,
        "fixture_contract": args.fixture_contract,
        "fixture_contract_sha256": args.identity["fixture_contract_sha256"],
        "construction_seconds": construction,
        "startup_import_seconds": _startup_seconds(),
        "source_provenance_before": before,
        "source_provenance_after": after,
        "source_manifest_sha256_before": before["manifest_sha256"],
        "source_manifest_sha256_after": after["manifest_sha256"],
        "source_provenance_unchanged": unchanged,
        "environment": _environment(),
        "process_lifetime_high_water_rss": common.rss(resource.RUSAGE_SELF),
        "failures": failures,
    }


def _load_coordinate(args):
    """Load, validate, and assemble one exact host coordinate."""

    bundle = fixture_tools.read_bundle(
        args.fixture_input,
        args.fixture_sha256,
        args.identity["fixture_byte_length"],
        args.profile,
        args.fixture_contract,
        contract,
    )
    inputs, workload, expected = fixture_tools.coordinate_input(
        bundle,
        args.coordinate,
        {"batch": batch, "jax": jax, "np": np, "contract": contract},
    )
    return bundle, inputs, workload, expected


def run_timing(args, before, argv):
    """Measure one complete candidate call before any comparator process."""

    initialize_worker()
    phase_memory = {"after_import": common.rss(resource.RUSAGE_SELF)}
    started = time.perf_counter_ns()
    _, host_inputs, workload, expected = _load_coordinate(args)
    input_seconds = (time.perf_counter_ns() - started) / 1e9
    input_bytes = common.tree_nbytes(host_inputs, jax, np)
    phase_memory["after_host_input"] = common.rss(resource.RUSAGE_SELF)
    started = time.perf_counter_ns()
    device_inputs = sync(jax.device_put(host_inputs))
    transfer = (time.perf_counter_ns() - started) / 1e9
    phase_memory["after_device_input"] = common.rss(resource.RUSAGE_SELF)
    device_phases = {"after_device_input": common.device_memory(jax)}
    executable, compilation = _compile(device_inputs, args.coordinate, args.profile)
    phase_memory["after_compilation"] = common.rss(resource.RUSAGE_SELF)
    device_phases["after_compilation"] = common.device_memory(jax)
    actual, measurement, failures = common.measure_executable(
        executable, device_inputs, args, sync, jax, np
    )
    if args.coordinate["interface"] in ("scalar", "batch") and (
        workload.get("workload_validation", {}).get("matches") is not True
    ):
        failures.append({"phase": "literal_workload_contract"})
    validation, projection = None, None
    if actual is not None:
        validation = validate_output(actual, host_inputs, expected, args.coordinate)
        projection = _projection(actual, args.coordinate)
        measurement["post_timing_validation_projection"] = projection
        measurement["post_timing_validation_output_logical_bytes"] = (
            common.tree_nbytes(actual, jax, np)
        )
        measurement["projection_and_full_output_digests_have_distinct_domains"] = True
        if not validation["matches"]:
            failures.append({"phase": "workload_result_state_validation"})
    after = _provenance(argv)
    unchanged = before == after and before["manifest_sha256"] == args.source_manifest
    if not unchanged:
        failures.append({"phase": "source_provenance_changed"})
    phase_memory["final"] = common.rss(resource.RUSAGE_SELF)
    device_phases["final"] = common.device_memory(jax)
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "worker_role": "timing",
        "identity": args.identity,
        "status": contract.TIMING_MEASURED if not failures else contract.FAILED,
        "coordinate": args.coordinate,
        "profile": args.profile,
        "fixture_sha256": args.fixture_sha256,
        "timed_interface": args.coordinate["interface"],
        "parallel_execution_claim": False,
        "parallel_width": None,
        "semantic_width": args.width,
        "requested_warmups": args.warmups,
        "requested_repetitions": args.repetitions,
        "requested_deadline_seconds": args.deadline_seconds,
        "timed_boundary": "one complete compiled call at the named candidate interface",
        "excluded_from_timing": [
            "startup/imports",
            "fixture/input construction",
            "host-device transfer",
            "lowering/compilation",
            "two validation calls and transfers",
            "all scalar/component/protected comparators",
        ],
        "startup_import_seconds": _startup_seconds(),
        "input_construction_seconds": input_seconds,
        "host_to_device_seconds": transfer,
        "host_to_device_logical_input_bytes": input_bytes,
        "compilation": compilation,
        "measurement": measurement,
        "workload_contract": workload,
        "post_timing_validation": validation,
        "source_provenance_before": before,
        "source_provenance_after": after,
        "source_manifest_sha256_before": before["manifest_sha256"],
        "source_manifest_sha256_after": after["manifest_sha256"],
        "source_provenance_unchanged": unchanged,
        "environment": _environment(),
        "process_lifetime_high_water_rss_by_phase": phase_memory,
        "backend_allocator_statistics_by_phase": device_phases,
        "simultaneous_process_and_device_peak_available": False,
        "failures": failures,
    }


def _scalar_batch_parity(inputs, actual, roles, profile, coordinate):
    """Run fresh scalar calls and compare every field/state to batch output."""

    carry, actions, _ = inputs
    results = []
    for lane_id in range(actions.shape[0]):
        lane = jax.tree.map(lambda leaf: leaf[lane_id], carry.lanes)
        state = jax.tree.map(lambda leaf: leaf[lane_id], carry.retained)
        results.append(
            sync(
                integrated.evaluate_selected_action_jit(
                    lane, actions[lane_id], state, mcvp_enabled=profile == "on"
                )
            )
        )
    fresh_roles = [
        {**role, "expected_scalar_result": result}
        for role, result in zip(roles, results, strict=True)
    ]
    return _batch_equal(actual, inputs, fresh_roles, coordinate)


def _current_dense_parity(inputs, actual, expected):
    """Compare valid streaming folds with the exact dense current classifier."""

    fold_exact = _current_equal(actual, expected)["matches"]
    if not expected["workload"]["expected_valid"]:
        return _current_equal(actual, expected)
    plan, context, frame, action, capacity_fit = inputs
    classifier = integrated.historical_adapter.selected_classifier
    dense = sync(
        classifier.classify_dense_action_with_context(
            plan,
            context=context,
            frame_id=frame,
            selected_action_id=action,
            capacity_fit=capacity_fit,
        )
    )
    fields = (
        "valid_input",
        "satisfiable",
        "universal_rule_violation",
        "final_follow",
        "final_violation",
        "universal_final_violation",
    )
    exact = all(
        np.array_equal(
            np.asarray(getattr(actual, name)), np.asarray(getattr(dense, name))
        )
        for name in fields
    )
    return {
        "matches": fold_exact and exact,
        "complete_fold_tree_exact": fold_exact,
        "dense_semantic_fields_exact": exact,
    }


def _historical_frozen_parity(inputs, actual, expected):
    """Compare retained derived relations and stage zero with frozen families."""

    value = inputs[0]
    complete = _historical_equal(actual, expected)["matches"]
    frozen = sync(integrated.factorized.compile_factorized_history_bucketed(value))
    families = frozen.family_words
    relations = (
        families[:, 0] & ~(families[:, 1] | families[:, 2]),
        families[:, 3],
        families[:, 2] | families[:, 4],
    )
    observed = (
        actual.effective_focus_words,
        actual.good_touch_words,
        actual.source_words_by_transition,
    )
    relation_exact = all(
        np.array_equal(np.asarray(left), np.asarray(right))
        for left, right in zip(observed, relations, strict=True)
    )
    cut = jnp.zeros((1, integrated.factorized.SOURCE_CAPACITY), dtype=jnp.bool_)
    expected_pass = sync(integrated.factorized.query_compiled_history(frozen, cut))
    actual_pass = sync(integrated.historical_streaming.stage0_pass(actual))
    pass_fields = {
        name: bool(
            np.array_equal(
                np.asarray(getattr(actual_pass, name)),
                np.asarray(getattr(expected_pass, name)),
            )
        )
        for name in actual_pass._fields
    }
    pass_exact = all(pass_fields.values())
    return {
        "matches": complete and relation_exact and pass_exact,
        "complete_compilation_tree_exact": complete,
        "derived_relations_exact": relation_exact,
        "stage_zero_exact": pass_exact,
        "stage_zero_field_equality": pass_fields,
    }


def run_parity(args, before, argv):
    """Recompute candidate first, then run the applicable fresh comparator."""

    initialize_worker()
    _, host_inputs, _, expected = _load_coordinate(args)
    device_inputs = sync(jax.device_put(host_inputs))
    executable, compilation = _compile(device_inputs, args.coordinate, args.profile)
    actual = sync(executable(*device_inputs))
    host_actual = jax.device_get(actual)
    digest = common.tree_digest(host_actual, jax, np)
    digest_matches = digest == args.expected_output_sha256
    interface = args.coordinate["interface"]
    if interface == "scalar":
        parity = _scalar_equal(host_actual, expected[0]["expected_scalar_result"])
    elif interface == "batch":
        parity = _scalar_batch_parity(
            device_inputs, actual, expected, args.profile, args.coordinate
        )
    elif interface == "current_envelope":
        parity = _current_dense_parity(device_inputs, actual, expected)
    else:
        parity = _historical_frozen_parity(device_inputs, actual, expected)
    failures = []
    if not digest_matches:
        failures.append({"phase": "timing_worker_output_digest"})
    if not parity["matches"]:
        failures.append({"phase": "scalar_or_component_parity"})
    after = _provenance(argv)
    unchanged = before == after and before["manifest_sha256"] == args.source_manifest
    if not unchanged:
        failures.append({"phase": "source_provenance_changed"})
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "worker_role": "parity",
        "identity": args.identity,
        "status": contract.PARITY_CONFIRMED if not failures else contract.FAILED,
        "coordinate": args.coordinate,
        "profile": args.profile,
        "fixture_sha256": args.fixture_sha256,
        "timing_worker_validation_output_sha256": args.expected_output_sha256,
        "comparator_candidate_output_sha256": digest,
        "timing_worker_output_matches": digest_matches,
        "candidate_compilation_excluded": compilation,
        "parity": parity,
        "candidate_executed_before_comparator_in_this_worker": True,
        "source_provenance_before": before,
        "source_provenance_after": after,
        "source_manifest_sha256_before": before["manifest_sha256"],
        "source_manifest_sha256_after": after["manifest_sha256"],
        "source_provenance_unchanged": unchanged,
        "environment": _environment(),
        "process_lifetime_high_water_rss": common.rss(resource.RUSAGE_SELF),
        "failures": failures,
    }


def _selected_lanes(inputs, coordinate):
    """Yield scalar lane/action/state triples in exact scatter order."""

    if coordinate["interface"] == "scalar":
        return [inputs]
    carry, actions, _ = inputs
    return [
        (
            jax.tree.map(lambda leaf, i=index: leaf[i], carry.lanes),
            actions[index],
            jax.tree.map(lambda leaf, i=index: leaf[i], carry.retained),
        )
        for index in range(actions.shape[0])
    ]


def run_protected(args, before, argv):
    """Compare candidate public bits with protected HSM in the final worker role."""

    initialize_worker()
    from obl.obl_train.conventions.h_group.projections.selected import (
        evaluate_selected_action as evaluate_protected,
    )

    _, host_inputs, _, _ = _load_coordinate(args)
    inputs = sync(jax.device_put(host_inputs))
    executable, candidate_compilation = _compile(
        inputs, args.coordinate, args.profile
    )
    actual = sync(executable(*inputs))
    candidate_digest = common.tree_digest(jax.device_get(actual), jax, np)
    digest_matches = candidate_digest == args.expected_output_sha256
    lanes = _selected_lanes(inputs, args.coordinate)
    protected_jit = jax.jit(
        lambda lane, action: evaluate_protected(
            lane,
            selected_action_id=action,
            num_players=5,
            mcvp_enabled=args.profile == "on",
        )
    )
    started = time.perf_counter_ns()
    lowered = protected_jit.lower(lanes[0][0], lanes[0][1])
    lowering = (time.perf_counter_ns() - started) / 1e9
    started = time.perf_counter_ns()
    protected_executable = lowered.compile()
    compilation = (time.perf_counter_ns() - started) / 1e9
    protected = []
    elapsed = []
    for lane, action, _ in lanes:
        started = time.perf_counter_ns()
        value = sync(protected_executable(lane, action))
        elapsed.append((time.perf_counter_ns() - started) / 1e9)
        protected.append(value)
    scalar_interface = args.coordinate["interface"] == "scalar"
    observed_follows = [actual.follows] if scalar_interface else actual.follows
    observed_violates = [actual.violates] if scalar_interface else actual.violates
    public = all(
        np.array_equal(np.asarray(follows), np.asarray(reference.follows))
        and np.array_equal(np.asarray(violates), np.asarray(reference.violates))
        for follows, violates, reference in zip(
            observed_follows, observed_violates, protected, strict=True
        )
    )
    parity = {
        "matches": public,
        "public_follow_violation_exact": public,
        "lane_count": len(lanes),
        "timing_worker_validation_output_sha256": args.expected_output_sha256,
        "protected_worker_candidate_output_sha256": candidate_digest,
        "timing_worker_output_matches": digest_matches,
        "candidate_compilation_excluded": candidate_compilation,
        "protected_execution_seconds_excluded_from_candidate_timing": elapsed,
        "protected_lowering_seconds_excluded_from_candidate_timing": lowering,
        "protected_compilation_seconds_excluded_from_candidate_timing": compilation,
        "protected_compiler_memory_excluded": common.memory_analysis(
            protected_executable
        ),
        "protected_timing_is_not_candidate_performance_evidence": True,
    }
    after = _provenance(argv)
    unchanged = before == after and before["manifest_sha256"] == args.source_manifest
    failures = []
    if not digest_matches:
        failures.append({"phase": "timing_worker_output_digest"})
    if not public:
        failures.append({"phase": "protected_public_parity"})
    if not unchanged:
        failures.append({"phase": "source_provenance_changed"})
    return {
        "schema_version": contract.SCHEMA_VERSION,
        "candidate": contract.CANDIDATE_ID,
        "worker_role": "protected",
        "identity": args.identity,
        "status": contract.PROTECTED_CONFIRMED if not failures else contract.FAILED,
        "coordinate": args.coordinate,
        "profile": args.profile,
        "fixture_sha256": args.fixture_sha256,
        "timing_worker_validation_output_sha256": args.expected_output_sha256,
        "comparator_candidate_output_sha256": candidate_digest,
        "timing_worker_output_matches": digest_matches,
        "parity": parity,
        "candidate_executed_before_protected_comparator_in_this_worker": True,
        "source_provenance_before": before,
        "source_provenance_after": after,
        "source_manifest_sha256_before": before["manifest_sha256"],
        "source_manifest_sha256_after": after["manifest_sha256"],
        "source_provenance_unchanged": unchanged,
        "environment": _environment(),
        "process_lifetime_high_water_rss": common.rss(resource.RUSAGE_SELF),
        "failures": failures,
    }
