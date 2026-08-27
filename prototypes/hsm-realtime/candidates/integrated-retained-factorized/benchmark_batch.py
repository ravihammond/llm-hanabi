"""PROTOTYPE: fresh-process evidence for the direct integrated batch API.

Measures the scalar ``lax.map`` schedule at widths 1, 2, 4, and 8 in fresh
workers with hard timeouts. Latency is synchronized whole-batch latency; only
the separately named throughput metric divides width by time.

Use a separate invocation with ``--mcvp-enabled`` for the static MCVP-on profile.
This is diagnostic evidence, not a qualifying benchmark or approval.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Sequence

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
_LAUNCH_EPOCH_ENV = "INTEGRATED_BATCH_LAUNCH_EPOCH_NS"
_CORPUS_PATH = _HERE.parent.parent / "validation/max-history-corpus/corpus.json"
_SUPPORTED_WIDTHS = (1, 2, 4, 8)
_SUPPORTED_SCENARIOS = ("ordinary", "mixed", "late", "repair_mixed")
_COMMON_FIELDS = (
    "follows",
    "violates",
    "valid_input",
    "protocol_valid",
    "chronology_exact",
    "accepted_complete",
    "historical_valid",
    "current_complete",
    "compact_complete",
    "used_full_rebuild",
    "solved_root_count",
    "historical_pass_count",
)

jax = None
jnp = None
jaxlib = None
np = None
batch = None
fixture = None
_MODULE_READY_EPOCH_NS = None


def _load(path: Path, name: str):
    """Load one candidate module under an isolated benchmark name."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = _load(_HERE / "benchmark_batch_common.py", "integrated_batch_benchmark_common")
fixture_tools = _load(
    _HERE / "benchmark_batch_fixtures.py", "integrated_batch_benchmark_fixtures"
)


def _initialize_worker(*, needs_fixture: bool = False) -> None:
    """Import JAX and requested candidate code only inside a fresh worker."""

    global jax, jnp, jaxlib, np, batch, fixture, _MODULE_READY_EPOCH_NS
    import jax as imported_jax
    import jax.numpy as imported_jnp
    import jaxlib as imported_jaxlib
    import numpy as imported_numpy

    jax = imported_jax
    jnp = imported_jnp
    jaxlib = imported_jaxlib
    np = imported_numpy
    batch = _load(_HERE / "batch.py", "bench_integrated_direct_batch")
    if needs_fixture:
        fixture = _load(
            _HERE.parent / "integrated-dense-engine" / "trusted_fixture.py",
            "bench_integrated_batch_fixture",
        )
    _MODULE_READY_EPOCH_NS = time.time_ns()


def _sync(tree: Any) -> Any:
    """Synchronize every device leaf and return the original pytree."""

    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()
    return tree


def _timed(function: Callable[[], Any]) -> tuple[float, Any, dict | None]:
    """Synchronously time one callable and retain Python failures."""

    started = time.perf_counter_ns()
    try:
        value = _sync(function())
    except Exception as error:  # Failures are benchmark evidence.
        elapsed = (time.perf_counter_ns() - started) / 1e9
        return (
            elapsed,
            None,
            {
                "type": type(error).__name__,
                "message": str(error),
            },
        )
    return (time.perf_counter_ns() - started) / 1e9, value, None


def _semantic_projection(result: Any, state: Any) -> dict:
    """Delegate the named cross-path projection to the import-light helper."""

    return common.semantic_projection(result, state, _COMMON_FIELDS, jax, np)


def _compile_candidate(inputs: tuple[Any, Any, Any], mcvp_enabled: bool):
    """Lower and compile one width/profile direct batch executable."""

    carry, actions, active = inputs
    started = time.perf_counter_ns()
    lowered = batch.evaluate_selected_action_batch_jit.lower(
        carry, actions, active, mcvp_enabled=mcvp_enabled
    )
    lowering = (time.perf_counter_ns() - started) / 1e9
    started = time.perf_counter_ns()
    executable = lowered.compile()
    compilation = (time.perf_counter_ns() - started) / 1e9
    return executable, {
        "lowering_seconds": lowering,
        "compilation_seconds": compilation,
        "xla_memory_analysis": common.memory_analysis(executable),
    }


def _compile_scalar_vmap(inputs: tuple[Any, Any, Any], mcvp_enabled: bool):
    """Lower the explicit full-vmap scalar selected wrapper baseline."""

    carry, actions, _ = inputs

    def one(lane, action, state):
        return batch.integrated.evaluate_selected_action(
            lane, action, state, mcvp_enabled=mcvp_enabled
        )

    compiled = jax.jit(jax.vmap(one))
    started = time.perf_counter_ns()
    lowered = compiled.lower(carry.lanes, actions, carry.retained)
    lowering = (time.perf_counter_ns() - started) / 1e9
    started = time.perf_counter_ns()
    executable = lowered.compile()
    compilation = (time.perf_counter_ns() - started) / 1e9
    return (
        executable,
        (carry.lanes, actions, carry.retained),
        {
            "lowering_seconds": lowering,
            "compilation_seconds": compilation,
            "xla_memory_analysis": common.memory_analysis(executable),
        },
    )


def _validate_workload(
    actual: Any, scenario_meta: dict, inputs: Any
) -> tuple[dict, list]:
    """Check validity, ordinary chronology, and intended history heterogeneity."""

    solved = np.asarray(actual.solved_root_count)
    passes = np.asarray(actual.historical_pass_count)
    expected_passes = np.asarray(scenario_meta["expected_historical_pass_counts"])
    expected_solved = np.asarray(scenario_meta["expected_solved_root_counts"])
    expected_full = np.asarray(scenario_meta["expected_used_full_rebuild"])
    observed = np.asarray(inputs[0].retained.observed_boundary)
    expected_observed = np.asarray(scenario_meta["expected_input_observed_boundaries"])
    boundaries = np.asarray(inputs[0].lanes.archive.transition_count)
    expected_boundaries = np.asarray(scenario_meta["boundaries"])
    lanes_equal = common.trees_array_equal(
        actual.next_carry.lanes, inputs[0].lanes, jax, np
    )
    stages = (
        "execution_active",
        "request_action_valid",
        "semantic_scheduled",
        "protocol_valid",
        "chronology_exact",
        "accepted_complete",
        "historical_valid",
        "historical_complete",
        "current_complete",
        "compact_complete",
        "plan_complete",
        "final_complete",
        "valid_input",
    )
    checks = {
        "all_active_and_complete": all(
            bool(np.all(getattr(actual, name))) for name in stages
        ),
        "all_failure_bits_zero": bool(np.all(np.asarray(actual.failure_bits) == 0)),
        "full_rebuild_lanes_match_scenario": bool(
            np.array_equal(np.asarray(actual.used_full_rebuild), expected_full)
        ),
        "solved_root_counts_match_scenario": bool(
            np.array_equal(solved, expected_solved)
        ),
        "historical_pass_counts_match_scenario": bool(
            np.array_equal(passes, expected_passes)
        ),
        "input_observed_boundaries_match_scenario": bool(
            np.array_equal(observed, expected_observed)
        ),
        "archive_transition_counts_match_scenario": bool(
            np.array_equal(boundaries, expected_boundaries)
        ),
        "next_carry_lanes_exactly_unchanged": lanes_equal,
        "observed_historical_pass_counts": passes.tolist(),
        "observed_solved_root_counts": solved.tolist(),
    }
    failed = [
        name for name, value in checks.items() if isinstance(value, bool) and not value
    ]
    return checks, [{"phase": "workload_contract", "check": name} for name in failed]


def _scalar_parity(inputs: tuple[Any, ...], actual: Any, mcvp_enabled: bool):
    """Compare named semantic/state projections with the frozen scalar path."""

    carry, actions, active = inputs
    lane0 = jax.tree.map(lambda leaf: leaf[0], carry.lanes)
    state0 = jax.tree.map(lambda leaf: leaf[0], carry.retained)
    started = time.perf_counter_ns()
    lowered = batch.integrated.evaluate_selected_action_jit.lower(
        lane0, actions[0], state0, mcvp_enabled=mcvp_enabled
    )
    lowering = (time.perf_counter_ns() - started) / 1e9
    started = time.perf_counter_ns()
    executable = lowered.compile()
    compilation = (time.perf_counter_ns() - started) / 1e9
    results = []
    execution = []
    for lane_id in range(actions.shape[0]):
        lane = jax.tree.map(lambda leaf: leaf[lane_id], carry.lanes)
        state = jax.tree.map(lambda leaf: leaf[lane_id], carry.retained)
        elapsed, result, error = _timed(
            lambda lane=lane, state=state, lane_id=lane_id: executable(
                lane, actions[lane_id], state
            )
        )
        execution.append(elapsed)
        if error is not None:
            return {
                "matches": False,
                "failure": error,
                "lowering_seconds_excluded": lowering,
                "compilation_seconds_excluded": compilation,
                "execution_samples_seconds_excluded": execution,
            }
        results.append(jax.device_get(result))
    stacked = actual._replace(
        **{
            name: np.stack([getattr(row, name) for row in results])
            for name in _COMMON_FIELDS
        }
    )
    scalar_state = fixture_tools.stack_host([row.state for row in results], jax, np)
    batch_projection = _semantic_projection(actual, actual.next_carry.retained)
    scalar_projection = _semantic_projection(stacked, scalar_state)
    field_equal = all(
        np.array_equal(
            np.asarray(getattr(actual, name)), np.asarray(getattr(stacked, name))
        )
        for name in _COMMON_FIELDS
    )
    state_equal = common.trees_array_equal(
        actual.next_carry.retained, scalar_state, jax, np
    )
    matches = bool(np.all(np.asarray(active))) and field_equal and state_equal
    return {
        "matches": matches,
        "common_fields_exact_array_equal": field_equal,
        "retained_state_exact_array_equal": state_equal,
        "batch_projection": batch_projection,
        "scalar_projection": scalar_projection,
        "lowering_seconds_excluded": lowering,
        "compilation_seconds_excluded": compilation,
        "execution_samples_seconds_excluded": execution,
        "xla_memory_analysis_excluded": common.memory_analysis(executable),
        "oracle": "frozen integrated scalar candidate, not protected HSM",
    }


def _provenance() -> dict:
    """Return the shared complete source manifest."""

    return common.provenance(_REPO, _HERE)


def _startup_seconds() -> float | None:
    """Return launcher-to-import completion time when supervised."""

    launch = os.environ.get(_LAUNCH_EPOCH_ENV)
    if launch is None:
        return None
    return (_MODULE_READY_EPOCH_NS - int(launch)) / 1e9


def _run_worker(args, provenance_before: dict) -> dict:
    """Build, compile, measure, validate, and describe one coordinate."""

    started = time.perf_counter_ns()
    values = fixture_tools.read_bundle(args.fixture_input, args.fixture_sha256)
    host_inputs, scenario_meta = fixture_tools.build_scenario(
        values, args.width, args.scenario, jax, np, batch
    )
    input_construction = (time.perf_counter_ns() - started) / 1e9
    rss_after_input = common.rss(resource.RUSAGE_SELF)
    transfer, device_inputs, error = _timed(lambda: jax.device_put(host_inputs))
    if error is not None:
        raise RuntimeError(f"initial host-to-device transfer failed: {error}")
    executable, compilation = _compile_candidate(device_inputs, args.mcvp_enabled)
    actual, measurement, failures = common.measure_executable(
        executable,
        device_inputs,
        args,
        _sync,
        jax,
        np,
        lambda result: _semantic_projection(result, result.next_carry.retained),
    )
    workload = None
    rss_after_candidate = common.rss(resource.RUSAGE_SELF)
    device_after_candidate = common.device_memory(jax)
    if actual is not None:
        workload, workload_failures = _validate_workload(
            actual, scenario_meta, host_inputs
        )
        failures.extend(workload_failures)
    provenance_after = _provenance()
    source_unchanged = (
        provenance_before == provenance_after
        and provenance_before["manifest_sha256"] == args.source_manifest_sha256
    )
    if not source_unchanged:
        failures.append({"phase": "source_provenance_changed"})
    return {
        "schema_version": 1,
        "worker_role": "timing",
        "status": (
            "MEASURED_DIAGNOSTIC_PENDING_INDEPENDENT_REVIEW"
            if not failures
            else "FAILED_DIAGNOSTIC"
        ),
        "candidate": "integrated-retained-factorized-direct-batch",
        "funnel_status": "CONCEPTUAL",
        "timed_boundary": (
            "complete evaluate_selected_action_batch executable call including "
            "retained chronology update, semantics, and state selection"
        ),
        "excluded_from_timed_boundary": [
            "worker startup/imports",
            "fixture/input construction",
            "host-device transfers",
            "lowering and compilation",
            "two post-timing validation repeats and their output transfers",
            "scalar parity",
        ],
        "width": args.width,
        "scenario": args.scenario,
        "fixture_sha256": args.fixture_sha256,
        "mcvp_enabled_static_profile": args.mcvp_enabled,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "startup_import_seconds_from_launcher": _startup_seconds(),
        "input_construction_seconds": input_construction,
        "initial_host_to_device_seconds_excluded": transfer,
        "scenario_contract": scenario_meta,
        "known_static_work_envelope": fixture_tools.work_envelope(
            args.width, scenario_meta
        ),
        "candidate_compilation": compilation,
        "measurement": measurement,
        "workload_validation": workload,
        "scalar_output_parity": "separate supervised post-timing worker",
        "timeout_contract": {
            "whole_worker_timeout_expected_from_launcher": _startup_seconds()
            is not None,
            "per_call_hard_timeout_implemented": False,
            "deadline_exceedances_are_not_timeouts": True,
        },
        "process_lifetime_high_water_rss_through_input": rss_after_input,
        "process_lifetime_high_water_rss_through_candidate": rss_after_candidate,
        "process_lifetime_high_water_rss_final": common.rss(resource.RUSAGE_SELF),
        "backend_allocator_lifetime_statistics_after_candidate": device_after_candidate,
        "backend_allocator_lifetime_statistics_final": common.device_memory(jax),
        "simultaneous_process_and_device_peak_available": False,
        "environment": common.environment(jax, jaxlib),
        "source_manifest_sha256_before": provenance_before["manifest_sha256"],
        "source_manifest_sha256_after": provenance_after["manifest_sha256"],
        "source_provenance_unchanged": source_unchanged,
        "failures": failures,
    }


def _run_fixture_worker(args, before: dict) -> dict:
    """Build exact paired host fixtures outside every timing process."""

    started = time.perf_counter_ns()
    bundle = fixture_tools.write_bundle(
        args.fixture_output,
        _CORPUS_PATH,
        args.fixture_scenarios,
        args.mcvp_enabled,
        jax,
        jnp,
        batch,
        fixture,
        _sync,
    )
    elapsed = (time.perf_counter_ns() - started) / 1e9
    after = _provenance()
    unchanged = (
        before == after and before["manifest_sha256"] == args.source_manifest_sha256
    )
    return {
        "schema_version": 1,
        "worker_role": "fixture",
        "candidate": "integrated-retained-factorized-direct-batch",
        "status": "FIXTURE_READY" if unchanged else "FAILED_DIAGNOSTIC",
        **bundle,
        "mcvp_enabled_static_profile": args.mcvp_enabled,
        "construction_seconds": elapsed,
        "startup_import_seconds_from_launcher": _startup_seconds(),
        "source_manifest_sha256_before": before["manifest_sha256"],
        "source_manifest_sha256_after": after["manifest_sha256"],
        "source_provenance_unchanged": unchanged,
        "process_lifetime_high_water_rss_final": common.rss(resource.RUSAGE_SELF),
        "failures": [] if unchanged else [{"phase": "source_provenance_changed"}],
    }


def _run_parity_worker(args, before: dict) -> dict:
    """Compare batch/scalar outputs in a post-timing fresh process."""

    values = fixture_tools.read_bundle(args.fixture_input, args.fixture_sha256)
    host_inputs, _ = fixture_tools.build_scenario(
        values, args.width, args.scenario, jax, np, batch
    )
    device_inputs = _sync(jax.device_put(host_inputs))
    executable, compilation = _compile_candidate(device_inputs, args.mcvp_enabled)
    _, actual, error = _timed(lambda: executable(*device_inputs))
    if error is not None:
        raise RuntimeError(f"parity batch execution failed: {error}")
    actual = jax.device_get(actual)
    actual_projection = _semantic_projection(actual, actual.next_carry.retained)
    actual_digest = actual_projection["sha256"]
    parity = _scalar_parity(device_inputs, actual, args.mcvp_enabled)
    digest_matches = actual_digest == args.expected_output_sha256
    after = _provenance()
    failures = []
    if not parity["matches"]:
        failures.append({"phase": "scalar_output_parity"})
    if not digest_matches:
        failures.append({"phase": "timing_worker_output_parity"})
    source_unchanged = (
        before == after and before["manifest_sha256"] == args.source_manifest_sha256
    )
    if not source_unchanged:
        failures.append({"phase": "source_provenance_changed"})
    return {
        "schema_version": 1,
        "worker_role": "parity",
        "candidate": "integrated-retained-factorized-direct-batch",
        "status": "PARITY_CONFIRMED" if not failures else "FAILED_DIAGNOSTIC",
        "width": args.width,
        "scenario": args.scenario,
        "mcvp_enabled_static_profile": args.mcvp_enabled,
        "fixture_sha256": args.fixture_sha256,
        "timing_worker_validation_output_sha256": args.expected_output_sha256,
        "parity_validation_output_sha256": actual_digest,
        "timing_worker_validation_output_matches": digest_matches,
        "scalar_output_parity": parity,
        "batch_compilation_excluded": compilation,
        "startup_import_seconds_from_launcher": _startup_seconds(),
        "source_manifest_sha256_before": before["manifest_sha256"],
        "source_manifest_sha256_after": after["manifest_sha256"],
        "source_provenance_unchanged": source_unchanged,
        "process_lifetime_high_water_rss_final": common.rss(resource.RUSAGE_SELF),
        "backend_allocator_lifetime_statistics_final": common.device_memory(jax),
        "failures": failures,
    }


def _run_baseline_worker(args, before: dict) -> dict:
    """Measure the full-vmap scalar wrapper in an isolated fresh process."""

    values = fixture_tools.read_bundle(args.fixture_input, args.fixture_sha256)
    host_inputs, _ = fixture_tools.build_scenario(
        values, args.width, args.scenario, jax, np, batch
    )
    transfer, device_inputs, error = _timed(lambda: jax.device_put(host_inputs))
    if error is not None:
        raise RuntimeError(f"baseline input transfer failed: {error}")
    executable, baseline_inputs, compilation = _compile_scalar_vmap(
        device_inputs, args.mcvp_enabled
    )
    actual, measurement, failures = common.measure_executable(
        executable,
        baseline_inputs,
        args,
        _sync,
        jax,
        np,
        lambda result: _semantic_projection(result, result.state),
    )
    observed_digest = measurement.get("post_timing_validation_output_sha256")
    digest_matches = observed_digest == args.expected_output_sha256
    if actual is not None and not bool(np.all(np.asarray(actual.valid_input))):
        failures.append({"phase": "baseline_valid_input"})
    if not digest_matches:
        failures.append({"phase": "candidate_validation_output_parity"})
    after = _provenance()
    source_unchanged = (
        before == after and before["manifest_sha256"] == args.source_manifest_sha256
    )
    if not source_unchanged:
        failures.append({"phase": "source_provenance_changed"})
    return {
        "schema_version": 1,
        "worker_role": "baseline",
        "candidate": "integrated-retained-factorized-direct-batch",
        "status": (
            "BASELINE_MEASURED_DIAGNOSTIC" if not failures else "FAILED_DIAGNOSTIC"
        ),
        "width": args.width,
        "scenario": args.scenario,
        "mcvp_enabled_static_profile": args.mcvp_enabled,
        "fixture_sha256": args.fixture_sha256,
        "baseline": "jax.jit(jax.vmap(integrated.evaluate_selected_action))",
        "timed_boundary": "complete full-vmap scalar selected wrapper call",
        "candidate_validation_output_sha256": args.expected_output_sha256,
        "baseline_validation_output_sha256": observed_digest,
        "candidate_validation_output_matches": digest_matches,
        "initial_host_to_device_seconds_excluded": transfer,
        "baseline_compilation": compilation,
        "measurement": measurement,
        "excluded_from_timed_boundary": [
            "startup and fixture load",
            "host-device transfer",
            "lowering and compilation",
            "two post-timing validation repeats and output transfers",
        ],
        "startup_import_seconds_from_launcher": _startup_seconds(),
        "source_manifest_sha256_before": before["manifest_sha256"],
        "source_manifest_sha256_after": after["manifest_sha256"],
        "source_provenance_unchanged": source_unchanged,
        "process_lifetime_high_water_rss_final": common.rss(resource.RUSAGE_SELF),
        "backend_allocator_lifetime_statistics_final": common.device_memory(jax),
        "environment": common.environment(jax, jaxlib),
        "failures": failures,
    }


def _parse_worker(arguments: Sequence[str]):
    """Parse one hidden fixture, timing, or parity worker invocation."""

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--worker", action="store_true")
    modes.add_argument("--fixture-worker", action="store_true")
    modes.add_argument("--parity-worker", action="store_true")
    modes.add_argument("--baseline-worker", action="store_true")
    parser.add_argument("--width", type=int)
    parser.add_argument("--scenario", choices=_SUPPORTED_SCENARIOS)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--deadline-seconds", type=float, default=1.0)
    parser.add_argument("--mcvp-enabled", action="store_true")
    parser.add_argument("--fixture-input", type=Path)
    parser.add_argument("--fixture-output", type=Path)
    parser.add_argument("--fixture-scenarios")
    parser.add_argument("--fixture-sha256")
    parser.add_argument("--expected-output-sha256")
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(arguments)
    if args.fixture_worker:
        if args.fixture_output is None or args.fixture_scenarios is None:
            raise ValueError("fixture worker requires output and scenarios")
        scenarios = tuple(args.fixture_scenarios.split(","))
        if not scenarios or len(set(scenarios)) != len(scenarios):
            raise ValueError("fixture scenarios must be nonempty and unique")
        if any(value not in _SUPPORTED_SCENARIOS for value in scenarios):
            raise ValueError("fixture worker received an unsupported scenario")
        args.fixture_scenarios = scenarios
        return args
    if args.width not in _SUPPORTED_WIDTHS or args.scenario is None:
        raise ValueError("timing/parity worker needs a supported width/scenario")
    if args.scenario == "mixed" and args.width == 1:
        raise ValueError("mixed scenario requires width at least two")
    if args.scenario in ("late", "repair_mixed") and args.width != 8:
        raise ValueError("late and repair scenarios use the canonical width eight")
    if args.fixture_input is None or args.fixture_sha256 is None:
        raise ValueError("timing/parity worker requires a verified fixture")
    if (
        args.parity_worker or args.baseline_worker
    ) and args.expected_output_sha256 is None:
        raise ValueError(
            "parity/baseline worker requires the candidate validation digest"
        )
    if args.warmups < 0 or args.repetitions < 1 or args.deadline_seconds <= 0:
        raise ValueError("warmups/repetitions/deadline are invalid")
    return args


def _worker_main(arguments: Sequence[str]) -> int:
    """Always write success or failure evidence for one fresh worker."""

    args = _parse_worker(arguments)
    role = (
        "fixture"
        if args.fixture_worker
        else (
            "parity"
            if args.parity_worker
            else "baseline" if args.baseline_worker else "timing"
        )
    )
    try:
        provenance_before = _provenance()
        if provenance_before["manifest_sha256"] != args.source_manifest_sha256:
            raise RuntimeError("worker source differs from launcher manifest")
        _initialize_worker(needs_fixture=args.fixture_worker)
        if args.fixture_worker:
            payload = _run_fixture_worker(args, provenance_before)
        elif args.parity_worker:
            payload = _run_parity_worker(args, provenance_before)
        elif args.baseline_worker:
            payload = _run_baseline_worker(args, provenance_before)
        else:
            payload = _run_worker(args, provenance_before)
    except Exception as error:  # Preserve worker-side negative evidence.
        payload = {
            "schema_version": 1,
            "status": "FAILED_DIAGNOSTIC",
            "worker_role": role,
            "candidate": "integrated-retained-factorized-direct-batch",
            "funnel_status": "CONCEPTUAL",
            "width": getattr(args, "width", None),
            "scenario": getattr(args, "scenario", None),
            "fixture_sha256": getattr(args, "fixture_sha256", None),
            "mcvp_enabled_static_profile": args.mcvp_enabled,
            "failure": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
            "process_lifetime_high_water_rss_final": common.rss(resource.RUSAGE_SELF),
        }
        if jax is not None:
            payload["backend_allocator_lifetime_statistics_final"] = (
                common.device_memory(jax)
            )
    common.write(args.output, payload)
    print(json.dumps({"status": payload["status"], "output": str(args.output)}))
    successes = ("FIXTURE_READY", "PARITY_CONFIRMED", "BASELINE_MEASURED_DIAGNOSTIC")
    return (
        0
        if payload["status"].startswith("MEASURED") or payload["status"] in successes
        else 1
    )


def _parse_launcher(arguments: Sequence[str]):
    """Parse a fresh-process width/scenario sweep."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--widths", nargs="+", type=int, default=list(_SUPPORTED_WIDTHS)
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=_SUPPORTED_SCENARIOS,
        default=list(_SUPPORTED_SCENARIOS),
    )
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--deadline-seconds", type=float, default=1.0)
    parser.add_argument("--timeout-seconds", type=float, default=1800.0)
    parser.add_argument("--mcvp-enabled", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(arguments)
    if args.widths != sorted(set(args.widths)):
        raise ValueError("widths must be unique and sorted")
    if any(width not in _SUPPORTED_WIDTHS for width in args.widths):
        raise ValueError(f"widths must be drawn from {_SUPPORTED_WIDTHS}")
    if args.scenarios != list(dict.fromkeys(args.scenarios)):
        raise ValueError("scenarios must be unique")
    if not _coordinates(args):
        raise ValueError("requested sweep contains no meaningful coordinates")
    if args.warmups < 0 or args.repetitions < 1:
        raise ValueError("warmups and repetitions are invalid")
    if args.deadline_seconds <= 0 or args.timeout_seconds <= 0:
        raise ValueError("deadline and timeout must be positive")
    try:
        args.output.resolve().relative_to(_REPO)
    except ValueError:
        pass
    else:
        raise ValueError("aggregate output must be outside the repository")
    return args


def _coordinates(args) -> list[tuple[int, str]]:
    """Return every meaningful requested width/scenario coordinate."""

    return [
        (width, scenario)
        for width in args.widths
        for scenario in args.scenarios
        if (
            scenario == "ordinary"
            or (scenario == "mixed" and width >= 2)
            or (scenario in ("late", "repair_mixed") and width == 8)
        )
    ]


def _child_command(mode: str, args, output: Path, **values) -> list[str]:
    """Build one explicit hidden-worker command without shell expansion."""

    command = [sys.executable, str(Path(__file__).resolve()), mode]
    for name, value in values.items():
        command.extend((f"--{name.replace('_', '-')}", str(value)))
    if mode in ("--worker", "--baseline-worker"):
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
    command.extend(("--source-manifest-sha256", args.source_manifest_sha256))
    command.extend(("--output", str(output)))
    if args.mcvp_enabled:
        command.append("--mcvp-enabled")
    return command


def _supervise(command: list[str], output: Path, timeout: float, identity: dict):
    """Delegate one hard-timeout process group to the import-light helper."""

    return common.supervise(
        command, output, timeout, identity, _LAUNCH_EPOCH_ENV, _REPO
    )


def _run_timing_sweep(args, directory: Path, fixture_path: Path, digest: str):
    """Run every timing coordinate before starting any parity process."""

    rows = []
    for sequence, (width, scenario) in enumerate(_coordinates(args), start=1):
        output = directory / f"timing-{scenario}-w{width}.json"
        command = _child_command(
            "--worker",
            args,
            output,
            width=width,
            scenario=scenario,
            fixture_input=fixture_path,
            fixture_sha256=digest,
        )
        rows.append(
            _supervise(
                command,
                output,
                args.timeout_seconds,
                {
                    "phase": "timing",
                    "width": width,
                    "scenario": scenario,
                    "fixture_sha256": digest,
                    "mcvp_enabled_static_profile": args.mcvp_enabled,
                    "sequence_index": sequence,
                },
            )
        )
    return rows


def _attach_baselines(args, directory: Path, fixture_path: Path, digest: str, rows):
    """Run one isolated full-vmap scalar baseline per measured coordinate."""

    sequence = 1 + len(rows)
    for row in rows:
        if not row["status"].startswith("MEASURED"):
            continue
        width, scenario = row["width"], row["scenario"]
        output = directory / f"baseline-{scenario}-w{width}.json"
        expected = row["measurement"]["post_timing_validation_output_sha256"]
        command = _child_command(
            "--baseline-worker",
            args,
            output,
            width=width,
            scenario=scenario,
            fixture_input=fixture_path,
            fixture_sha256=digest,
            expected_output_sha256=expected,
        )
        row["full_vmap_scalar_baseline"] = _supervise(
            command,
            output,
            args.timeout_seconds,
            {
                "phase": "baseline",
                "width": width,
                "scenario": scenario,
                "fixture_sha256": digest,
                "mcvp_enabled_static_profile": args.mcvp_enabled,
                "sequence_index": sequence,
            },
        )
        sequence += 1
    return sequence


def _attach_parity(
    args, directory: Path, fixture_path: Path, digest: str, rows, sequence: int
):
    """Run post-timing scalar parity workers and attach their evidence."""

    for row in rows:
        if not row["status"].startswith("MEASURED"):
            continue
        width, scenario = row["width"], row["scenario"]
        output = directory / f"parity-{scenario}-w{width}.json"
        expected = row["measurement"]["post_timing_validation_output_sha256"]
        command = _child_command(
            "--parity-worker",
            args,
            output,
            width=width,
            scenario=scenario,
            fixture_input=fixture_path,
            fixture_sha256=digest,
            expected_output_sha256=expected,
        )
        parity = _supervise(
            command,
            output,
            args.timeout_seconds,
            {
                "phase": "parity",
                "width": width,
                "scenario": scenario,
                "fixture_sha256": digest,
                "mcvp_enabled_static_profile": args.mcvp_enabled,
                "sequence_index": sequence,
            },
        )
        sequence += 1
        row["post_timing_scalar_parity"] = parity


def _launcher_main(arguments: Sequence[str]) -> int:
    """Run isolated fixture, timing, then parity workers and write JSONL."""

    args = _parse_launcher(arguments)
    provenance_before = _provenance()
    args.source_manifest_sha256 = provenance_before["manifest_sha256"]
    coordinates = _coordinates(args)
    with tempfile.TemporaryDirectory(prefix="integrated-batch-") as temporary:
        directory = Path(temporary)
        fixture_path = directory / "paired-inputs.pkl"
        fixture_output = directory / "fixture.json"
        command = _child_command(
            "--fixture-worker",
            args,
            fixture_output,
            fixture_output=fixture_path,
            fixture_scenarios=",".join(
                dict.fromkeys(scenario for _, scenario in coordinates)
            ),
        )
        fixture_evidence = _supervise(
            command,
            fixture_output,
            args.timeout_seconds,
            {
                "phase": "fixture",
                "mcvp_enabled_static_profile": args.mcvp_enabled,
                "sequence_index": 0,
            },
        )
        if fixture_evidence["status"] == "FIXTURE_READY":
            digest = fixture_evidence["fixture_sha256"]
            results = _run_timing_sweep(args, directory, fixture_path, digest)
            sequence = _attach_baselines(args, directory, fixture_path, digest, results)
            _attach_parity(args, directory, fixture_path, digest, results, sequence)
        else:
            results = []
    provenance_after = _provenance()
    counts = common.summarize_workers(results, fixture_evidence)
    canonical_requested = args.widths == list(
        _SUPPORTED_WIDTHS
    ) and args.scenarios == list(_SUPPORTED_SCENARIOS)
    unchanged = provenance_before == provenance_after
    status = (
        "MEASURED_DIAGNOSTIC_PENDING_INDEPENDENT_REVIEW"
        if counts["worker_or_child_failure_count"] == 0 and unchanged
        else "FAILED_DIAGNOSTIC"
    )
    payload = {
        "schema_version": 1,
        "status": status,
        "candidate": "integrated-retained-factorized-direct-batch",
        "funnel_status": "CONCEPTUAL",
        "raw_format": "one compact JSON object on one physical line",
        "requested_widths": args.widths,
        "requested_scenarios": args.scenarios,
        "scenario_schedule": "ordinary all widths; mixed >=2; late/repair_mixed width 8",
        "mcvp_enabled_static_profile": args.mcvp_enabled,
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "whole_worker_timeout_seconds": args.timeout_seconds,
        "coordinate_count": len(results),
        "planned_coordinate_count": len(coordinates),
        "canonical_required_coordinate_count": 9,
        "canonical_required_sweep_requested": canonical_requested,
        "canonical_required_sweep_complete": (
            canonical_requested
            and len(results) == 9
            and counts["worker_or_child_failure_count"] == 0
            and unchanged
        ),
        "canonical_completion_scope": "one static MCVP profile per invocation",
        **counts,
        "failure_count": counts["worker_or_child_failure_count"] + int(not unchanged),
        "source_provenance_before": provenance_before,
        "source_provenance_after": provenance_after,
        "source_provenance_unchanged": unchanged,
        "fixture_process": fixture_evidence,
        "observed_child_peak_rss_high_water_workers_and_provenance_children": common.rss(
            resource.RUSAGE_CHILDREN
        ),
        "coordinates": results,
    }
    common.write(args.output, payload)
    print(
        json.dumps(
            {
                "status": status,
                "output": str(args.output),
                "coordinates": len(results),
                "failures": payload["failure_count"],
                "timeouts": counts["worker_timeout_count"],
            },
            sort_keys=True,
        )
    )
    return 0 if status.startswith("MEASURED") else 1


def main(arguments: Sequence[str] | None = None) -> int:
    """Dispatch to the import-light launcher or hidden JAX worker."""

    values = list(sys.argv[1:] if arguments is None else arguments)
    if any(
        mode in values
        for mode in (
            "--worker",
            "--fixture-worker",
            "--parity-worker",
            "--baseline-worker",
        )
    ):
        return _worker_main(values)
    return _launcher_main(values)


if __name__ == "__main__":
    raise SystemExit(main())
