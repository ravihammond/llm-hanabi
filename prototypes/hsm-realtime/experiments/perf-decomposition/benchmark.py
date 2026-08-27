"""Throwaway synchronized stage decomposition for the integrated dense engine."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import platform
import statistics
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group.history.interpretation import (
    prepare_current_action,
)
from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    load_trusted_preset_games,
)
from obl.obl_train.conventions.h_group.replay import CanonicalReplay
from obl.obl_train.conventions.h_group.rules.clues.licenses import (
    clue_action_license_capacity,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import (
    knowledge_frame_id,
)
from obl.obl_train.conventions.h_group.solver.solve import _prepare_action_plan
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
    LicenseKind,
)

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[3]
_CANDIDATE = _REPO / "prototypes/hsm-realtime/candidates/integrated-dense-engine"
_BOUNDARIES = (18, 33, 51)
_REPLAY = CanonicalReplay()


def _load_candidate(name: str):
    """Load one candidate module without installing or mutating it."""

    path = _CANDIDATE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"perf_decomposition_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


selected_path = _load_candidate("selected_path")
chronological = selected_path.chronological
accepted_history = selected_path.accepted_history
selected_classifier = selected_path.selected_classifier
historical_dense = selected_path.historical_dense
historical_classifier = historical_dense.historical_classifier
current_action = selected_path.current_action
_SHAPE = selected_path._SHAPE


class RootDiagnostics(NamedTuple):
    """Per-root geometry and historical rectangle rank for one Source cut."""

    geometric_evaluable: jax.Array
    pass_evaluable: jax.Array
    evaluated: jax.Array
    root_fit: jax.Array
    selected_license_count: jax.Array
    rectangle_count: jax.Array
    bucket: jax.Array
    count_inputs_valid: jax.Array


class CurrentCompileResult(NamedTuple):
    """Compacted current plan plus every current-writer capacity premise."""

    compact: object
    current_complete_fit: jax.Array
    compact_fit: jax.Array
    plan_certificate: jax.Array


def replay_prepare_stage(lane):
    """Create the selected request and observer-relative replay boundary."""

    index = lane.archive.transition_count.astype(jnp.int16)
    request = _REPLAY.selected_evaluation_request(
        lane.archive,
        boundary=index,
        perspective_player=lane.archive.current_player[index].astype(jnp.int8),
        mcvp_enabled=False,
    )
    return request, _REPLAY.prepare(lane.archive, request)


def chronology_stage(boundary, request):
    """Run the current adaptive chronological Knowledge compiler."""

    return chronological.compile_chronological_knowledge_fast(
        boundary, request, _SHAPE
    )


def accepted_history_stage(boundary, compilation, request):
    """Emit accepted history and activation-normalized writer fit."""

    return accepted_history.interpret_accepted_actions_with_fit(
        boundary, compilation, request
    )


def certificate_stage(history):
    """Evaluate the stored-plan structural specialization certificate."""

    return historical_dense.accepted_plan_source_guard_certificate(history)


def dense_context_stage(history, request, boundary):
    """Build the shared current ONTIC physical bitset context."""

    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    return selected_classifier.build_dense_physical_context(history.plan, frame_id)


def mistaken_from_certificate_stage(request, history, context, accepted_fit):
    """Run the candidate Mistaken control flow without recomputing its certificate."""

    empty_sources = jnp.zeros_like(history.plan.sources.valid)
    licenses = history.plan.action_licenses
    possible = jnp.any(
        licenses.valid
        & licenses.positive
        & (licenses.kind == int(LicenseKind.VIOLATION))
        & (licenses.root_boundary >= 0)
        & (licenses.root_boundary < request.target_boundary)
    )

    def no_pass(_):
        resolution = historical_dense.MistakenActionResolution(
            historical_dense.empty_mistaken_actions(), empty_sources
        )
        return historical_dense.DenseMistakenResult(
            resolution,
            jnp.asarray(True),
            accepted_fit & context.valid_input,
            jnp.asarray(0, dtype=jnp.int32),
        )

    def run_passes(_):
        stage0 = historical_dense.evaluate_historical_roots_dense(
            request, history, empty_sources, _SHAPE, context
        )
        _, disabled1, fit0 = historical_dense._finalize_pass(
            request, history, stage0, empty_sources, accepted_fit
        )

        def second(_):
            stage1 = historical_dense.evaluate_historical_roots_dense(
                request,
                history,
                disabled1,
                _SHAPE,
                context,
                initial=stage0,
                source_sensitive_only=True,
            )
            return stage1, jnp.asarray(2, dtype=jnp.int32)

        final, pass_count = lax.cond(
            fit0 & jnp.any(disabled1),
            second,
            lambda _: (stage0, jnp.asarray(1, dtype=jnp.int32)),
            None,
        )
        proven, disabled_final, final_fit = historical_dense._finalize_pass(
            request, history, final, disabled1, accepted_fit
        )
        stable = (
            fit0
            & final_fit
            & (final.within_capacity == stage0.within_capacity)
            & jnp.array_equal(disabled_final, disabled1)
        )
        mistaken = historical_dense._mistaken_actions_from_proofs(
            history, proven & stable, final.universal_rule_violation
        )
        return historical_dense.DenseMistakenResult(
            historical_dense.MistakenActionResolution(mistaken, disabled1),
            stage0.within_capacity & final.within_capacity,
            context.valid_input & stage0.valid_input & final.valid_input & stable,
            pass_count,
        )

    return lax.cond(possible, run_passes, no_pass, None)


def mistaken_candidate_full_stage(request, history, context):
    """Call the unchanged candidate resolver with its static shape closed over."""

    return historical_dense.resolve_mistaken_actions_dense(
        request, history, _SHAPE, context
    )


def historical_stage0_pass(request, history, context):
    """Run the candidate's first historical pass at the empty Source cut."""

    return historical_dense.evaluate_historical_roots_dense(
        request, history, jnp.zeros_like(history.plan.sources.valid), _SHAPE, context
    )


def historical_stage1_pass(request, history, disabled_sources, context, initial):
    """Run the candidate's source-sensitive second pass from stage-zero state."""

    return historical_dense.evaluate_historical_roots_dense(
        request,
        history,
        disabled_sources,
        _SHAPE,
        context,
        initial=initial,
        source_sensitive_only=True,
    )


def current_compile_stage(
    boundary, compilation, request, history, disabled_sources, selected_action_id
):
    """Prepare current Sources, emit the action, and compact selected licenses."""

    prepared = prepare_current_action(
        boundary, compilation, request, history, disabled_sources
    )
    current = current_action.compile_current_action_with_fit(
        boundary,
        compilation,
        request,
        prepared,
        selected_action_id,
    )
    finalized = current.finalized
    compact, compact_fit = _prepare_action_plan(
        finalized.plan,
        root_boundary=request.target_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=disabled_sources,
        license_row_capacity=clue_action_license_capacity(
            _SHAPE.topology.num_players, _SHAPE.topology.hand_size
        ),
        physical_predicate_width=_SHAPE.topology.hand_size,
    )
    return CurrentCompileResult(
        compact,
        current.current_complete_fit,
        compact_fit,
        historical_dense.plan_all_false_certificate(finalized.plan),
    )


def final_classifier_stage(
    compact, context, request, boundary, selected_action_id, capacity_fit
):
    """Run only the final dense selected Follow/Violation classifier."""

    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    fold = selected_classifier.classify_dense_action_with_context(
        compact,
        context=context,
        frame_id=frame_id,
        selected_action_id=selected_action_id,
        capacity_fit=capacity_fit,
    )
    return selected_path.DensePathResult(
        fold.final_follow, fold.final_violation, fold.valid_input
    )


def full_no_mistaken_diagnostic(lane, selected_action_id):
    """Run a non-semantic complete path with Mistaken root resolution omitted."""

    request, boundary = replay_prepare_stage(lane)
    fast = chronology_stage(boundary, request)
    accepted = accepted_history_stage(boundary, fast.compilation, request)
    history = accepted.history
    certificate = certificate_stage(history)
    context = dense_context_stage(history, request, boundary)
    empty_sources = jnp.zeros_like(history.plan.sources.valid)
    current = current_compile_stage(
        boundary,
        fast.compilation,
        request,
        history,
        empty_sources,
        selected_action_id,
    )
    fit = (
        fast.valid_input
        & fast.frontier_within_bound
        & accepted.accepted_complete_fit
        & certificate
        & context.valid_input
        & current.current_complete_fit
        & current.compact_fit
        & current.plan_certificate
    )
    return final_classifier_stage(
        current.compact, context, request, boundary, selected_action_id, fit
    )


def _historical_rectangle_metrics(compact, context, frame_id, action, root_fit):
    """Return rank, bucket, and input validity for one selected root plan."""

    enabled, semantic_valid = selected_classifier._license_semantic_gate(
        compact, frame_id, action
    )
    ir = selected_classifier.normalizer.normalize_action_license_rectangles(
        compact.action_licenses,
        compact.physical_predicate_sets,
        compact.action_licenses.valid,
        context.frontier_valid,
        context.frontier_cards,
        context.identity_domains,
        context.card_valid,
        context.satisfiable,
    )
    ids = ir.rectangle_license_id.astype(jnp.int32)
    relevant = (
        ir.rectangle_valid
        & enabled[ids]
        & (compact.action_licenses.kind[ids] == int(LicenseKind.VIOLATION))
    )
    count = jnp.sum(relevant, dtype=jnp.int32)
    bucket = jnp.sum(
        count > jnp.asarray((16, 42, 90), dtype=jnp.int32), dtype=jnp.int8
    )
    return count, bucket, semantic_valid & ir.valid_input & root_fit


def root_diagnostics_stage(
    request, history, disabled_sources, context, source_sensitive_only
):
    """Count candidate-evaluable roots and actual historical rank buckets."""

    roots = history.historical_roots
    size = roots.valid.size
    initial = RootDiagnostics(
        jnp.zeros(size, dtype=jnp.bool_),
        jnp.zeros(size, dtype=jnp.bool_),
        jnp.zeros(size, dtype=jnp.bool_),
        jnp.ones(size, dtype=jnp.bool_),
        jnp.zeros(size, dtype=jnp.int32),
        jnp.zeros(size, dtype=jnp.int32),
        jnp.full(size, -1, dtype=jnp.int8),
        jnp.ones(size, dtype=jnp.bool_),
    )
    license_capacity = clue_action_license_capacity(
        _SHAPE.topology.num_players, _SHAPE.topology.hand_size
    )

    def inspect(root_id, current):
        boundary = roots.pre_action_boundary[root_id]
        frame_id, frame_exists = historical_dense._historical_frame(
            history.plan, boundary, roots.observer
        )
        geometric_evaluable = (
            roots.valid[root_id]
            & (boundary < request.target_boundary)
            & (roots.action_id[root_id] >= 0)
            & frame_exists
        )
        source_sensitive = historical_dense._root_has_source_sensitive_license(
            history.plan, boundary, roots.action_id[root_id]
        )
        pass_evaluable = geometric_evaluable & (
            ~source_sensitive_only | source_sensitive
        )

        def inspect_evaluable(value):
            action = roots.action_id[root_id]
            compact, root_fit = _prepare_action_plan(
                history.plan,
                root_boundary=boundary,
                selected_action_id=action,
                disabled_sources=disabled_sources,
                license_row_capacity=license_capacity,
                physical_predicate_width=_SHAPE.topology.hand_size,
            )
            can_violate = historical_dense._root_can_be_universally_violating(
                history.plan, boundary, action
            )
            value = value._replace(
                pass_evaluable=value.pass_evaluable.at[root_id].set(True),
                evaluated=value.evaluated.at[root_id].set(can_violate),
                root_fit=value.root_fit.at[root_id].set(root_fit),
                selected_license_count=value.selected_license_count.at[root_id].set(
                    compact.action_licenses.count
                ),
            )

            def count_rectangles(counted):
                count, bucket, valid = _historical_rectangle_metrics(
                    compact, context, frame_id, action, root_fit
                )
                return counted._replace(
                    rectangle_count=counted.rectangle_count.at[root_id].set(count),
                    bucket=counted.bucket.at[root_id].set(bucket),
                    count_inputs_valid=counted.count_inputs_valid.at[root_id].set(
                        valid
                    ),
                )

            return lax.cond(can_violate, count_rectangles, lambda x: x, value)

        current = current._replace(
            geometric_evaluable=current.geometric_evaluable.at[root_id].set(
                geometric_evaluable
            )
        )
        return lax.cond(pass_evaluable, inspect_evaluable, lambda x: x, current)

    return lax.fori_loop(0, size, inspect, initial)


_JITTED = {
    "replay_prepare": jax.jit(replay_prepare_stage),
    "fast_chronology": jax.jit(chronology_stage),
    "accepted_history_emission": jax.jit(accepted_history_stage),
    "structural_certificate": jax.jit(certificate_stage),
    "dense_context": jax.jit(dense_context_stage),
    "mistaken_root_resolution": jax.jit(mistaken_from_certificate_stage),
    "mistaken_candidate_full": jax.jit(mistaken_candidate_full_stage),
    "historical_stage0_pass": jax.jit(historical_stage0_pass),
    "historical_stage1_pass": jax.jit(historical_stage1_pass),
    "current_compile": jax.jit(current_compile_stage),
    "final_classifier": jax.jit(final_classifier_stage),
    "full_selected_path": selected_path.evaluate_selected_action_dense_jit,
    "full_no_mistaken_diagnostic": jax.jit(full_no_mistaken_diagnostic),
    "root_diagnostics": jax.jit(root_diagnostics_stage),
}


def _inputs(seed: int):
    """Build seed-stable five-player lane snapshots for the requested boundaries."""

    with contextlib.redirect_stdout(io.StringIO()):
        import jaxmarl

    actions = load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    environment = jaxmarl.make("hanabi", num_agents=5)
    key = key_from_game_seed(seed)
    _, authority = environment.reset(key)
    replay = CanonicalReplay()
    lane = replay.initialize_from_authority(
        generation_id=replay.generation_id(key), authority_state=authority
    )
    snapshots = {}
    requested = set(_BOUNDARIES)
    for boundary, action in enumerate(actions):
        if boundary in requested:
            snapshots[boundary] = (lane, jnp.asarray(action, dtype=jnp.int8))
        if boundary >= max(_BOUNDARIES):
            break
        lane = replay.advance(lane, selected_action_id=jnp.asarray(action, jnp.int8))
    return [
        {"boundary": boundary, "lane": snapshots[boundary][0], "action": snapshots[boundary][1]}
        for boundary in _BOUNDARIES
    ]


def _json_number(value):
    """Convert one analysis scalar into a JSON-safe primitive."""

    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    try:
        return int(value) if float(value).is_integer() else float(value)
    except (TypeError, ValueError):
        return str(value)


def _executable_analysis(executable):
    """Capture stable XLA memory/cost fields and approximate HLO token counts."""

    memory = executable.memory_analysis()
    memory_names = (
        "argument_size_in_bytes",
        "output_size_in_bytes",
        "alias_size_in_bytes",
        "temp_size_in_bytes",
        "generated_code_size_in_bytes",
    )
    memory_json = {name: _json_number(getattr(memory, name, None)) for name in memory_names}
    cost = executable.cost_analysis()
    if isinstance(cost, list) and len(cost) == 1:
        cost = cost[0]
    cost_json = (
        {str(key): _json_number(value) for key, value in cost.items()}
        if isinstance(cost, dict)
        else {"unavailable": str(cost)}
    )
    hlo = executable.as_text() or ""
    tokens = ("while(", "conditional(", " dot(", " gather(", " scatter(", " reduce(")
    return {
        "memory_analysis": memory_json,
        "cost_analysis": cost_json,
        "optimized_hlo_text_bytes": len(hlo.encode()),
        "approximate_hlo_token_counts": {token.strip(" ("): hlo.count(token) for token in tokens},
    }


def _compile(name: str, args):
    """Lower and compile one fixed-shape stage with separately clocked phases."""

    started = time.perf_counter()
    lowered = _JITTED[name].lower(*args)
    lowering = time.perf_counter() - started
    started = time.perf_counter()
    executable = lowered.compile()
    compilation = time.perf_counter() - started
    return executable, {
        "lowering_seconds": lowering,
        "compilation_seconds": compilation,
        **_executable_analysis(executable),
    }


def _execute(executable, args):
    """Run and synchronize one precompiled executable."""

    result = executable(*args)
    jax.block_until_ready(result)
    return result


def _percentile(samples: list[float], quantile: float) -> float:
    """Return the benchmark's linearly interpolated empirical percentile."""

    ordered = sorted(samples)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _measure(executable, args, warmups: int, repetitions: int):
    """Synchronously measure first and warmed execution for one stage input."""

    started = time.perf_counter()
    result = _execute(executable, args)
    first = time.perf_counter() - started
    for _ in range(warmups):
        _execute(executable, args)
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter()
        result = _execute(executable, args)
        samples.append(time.perf_counter() - started)
    return result, {
        "first_execution_seconds": first,
        "warmups": warmups,
        "repetitions": repetitions,
        "samples_seconds": samples,
        "p50_seconds": _percentile(samples, 0.50),
        "p95_seconds": _percentile(samples, 0.95),
        "p99_seconds": _percentile(samples, 0.99),
        "maximum_seconds": max(samples),
        "variance_seconds_squared": statistics.pvariance(samples),
        "deadline_exceedances": sum(value >= 1.0 for value in samples),
    }


def _tree_equal(left, right) -> bool:
    """Return exact leaf equality for two device pytrees."""

    return bool(
        jax.tree_util.tree_all(
            jax.tree.map(lambda a, b: jnp.array_equal(a, b), left, right)
        )
    )


def _stage_args(name: str, state):
    """Return already-materialized fixed-shape inputs for one measured stage."""

    if name == "replay_prepare":
        return (state["lane"],)
    if name == "fast_chronology":
        return state["boundary_value"], state["request"]
    if name == "accepted_history_emission":
        return state["boundary_value"], state["fast"].compilation, state["request"]
    if name == "structural_certificate":
        return (state["accepted"].history,)
    if name == "dense_context":
        return state["accepted"].history, state["request"], state["boundary_value"]
    if name == "mistaken_root_resolution":
        return state["request"], state["accepted"].history, state["context"], state["certificate"]
    if name == "mistaken_candidate_full":
        return state["request"], state["accepted"].history, state["context"]
    if name == "historical_stage0_pass":
        return state["request"], state["accepted"].history, state["context"]
    if name == "historical_stage1_pass":
        return (
            state["request"], state["accepted"].history,
            state["mistaken"].resolution.disabled_sources, state["context"],
            state["stage0"],
        )
    if name == "current_compile":
        return (
            state["boundary_value"], state["fast"].compilation, state["request"],
            state["accepted"].history, state["mistaken"].resolution.disabled_sources,
            state["action"],
        )
    if name == "final_classifier":
        return (
            state["current"].compact, state["context"], state["request"], state["boundary_value"],
            state["action"], state["capacity_fit"],
        )
    if name in ("full_selected_path", "full_no_mistaken_diagnostic"):
        return state["lane"], state["action"]
    if name == "root_diagnostics":
        return (
            state["request"], state["accepted"].history,
            state["diagnostic_sources"], state["context"],
            state["diagnostic_source_sensitive"],
        )
    raise KeyError(name)


def _materialize_capacity_fit(state):
    """Conjoin the exact capacity premises consumed by the final classifier."""

    current = state["current"]
    return jax.block_until_ready(
        state["fast"].valid_input
        & state["fast"].frontier_within_bound
        & state["mistaken"].within_capacity
        & state["mistaken"].valid_input
        & state["accepted"].accepted_complete_fit
        & current.current_complete_fit
        & current.compact_fit
        & current.plan_certificate
    )


def _prepare_states(states, executables):
    """Materialize every decomposition boundary before timed repetitions."""

    for state in states:
        state["request"], state["boundary_value"] = _execute(
            executables["replay_prepare"], _stage_args("replay_prepare", state)
        )
        state["fast"] = _execute(
            executables["fast_chronology"], _stage_args("fast_chronology", state)
        )
        state["accepted"] = _execute(
            executables["accepted_history_emission"],
            _stage_args("accepted_history_emission", state),
        )
        state["certificate"] = _execute(
            executables["structural_certificate"],
            _stage_args("structural_certificate", state),
        )
        state["context"] = _execute(
            executables["dense_context"], _stage_args("dense_context", state)
        )
        state["mistaken"] = _execute(
            executables["mistaken_root_resolution"],
            _stage_args("mistaken_root_resolution", state),
        )
        state["stage0"] = _execute(
            executables["historical_stage0_pass"],
            _stage_args("historical_stage0_pass", state),
        )
        state["current"] = _execute(
            executables["current_compile"], _stage_args("current_compile", state)
        )
        state["capacity_fit"] = _materialize_capacity_fit(state)


def _compile_pipeline(states):
    """Compile each stage once, materializing dependencies as compilation proceeds."""

    executables = {}
    metadata = {}
    first = states[0]
    order = (
        "replay_prepare", "fast_chronology", "accepted_history_emission",
        "structural_certificate", "dense_context", "mistaken_root_resolution",
        "mistaken_candidate_full", "historical_stage0_pass",
        "historical_stage1_pass", "current_compile", "final_classifier",
        "full_selected_path", "full_no_mistaken_diagnostic", "root_diagnostics",
    )
    for name in order:
        if name == "fast_chronology":
            for state in states:
                state["request"], state["boundary_value"] = _execute(
                    executables["replay_prepare"], _stage_args("replay_prepare", state)
                )
        elif name == "accepted_history_emission":
            for state in states:
                state["fast"] = _execute(
                    executables["fast_chronology"], _stage_args("fast_chronology", state)
                )
        elif name == "structural_certificate":
            for state in states:
                state["accepted"] = _execute(
                    executables["accepted_history_emission"],
                    _stage_args("accepted_history_emission", state),
                )
        elif name == "dense_context":
            for state in states:
                state["certificate"] = _execute(
                    executables["structural_certificate"],
                    _stage_args("structural_certificate", state),
                )
        elif name == "mistaken_root_resolution":
            for state in states:
                state["context"] = _execute(
                    executables["dense_context"], _stage_args("dense_context", state)
                )
        elif name == "historical_stage1_pass":
            for state in states:
                state["mistaken"] = _execute(
                    executables["mistaken_root_resolution"],
                    _stage_args("mistaken_root_resolution", state),
                )
                state["stage0"] = _execute(
                    executables["historical_stage0_pass"],
                    _stage_args("historical_stage0_pass", state),
                )
        elif name == "final_classifier":
            for state in states:
                state["current"] = _execute(
                    executables["current_compile"], _stage_args("current_compile", state)
                )
                state["capacity_fit"] = _materialize_capacity_fit(state)
        elif name == "root_diagnostics":
            first["diagnostic_sources"] = jnp.zeros_like(
                first["accepted"].history.plan.sources.valid
            )
            first["diagnostic_source_sensitive"] = jnp.asarray(False)
        executable, compiled = _compile(name, _stage_args(name, first))
        executables[name] = executable
        metadata[name] = compiled
    _prepare_states(states, executables)
    return executables, metadata


def _summarize_roots(host, cut: str):
    """Convert fixed root arrays into compact counts and bucket evidence."""

    geometric = [bool(value) for value in host.geometric_evaluable.tolist()]
    evaluable = [bool(value) for value in host.pass_evaluable.tolist()]
    evaluated = [bool(value) for value in host.evaluated.tolist()]
    rectangles = [int(value) for value in host.rectangle_count.tolist()]
    buckets = [int(value) for value in host.bucket.tolist()]
    selected = [int(value) for value in host.selected_license_count.tolist()]
    root_fit = [bool(value) for value in host.root_fit.tolist()]
    count_valid = [bool(value) for value in host.count_inputs_valid.tolist()]
    evaluated_ids = [index for index, value in enumerate(evaluated) if value]
    names = ("le16", "17_to_42", "43_to_90", "91_to_180")
    histogram = {name: 0 for name in names}
    overflow = 0
    for index in evaluated_ids:
        if rectangles[index] > historical_classifier.HISTORICAL_VIOLATION_RECTANGLE_CAPACITY:
            overflow += 1
        elif 0 <= buckets[index] < len(names):
            histogram[names[buckets[index]]] += 1
    return {
        "cut": cut,
        "geometric_evaluable_root_count": sum(geometric),
        "evaluable_root_count": sum(evaluable),
        "source_insensitive_root_count": sum(g and not e for g, e in zip(geometric, evaluable)),
        "evaluated_root_count": sum(evaluated),
        "pruned_root_count": sum(e and not v for e, v in zip(evaluable, evaluated)),
        "root_fit_failures": sum(e and not f for e, f in zip(evaluable, root_fit)),
        "count_input_failures": sum(evaluated[i] and not count_valid[i] for i in range(len(evaluated))),
        "bucket_histogram": histogram,
        "rank_overflow_count": overflow,
        "evaluated_root_ids": evaluated_ids,
        "rectangle_counts": [rectangles[index] for index in evaluated_ids],
        "selected_license_counts": [selected[index] for index in evaluated_ids],
    }


def _environment():
    """Capture hardware and JAX settings required to interpret timings."""

    flags = ("XLA_FLAGS", "OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jax.lib.__version__,
        "backend": jax.default_backend(),
        "device_count": jax.device_count(),
        "devices": [str(device) for device in jax.devices()],
        "x64_enabled": bool(jax.config.x64_enabled),
        "default_matmul_precision": str(jax.config.jax_default_matmul_precision),
        "environment_flags": {name: os.environ.get(name) for name in flags},
    }


def _source_hashes():
    """Bind raw measurements to every imported candidate source file."""

    files = (
        "accepted_history.py", "chronological.py", "frame_solver.py",
        "current_action.py", "historical_classifier.py", "historical_dense.py", "normalizer.py",
        "selected_classifier.py", "selected_path.py",
    )
    return {
        name: hashlib.sha256((_CANDIDATE / name).read_bytes()).hexdigest()
        for name in files
    }


def _measure_stages(states, executables, warmups, repetitions):
    """Measure all semantic and explicitly non-semantic stage executables."""

    measured = {name: [] for name in _JITTED if name != "root_diagnostics"}
    for name in measured:
        for state in states:
            result, timing = _measure(
                executables[name], _stage_args(name, state), warmups, repetitions
            )
            timing["boundary"] = state["boundary"]
            if name in ("historical_stage0_pass", "historical_stage1_pass"):
                expected = 1 if name == "historical_stage0_pass" else 2
                count = int(jax.device_get(state["mistaken"].pass_count))
                timing["candidate_invoked_on_path"] = count >= expected
            measured[name].append(timing)
            if name == "final_classifier":
                state["staged_final"] = result
            elif name == "full_selected_path":
                state["full_final"] = result
            elif name == "full_no_mistaken_diagnostic":
                state["no_mistaken_final"] = result
            elif name == "mistaken_candidate_full":
                state["candidate_mistaken"] = result
    return measured


def _collect_root_evidence(states, executable):
    """Run untimed root/rank accounting at each actually selected Source cut."""

    evidence = []
    for state in states:
        pass_count = int(jax.device_get(state["mistaken"].pass_count))
        cuts = [(
            "stage0_empty",
            jnp.zeros_like(state["accepted"].history.plan.sources.valid),
            False,
        )]
        if pass_count == 2:
            cuts.append((
                "stage1_final",
                state["mistaken"].resolution.disabled_sources,
                True,
            ))
        summaries = []
        for cut_name, sources, source_sensitive in cuts:
            state["diagnostic_sources"] = sources
            state["diagnostic_source_sensitive"] = jnp.asarray(source_sensitive)
            device = _execute(executable, _stage_args("root_diagnostics", state))
            summaries.append(_summarize_roots(jax.device_get(device), cut_name))
        evidence.append({
            "boundary": state["boundary"],
            "selected_action_id": int(state["action"]),
            "mistaken_pass_count": pass_count,
            "actual_root_solve_invocations": sum(
                row["evaluated_root_count"] for row in summaries
            ),
            "cuts": summaries,
        })
    return evidence


def _validation_rows(states):
    """Compare decomposed semantic outputs to the frozen integrated candidate."""

    return [{
        "boundary": state["boundary"],
        "decomposed_mistaken_equals_candidate": _tree_equal(
            state["mistaken"], state["candidate_mistaken"]
        ),
        "staged_final_equals_full_candidate": _tree_equal(
            state["staged_final"], state["full_final"]
        ),
        "no_mistaken_output_equals_candidate": _tree_equal(
            state["no_mistaken_final"], state["full_final"]
        ),
    } for state in states]


def main():
    """Compile, execute, and save the complete decomposition experiment."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--output", type=Path, default=_HERE / "raw-results.json")
    args = parser.parse_args()
    starting_hashes = _source_hashes()
    states = _inputs(args.seed)
    executables, compilation = _compile_pipeline(states)
    measured = _measure_stages(
        states, executables, args.warmups, args.repetitions
    )
    root_diagnostics = _collect_root_evidence(
        states, executables["root_diagnostics"]
    )
    validations = _validation_rows(states)
    ending_hashes = _source_hashes()
    if ending_hashes != starting_hashes:
        raise RuntimeError("candidate source changed during measurement; results discarded")
    payload = {
        "status": "MEASURED_THROWAWAY_PERFORMANCE_DECOMPOSITION_NOT_QUALIFYING",
        "question": "Which compiled stages dominate the current integrated dense candidate at seed-0 B18/B33/B51?",
        "semantic_scope": {
            "full_selected_path": "current integrated candidate",
            "decomposed_stages": "same candidate operations with forced executable materialization seams",
            "full_no_mistaken_diagnostic": "non-semantic shortcut; no equivalence claim",
        },
        "seed": args.seed,
        "boundaries": list(_BOUNDARIES),
        "warmups": args.warmups,
        "repetitions": args.repetitions,
        "synchronization": "jax.block_until_ready on every first, warmup, and sample result",
        "source_hashes": starting_hashes,
        "environment": _environment(),
        "compilation": compilation,
        "stage_timings": measured,
        "root_diagnostics": root_diagnostics,
        "validations": validations,
        "limitations": [
            "separate stages materialize outputs and their latencies are not additive",
            "one seed and three selected boundaries only",
            "width-one CPU diagnostic; no vmap batch measurement",
            "no-Mistaken output agreement, if observed, is not a proof for other states",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "source_hashes": payload["source_hashes"],
        "validations": validations,
        "root_diagnostics": root_diagnostics,
        "stage_maxima": {
            name: max(row["maximum_seconds"] for row in rows)
            for name, rows in measured.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
