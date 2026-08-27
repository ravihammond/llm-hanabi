"""Localize fail-closed historical validity in one retained game prefix."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
_CANDIDATE = _ROOT / "candidates" / "integrated-retained-factorized"


def _load(path: Path, name: str):
    """Load one prototype module without changing repository packages."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


integrated = _load(_CANDIDATE / "integrated.py", "invalid_probe_integrated")
fixture = _load(
    _ROOT / "candidates" / "integrated-dense-engine" / "trusted_fixture.py",
    "invalid_probe_fixture",
)


def _guarded_failures(plan, sets):
    """Return the first five guarded rows that violate canonical payload."""

    adapter = integrated.historical.adapter
    licenses = plan.action_licenses
    set_count = licenses.physical_predicate_set_count.astype(jnp.int32)
    set_id = licenses.physical_predicate_set_ids[:, 0].astype(jnp.int32)
    set_capacity = plan.physical_predicate_sets.valid.size
    in_range = (set_id >= 0) & (set_id < set_capacity)
    safe_set = jnp.clip(set_id, 0, set_capacity - 1)
    candidate = licenses.valid & (licenses.source_id == -1) & (set_count == 1)
    checks = jnp.stack(
        (
            in_range,
            plan.physical_predicate_sets.valid[safe_set],
            licenses.classifier_id == int(adapter.Classifier.FOCUSED_CLUE),
            licenses.decision_id == -1,
            licenses.guard_id == -1,
            licenses.required_source_count == 0,
            jnp.all(licenses.required_source_ids == -1, axis=1),
            licenses.physical_predicate_count == 0,
            jnp.all(licenses.physical_card_ids == -1, axis=1),
            jnp.all(licenses.physical_identity_masks == 0, axis=1),
            jnp.all(licenses.physical_predicate_set_ids[:, 1:] == -1, axis=1),
            jnp.all(licenses.physical_predicate_set_expected, axis=1),
            licenses.formula_id == -1,
            licenses.formula_expected,
            licenses.root_boundary == sets.root_boundary[safe_set],
            licenses.action_id == sets.action_id[safe_set],
        ),
        axis=1,
    )
    payload = jnp.all(checks, axis=1)
    ids = jnp.nonzero(candidate & ~payload, size=5, fill_value=-1)[0]
    safe_ids = jnp.clip(ids, 0, licenses.valid.size - 1)
    return {
        "ids": ids,
        "checks": checks[safe_ids],
        "kind": licenses.kind[safe_ids],
        "positive": licenses.positive[safe_ids],
        "classifier": licenses.classifier_id[safe_ids],
        "set_id": set_id[safe_ids],
        "predicate_count": licenses.physical_predicate_count[safe_ids],
        "root": licenses.root_boundary[safe_ids],
        "action": licenses.action_id[safe_ids],
    }


def _primitive_checks(atomic):
    """Expose each source-derived premise of primitive IR validity."""

    adapter = integrated.historical.adapter
    factorized = integrated.historical.factorized
    history = atomic.history
    context = atomic.context
    plan = history.plan
    ir = adapter.normalizer.normalize_action_license_rectangles(
        plan.action_licenses,
        plan.physical_predicate_sets,
        plan.action_licenses.valid,
        context.frontier_valid,
        context.frontier_cards,
        context.identity_domains,
        context.card_valid,
        context.satisfiable,
    )
    sets = adapter._set_semantics(plan)
    guarded_pairs_ok = adapter._guarded_pair_certificate(plan, sets)
    routes = adapter._license_routes(plan, history.historical_roots, ir, sets)
    rectangle_rows = plan.action_licenses.root_boundary[
        ir.rectangle_license_id.astype(jnp.int32)
    ].astype(jnp.int32)
    families = integrated._pack_routes_streaming(
        routes,
        rectangle_rows,
        ir.axis_masks,
        plan.action_licenses.count,
    )
    ordinary = adapter._source_interpretations(plan, history, context)
    _, _, _, source_output_ok = ordinary
    roots = history.historical_roots
    _, frames_ok = adapter._root_fit_and_frames(plan, roots)
    root_is_play = roots.valid & (roots.action_id >= 4) & (roots.action_id < 8)
    ranks_ok = jnp.all(jnp.stack(tuple(item[2] for item in families)))
    source_license_ok = adapter._source_license_certificate(
        plan, roots, atomic.played_stable_card, root_is_play
    )
    played_valid = jnp.all(
        ~roots.valid
        | jnp.where(
            root_is_play,
            (atomic.played_stable_card >= 0)
            & (atomic.played_stable_card < 50),
            atomic.played_stable_card == -1,
        )
    )
    return {
        "normalizer": ir.valid_input,
        "sets": sets.valid_input,
        "routes": routes.valid_input,
        "ranks": ranks_ok,
        "guarded_pairs": guarded_pairs_ok,
        "source_output": source_output_ok,
        "source_license": source_license_ok,
        "primitive_frames": frames_ok,
        "played": played_valid,
        "guarded_failures": _guarded_failures(plan, sets),
    }


def _probe(lane, state):
    """Return each premise of the cheap no-positive history result."""

    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=False
    )
    chronology = integrated.historical.retained.compile_chronological_knowledge_retained(
        boundary, request, state, integrated._SHAPE
    )
    atomic = integrated.historical.adapter._atomic_inputs_from_trusted_chronology(
        boundary, chronology, request
    )
    adapter = integrated.historical.adapter
    roots = atomic.history.historical_roots
    root_fit, frames_ok = adapter._root_fit_and_frames(
        atomic.history.plan, roots
    )
    within = jnp.all(~roots.valid | root_fit)
    accepted_safe = adapter.historical_dense.accepted_plan_source_guard_certificate(
        atomic.history
    )
    positive = adapter._has_positive_historical_violation(
        request, atomic.history
    )
    empty_cut = jnp.zeros(
        (1, integrated.historical.factorized.SOURCE_CAPACITY),
        dtype=jnp.bool_,
    )
    factorized = integrated._factorized_history_fast(atomic, empty_cut)
    factor_within, factor_valid = (
        integrated.historical.factorized.factorized_history_status(factorized)
    )
    return {
        "within": within,
        "frames_ok": frames_ok,
        "accepted_safe": accepted_safe,
        "accepted_complete": atomic.accepted_complete,
        "coordinate_valid": atomic.coordinate_valid,
        "positive": positive,
        "factor_within": factor_within,
        "factor_valid": factor_valid,
        "primitive_ir_valid": factorized.primitive_ir_valid,
        "shared_base_valid": factorized.shared_base_valid,
        "factor_accepted_safe": factorized.accepted_safe,
        "factor_accepted_complete": factorized.accepted_complete,
        "root_fit": root_fit,
        "root_valid": roots.valid,
        "chronology_exact": chronology.validity.exact_output,
        "protocol_valid": chronology.validity.protocol_valid,
        "primitive_checks": _primitive_checks(atomic),
    }


def _host(value):
    """Synchronize and convert one pytree to JSON-compatible values."""

    value = jax.tree.map(lambda leaf: leaf.block_until_ready(), value)
    return jax.tree.map(lambda leaf: leaf.tolist(), value)


def main() -> None:
    """Advance seed one through boundary ten and report failed premises."""

    replay, lane = fixture.lane_at_boundary(0, seed=1)
    actions = fixture.load_trusted_preset_games(2)[1].canonical_action_ids
    state = integrated.initialize_state(lane)
    evaluate = integrated.evaluate_selected_action_jit.lower(
        lane, jnp.asarray(actions[0], dtype=jnp.int8), state, mcvp_enabled=False
    ).compile()
    probe = jax.jit(_probe).lower(lane, state).compile()
    records = []
    for boundary, action_id in enumerate(actions[:11]):
        if boundary in (5, 9, 10):
            records.append({"boundary": boundary, **_host(probe(lane, state))})
        result = evaluate(
            lane, jnp.asarray(action_id, dtype=jnp.int8), state
        )
        jax.tree.map(lambda leaf: leaf.block_until_ready(), result)
        state = result.state
        lane = replay.advance(
            lane, selected_action_id=jnp.asarray(action_id, dtype=jnp.int8)
        )
        jax.tree.map(lambda leaf: leaf.block_until_ready(), lane)
    output = {"status": "DIAGNOSTIC_NOT_QUALIFYING", "records": records}
    path = _HERE / "invalid-history-breakdown.json"
    path.write_text(json.dumps(output, sort_keys=True) + "\n")
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
