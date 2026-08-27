"""Substage timing for the factorized-history adapter at Turn 0."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp


_HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    """Load a local diagnostic module once."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


diagnose = _load(_HERE / "diagnose.py", "adapter_stage_base")
integrated = diagnose.integrated
adapter = integrated.historical.adapter


def _normalizer(atomic):
    """Normalize every canonical accepted license into rectangles."""

    plan = atomic.history.plan
    context = atomic.context
    return adapter.normalizer.normalize_action_license_rectangles(
        plan.action_licenses,
        plan.physical_predicate_sets,
        plan.action_licenses.valid,
        context.frontier_valid,
        context.frontier_cards,
        context.identity_domains,
        context.card_valid,
        context.satisfiable,
    )


def _sets(atomic):
    """Type every physical set through its focused-output owner."""

    return adapter._set_semantics(atomic.history.plan)


def _guarded(atomic, sets):
    """Validate exact guarded Follow/negative-Violation pairs."""

    return adapter._guarded_pair_certificate(atomic.history.plan, sets)


def _routes(atomic, ir, sets):
    """Classify accepted Violation rows into exact families."""

    return adapter._license_routes(
        atomic.history.plan, atomic.history.historical_roots, ir, sets
    )


def _pack_families(atomic, ir, routes):
    """Pack the four non-Source family prefixes by root."""

    plan = atomic.history.plan
    rows = plan.action_licenses.root_boundary[
        ir.rectangle_license_id.astype(jnp.int32)
    ].astype(jnp.int32)
    return (
        adapter._pack_route(routes.focused, rows, ir.axis_masks, 1),
        adapter._pack_route(routes.finesse, rows, ir.axis_masks, 1),
        adapter._pack_route(routes.two_save, rows, ir.axis_masks, 5),
        adapter._pack_route(routes.good_touch, rows, ir.axis_masks, 34),
    )


def _source_interpretations(atomic):
    """Compile ordinary Save Source boxes."""

    return adapter._source_interpretations(
        atomic.history.plan, atomic.history, atomic.context
    )


def _source_license(atomic):
    """Validate every ordered Play response against its Save output."""

    roots = atomic.history.historical_roots
    root_is_play = roots.valid & (roots.action_id >= 4) & (roots.action_id < 8)
    return adapter._source_license_certificate(
        atomic.history.plan, roots, atomic.played_stable_card, root_is_play
    )


def _root_fit(atomic):
    """Compute per-root Action-License capacity and ONTIC-frame fit."""

    return adapter._root_fit_and_frames(
        atomic.history.plan, atomic.history.historical_roots
    )


def _measure_all(atomic):
    """Measure each independently materialized adapter operation."""

    rows = []
    ir, result = diagnose._measure("normalizer", _normalizer, atomic)
    rows.append(result)
    sets, result = diagnose._measure("set_semantics", _sets, atomic)
    rows.append(result)
    _, result = diagnose._measure("guarded_pairs", _guarded, atomic, sets)
    rows.append(result)
    routes, result = diagnose._measure("license_routes", _routes, atomic, ir, sets)
    rows.append(result)
    _, result = diagnose._measure("pack_families", _pack_families, atomic, ir, routes)
    rows.append(result)
    _, result = diagnose._measure(
        "source_interpretations", _source_interpretations, atomic
    )
    rows.append(result)
    _, result = diagnose._measure("source_license", _source_license, atomic)
    rows.append(result)
    _, result = diagnose._measure("root_fit", _root_fit, atomic)
    rows.append(result)
    return rows


def main() -> None:
    """Prepare one authentic Turn-0 history and run the adapter bisection."""

    _, lane = diagnose.fixture.lane_at_boundary(0, seed=0)
    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=False
    )
    state = integrated.initialize_state(lane)
    chronology, _ = diagnose._measure(
        "setup_chronology", diagnose._chronology, boundary, request, state
    )
    atomic, _ = diagnose._measure(
        "setup_atomic", diagnose._atomic, boundary, request, chronology
    )
    result = {
        "status": "MEASURED_DIAGNOSTIC_NOT_QUALIFYING",
        "boundary": 0,
        "stages": _measure_all(atomic),
    }
    (_HERE / "adapter-raw-results.json").write_text(
        json.dumps(result, sort_keys=True) + "\n"
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
