"""Forced-materialization timing probes for the first atomic integration."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.history.interpretation import (
    prepare_current_action,
)
from obl.obl_train.conventions.h_group.rules.clues.licenses import (
    clue_action_license_capacity,
)
from obl.obl_train.conventions.h_group.solver.solve import _prepare_action_plan


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
_CANDIDATE = _ROOT / "candidates" / "integrated-retained-factorized"


def _load(path: Path, name: str):
    """Load a prototype module once for the isolated process."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


integrated = _load(_CANDIDATE / "integrated.py", "diagnosed_atomic")
fixture = _load(
    _ROOT / "candidates" / "integrated-dense-engine" / "trusted_fixture.py",
    "diagnosed_fixture",
)


def _chronology(boundary, request, state):
    """Materialize only the retained chronological compilation."""

    return integrated.historical.retained.compile_chronological_knowledge_retained(
        boundary, request, state, integrated._SHAPE
    )


def _atomic(boundary, request, chronology):
    """Materialize accepted history, exact context, and adapter evidence."""

    return integrated.historical.adapter._atomic_inputs_from_trusted_chronology(
        boundary, chronology, request
    )


def _mistaken(request, atomic):
    """Materialize factor IR plus the guarded exact Mistaken resolver."""

    empty = jnp.zeros(
        (1, integrated.historical.factorized.SOURCE_CAPACITY), dtype=jnp.bool_
    )
    value = integrated.historical.adapter._factorized_from_atomic_inputs(
        atomic, empty
    )
    return integrated.historical.adapter._resolve_prepared_bucketed(
        request, atomic.history, value
    )


def _current(boundary, request, chronology, atomic, mistaken, action):
    """Materialize current writer output and compact selected plan."""

    disabled = mistaken.resolution.disabled_sources
    prepared = prepare_current_action(
        boundary, chronology.compilation, request, atomic.history, disabled
    )
    current = integrated.current_action.compile_current_action_with_fit(
        boundary,
        chronology.compilation,
        request,
        prepared,
        action,
    )
    compact, compact_fit = _prepare_action_plan(
        current.finalized.plan,
        root_boundary=request.target_boundary,
        selected_action_id=action,
        disabled_sources=disabled,
        license_row_capacity=clue_action_license_capacity(5, 4),
        physical_predicate_width=4,
    )
    all_false = (
        integrated.historical.adapter.historical_dense.plan_all_false_certificate(
            current.finalized.plan
        )
    )
    return compact, current.current_complete_fit & compact_fit & all_false


def _final(request, atomic, compact, action, fit):
    """Materialize only the reviewed dense selected-action fold."""

    return integrated.historical.adapter.selected_classifier.classify_dense_action_with_context(
        compact,
        context=atomic.context,
        frame_id=atomic.context.frame_id,
        selected_action_id=action,
        capacity_fit=fit,
    )


def _sync(value):
    """Block every JAX leaf before stopping a timing interval."""

    jax.tree.map(lambda leaf: leaf.block_until_ready(), value)
    return value


def _measure(name, function, *arguments):
    """Lower, compile, and collect five synchronized warmed samples."""

    started = time.perf_counter()
    lowered = jax.jit(function).lower(*arguments)
    lowering = time.perf_counter() - started
    started = time.perf_counter()
    executable = lowered.compile()
    compilation = time.perf_counter() - started
    started = time.perf_counter()
    value = _sync(executable(*arguments))
    first = time.perf_counter() - started
    _sync(executable(*arguments))
    samples = []
    for _ in range(5):
        started = time.perf_counter()
        value = _sync(executable(*arguments))
        samples.append(time.perf_counter() - started)
    memory = executable.memory_analysis()
    return value, {
        "stage": name,
        "lowering_seconds": lowering,
        "compilation_seconds": compilation,
        "first_seconds": first,
        "samples_seconds": samples,
        "p50_seconds": statistics.median(samples),
        "maximum_seconds": max(samples),
        "temp_size_in_bytes": int(memory.temp_size_in_bytes),
        "output_size_in_bytes": int(memory.output_size_in_bytes),
    }


def _persist(stages, *, valid_input=None):
    """Checkpoint each completed diagnostic stage as compact JSON."""

    result = {
        "status": "MEASURED_PARTIAL_DIAGNOSTIC_NOT_QUALIFYING",
        "boundary": 0,
        "valid_input": valid_input,
        "stages": stages,
    }
    (_HERE / "raw-results.json").write_text(
        json.dumps(result, sort_keys=True) + "\n"
    )


def main() -> None:
    """Run the deterministic boundary-zero stage bisection."""

    _, lane = fixture.lane_at_boundary(0, seed=0)
    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=False
    )
    action = jnp.asarray(
        fixture.load_trusted_preset_games(1)[0].canonical_action_ids[0],
        dtype=jnp.int8,
    )
    state = integrated.initialize_state(lane)
    chronology, c_stats = _measure(
        "retained_chronology", _chronology, boundary, request, state
    )
    stages = [c_stats]
    _persist(stages)
    atomic, a_stats = _measure(
        "accepted_and_context", _atomic, boundary, request, chronology
    )
    stages.append(a_stats)
    _persist(stages)
    mistaken, m_stats = _measure("factorized_mistaken", _mistaken, request, atomic)
    stages.append(m_stats)
    _persist(stages)
    current, w_stats = _measure(
        "current_compaction",
        _current,
        boundary,
        request,
        chronology,
        atomic,
        mistaken,
        action,
    )
    stages.append(w_stats)
    _persist(stages)
    compact, current_fit = current
    fold, f_stats = _measure(
        "dense_final", _final, request, atomic, compact, action, current_fit
    )
    stages.append(f_stats)
    result = {
        "status": "MEASURED_DIAGNOSTIC_NOT_QUALIFYING",
        "boundary": 0,
        "valid_input": bool(fold.valid_input),
        "stages": stages,
    }
    (_HERE / "raw-results.json").write_text(
        json.dumps(result, sort_keys=True) + "\n"
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
