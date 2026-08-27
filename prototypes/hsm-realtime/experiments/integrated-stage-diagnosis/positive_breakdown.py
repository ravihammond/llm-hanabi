"""Decompose the optimized positive-history branch at boundary one."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp


_HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    """Load a diagnostic sibling once."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


diagnose = _load(_HERE / "diagnose.py", "positive_stage_base")
integrated = diagnose.integrated
factorized = integrated.historical.factorized
adapter = integrated.historical.adapter


def _build(atomic):
    """Materialize the optimized exact factorized IR."""

    empty = jnp.zeros((1, factorized.SOURCE_CAPACITY), dtype=jnp.bool_)
    return integrated._factorized_history_fast(atomic, empty)


def _status(value):
    """Materialize only the complete factor IR certificate."""

    return factorized.factorized_history_status(value)


def _compile(value):
    """Materialize cut-independent rank-bucketed family words."""

    return factorized.compile_factorized_history_bucketed(value)


def _query(request, history, compiled):
    """Materialize exact two-cut Mistaken reduction from compiled families."""

    return adapter._resolve_positive_compiled(request, history, compiled)


def _prepare_boundary_one():
    """Build a correctly paired state after one accepted transition."""

    replay, lane = diagnose.fixture.lane_at_boundary(0, seed=0)
    request0, boundary0 = integrated._request_and_boundary(
        lane, mcvp_enabled=False
    )
    state = integrated.initialize_state(lane)
    compiled_chronology = jax.jit(diagnose._chronology)
    first = diagnose._sync(compiled_chronology(boundary0, request0, state))
    action0 = jnp.asarray(
        diagnose.fixture.load_trusted_preset_games(1)[0].canonical_action_ids[0],
        dtype=jnp.int8,
    )
    lane = diagnose._sync(replay.advance(lane, selected_action_id=action0))
    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=False
    )
    chronology = diagnose._sync(
        compiled_chronology(boundary, request, first.state)
    )
    atomic = diagnose._sync(jax.jit(diagnose._atomic)(boundary, request, chronology))
    return request, atomic


def main() -> None:
    """Run and persist the boundary-one positive-stage bisection."""

    request, atomic = _prepare_boundary_one()
    value, build = diagnose._measure("optimized_ir_build", _build, atomic)
    _, status = diagnose._measure("factor_status", _status, value)
    compiled, compilation = diagnose._measure("family_compile", _compile, value)
    result, query = diagnose._measure(
        "two_cut_query", _query, request, atomic.history, compiled
    )
    payload = {
        "status": "MEASURED_DIAGNOSTIC_NOT_QUALIFYING",
        "boundary": 1,
        "valid_input": bool(result.valid_input),
        "pass_count": int(result.pass_count),
        "stages": [build, status, compilation, query],
    }
    (_HERE / "positive-raw-results.json").write_text(
        json.dumps(payload, sort_keys=True) + "\n"
    )
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
