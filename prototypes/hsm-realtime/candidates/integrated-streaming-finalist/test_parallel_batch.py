"""Static review gates for the homogeneous-bucket parallel batch experiment."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import pytest


_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent
_PATHS = {
    "parallel": _HERE / "parallel_batch.py",
    "serial": _HERE / "batch.py",
    "integrated": _HERE / "integrated.py",
    "fixture": _CANDIDATES / "integrated-dense-engine/trusted_fixture.py",
    "edge_cases": _HERE / "test_integrated_backend_edges.py",
}
_EXPECTED_HASHES = {
    "parallel": "1623d9884a80b6724b3a3dbf4c54b8d4ae62cf0da528809419d712c385b049e2",
    "serial": "5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b",
    "integrated": (
        "4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088"
    ),
    "fixture": "0c27a6046d21c85689841097cbbacaadeccd4dcf6da0e78b1ca2393b236dfa07",
    "edge_cases": (
        "5dfea131c6d0b194722703c0b077e16424b0d3f079a04e8c7676b47c268ce69f"
    ),
}


def _verify_inputs() -> None:
    """Reject drift in every dynamically loaded prototype input."""

    mismatches = []
    for name, path in _PATHS.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != _EXPECTED_HASHES[name]:
            mismatches.append(
                f"{name}: expected {_EXPECTED_HASHES[name]}, got {actual}"
            )
    if mismatches:
        raise ImportError("parallel batch test input drift: " + "; ".join(mismatches))


def _load(path: Path, name: str):
    """Load one exact source path under a test-owned module name."""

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


_verify_inputs()
parallel = _load(_PATHS["parallel"], "parallel_batch_static_review")
serial = parallel.serial
integrated = parallel.integrated
fixture = _load(_PATHS["fixture"], "parallel_batch_trusted_fixture")
edge_cases = _load(_PATHS["edge_cases"], "parallel_batch_edge_cases")


def _stack(values):
    """Stack equal-structure lane, state, or component pytrees."""

    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *values)


def _sync(value):
    """Synchronize all leaves before host-side exact assertions."""

    jax.block_until_ready(value)
    return value


def _tree_equal(expected, actual) -> None:
    """Require exact equality for every corresponding pytree leaf."""

    expected_leaves = jax.tree.leaves(expected)
    actual_leaves = jax.tree.leaves(actual)
    assert len(expected_leaves) == len(actual_leaves)
    for left, right in zip(expected_leaves, actual_leaves, strict=True):
        assert bool(jnp.array_equal(left, right))


def _initial(seed: int):
    """Return one B0 authority-owned lane, selected action, and clean state."""

    _, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    action = jnp.asarray(actions[0], dtype=jnp.int8)
    return lane, action, integrated.initialize_state(lane)


def _after_one(seed: int):
    """Return one exactly paired B1 lane and adopted retained state."""

    replay, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    first_action = jnp.asarray(actions[0], dtype=jnp.int8)
    state = integrated.initialize_state(lane)
    first = _sync(
        integrated.evaluate_selected_action_jit(
            lane, first_action, state, mcvp_enabled=False
        )
    )
    assert bool(first.valid_input)
    advanced = _sync(replay.advance(lane, selected_action_id=first_action))
    return advanced, jnp.asarray(actions[1], dtype=jnp.int8), first.state


def _program(width: int, *, mcvp_enabled: bool = False):
    """Create the initial same-width static concurrency profile."""

    return parallel.make_parallel_batch_program(
        width=width,
        semantic_width=width,
        history_axis_width=width,
        current_axis_width=width,
        mcvp_enabled=mcvp_enabled,
    )


@pytest.mark.parametrize("width", (1, 2, 4, 8))
def test_static_factories_cover_declared_widths(width: int) -> None:
    """Construct all declared width/profile callables without dynamic MCVP."""

    assert callable(_program(width, mcvp_enabled=False))
    assert callable(_program(width, mcvp_enabled=True))


def test_width_two_inactive_padding_matches_serial_reference() -> None:
    """Drop one nonzero padding target and preserve its incoming state exactly."""

    idle = _initial(1)
    live = _initial(0)
    lanes, actions, states = zip(idle, live, strict=True)
    carry = serial.BatchSelectedCarry(_stack(lanes), _stack(states))
    active = jnp.asarray((False, True), dtype=jnp.bool_)
    expected = serial.evaluate_selected_action_batch_jit(
        carry, jnp.stack(actions), active, mcvp_enabled=False
    )
    actual = _program(2)(carry, jnp.stack(actions), active)
    _sync((expected, actual))
    _tree_equal(expected, actual)
    assert int(actual.downstream_slot_count) == 1
    assert int(actual.current_backend_id[0]) == int(
        integrated.final_streaming.BACKEND_UNSUPPORTED
    )


def test_width_two_no_positive_and_positive_match_serial_reference() -> None:
    """Compact B0/B1 lanes without batching the no/positive conditional."""

    first = _initial(1)
    second = _after_one(0)
    lanes, actions, states = zip(first, second, strict=True)
    carry = serial.BatchSelectedCarry(_stack(lanes), _stack(states))
    active = jnp.ones((2,), dtype=jnp.bool_)
    expected = serial.evaluate_selected_action_batch_jit(
        carry, jnp.stack(actions), active, mcvp_enabled=False
    )
    actual = _program(2)(carry, jnp.stack(actions), active)
    _sync((expected, actual))
    _tree_equal(expected, actual)
    assert tuple(map(int, actual.historical_pass_count)) == (0, 1)


def test_invalid_state_never_partially_adopts_retained_leaves() -> None:
    """Match reference failure bits and exact all-leaf non-adoption."""

    lane0, action0, state0 = _initial(0)
    lane1, action1, state1 = _initial(1)
    malformed = state1.replace(schema_version=state1.schema_version + 1)
    carry = serial.BatchSelectedCarry(
        _stack((lane0, lane1)), _stack((state0, malformed))
    )
    actions = jnp.stack((action0, action1))
    active = jnp.ones((2,), dtype=jnp.bool_)
    expected = serial.evaluate_selected_action_batch_jit(
        carry, actions, active, mcvp_enabled=False
    )
    actual = _program(2)(carry, actions, active)
    _sync((expected, actual))
    _tree_equal(expected, actual)
    retained_lane = jax.tree.map(
        lambda value: value[1], actual.next_carry.retained
    )
    _tree_equal(malformed, retained_lane)


def _historical_scheduler(values, live):
    """Return bucketed and scalar-reference compilations for exact comparison."""

    actual, _, _, counts = parallel._compile_historical(values, live, 2)
    expected = jax.lax.map(
        parallel.streaming.compile_streaming_history, values
    )
    return actual, expected, counts


_historical_scheduler_jit = jax.jit(_historical_scheduler)


def test_synthetic_mixed_axis_pair_roots_match_scalar_compilations() -> None:
    """Exercise unique root scatter across exact axis and rank-42 pair routes."""

    axis = edge_cases._historical_value(rank=9, scan_cost=512)
    pair = edge_cases._historical_value(rank=42, scan_cost=513)
    actual, expected, counts = _sync(
        _historical_scheduler_jit(
            _stack((axis, pair)), jnp.ones((2,), dtype=jnp.bool_)
        )
    )
    _tree_equal(expected, actual)
    assert tuple(map(int, counts)) == (1, 1)
    query_actual = jax.vmap(parallel.streaming.query_derived_history)(
        actual, _stack((axis.disabled_by_cut, pair.disabled_by_cut))
    )
    query_expected = jax.vmap(parallel.streaming.query_derived_history)(
        expected, _stack((axis.disabled_by_cut, pair.disabled_by_cut))
    )
    _sync((query_actual, query_expected))
    _tree_equal(query_expected, query_actual)


def _current_scheduler(plans, contexts, frames, actions, live):
    """Return private bucketed and scalar-reference current fold results."""

    programs, valid = jax.vmap(parallel._compile_private_current_program)(
        plans, contexts, frames, actions, live
    )
    actual, counts = parallel._classify_current_batch(
        programs, contexts, valid, 2
    )
    expected = jax.lax.map(
        lambda values: integrated._classify_current(
            values[0], values[1], values[2], values[3], values[4]
        ),
        (plans, contexts, frames, actions, live),
    )
    return actual, expected, counts


_current_scheduler_jit = jax.jit(_current_scheduler)


def test_synthetic_current_scalar_axis_routes_match_private_scalar_fold() -> None:
    """Exercise both cheap current buckets without a vmapped route conditional."""

    scalar = edge_cases._current_case("scalar")
    axis = edge_cases._current_case("scan320")
    plans = _stack((scalar[0], axis[0]))
    contexts = _stack((scalar[1], axis[1]))
    frames = jnp.stack((scalar[3].request.frame_id, axis[3].request.frame_id))
    actions = jnp.stack((scalar[2], axis[2]))
    actual, expected, counts = _sync(
        _current_scheduler_jit(
            plans,
            contexts,
            frames,
            actions,
            jnp.ones((2,), dtype=jnp.bool_),
        )
    )
    _tree_equal(expected, actual)
    assert tuple(map(int, counts)) == (1, 1, 0)


def test_synthetic_current_pair_route_matches_private_scalar_fold() -> None:
    """Keep the distinct current pair fallback in a scalar device worklist."""

    plan, context, action, proof, _, _, _ = edge_cases._current_case("pair")
    actual, expected, counts = _sync(
        _current_scheduler_jit(
            _stack((plan,)),
            _stack((context,)),
            jnp.asarray(proof.request.frame_id)[None],
            jnp.asarray(action)[None],
            jnp.ones((1,), dtype=jnp.bool_),
        )
    )
    _tree_equal(expected, actual)
    assert tuple(map(int, counts)) == (0, 0, 1)
