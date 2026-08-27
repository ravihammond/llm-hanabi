"""Focused exactness tests for the compact scalar-lax.map batch schedule."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest


_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent


def _load(path: Path, name: str):
    """Load one exact prototype module for this test process."""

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


batch = _load(_HERE / "batch.py", "integrated_streaming_finalist_batch")
integrated = batch.integrated
fixture = _load(
    _CANDIDATES / "integrated-dense-engine" / "trusted_fixture.py",
    "integrated_streaming_finalist_fixture",
)


def _stack(values):
    """Stack equal-structure lane or retained-state pytrees."""

    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *values)


def _sync(value):
    """Synchronize every output leaf before making assertions."""

    jax.tree.map(lambda leaf: leaf.block_until_ready(), value)
    return value


def _initial(seed: int):
    """Return one boundary-zero lane, selected action, and fresh state."""

    _, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    action = jnp.asarray(actions[0], dtype=jnp.int8)
    return lane, action, integrated.initialize_state(lane)


def _after_one(seed: int):
    """Return a paired B1 lane, selected action, and adopted state."""

    replay, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    action0 = jnp.asarray(actions[0], dtype=jnp.int8)
    state = integrated.initialize_state(lane)
    first = _sync(
        integrated.evaluate_selected_action_jit(
            lane, action0, state, mcvp_enabled=False
        )
    )
    assert bool(first.valid_input)
    lane = _sync(replay.advance(lane, selected_action_id=action0))
    return lane, jnp.asarray(actions[1], dtype=jnp.int8), first.state


def _assert_tree_equal(expected, actual) -> None:
    """Require exact equality for every pytree leaf."""

    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, expected, actual))


def _assert_lane_matches_scalar(expected, actual, lane_id: int) -> None:
    """Compare public results, stage evidence, backend evidence, and state."""

    fields = (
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
    for name in fields:
        assert bool(
            jnp.array_equal(getattr(expected, name), getattr(actual, name)[lane_id])
        ), name
    state = jax.tree.map(lambda leaf: leaf[lane_id], actual.next_carry.retained)
    _assert_tree_equal(expected.state, state)
    assert int(actual.failure_bits[lane_id]) == 0


@pytest.mark.parametrize("width", (1, 2, 4, 8))
def test_supported_homogeneous_widths_match_scalar(width: int) -> None:
    """Match scalar semantics and atomic adoption at every supported width."""

    lane, action, state = _initial(0)
    carry = batch.BatchSelectedCarry(
        _stack((lane,) * width), _stack((state,) * width)
    )
    actions = jnp.full((width,), action, dtype=jnp.int8)
    active = jnp.ones((width,), dtype=jnp.bool_)
    expected = integrated.evaluate_selected_action_jit(
        lane, action, state, mcvp_enabled=False
    )
    actual = batch.evaluate_selected_action_batch_jit(
        carry, actions, active, mcvp_enabled=False
    )
    _sync((expected, actual))
    assert int(actual.downstream_slot_count) == width
    for lane_id in range(width):
        _assert_lane_matches_scalar(expected, actual, lane_id)


def test_heterogeneous_no_and_positive_history_match_scalars() -> None:
    """Keep B0 and B1 heavy conditionals scalar inside one width-two map."""

    first = _initial(1)
    second = _after_one(0)
    lanes, actions, states = zip(first, second, strict=True)
    carry = batch.BatchSelectedCarry(_stack(lanes), _stack(states))
    actual = batch.evaluate_selected_action_batch_jit(
        carry,
        jnp.stack(actions),
        jnp.ones((2,), dtype=jnp.bool_),
        mcvp_enabled=False,
    )
    expected = tuple(
        integrated.evaluate_selected_action_jit(
            lane, action, state, mcvp_enabled=False
        )
        for lane, action, state in zip(lanes, actions, states, strict=True)
    )
    _sync((expected, actual))
    for lane_id, scalar in enumerate(expected):
        _assert_lane_matches_scalar(scalar, actual, lane_id)
    assert tuple(map(int, actual.historical_pass_count)) == (0, 1)


def test_inactive_lane_is_unscheduled_and_keeps_state() -> None:
    """Compact one active nonzero slot and drop the inactive padding slot."""

    idle = _initial(1)
    live = _initial(0)
    lanes, actions, states = zip(idle, live, strict=True)
    carry = batch.BatchSelectedCarry(_stack(lanes), _stack(states))
    actual = batch.evaluate_selected_action_batch_jit(
        carry,
        jnp.stack(actions),
        jnp.asarray((False, True)),
        mcvp_enabled=False,
    )
    expected = integrated.evaluate_selected_action_jit(
        *live, mcvp_enabled=False
    )
    _sync((expected, actual))
    assert int(actual.downstream_slot_count) == 1
    assert not bool(actual.semantic_scheduled[0])
    assert int(actual.failure_bits[0]) == 0
    assert int(actual.current_backend_id[0]) == int(
        integrated.final_streaming.BACKEND_UNSUPPORTED
    )
    idle_state = jax.tree.map(lambda leaf: leaf[0], actual.next_carry.retained)
    _assert_tree_equal(idle[2], idle_state)
    _assert_lane_matches_scalar(expected, actual, 1)


def test_invalid_action_and_state_fail_without_adoption() -> None:
    """Name request and chronology failures independently in one batch."""

    lane0, _, state0 = _initial(0)
    lane1, action1, state1 = _initial(1)
    malformed = state1.replace(schema_version=state1.schema_version + 1)
    carry = batch.BatchSelectedCarry(
        _stack((lane0, lane1)), _stack((state0, malformed))
    )
    actual = batch.evaluate_selected_action_batch_jit(
        carry,
        jnp.asarray((-1, int(action1)), dtype=jnp.int8),
        jnp.ones((2,), dtype=jnp.bool_),
        mcvp_enabled=False,
    )
    _sync(actual)
    assert tuple(map(bool, actual.valid_input)) == (False, False)
    assert int(actual.failure_bits[0]) == int(batch.FAIL_REQUEST_ACTION)
    assert int(actual.failure_bits[1]) in (
        int(batch.FAIL_PROTOCOL),
        int(batch.FAIL_CHRONOLOGY),
    )
    _assert_tree_equal(carry.retained, actual.next_carry.retained)


def test_context_failure_bit_precedes_downstream_failures() -> None:
    """Keep a direct-context rejection distinct from historical/final failure."""

    false = jnp.asarray((False,))
    true = jnp.asarray((True,))
    zero = jnp.asarray((0,), dtype=jnp.int32)
    semantics = batch._LaneSemanticResult(
        false,
        false,
        false,
        false,
        true,
        false,
        false,
        false,
        false,
        false,
        false,
        zero,
        zero,
        zero,
        zero,
    )
    chronology = SimpleNamespace(
        validity=SimpleNamespace(protocol_valid=true, exact_output=true)
    )
    bits = batch._failure_bits(true, true, chronology, semantics, false)
    assert int(bits[0]) == int(batch.FAIL_CONTEXT)


def test_static_mcvp_profiles_each_match_scalar_width_one() -> None:
    """Keep MCVP off/on as separate executable-wide static profiles."""

    lane, _, state = _initial(0)
    action = jnp.asarray(8, dtype=jnp.int8)
    carry = batch.BatchSelectedCarry(_stack((lane,)), _stack((state,)))
    for enabled in (False, True):
        expected = integrated.evaluate_selected_action_jit(
            lane, action, state, mcvp_enabled=enabled
        )
        actual = batch.evaluate_selected_action_batch_jit(
            carry,
            action[None],
            jnp.ones((1,), dtype=jnp.bool_),
            mcvp_enabled=enabled,
        )
        _sync((expected, actual))
        _assert_lane_matches_scalar(expected, actual, 0)
