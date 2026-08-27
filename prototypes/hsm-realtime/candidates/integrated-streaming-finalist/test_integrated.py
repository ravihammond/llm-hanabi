"""Focused scalar exactness tests for the integrated streaming candidate."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.projections.selected import (
    evaluate_selected_action as evaluate_protected,
)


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


integrated = _load(
    _HERE / "integrated.py", "integrated_streaming_finalist_scalar"
)
fixture = _load(
    _CANDIDATES / "integrated-dense-engine" / "trusted_fixture.py",
    "integrated_streaming_finalist_fixture",
)


_protected_jit = jax.jit(
    lambda lane, action, mcvp: evaluate_protected(
        lane,
        selected_action_id=action,
        num_players=5,
        mcvp_enabled=mcvp,
    ),
    static_argnums=(2,),
)


def _sync(value):
    """Synchronize every output leaf before making assertions."""

    jax.tree.map(lambda leaf: leaf.block_until_ready(), value)
    return value


def _initial(seed: int = 0):
    """Return a canonical B0 lane, selected action, and fresh state."""

    replay, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    action = jnp.asarray(actions[0], dtype=jnp.int8)
    return replay, lane, actions, action, integrated.initialize_state(lane)


def _assert_selected_equal(expected, actual) -> None:
    """Require exact public output equality and a valid integrated result."""

    assert bool(actual.valid_input)
    assert bool(jnp.array_equal(expected.follows, actual.follows))
    assert bool(jnp.array_equal(expected.violates, actual.violates))
    assert bool(actual.action_valid)
    assert bool(actual.protocol_valid)
    assert bool(actual.chronology_exact)
    assert bool(actual.direct_context_valid)
    assert bool(actual.accepted_complete)
    assert bool(actual.historical_complete)
    assert bool(actual.plan_complete)


@pytest.mark.parametrize("mcvp_enabled", [False, True])
def test_b0_matches_protected_selected_action(mcvp_enabled: bool) -> None:
    """Match the protected oracle at the decisive no-history coordinate."""

    _, lane, _, action, state = _initial(0)
    expected = _protected_jit(lane, action, mcvp_enabled)
    actual = integrated.evaluate_selected_action_jit(
        lane, action, state, mcvp_enabled=mcvp_enabled
    )
    _sync((expected, actual))
    _assert_selected_equal(expected, actual)
    assert int(actual.historical_pass_count) == 0
    assert int(actual.solved_root_count) <= 5


def test_b1_positive_history_matches_protected_selected_action() -> None:
    """Match the protected oracle after one accepted historical clue."""

    replay, lane, actions, action0, state = _initial(0)
    first = _sync(
        integrated.evaluate_selected_action_jit(
            lane, action0, state, mcvp_enabled=False
        )
    )
    assert bool(first.valid_input)
    lane = _sync(replay.advance(lane, selected_action_id=action0))
    action1 = jnp.asarray(actions[1], dtype=jnp.int8)
    expected = _protected_jit(lane, action1, False)
    actual = integrated.evaluate_selected_action_jit(
        lane, action1, first.state, mcvp_enabled=False
    )
    _sync((expected, actual))
    _assert_selected_equal(expected, actual)
    assert int(actual.historical_pass_count) == 1
    assert int(actual.solved_root_count) <= 5


def test_direct_context_uses_classifier_owner_pytree_type() -> None:
    """Close the reviewed lookalike-NamedTuple integration counterexample."""

    _, lane, _, _, state = _initial(0)
    request, boundary = integrated._request_and_boundary(
        lane, mcvp_enabled=False
    )
    chronology = (
        integrated.chronology_retained.compile_chronological_knowledge_retained(
            boundary, request, state, integrated._SHAPE
        )
    )
    atomic = _sync(integrated._atomic_inputs(boundary, request, chronology))
    owner = integrated.historical_adapter.selected_classifier.DensePhysicalContext
    assert type(atomic.context) is owner
    assert bool(atomic.context.valid_input)
    assert bool(atomic.coordinate_valid)


def test_invalid_action_fails_closed_and_preserves_state() -> None:
    """Reject a caller-supplied out-of-range action without state adoption."""

    _, lane, _, _, state = _initial(0)
    actual = _sync(
        integrated.evaluate_selected_action_jit(
            lane,
            jnp.asarray(-1, dtype=jnp.int8),
            state,
            mcvp_enabled=False,
        )
    )
    assert not bool(actual.valid_input)
    assert not bool(actual.action_valid)
    assert not bool(actual.follows)
    assert not bool(actual.violates)
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, actual.state, state)
    )


def test_malformed_retained_state_is_not_partially_adopted() -> None:
    """Preserve every caller-state leaf after a chronology protocol failure."""

    _, lane, _, action, state = _initial(0)
    malformed = state.replace(schema_version=state.schema_version + 1)
    actual = _sync(
        integrated.evaluate_selected_action_jit(
            lane, action, malformed, mcvp_enabled=False
        )
    )
    assert not bool(actual.valid_input)
    assert not bool(actual.protocol_valid)
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, actual.state, malformed)
    )
