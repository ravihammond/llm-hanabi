"""Targeted exactness tests for the atomic integrated prototype."""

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
    """Load one prototype dependency exactly once for this test process."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


integrated = _load(_HERE / "integrated.py", "tested_atomic_integrated")
fixture = _load(
    _CANDIDATES / "integrated-dense-engine" / "trusted_fixture.py",
    "tested_atomic_fixture",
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


def _assert_selected_equal(expected, actual) -> None:
    """Require exact Follow/Violation equality and a valid prototype result."""

    assert bool(actual.valid_input)
    assert bool(jnp.array_equal(expected.follows, actual.follows))
    assert bool(jnp.array_equal(expected.violates, actual.violates))


@pytest.mark.parametrize("mcvp_enabled", [False, True])
def test_boundary_zero_matches_protected_selected_action(
    mcvp_enabled: bool,
) -> None:
    """Match the protected oracle on a no-history selected clue."""

    _, lane = fixture.lane_at_boundary(0, seed=0)
    action = jnp.asarray(
        fixture.load_trusted_preset_games(1)[0].canonical_action_ids[0],
        dtype=jnp.int8,
    )
    state = integrated.initialize_state(lane)
    expected = _protected_jit(lane, action, mcvp_enabled)
    actual = integrated.evaluate_selected_action_jit(
        lane, action, state, mcvp_enabled=mcvp_enabled
    )
    jax.block_until_ready((expected, actual))
    _assert_selected_equal(expected, actual)
    assert bool(actual.protocol_valid)
    assert bool(actual.chronology_exact)
    assert int(actual.solved_root_count) <= 5


@pytest.mark.parametrize("mcvp_enabled", [False, True])
def test_positive_history_turn_matches_protected_selected_action(
    mcvp_enabled: bool,
) -> None:
    """Match the oracle after a clue creates a historical proof branch."""

    replay, lane = fixture.lane_at_boundary(0, seed=0)
    actions = fixture.load_trusted_preset_games(1)[0].canonical_action_ids
    first_action = jnp.asarray(actions[0], dtype=jnp.int8)
    state = integrated.initialize_state(lane)
    first = integrated.evaluate_selected_action_jit(
        lane, first_action, state, mcvp_enabled=mcvp_enabled
    )
    jax.block_until_ready(first)
    assert bool(first.valid_input)
    lane = replay.advance(lane, selected_action_id=first_action)
    action = jnp.asarray(actions[1], dtype=jnp.int8)
    expected = _protected_jit(lane, action, mcvp_enabled)
    actual = integrated.evaluate_selected_action_jit(
        lane, action, first.state, mcvp_enabled=mcvp_enabled
    )
    jax.block_until_ready((expected, actual))
    _assert_selected_equal(expected, actual)
    assert int(actual.historical_pass_count) == 1
    assert int(actual.solved_root_count) <= 5


def test_global_route_packer_matches_per_root_reference() -> None:
    """Preserve stable per-root prefixes, masks, and overflow evidence."""

    row_count = 256
    capacity = 3
    axis = jnp.arange(row_count, dtype=jnp.int32)
    rows = ((axis * 17 + 5) % integrated.historical.factorized.ROOT_CAPACITY).astype(
        jnp.int32
    )
    route = ((axis * 13 + 7) % 11) < 4
    masks = jnp.stack(
        tuple(
            jnp.left_shift(
                jnp.uint32(1), ((axis + offset * 3) % 25).astype(jnp.uint32)
            )
            for offset in range(4)
        ),
        axis=1,
    )
    expected = integrated.historical.adapter._pack_route(
        route, rows, masks, capacity
    )
    actual = integrated._pack_route_once(route, rows, masks, capacity)
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, expected, actual)
    )


def test_streaming_family_packer_matches_four_reference_packs() -> None:
    """Pack four disjoint families exactly in one live-prefix traversal."""

    row_count = 250
    axis = jnp.arange(row_count, dtype=jnp.int32)
    rows = ((axis * 19 + 3) % integrated.historical.factorized.ROOT_CAPACITY)
    family = (axis * 7 + 2) % 5
    active = family < 4
    route_rows = tuple(active & (family == item) for item in range(4))
    masks = jnp.stack(
        tuple(
            jnp.left_shift(
                jnp.uint32(1), ((axis + offset * 7) % 25).astype(jnp.uint32)
            )
            for offset in range(4)
        ),
        axis=1,
    )
    routes = integrated.historical.adapter._Routes(
        *route_rows,
        jnp.zeros((72, 9), dtype=jnp.bool_),
        jnp.asarray(True),
    )
    expected = (
        integrated.historical.adapter._pack_route(route_rows[0], rows, masks, 1),
        integrated.historical.adapter._pack_route(route_rows[1], rows, masks, 1),
        integrated.historical.adapter._pack_route(route_rows[2], rows, masks, 5),
        integrated.historical.adapter._pack_route(route_rows[3], rows, masks, 34),
    )
    actual = integrated._pack_routes_streaming(
        routes, rows, masks, jnp.asarray(row_count // 5, dtype=jnp.int32)
    )
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, expected, actual)
    )


def test_hybrid_root_compiler_matches_pair_reference_on_both_routes() -> None:
    """Match exact packed words on sparse-axis and balanced-pair branches."""

    rank = integrated.historical.factorized.PRIMITIVE_RANK
    axis = jnp.arange(rank, dtype=jnp.uint32)
    low_valid = jnp.zeros((rank,), dtype=jnp.bool_).at[
        jnp.asarray((0, 1, 2, 7, 8), dtype=jnp.int32)
    ].set(True)
    low_masks = jnp.stack(
        tuple(
            jnp.left_shift(jnp.uint32(1), (axis + offset * 5) % 25)
            for offset in range(4)
        ),
        axis=1,
    )
    balanced_valid = jnp.ones((rank,), dtype=jnp.bool_)
    balanced = jnp.uint32((1 << 12) - 1)
    balanced_masks = jnp.full((rank, 4), balanced, dtype=jnp.uint32)

    @jax.jit
    def compare(valid, masks):
        actual, backend_valid = integrated._compile_one_root_hybrid(
            (valid, masks)
        )
        expected = integrated.historical.factorized._compile_one_root_bucketed(
            (valid, masks)
        )
        return actual, expected, backend_valid

    for valid, masks in (
        (low_valid, low_masks),
        (balanced_valid, balanced_masks),
    ):
        actual, expected, backend_valid = compare(valid, masks)
        assert bool(backend_valid)
        assert bool(jnp.array_equal(actual, expected))


def test_invalid_selected_evaluation_does_not_adopt_new_state() -> None:
    """Keep the exact caller carry when any integrated premise fails."""

    _, lane = fixture.lane_at_boundary(0, seed=0)
    action = jnp.asarray(
        fixture.load_trusted_preset_games(1)[0].canonical_action_ids[0],
        dtype=jnp.int8,
    )
    state = integrated.initialize_state(lane)
    malformed = state.replace(schema_version=state.schema_version + 1)
    actual = integrated.evaluate_selected_action_jit(
        lane, action, malformed, mcvp_enabled=False
    )
    jax.block_until_ready(actual)
    assert not bool(actual.valid_input)
    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, actual.state, malformed)
    )
