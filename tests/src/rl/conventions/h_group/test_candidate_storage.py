# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check lossless candidate bounds through the canonical Route storage seam."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import route_store


def _empty_state():
    """Create a small canonical bank without engine or matching work.

    Returns:
        Two-player state with two empty Route rows and five-card hands.
    """
    # Storage tests need the real immutable state, but no physical game simulation.
    literal = jnp.full((1, 2, 5), hsm_types.FULL_IDENTITY_MASK, jnp.uint32)
    return hsm_types.HSMState(
        hand_card_ids=jnp.arange(10, dtype=jnp.int8).reshape(1, 2, 5),
        early_game_active=jnp.ones((1,), jnp.bool_),
        capacity_overflow=jnp.zeros((1,), jnp.bool_),
        **observer_state.initialize_variants(literal),
        **observer_state.empty_good_touch_facts(1),
        **candidate_storage.pack_fields(route_store.empty_routes(1, 2, 5)),
    )


@pytest.mark.jax
def test_every_five_card_candidate_count_and_index_round_trips():
    """Retain all 36 count/index pairs, including exhausted five-card windows."""
    # Counts and cursors are independent, so cover their full Cartesian product.
    counts = jnp.repeat(jnp.arange(6, dtype=jnp.int8), 6)
    indices = jnp.tile(jnp.arange(6, dtype=jnp.int8), 6)
    packed = candidate_storage.pack(counts, indices)
    assert packed.dtype == jnp.uint8
    assert packed.size * packed.dtype.itemsize == 36
    assert candidate_storage.counts(packed).tolist() == counts.tolist()
    assert candidate_storage.indices(packed).tolist() == indices.tolist()


@pytest.mark.jax
def test_partial_candidate_updates_and_route_clearing_preserve_other_bounds():
    """Update either logical field while retaining the other and clear rows exactly."""
    state = _empty_state()
    counts = jnp.asarray([[[5, 4, 3, 2], [1, 2, 3, 4]]], jnp.int8)
    indices = jnp.asarray([[[5, 1, 0, 2], [0, 1, 2, 3]]], jnp.int8)
    state = candidate_storage.update(state, route_candidate_counts=counts)
    state = candidate_storage.update(state, route_candidate_indices=indices)
    assert state.route_candidate_counts.tolist() == counts.tolist()
    assert state.route_candidate_indices.tolist() == indices.tolist()
    assert "route_candidate_counts" not in state.__dataclass_fields__
    assert "route_candidate_indices" not in state.__dataclass_fields__
    assert state.route_candidate_bounds.nbytes == 8

    # An exhausted cursor remains representable while its original count changes.
    updated_counts = counts.at[0, 0, 0].set(4)
    state = candidate_storage.update(state, route_candidate_counts=updated_counts)
    assert state.route_candidate_indices.tolist() == indices.tolist()
    cleared = route_store.clear_route_rows(state, jnp.asarray([[True, False]]))
    assert cleared.route_candidate_counts[0, 0].tolist() == [0, 0, 0, 0]
    assert cleared.route_candidate_indices[0, 0].tolist() == [0, 0, 0, 0]
    assert cleared.route_candidate_counts[0, 1].tolist() == counts[0, 1].tolist()
    assert cleared.route_candidate_indices[0, 1].tolist() == indices[0, 1].tolist()


@pytest.mark.jax
def test_transient_route_extension_and_compaction_preserve_packed_bounds():
    """Keep live windows intact when temporary replacement capacity is reclaimed."""
    state = _empty_state()
    counts = jnp.asarray([[[5, 4, 0, 0], [3, 0, 0, 0]]], jnp.int8)
    indices = jnp.asarray([[[4, 2, 0, 0], [1, 0, 0, 0]]], jnp.int8)
    state = candidate_storage.update(
        state, route_candidate_counts=counts, route_candidate_indices=indices,
        route_variant_bits=jnp.asarray([[1, 2]], jnp.uint32),
    )
    # Working capacity can grow without adding a second persistent bound array.
    expanded = route_store.extend_routes(state, 3)
    assert expanded.route_candidate_bounds.shape == (1, 5, 4)
    assert expanded.route_candidate_counts[0, 2:].tolist() == [[0] * 4] * 3
    fitted = route_store.fit_routes(expanded, 2)
    assert fitted.route_candidate_counts.tolist() == counts.tolist()
    assert fitted.route_candidate_indices.tolist() == indices.tolist()
    assert fitted.capacity_overflow.tolist() == [False]
