"""Bounded route merge and Source reclamation behavior."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.route_store import insert_route
from obl.obl_train.conventions.h_group.source_state import (
    reclaim_unreferenced_sources,
)
from obl.obl_train.conventions.h_group.topology import Topology


def _insert_play_route(state: object, identity_mask: int) -> object:
    """Insert one otherwise-identical direct-play route into a test lane."""

    topology = Topology.standard(2)
    prerequisites = (1, 4)
    candidates = prerequisites + (topology.hand_size,)
    return insert_route(
        state,
        valid=jnp.asarray([True]),
        kind=jnp.asarray([2], dtype=jnp.int8),
        owner=jnp.asarray([1], dtype=jnp.int8),
        focus_card_id=jnp.asarray([5], dtype=jnp.int8),
        candidate_card_id=jnp.asarray([5], dtype=jnp.int8),
        identity_mask=jnp.asarray([identity_mask], dtype=jnp.uint32),
        source_id=jnp.asarray([0], dtype=jnp.int8),
        prerequisite_masks=jnp.zeros(prerequisites, dtype=jnp.uint32),
        candidate_card_ids=jnp.full(candidates, -1, dtype=jnp.int8),
        candidate_counts=jnp.zeros(prerequisites, dtype=jnp.int8),
        candidate_indices=jnp.zeros(prerequisites, dtype=jnp.int8),
        prerequisite_kinds=jnp.zeros(prerequisites, dtype=jnp.int8),
        prerequisite_owners=jnp.full(prerequisites, -1, dtype=jnp.int8),
        prerequisite_count=jnp.zeros((1,), dtype=jnp.int8),
    )


@pytest.mark.jax
def test_compatible_routes_merge_and_release_their_unreferenced_source() -> None:
    """Identity alternatives share one route and release Source storage together."""

    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(0))
    authority = jax.tree.map(lambda value: value[None], authority)
    state = HSM(Topology.standard(2), route_capacity=2).initialize(authority)
    state = state.replace(source_active=state.source_active.at[0, 0].set(True))

    merged = _insert_play_route(_insert_play_route(state, 1), 1 << 5)

    assert int(jnp.sum(merged.route_active)) == 1
    assert int(merged.route_identity_mask[0, 0]) == (1 | (1 << 5))
    assert not bool(merged.capacity_overflow[0])
    assert bool(reclaim_unreferenced_sources(merged).source_active[0, 0])

    released = reclaim_unreferenced_sources(
        merged.replace(route_active=jnp.zeros_like(merged.route_active))
    )
    assert not bool(released.source_active[0, 0])
