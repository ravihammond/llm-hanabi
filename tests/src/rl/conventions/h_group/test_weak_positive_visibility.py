# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check visible positive evidence without granting useful-copy commitments."""

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import observer_state


@pytest.mark.parametrize("compatible", (True, False), ids=("compatible", "contradicted"))
@pytest.mark.jax
def test_visible_weak_positive_fact_must_agree_with_observed_identity(compatible):
    """Reject only the observer whose weak fact contradicts a visible card.

    Args:
        compatible: Whether Alice's positive mask includes Cathy's visible card.
    """
    environment = jaxmarl.make("hanabi", num_agents=3, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(31))
    # Cathy is outside both Alice's own hand and an Alice/Bob joint frame.
    # Read only this card, which Alice can see, to construct the contradiction.
    actual = int(jnp.argmax(authority.player_hands[2, 0].reshape(-1)))
    different = (actual + 1) % 25
    mask = (1 << different) | ((1 << actual) if compatible else 0)
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = game_topology.Topology.standard(3)
    state = h_group.HSM(topology).initialize(authority)
    assert not bool(jnp.any(state.route_variant_bits))
    state = observer_state.insert_good_touch_facts(
        state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 2, 0],
        identity_mask=jnp.asarray([mask], jnp.uint32),
        variant_bits=jnp.asarray([1], jnp.uint32), requires_useful_copy=False,
    )

    views, _ = authority_lib.project_safe_actions(
        state, authority, jnp.asarray([[0]], jnp.int32), topology,
        all_outer=True, variant_limit=3,
    )

    # Other observers have no such fact and cannot inherit Alice's contradiction.
    assert not bool(jnp.any(views.capacity_overflow))
    assert views.variant_active.tolist() == [[compatible, True, True]]
