# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Reuse an unplayed original candidate after its earlier connection finishes."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_finesse_connections


def _two_candidate_boundary():
    """Give Alice two clued ones and an ordered Prompt for Bob's red two.

    Returns:
        HSM, physical authority, and stored connection before Alice plays R1.
    """
    # Either original clued one could have supplied R1 from Alice's viewpoint.
    hands = {0: (0, 10, 3, 8, 18), 1: (1, 6, 11, 16, 21)}
    authority = semantic_test_fixtures.authority_boundary(
        2, hands, fireworks=(0, 0, 0, 0, 0)
    )
    authority = test_finesse_connections.complete_deck(authority, hands)
    ones = jax.nn.one_hot(0, 25) + jax.nn.one_hot(10, 25)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, :2].set(ones),
        ranks_revealed=authority.ranks_revealed.at[0, 0, :2, 0].set(1),
        info_tokens=authority.info_tokens.at[0, -1].set(0),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = semantic_test_fixtures._install_two_candidate_prompt(
        machine.initialize(authority)
    )
    return machine, authority, state


@pytest.mark.jax
def test_unplayed_candidate_can_supply_an_independent_later_connection():
    """Release Alice's original G1 after R1 completes the older Prompt."""
    # R1 answers the old connection, leaving the other original candidate held.
    machine, authority, state = _two_candidate_boundary()
    original = int(state.hand_card_ids[0, 0, 1])
    old_focus = int(state.hand_card_ids[0, 1, 0])
    new_focus = int(state.hand_card_ids[0, 1, 2])
    authority, completed = semantic_test_fixtures.selected_turn(
        state, authority, 5, num_players=2
    )
    state = completed.next_state
    assert int(state.hand_card_ids[0, 0, 0]) == original
    old_routes = (state.route_focus_card_id == old_focus) & (
        state.route_variant_bits != 0
    )
    assert bool(jnp.any(old_routes))
    assert bool(jnp.all(state.route_prerequisite_count[old_routes] == 0))
    assert not bool(jnp.any(state.route_candidate_card_ids[old_routes] == original))

    # Bob independently identifies G1, then Alice connects his G2 through it.
    authority, intervening = semantic_test_fixtures.selected_turn(
        state, authority, 12, num_players=2
    )
    assert intervening.follows.tolist() == [True]
    assert intervening.capacity_overflow.tolist() == [False]
    authority, connected = semantic_test_fixtures.selected_turn(
        intervening.next_state, authority, 12, num_players=2
    )
    assert connected.follows.tolist() == [True]
    assert connected.capacity_overflow.tolist() == [False]
    state = connected.next_state
    new_routes = (state.route_focus_card_id == new_focus) & (
        state.route_variant_bits != 0
    )
    reused = jnp.any(state.route_candidate_card_ids == original, axis=-1)
    reused &= new_routes[..., None]
    assert bool(jnp.any(reused))
    assert bool(jnp.all(
        state.route_prerequisite_kinds[reused] == hsm_types.RouteKind.PLAY
    ))

    # The new connection creates no second Prompt or blind-play instruction.
    report = test_finesse_connections.profile_actions(
        state, authority, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    notes = report.evidence.card_note_masks[0, 0, 0]
    assert int(notes[hsm_types.CardNoteKind.PROMPT]) == 0
    assert int(notes[hsm_types.CardNoteKind.FINESSE]) == 0
