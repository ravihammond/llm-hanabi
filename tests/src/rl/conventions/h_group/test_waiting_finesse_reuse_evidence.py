# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Require owner-established evidence before reusing a waiting finesse."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group.test_finesse_connections import profile_actions
from tests.src.rl.conventions.h_group.finesse_connection_test_support import (
    three_responder_boundary,
)
from tests.src.rl.conventions.h_group.test_waiting_conditional_finesse import (
    _waiting_boundary,
)


@pytest.mark.jax
def test_resolved_conditional_finesse_supplies_a_later_clue_while_waiting():
    """Reuse Cathy's original G3 after Bob's original blocker disappears."""
    # Alice's real clue first leaves G3 conditional between Bob and Cathy.
    machine, authority, state = _waiting_boundary(bob_chop=True)
    original = int(state.hand_card_ids[0, 2, 3])
    focus = int(state.hand_card_ids[0, 3, 1])
    authority, first = semantic_test_fixtures.selected_turn(
        state, authority, 25, num_players=5
    )
    assert first.follows.tolist() == [True]
    authority, discarded = semantic_test_fixtures.selected_turn(
        first.next_state, authority, 0, num_players=5
    )
    assert discarded.follows.tolist() == [True]

    # Cathy now owns the sole original G3, but G2 has still not been played.
    before = profile_actions(
        discarded.next_state, authority, jnp.asarray([[10]]),
        jnp.asarray([[True]]), machine.topology,
    )
    assert int(before.evidence.card_note_masks[
        0, 2, 3, hsm_types.CardNoteKind.FINESSE
    ]) == 1 << 12
    assert int(before.evidence.ready_masks[0, 2, 3, 2]) == 0
    assert not bool(jnp.any(
        before.evidence.conditional_finesses.card_ids == original
    ))

    # Her green clue to Donald's G5 reuses that duty alongside Alice and Emily.
    assert before.result.follows.tolist() == [[True]]
    assert before.evidence.play_meaning.tolist() == [[True]]
    assert before.evidence.finesse_route.tolist() == [[False]]
    _, selected = semantic_test_fixtures.selected_turn(
        discarded.next_state, authority, 10, num_players=5
    )
    assert selected.follows.tolist() == [True]
    state = selected.next_state
    routes = (state.route_variant_bits != 0) & (state.route_focus_card_id == focus)
    reused = jnp.any(state.route_candidate_card_ids == original, axis=-1)
    reused &= routes[..., None]
    assert bool(jnp.any(reused))
    assert bool(jnp.all(jnp.where(
        reused, state.route_prerequisite_kinds == int(hsm_types.RouteKind.PLAY), True
    )))
    assert not bool(jnp.any(selected.capacity_overflow))


@pytest.mark.jax
def test_unresolved_conditional_finesse_cannot_supply_an_established_chain():
    """Reject Cathy's G5 clue while the earlier G3 supplier remains unresolved."""
    # This time Bob's ordinary discard leaves his original G3 candidate alive.
    machine, authority, state = _waiting_boundary()
    bob_card = int(state.hand_card_ids[0, 1, 3])
    cathy_card = int(state.hand_card_ids[0, 2, 3])
    authority, first = semantic_test_fixtures.selected_turn(
        state, authority, 25, num_players=5
    )
    assert first.follows.tolist() == [True]
    authority, discarded = semantic_test_fixtures.selected_turn(
        first.next_state, authority, 0, num_players=5
    )
    assert discarded.follows.tolist() == [True]
    state = discarded.next_state
    assert bool(jnp.any(state.hand_card_ids == bob_card))

    # Cathy still depends on Bob's original card, so neither possibility is proof.
    before = profile_actions(
        state, authority, jnp.asarray([[10]]), jnp.asarray([[True]]),
        machine.topology,
    )
    conditional = before.evidence.conditional_finesses
    assert bool(jnp.any(
        (conditional.card_ids == cathy_card)
        & (conditional.identity_masks == 1 << 12)
        & (conditional.blocker_card_ids == bob_card)
    ))
    assert int(before.evidence.card_note_masks[
        0, 2, 3, hsm_types.CardNoteKind.FINESSE
    ]) == 0

    # Donald is next, leaving no eligible new blind supplier before his G5.
    assert before.evidence.play_meaning.tolist() == [[False]]
    assert before.evidence.finesse_route.tolist() == [[False]]
    assert before.result.follows.tolist() == [[False]]
    _, selected = semantic_test_fixtures.selected_turn(
        state, authority, 10, num_players=5
    )
    assert selected.follows.tolist() == [False]
    assert selected.violations.tolist() == [True]
    assert not bool(jnp.any(selected.capacity_overflow))


@pytest.mark.jax
def test_clue_does_not_skip_another_original_response_candidate():
    """Keep Donald's R1 unresolved when Bob clues before Cathy's opportunity."""
    # Give Donald another one without changing any physical copy counts.
    machine, authority, _ = three_responder_boundary(bob_has_red=False)
    replacement = 20 + int(jnp.argmax(authority.deck[0, 20:].reshape(-1, 25)[:, 10]))
    white_five = authority.player_hands[0, 3, 2]
    green_one = authority.deck[0, replacement]
    assert int(jnp.argmax(green_one)) == 10
    authority = authority.replace(
        player_hands=authority.player_hands.at[0, 3, 2].set(green_one),
        deck=authority.deck.at[0, replacement].set(white_five),
    )
    state = machine.initialize(authority)
    cathy_card = int(state.hand_card_ids[0, 2, 3])
    donald_card = int(state.hand_card_ids[0, 3, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 23, num_players=5
    )
    assert clue.follows.tolist() == [True]

    # Bob's rank-one clue passes only Bob, leaving Cathy before Donald's R1.
    result = profile_actions(
        clue.next_state, authority, jnp.asarray([[33]]), jnp.asarray([[True]]),
        machine.topology,
    )
    conditions = result.evidence.conditional_finesses
    assert bool(jnp.any(
        (conditions.card_ids == donald_card)
        & (conditions.blocker_card_ids == cathy_card)
    ))
    focuses = result.evidence.focus_card_ids[0, 0]
    assert bool(jnp.any(focuses == donald_card))
    assert bool(jnp.all((focuses < 0) | (focuses == donald_card)))
    assert int(result.evidence.card_note_masks[
        0, 3, 3, hsm_types.CardNoteKind.FINESSE
    ]) == 0
    assert not bool(jnp.any(result.result.capacity_overflow))
