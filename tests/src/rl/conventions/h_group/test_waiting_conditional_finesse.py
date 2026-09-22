# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep future conditional finesse meanings separate from current responses."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology, hsm_types, rule_hierarchy
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_finesse_connections


def _waiting_boundary(*, bob_chop=False, cathy_connector=True):
    """Place two possible G3 suppliers behind Alice's established G2.

    Args:
        bob_chop: Whether Bob's original G3 is also his only unclued card.
        cathy_connector: Whether Cathy also holds an original G3 supplier.

    Returns:
        The five-player machine, authority, and initialized convention state.
    """
    # Alice already knows G2, while Bob and Cathy can connect Emily's G4.
    hands = {
        0: (6, 11, 16, 21),
        1: (12, 7, 2, 17) if bob_chop else (7, 2, 17, 12),
        2: (8, 3, 18, 12 if cathy_connector else 5),
        3: (9, 14, 19, 5),
        4: (1, 22, 23, 13),
    }
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(0, 0, 1, 0, 0)
    )
    authority = test_finesse_connections.complete_deck(authority, hands)
    # Leave room for both players' later discards to be authority-legal.
    authority = authority.replace(
        info_tokens=authority.info_tokens.at[0, -1].set(0),
        card_knowledge=authority.card_knowledge.at[0, 0, 1].set(
            jax.nn.one_hot(11, 25)
        ),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 1, 1].set(1),
        colors_revealed=authority.colors_revealed.at[0, 0, 1, 2].set(1),
    )
    if bob_chop:
        # Clued newer cards leave Bob's original G3 on both chop and finesse.
        identities = jnp.asarray(hands[1][1:])
        slots = jnp.arange(1, 4)
        authority = authority.replace(
            card_knowledge=authority.card_knowledge.at[0, 1, 1:].set(
                jax.nn.one_hot(identities, 25)
            ),
            ranks_revealed=authority.ranks_revealed.at[
                0, 1, slots, identities % 5
            ].set(1),
            colors_revealed=authority.colors_revealed.at[
                0, 1, slots, identities // 5
            ].set(1),
        )
    machine = h_group.HSM(game_topology.Topology.standard(5))
    # This midgame boundary has already left the opening discard restriction.
    state = machine.initialize(authority).replace(
        early_game_active=jnp.asarray([False])
    )
    return machine, authority, state


@pytest.mark.jax
def test_future_conditional_finesse_waits_without_passing_original_candidates():
    """Retain Cathy's conditional G3 while Bob acts before G2 is played."""
    # Establish the future response through a real green clue, not stored rows.
    machine, authority, state = _waiting_boundary()
    bob_card = int(state.hand_card_ids[0, 1, 3])
    cathy_card = int(state.hand_card_ids[0, 2, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 25, num_players=5
    )
    assert clue.follows.tolist() == [True]
    state = clue.next_state

    # Cathy retains a conditional annotation, but neither card is playable yet.
    bob = test_finesse_connections.profile_actions(
        state, authority, jnp.asarray([[0]]), jnp.asarray([[True]]),
        machine.topology,
    )
    conditional = bob.evidence.conditional_finesses
    assert bool(jnp.any(
        (conditional.card_ids == cathy_card)
        & (conditional.identity_masks == 1 << 12)
        & (conditional.blocker_card_ids == bob_card)
    ))
    assert not bool(jnp.any(bob.evidence.ready_masks[0, 1:3, :, 2]))
    assert not bool(bob.evidence.rule_violations[
        0, 0, int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ])

    # Bob's normal discard cannot pass an opportunity that is not playable.
    authority, waited = semantic_test_fixtures.selected_turn(
        state, authority, 0, num_players=5
    )
    assert waited.follows.tolist() == [True]
    future = state.route_prerequisite_kinds == int(
        hsm_types.RouteKind.CONDITIONAL_FINESSE
    )
    assert bool(jnp.any(future[..., 1]))
    assert bool(jnp.all(jnp.where(
        future,
        waited.next_state.route_candidate_indices == state.route_candidate_indices,
        True,
    )))


@pytest.mark.jax
def test_original_candidate_discard_establishes_a_waiting_conditional_supplier():
    """Infer Cathy's original G3 after Bob discards without making it ready."""
    # The real clue leaves two suppliers, and Bob may discard before G2 plays.
    machine, authority, state = _waiting_boundary(bob_chop=True)
    bob_card = int(state.hand_card_ids[0, 1, 0])
    cathy_card = int(state.hand_card_ids[0, 2, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 25, num_players=5
    )
    assert clue.follows.tolist() == [True]
    authority, discarded = semantic_test_fixtures.selected_turn(
        clue.next_state, authority, 0, num_players=5
    )
    assert discarded.follows.tolist() == [True]
    state = discarded.next_state
    assert not bool(jnp.any(state.hand_card_ids == bob_card))

    # Cathy's unique original supplier is established while green stays at one.
    cathy = test_finesse_connections.profile_actions(
        state, authority, jnp.asarray([[0, 7]]), jnp.asarray([[True, True]]),
        machine.topology,
    )
    assert int(cathy.evidence.card_note_masks[
        0, 2, 3, hsm_types.CardNoteKind.FINESSE
    ]) == 1 << 12
    assert int(cathy.evidence.ready_masks[0, 2, 3, 2]) == 0
    assert not bool(jnp.any(cathy.evidence.conditional_finesses.card_ids == bob_card))
    assert not bool(jnp.any(cathy.evidence.rule_violations[
        ..., int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ]))

    # Catalogue and selected evaluation agree while her original card compacts.
    authority, waited = semantic_test_fixtures.selected_turn(
        state, authority, 0, num_players=5
    )
    assert waited.follows.tolist() == cathy.result.follows[:, 0].tolist() == [True]
    assert waited.violations.tolist() == cathy.result.violations[:, 0].tolist()
    assert int(waited.next_state.hand_card_ids[0, 2, 2]) == cathy_card


def _next_draw_is_green_three(authority):
    """Exchange an undrawn G3 with the next card without changing copy counts.

    Args:
        authority: Complete five-player deck with a spare undrawn G3.

    Returns:
        The same authority boundary with G3 at the next draw position.
    """
    # Both cards stay in the deck; only their unseen draw order changes.
    undrawn = authority.deck[0, 20:].reshape(-1, 25)
    slot = 20 + int(jnp.argmax(undrawn[:, 12]))
    assert int(jnp.argmax(authority.deck[0, slot])) == 12
    first, replacement = authority.deck[0, 20], authority.deck[0, slot]
    return authority.replace(
        deck=authority.deck.at[0, 20].set(replacement).at[0, slot].set(first)
    )


@pytest.mark.jax
def test_removed_waiting_finesse_does_not_transfer_to_matching_draw():
    """Release Bob's original G3 duty even when his next draw is another G3."""
    # The clue has one actual blind supplier and one still-undrawn matching copy.
    machine, authority, state = _waiting_boundary(
        bob_chop=True, cathy_connector=False
    )
    authority = _next_draw_is_green_three(authority)
    original = int(state.hand_card_ids[0, 1, 0])
    focus = int(state.hand_card_ids[0, 4, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 25, num_players=5
    )
    assert clue.follows.tolist() == [True]
    bob = test_finesse_connections.profile_actions(
        clue.next_state, authority, jnp.asarray([[0]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert int(bob.evidence.card_note_masks[
        0, 1, 0, hsm_types.CardNoteKind.FINESSE
    ]) == 1 << 12

    # Removing the unready original is legal and cannot appoint the new draw.
    authority, discarded = semantic_test_fixtures.selected_turn(
        clue.next_state, authority, 0, num_players=5
    )
    assert discarded.follows.tolist() == [True]
    state = discarded.next_state
    replacement = int(state.hand_card_ids[0, 1, 3])
    assert replacement != original
    assert not bool(jnp.any(state.hand_card_ids == original))
    assert int(jnp.argmax(authority.player_hands[0, 1, 3])) == 12

    # Return to the giver through real turns, including a harmless known-G2 clue.
    for action in (0, 15, 0):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.follows.tolist() == [True]
        state = update.next_state
    alice = test_finesse_connections.profile_actions(
        state, authority, jnp.asarray([[5]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert int(alice.evidence.card_note_masks[
        0, 1, 3, hsm_types.CardNoteKind.FINESSE
    ]) == 0
    assert int(alice.evidence.ready_masks[0, 1, 3, 2]) == 0
    assert not bool(jnp.any(alice.evidence.conditional_finesses.card_ids == replacement))
    focus_slot = int(jnp.argmax(state.hand_card_ids[0, 4] == focus))
    assert int(alice.evidence.card_note_masks[
        0, 4, focus_slot, hsm_types.CardNoteKind.PLAY
    ]) == 0
