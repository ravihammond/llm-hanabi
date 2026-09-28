# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain deferred finesse knowledge after an owner supplies its prerequisite."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group.finesse_connection_test_support import (
    complete_deck,
)


profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def _blue_chain_boundary(
    *, unrelated_identity=6, competing_supplier=False, prerequisite_owner=1,
    supplier_owner=1,
):
    """Place the first two known blue cards before an unclued blue connection.

    Args:
        unrelated_identity: Identity beside Bob's blue prerequisite and supplier.
        competing_supplier: Whether Donald also holds B3 in his finesse position.
        prerequisite_owner: Seat holding the established B2 before Alice's clue.
        supplier_owner: Seat holding the original unclued B3 finesse candidate.

    Returns:
        The five-player HSM, complete initial authority, and convention state.
    """
    # Start before B1 plays so the real engine accounts for every physical copy.
    hands = {
        0: (0, 5, 10, 15),
        1: (21, unrelated_identity, 11, 22),
        2: (2, 7, 12, 17),
        3: (3, 8, 13, 22 if competing_supplier else 18),
        4: (20, 9, 14, 23),
    }
    if prerequisite_owner != 1:
        # Move B2 without changing the physical copies in the complete deal.
        other_hand = hands[prerequisite_owner]
        hands[1] = (other_hand[0], *hands[1][1:])
        hands[prerequisite_owner] = (21, *other_hand[1:])
    if supplier_owner != 1:
        # Keep the former owner's last card as an earlier hidden possibility.
        other_hand = hands[supplier_owner]
        hands[1] = (*hands[1][:-1], other_hand[-1])
        hands[supplier_owner] = (*other_hand[:-1], 22)
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(0, 0, 0, 0, 0)
    )
    authority = complete_deck(authority, hands)

    # Only B1 and B2 have literal clues; the later clue must discover B3 itself.
    owners = jnp.asarray([4, prerequisite_owner])
    identities = jnp.asarray([20, 21])
    authority = authority.replace(
        cur_player_idx=jax.nn.one_hot(4, 5)[None],
        card_knowledge=authority.card_knowledge.at[0, owners, 0].set(
            jax.nn.one_hot(identities, 25)
        ),
        ranks_revealed=authority.ranks_revealed.at[
            0, owners, 0, identities % 5
        ].set(1),
        colors_revealed=authority.colors_revealed.at[0, owners, 0, 4].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(5))
    return machine, authority, machine.initialize(authority)


@pytest.mark.jax
def test_two_intervening_players_keep_the_same_owners_deferred_finesse():
    """Keep Bob's original B3 established for both intervening observers."""
    # Emily supplies B1, then Alice clues her B4 through Bob's known B2 and B3.
    machine, authority, state = _blue_chain_boundary()
    original = int(state.hand_card_ids[0, 1, 3])
    for action in (4, 46, 4):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.follows.tolist() == [True]
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state

    # Cathy and Donald both see Bob's surviving obligation after his B2 play.
    for observer, action in ((2, 37), (3, 0)):
        assert int(jnp.argmax(authority.cur_player_idx[0])) == observer
        assert int(state.hand_card_ids[0, 1, 2]) == original
        inspected = profile_actions(
            state, authority, jnp.asarray([[action]]), jnp.asarray([[True]]),
            machine.topology,
        )
        assert int(inspected.evidence.card_note_masks[
            0, 1, 2, hsm_types.CardNoteKind.FINESSE
        ]) == 1 << 22
        assert int(inspected.evidence.ready_masks[0, 1, 2, 2]) == 1 << 22
        assert not bool(jnp.any(
            inspected.evidence.required_finesse_card_ids >= 0
        ))
        assert not bool(jnp.any(inspected.result.capacity_overflow))

        # Cathy's five save passes her turn without touching the blue connection.
        if observer == 2:
            assert inspected.result.follows.tolist() == [[True]]
            authority, update = semantic_test_fixtures.selected_turn(
                state, authority, action, num_players=5
            )
            assert update.follows.tolist() == [True]
            assert update.capacity_overflow.tolist() == [False]
            state = update.next_state


@pytest.mark.jax
@pytest.mark.parametrize("unrelated_identity", (5, 6), ids=("success", "failure"))
def test_unrelated_play_does_not_establish_the_deferred_finesse(
    unrelated_identity,
):
    """Keep the blue response uncertain when Bob plays an unrelated card.

    Args:
        unrelated_identity: Y1 succeeds on the empty stack; Y2 fails instead.
    """
    # Establish the same B4 connection before Bob chooses a different card.
    machine, authority, state = _blue_chain_boundary(
        unrelated_identity=unrelated_identity
    )
    original = int(state.hand_card_ids[0, 1, 3])
    for action in (4, 46):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.follows.tolist() == [True]
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state

    # Both outcomes move B3, but neither supplies the missing blue prerequisite.
    authority, update = semantic_test_fixtures.selected_turn(
        state, authority, 5, num_players=5
    )
    state = update.next_state
    assert update.capacity_overflow.tolist() == [False]
    assert int(jnp.sum(authority.fireworks[0, 1])) == (unrelated_identity == 5)
    assert int(jnp.sum(authority.fireworks[0, 4])) == 1
    assert int(state.hand_card_ids[0, 1, 2]) == original

    # Cathy retains the original conditional response without inventing a duty.
    inspected = profile_actions(
        state, authority, jnp.asarray([[37]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert int(inspected.evidence.card_note_masks[
        0, 1, 2, hsm_types.CardNoteKind.FINESSE
    ]) == 0
    assert int(inspected.evidence.ready_masks[0, 1, 2, 2]) == 0
    conditions = inspected.evidence.conditional_finesses
    assert bool(jnp.any(
        (conditions.blocker_card_ids == original)
        & (conditions.identity_masks == 1 << 22)
    ))
    assert not bool(jnp.any(inspected.result.capacity_overflow))


@pytest.mark.jax
def test_competing_visible_supplier_keeps_the_deferred_finesse_uncertain():
    """Keep both original B3 suppliers possible after Bob supplies B2."""
    # The real B4 clue can connect through either Bob's or Donald's original B3.
    machine, authority, state = _blue_chain_boundary(competing_supplier=True)
    bob_card = int(state.hand_card_ids[0, 1, 3])
    donald_card = int(state.hand_card_ids[0, 3, 3])
    for action in (4, 46, 4):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.follows.tolist() == [True]
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state

    # Cathy sees both copies, so Bob's prerequisite play cannot pick one for her.
    assert int(state.hand_card_ids[0, 1, 2]) == bob_card
    assert int(state.hand_card_ids[0, 3, 3]) == donald_card
    inspected = profile_actions(
        state, authority, jnp.asarray([[37]]), jnp.asarray([[True]]),
        machine.topology,
    )
    finesse = hsm_types.CardNoteKind.FINESSE
    assert int(inspected.evidence.card_note_masks[0, 1, 2, finesse]) == 0
    assert int(inspected.evidence.card_note_masks[0, 3, 3, finesse]) == 0
    assert int(inspected.evidence.ready_masks[0, 1, 2, 2]) == 0
    assert int(inspected.evidence.ready_masks[0, 3, 3, 2]) == 0
    # The connection still supports Emily's waiting B4 without choosing a B3.
    assert int(inspected.evidence.card_note_masks[
        0, 4, 2, hsm_types.CardNoteKind.PLAY
    ]) & (1 << 23)
    assert not int(inspected.evidence.ready_masks[0, 4, 2, 0]) & (1 << 23)
    assert not bool(jnp.any(inspected.result.capacity_overflow))


@pytest.mark.jax
def test_another_players_prerequisite_does_not_establish_the_finesse():
    """Keep Bob's B3 unresolved when Cathy supplies the preceding B2."""
    # Alice's B4 clue now depends on Cathy's known B2 before Bob can supply B3.
    machine, authority, state = _blue_chain_boundary(
        unrelated_identity=5, prerequisite_owner=2
    )
    original = int(state.hand_card_ids[0, 1, 3])
    for action in (4, 46):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.follows.tolist() == [True]
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state

    # Bob plays Y1 while B3 waits, then Cathy successfully plays her known B2.
    for action in (5, 4):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state
    assert update.follows.tolist() == [True]
    assert int(jnp.sum(authority.fireworks[0, 4])) == 2
    assert int(state.hand_card_ids[0, 1, 2]) == original

    # Donald retains the B4 connection without attributing Cathy's play to Bob.
    inspected = profile_actions(
        state, authority, jnp.asarray([[0]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert int(jnp.argmax(authority.cur_player_idx[0])) == 3
    assert int(inspected.evidence.card_note_masks[
        0, 1, 2, hsm_types.CardNoteKind.FINESSE
    ]) == 0
    assert int(inspected.evidence.ready_masks[0, 1, 2, 2]) == 0
    assert int(inspected.evidence.card_note_masks[
        0, 4, 2, hsm_types.CardNoteKind.PLAY
    ]) & (1 << 23)
    assert not int(inspected.evidence.ready_masks[0, 4, 2, 0]) & (1 << 23)
    assert not bool(jnp.any(inspected.result.capacity_overflow))


@pytest.mark.jax
def test_earlier_hidden_candidate_keeps_the_later_owners_finesse_uncertain():
    """Keep Bob's earlier possibility after Cathy plays her own B2."""
    # Cathy owns both blue cards, while Bob cannot see his earlier response card.
    machine, authority, state = _blue_chain_boundary(
        unrelated_identity=5, prerequisite_owner=2, supplier_owner=2
    )
    bob_card = int(state.hand_card_ids[0, 1, 3])
    cathy_card = int(state.hand_card_ids[0, 2, 3])
    for action in (4, 46):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.follows.tolist() == [True]
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state

    # Bob's Y1 play precedes B2, so it cannot refuse an unready B3 obligation.
    for action in (5, 4):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state
    assert update.follows.tolist() == [True]
    assert int(state.hand_card_ids[0, 1, 2]) == bob_card
    assert int(state.hand_card_ids[0, 2, 2]) == cathy_card

    # Bob's safe view must keep his earlier hidden card in the original window.
    views, _ = semantic_test_fixtures.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=state.variant_outer.shape[1],
    )
    notes, ready = semantic_test_fixtures.observer_card_notes(views, 1)
    assert int(notes[2, 2, hsm_types.CardNoteKind.FINESSE]) == 0
    assert int(ready[2, 2, 2]) == 0
    assert int(notes[4, 2, hsm_types.CardNoteKind.PLAY]) & (1 << 23)
    conditions = views.conditional_finesses
    bob_views = views.variant_active & (views.outer_observer == 1)
    assert bool(jnp.any(
        bob_views[..., None, None]
        & (conditions.card_ids == cathy_card)
        & (conditions.blocker_card_ids == bob_card)
        & (conditions.identity_masks == 1 << 22)
    ))
    assert not bool(jnp.any(views.capacity_overflow))


@pytest.mark.jax
def test_hidden_physical_supplier_does_not_change_the_observers_inference():
    """Give Cathy identical conclusions with W3 or B3 in her own hidden slot."""
    observations = []
    for hidden_blue in (False, True):
        machine, authority, state = _blue_chain_boundary()
        if hidden_blue:
            # Exchange only Cathy's hidden card and an undrawn physical copy.
            undrawn = authority.deck[0, 20:].reshape(-1, 25)
            position = 20 + int(jnp.argmax(undrawn[:, 22]))
            assert int(jnp.argmax(authority.deck[0, position])) == 22
            hidden = authority.player_hands[0, 2, 3]
            replacement = authority.deck[0, position]
            authority = authority.replace(
                player_hands=authority.player_hands.at[0, 2, 3].set(replacement),
                deck=authority.deck.at[0, position].set(hidden),
            )
            state = machine.initialize(authority)

        # Every visible clue, play, and draw is the same in both histories.
        original = int(state.hand_card_ids[0, 1, 3])
        for action in (4, 46, 4):
            authority, update = semantic_test_fixtures.selected_turn(
                state, authority, action, num_players=5
            )
            assert update.capacity_overflow.tolist() == [False]
            state = update.next_state
        assert int(state.hand_card_ids[0, 1, 2]) == original

        # Cathy's conclusions must come from her observations, not her real card.
        inspected = profile_actions(
            state, authority, jnp.asarray([[37]]), jnp.asarray([[True]]),
            machine.topology,
        )
        assert int(inspected.evidence.card_note_masks[
            0, 1, 2, hsm_types.CardNoteKind.FINESSE
        ]) == 1 << 22
        assert not bool(jnp.any(inspected.result.capacity_overflow))
        observations.append((
            inspected.evidence.card_note_masks.tolist(),
            inspected.evidence.ready_masks.tolist(),
            inspected.evidence.required_finesse_card_ids.tolist(),
            inspected.result.follows.tolist(),
            inspected.result.violations.tolist(),
        ))
    assert observations[0] == observations[1]


def _draw_blue_three_next(authority):
    """Move an undrawn B3 to the next draw without changing physical copies.

    Args:
        authority: Complete current boundary with one spare B3 still undrawn.

    Returns:
        The boundary with only the unseen deck order changed.
    """
    # Exchange two remaining deck cards, preserving every player's observations.
    next_position = int(authority.num_cards_dealt[0])
    remaining = authority.deck[0, next_position:].reshape(-1, 25)
    blue_position = next_position + int(jnp.argmax(remaining[:, 22]))
    assert int(jnp.argmax(authority.deck[0, blue_position])) == 22
    first = authority.deck[0, next_position]
    blue = authority.deck[0, blue_position]
    return authority.replace(
        deck=authority.deck.at[0, next_position].set(blue)
        .at[0, blue_position].set(first)
    )


@pytest.mark.jax
@pytest.mark.parametrize("removal", (6, 2), ids=("play", "discard"))
def test_removed_deferred_finesse_does_not_transfer_to_matching_draw(removal):
    """Retire Bob's established original B3 without marking its replacement.

    Args:
        removal: Play or discard action removing Bob's original B3 from slot two.
    """
    # Establish the blue duty, then complete the rotation with real legal actions.
    machine, authority, state = _blue_chain_boundary()
    original = int(state.hand_card_ids[0, 1, 3])
    for action in (4, 46, 4, 37, 0, 28, 0):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state
    assert int(jnp.argmax(authority.cur_player_idx[0])) == 1
    assert int(state.hand_card_ids[0, 1, 2]) == original
    before = profile_actions(
        state, authority, jnp.asarray([[removal]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert int(before.evidence.card_note_masks[
        0, 1, 2, hsm_types.CardNoteKind.FINESSE
    ]) == 1 << 22
    assert int(before.evidence.ready_masks[0, 1, 2, 2]) == 1 << 22
    assert original in before.evidence.required_finesse_card_ids[0].tolist()

    # The engine consumes the original card and draws a distinct B3 reference.
    authority = _draw_blue_three_next(authority)
    authority, update = semantic_test_fixtures.selected_turn(
        state, authority, removal, num_players=5
    )
    assert update.follows.tolist() == [removal == 6]
    assert update.capacity_overflow.tolist() == [False]
    state = update.next_state
    replacement = int(state.hand_card_ids[0, 1, 3])
    assert replacement != original
    assert not bool(jnp.any(state.hand_card_ids == original))
    assert int(jnp.argmax(authority.player_hands[0, 1, 3])) == 22

    # Cathy sees the matching new card without inheriting the old connection.
    after = profile_actions(
        state, authority, jnp.asarray([[0]]), jnp.asarray([[True]]),
        machine.topology,
    )
    assert int(after.evidence.card_note_masks[
        0, 1, 3, hsm_types.CardNoteKind.FINESSE
    ]) == 0
    assert int(after.evidence.ready_masks[0, 1, 3, 2]) == 0
    assert not bool(jnp.any(
        after.evidence.conditional_finesses.card_ids == replacement
    ))
    assert not bool(jnp.any(after.result.capacity_overflow))
