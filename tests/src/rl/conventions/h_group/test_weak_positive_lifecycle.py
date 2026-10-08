# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Recalculate Duplicated identities through movement, draws, and departures."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck
from tests.src.rl.conventions.h_group import semantic_test_fixtures as semantic_cases


def _played_prefix_deck(authority, hands):
    """Account for played R1 and R2 before either replacement draw.

    Args:
        authority: Arranged boundary whose fireworks already contain R1 and R2.
        hands: Complete physical starting hands.

    Returns:
        Authority with the two played cards removed from its undrawn inventory.
    """
    # The shared helper removes hands; move the played cards into consumed slots.
    authority = complete_deck(authority, hands)
    remaining = jnp.argmax(authority.deck[0, 10:].reshape(-1, 25), axis=-1).tolist()
    for identity in (0, 1):
        remaining.remove(identity)
    deck = jax.nn.one_hot(jnp.asarray([0, 1, *remaining]), 25).reshape(-1, 5, 5)
    return authority.replace(
        deck=authority.deck.at[0, 10:].set(deck),
        num_cards_dealt=jnp.full_like(authority.num_cards_dealt, 12),
        remaining_deck_size=authority.remaining_deck_size - 2,
    )


def _duplicate_boundary(survivor):
    """Give both owners independent weak positive information for exact R3s.

    Args:
        survivor: Owner acting first, whose R3 remains through both transitions.

    Returns:
        Machine, coherent engine boundary, and two retained positive records.
    """
    # Different filler cards make the two ownership orders distinct examples.
    hands = {0: (6, 2, 11, 16, 21), 1: (7, 2, 12, 17, 22)}
    authority = semantic_cases.authority_boundary(2, hands, fireworks=(2, 0, 0, 0, 0))
    authority = _played_prefix_deck(authority, hands)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, :, 1].set(jax.nn.one_hot(2, 25)),
        ranks_revealed=authority.ranks_revealed.at[0, :, 1, 2].set(1),
        cur_player_idx=jax.nn.one_hot(jnp.asarray([survivor]), 2).astype(
            authority.cur_player_idx.dtype
        ),
        info_tokens=jnp.zeros_like(authority.info_tokens).at[0, :5].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)
    state = state.replace(
        early_game_active=jnp.asarray([False]),
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(state.hand_card_ids[0, :, 1]),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(4),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(3),
        good_touch_evidence_kind=state.good_touch_evidence_kind.at[0, :2].set(int(hsm_types.EvidenceKind.WEAK_POSITIVE)),
    )
    return machine, authority, state


def _notes(machine, authority, state):
    """Collect both observers' notes through the ordinary shared projection.

    Args:
        machine: Two-player HSM supplying the production topology.
        authority: Current engine boundary.
        state: Current retained HSM state.

    Returns:
        Notes indexed by observer, card owner, slot, and note kind.
    """
    # Each observer must independently reach the same conclusion in this known case.
    views, _ = semantic_cases.project_views(
        state, authority, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    assert not bool(jnp.any(views.capacity_overflow))
    return jnp.stack([semantic_cases.observer_card_notes(views, owner)[0] for owner in (0, 1)])


@pytest.mark.jax
@pytest.mark.parametrize("survivor", (0, 1), ids=("alice-survives", "bob-survives"))
@pytest.mark.parametrize("played", (False, True), ids=("discard", "play"))
def test_duplicate_departure_recalculates_survivor_after_hand_movement(survivor, played):
    """Restore usefulness after either discard, or retain public Trash after play.

    Args:
        survivor: Owner whose original R3 survives in a shifted hand position.
        played: Whether the other R3 leaves by successful play rather than discard.
    """
    # Both original copies retain R3 identity but lose Good Touch while duplicated.
    machine, authority, state = _duplicate_boundary(survivor)
    departing = 1 - survivor
    survivor_id, departed_id = map(int, state.hand_card_ids[0, [survivor, departing], 1])
    original = _notes(machine, authority, state)
    assert original[:, :, 1, hsm_types.CardNoteKind.GOOD_TOUCH].tolist() == [[0, 0], [0, 0]]
    assert original[:, :, 1, hsm_types.CardNoteKind.DUPLICATED].tolist() == [[4, 4], [4, 4]]

    # Discarding the preceding filler shifts the survivor while drawing a fresh ID.
    moved_authority, moved = semantic_cases.selected_turn(state, authority, 0, num_players=2)
    assert moved.capacity_overflow.tolist() == [False]
    assert int(moved.next_state.hand_card_ids[0, survivor, 0]) == survivor_id
    moved_notes = _notes(machine, moved_authority, moved.next_state)
    assert moved_notes[:, survivor, 0, hsm_types.CardNoteKind.GOOD_TOUCH].tolist() == [0, 0]
    assert moved_notes[:, survivor, 0, hsm_types.CardNoteKind.DUPLICATED].tolist() == [4, 4]

    # The other owner removes slot one through the real engine and selected update.
    after, update = semantic_cases.selected_turn(
        moved.next_state, moved_authority, 6 if played else 1, num_players=2
    )
    assert update.capacity_overflow.tolist() == [False]
    next_state = update.next_state
    assert int(next_state.hand_card_ids[0, survivor, 0]) == survivor_id
    assert not bool(jnp.any(next_state.hand_card_ids == departed_id))
    assert not bool(jnp.any(next_state.good_touch_card_id == departed_id))
    notes = _notes(machine, after, next_state)
    assert notes[:, survivor, 0, hsm_types.CardNoteKind.GROUNDED].tolist() == [4, 4]
    assert notes[:, survivor, 0, hsm_types.CardNoteKind.GOOD_TOUCH].tolist() == [0 if played else 4] * 2
    assert notes[:, survivor, 0, hsm_types.CardNoteKind.TRASH].tolist() == [4 if played else 0] * 2
    assert notes[:, survivor, 0, hsm_types.CardNoteKind.DUPLICATED].tolist() == [0, 0]
    assert int(jnp.sum(after.fireworks[0, 0])) == (3 if played else 2)

    # Neither replacement inherits a departed or shifted card's positive record.
    for owner in (0, 1):
        drawn_id = int(next_state.hand_card_ids[0, owner, -1])
        assert drawn_id not in (survivor_id, departed_id)
        assert not bool(jnp.any(next_state.good_touch_card_id == drawn_id))
        assert notes[:, owner, -1, hsm_types.CardNoteKind.GOOD_TOUCH].tolist() == [0, 0]
    retained = next_state.good_touch_card_id == survivor_id
    assert bool(jnp.any(retained))
    expected = (hsm_types.EvidenceKind.IDENTITY_ONLY if played
                else hsm_types.EvidenceKind.WEAK_POSITIVE)
    assert bool(jnp.all(next_state.good_touch_evidence_kind[retained] == int(expected)))
