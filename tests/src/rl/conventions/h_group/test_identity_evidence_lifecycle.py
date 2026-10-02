# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep independently learned identities through public role retirement."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures as cases
from tests.src.rl.conventions.h_group.finesse_connection_test_support import complete_deck


_profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def _independent_role_boundary(kind):
    """Give Bob learned R1 evidence while his literal knowledge stays broader.

    Args:
        kind: Independent Play, Save, Prompt, or Finesse evidence to establish.

    Returns:
        HSM, real authority boundary, and original retained evidence.
    """
    # Alice's separate R1 can finish the stack without removing Bob's card.
    hands = {
        0: (0, 6, 11, 16, 21), 1: (0, 7, 12, 17, 22),
        2: (1, 8, 13, 18, 23),
    }
    authority = complete_deck(cases.authority_boundary(
        3, hands, fireworks=(0, 0, 0, 0, 0)
    ), hands)
    authority = cases.after_clue(authority, target=1, color=0, next_player=0)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    supplier = state.hand_card_ids[0, 1, 0]
    connection = kind in (hsm_types.RouteKind.PROMPT, hsm_types.RouteKind.FINESSE)
    focus = state.hand_card_ids[0, 2, 0] if connection else supplier
    final = hsm_types.RouteKind.PLAY if connection else kind
    final = int(final) | (hsm_types.SAVE_CRITICAL_FLAG if kind == hsm_types.RouteKind.SAVE else 0)
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(7),
        route_group_id=state.route_group_id.at[0, 0].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(focus),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(2 if connection else 1),
        route_final_kind=state.route_final_kind.at[0, 0].set(final),
    )
    if connection:
        # A singleton original supplier establishes identity independently;
        # the separate conditional-group regression covers ambiguous windows.
        state = candidate_storage.update(state,
            route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
            route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(1),
            route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(int(kind)),
            route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, 0, 0].set(1),
            route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, 0].set(supplier),
            route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        )
    return machine, authority, state


@pytest.mark.jax
@pytest.mark.parametrize("kind", (
    hsm_types.RouteKind.PLAY, hsm_types.RouteKind.SAVE,
    hsm_types.RouteKind.PROMPT, hsm_types.RouteKind.FINESSE,
))
def test_independent_role_retains_identity_after_another_copy_plays(kind):
    """Retain each independently established identity after usefulness expires.

    Args:
        kind: Convention that originally established Bob's R1 identity.
    """
    # Public progress retires the role while Bob's original stable card stays.
    machine, authority, state = _independent_role_boundary(kind)
    after, update = cases.selected_turn(state, authority, 5, num_players=3)
    result = _profile_actions(
        update.next_state, after, jnp.asarray([[0]]),
        jnp.asarray([[True]]), machine.topology,
    )
    assert update.capacity_overflow.tolist() == [False]
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert bool(result.evidence.known_trash_by_card[0, 1, 0])
    assert result.result.follows.tolist() == [[True]]

    # Grounded remains diagnostic; expired evidence adds no positive note or
    # ready instruction, even when its retained identity permits discarding.
    notes = result.evidence.card_note_masks[0, 1, 0]
    assert int(notes[int(hsm_types.CardNoteKind.GROUNDED)]) & 2
    assert int(notes[int(hsm_types.CardNoteKind.TRASH)]) & 1
    assert not bool(jnp.any(notes[1:int(hsm_types.CardNoteKind.TRASH)]))
    assert not bool(jnp.any(result.evidence.ready_masks[0, 1, 0]))
    views, _ = cases.project_views(
        update.next_state, after, jnp.asarray([[0]]), machine.topology,
        all_outer=True, variant_limit=hsm_types.MAX_OBSERVER_VARIANTS,
    )
    bob = (views.outer_observer[0] == 1) & views.variant_active[0]
    assert bool(jnp.any(bob))
    assert bool(jnp.all(views.semantic_identity_masks[0, bob, 1, 0] == 1))


@pytest.mark.jax
def test_retained_identity_does_not_transfer_to_replacement_draw():
    """Forget a removed stable card without identifying its replacement draw."""
    # Bob first retains the old Prompt's identity when Alice plays another R1.
    machine, authority, state = _independent_role_boundary(hsm_types.RouteKind.PROMPT)
    after, update = cases.selected_turn(state, authority, 5, num_players=3)
    original = state.hand_card_ids[0, 1, 0]
    after, removed = cases.selected_turn(update.next_state, after, 0, num_players=3)
    assert removed.capacity_overflow.tolist() == [False]
    assert removed.follows.tolist() == [True]
    assert not bool(jnp.any(removed.next_state.hand_card_ids == original))

    # Hand compaction places an unrelated draw in the last slot. It inherits
    # neither the old identity restriction nor any positive response role.
    result = _profile_actions(
        removed.next_state, after, jnp.asarray([[0]]),
        jnp.asarray([[True]]), machine.topology,
    )
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert not bool(result.evidence.known_trash_by_card[0, 1, -1])
    notes = result.evidence.card_note_masks[0, 1, -1]
    assert int(notes[int(hsm_types.CardNoteKind.GROUNDED)]) & 2
    assert not bool(jnp.any(notes[1:int(hsm_types.CardNoteKind.TRASH)]))
    assert not bool(jnp.any(result.evidence.ready_masks[0, 1, -1]))


@pytest.mark.jax
def test_literal_contradiction_invalidates_retained_interpretation():
    """Allow a new literal clue to disprove a previously possible identity."""
    # Only Bob's hidden-hand interpretation supported the incorrect R2 Save;
    # Alice's rank-one clue gives public evidence that this interpretation fails.
    machine, authority, state = _independent_role_boundary(hsm_types.RouteKind.SAVE)
    state = state.replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(2),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(2),
    )
    after, update = cases.selected_turn(state, authority, 20, num_players=3)
    result = _profile_actions(
        update.next_state, after, jnp.asarray([[5]]),
        jnp.asarray([[True]]), machine.topology,
    )

    # Public knowledge replaces the contradicted identity; it does not promise
    # that a disproved observer interpretation supplies a new action permission.
    assert update.capacity_overflow.tolist() == [False]
    assert result.result.capacity_overflow.tolist() == [[False]]
    notes = result.evidence.card_note_masks[0, 1, 0]
    assert int(notes[int(hsm_types.CardNoteKind.GROUNDED)]) == 1
    assert not bool(jnp.any((notes[1:] & jnp.uint32(2)) != 0))
    active = update.next_state.route_variant_bits != 0
    original = update.next_state.route_focus_card_id == state.hand_card_ids[0, 1, 0]
    contradicted = (update.next_state.route_identity_mask & jnp.uint32(2)) != 0
    assert not bool(jnp.any(active & original & contradicted))


def _last_prerequisite_boundary():
    """Arrange the last G1 discard while Bob retains learned G2 identity.

    Returns:
        HSM, authority, and strong identity evidence before permanent blockage.
    """
    # Two G1s are already discarded. The remaining one is Alice's selected card,
    # while Bob's rank-two clue still literally permits useful blue and red twos.
    hands = {0: (10, 6, 16, 21, 22), 1: (11, 7, 12, 17, 23),
             2: (1, 8, 13, 18, 24)}
    authority = cases.authority_boundary(3, hands, fireworks=(0, 0, 0, 0, 0))
    remaining = [identity for identity, copies in enumerate(
        hsm_types.IDENTITY_COPY_COUNTS.tolist()
    ) for _ in range(copies)]
    for identities in (*hands.values(), (10, 10)):
        for identity in identities:
            remaining.remove(identity)
    deck = jax.nn.one_hot(jnp.asarray(remaining), 25).reshape(-1, 5, 5)
    authority = authority.replace(
        discard_pile=authority.discard_pile.at[0, :2, 2, 0].set(1),
        num_cards_discarded=jnp.asarray([2], jnp.int32),
        num_cards_dealt=jnp.asarray([17], jnp.int32),
        remaining_deck_size=authority.remaining_deck_size - 2,
        deck=authority.deck.at[0, 17:].set(deck),
    )
    authority = cases.after_clue(authority, target=1, rank=1, next_player=0)
    machine = h_group.HSM(game_topology.Topology.standard(3))
    state = machine.initialize(authority)
    state = observer_state.insert_good_touch_facts(
        state, valid=jnp.asarray([True]), card_id=state.hand_card_ids[:, 1, 0],
        identity_mask=jnp.asarray([1 << 11], jnp.uint32),
        variant_bits=jnp.asarray([7], jnp.uint32),
    )
    return machine, authority, state


@pytest.mark.jax
def test_last_prerequisite_discard_preserves_learned_blocked_identity():
    """Retain learned G2 when discarding the last G1 permanently blocks green."""
    # Alice's public discard changes reachability without touching Bob's card.
    machine, authority, state = _last_prerequisite_boundary()
    assert int(jnp.sum(authority.info_tokens[0])) < 8
    after, update = cases.selected_turn(state, authority, 0, num_players=3)
    result = _profile_actions(
        update.next_state, after, jnp.asarray([[0]]),
        jnp.asarray([[True]]), machine.topology,
    )
    assert update.capacity_overflow.tolist() == [False]
    assert int(after.num_cards_discarded[0]) == 3
    assert int(jnp.sum(after.discard_pile[0, :, 2, 0])) == 3
    assert bool(result.evidence.known_trash_by_card[0, 1, 0])
    assert result.result.follows.tolist() == [[True]]

    # The broader literal rank-two possibilities include still-live colours;
    # retained identity, rather than Grounded diagnostics, establishes disposal.
    notes = result.evidence.card_note_masks[0, 1, 0]
    assert int(notes[int(hsm_types.CardNoteKind.GROUNDED)]) & (1 << 21)
    assert int(notes[int(hsm_types.CardNoteKind.TRASH)]) & (1 << 11)
    assert not bool(jnp.any(notes[1:int(hsm_types.CardNoteKind.TRASH)]))
