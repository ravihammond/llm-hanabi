# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check original conditional connections across real public transitions."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import rule_hierarchy
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group import test_finesse_connections


def _conditional_window_with_yellow_candidate():
    """Arrange a response window whose middle candidate receives a yellow clue.

    Returns:
        The five-player HSM, complete authority boundary, and initial state.
    """
    # Emily's actual R1 permits the original red clue's direct interpretation.
    # Bob and Donald hold the two other R1 copies around Cathy's hidden Y1.
    hands = {
        0: (6, 11, 16, 21),
        1: (7, 12, 17, 0),
        2: (8, 13, 18, 5),
        3: (9, 14, 19, 0),
        4: (0, 22, 23, 24),
    }
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(0, 0, 0, 0, 0)
    )
    authority = test_finesse_connections.complete_deck(authority, hands)
    machine = h_group.HSM(game_topology.Topology.standard(5))
    return machine, authority, machine.initialize(authority)


@pytest.mark.jax
def test_conditional_wait_skips_a_candidate_removed_by_a_later_clue():
    """Resolve Emily's R1 after the remaining original responders wait."""
    # Alice's red clue creates a possible R2 connection. Bob's yellow clue
    # rules Cathy's middle candidate out while leaving Donald's position intact.
    machine, authority, state = _conditional_window_with_yellow_candidate()
    focus = state.hand_card_ids[0, 4, 0]
    donald_card = state.hand_card_ids[0, 3, 3]
    for action in (23, 9):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state
    delayed = (
        (state.route_focus_card_id == focus)
        & ((state.route_variant_bits & 16) != 0)
        & ((state.route_identity_mask & 2) != 0)
    )
    assert bool(jnp.any(
        delayed & (state.route_candidate_card_ids[:, :, 0, 1] == -1)
        & (state.route_candidate_card_ids[:, :, 0, 2] == donald_card)
    ))

    # Cathy and Donald give unrelated legal clues. Donald's missed response
    # must resolve the old connection despite the empty position before him.
    for action in (19, 17):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state
    emily = test_finesse_connections.profile_actions(
        state, authority, jnp.asarray([[4]]), jnp.asarray([[True]]), machine.topology
    )
    assert emily.result.capacity_overflow.tolist() == [[False]]
    assert emily.result.follows.tolist() == [[True]]
    assert int(emily.evidence.card_note_masks[
        0, 4, 0, int(hsm_types.CardNoteKind.PLAY)
    ]) == 1
    assert emily.evidence.ready_masks[0, 4, 0].tolist() == [1, 0, 0]
    assert int(emily.evidence.card_note_masks[
        0, 4, 0, int(hsm_types.CardNoteKind.FINESSE)
    ]) == 0
    assert int(focus) not in emily.evidence.required_finesse_card_ids[0].tolist()
    conditions = emily.evidence.conditional_finesses
    assert not bool(jnp.any(
        (conditions.card_ids == focus)
        & (conditions.blocker_card_ids == donald_card)
    ))


def _established_alternative_after_wait():
    """Retain recipient alternatives after an earlier responder has waited.

    Returns:
        Four-player HSM, authority, and Cathy's retained interpretation.
    """
    # Donald could interpret the rank-four clue as R4 through the original
    # Bob/Cathy window or G4 through Alice's already-established G3.
    authority = semantic_test_fixtures.authority_boundary(
        4, {0: (6, 12, 16, 21), 1: (7, 11, 17, 2),
            2: (8, 13, 18, 2), 3: (13, 20, 22, 24)},
        fireworks=(2, 0, 2, 0, 0),
    )
    rank_four = (jnp.arange(25) % 5) == 3
    authority = authority.replace(
        cur_player_idx=jax.nn.one_hot(2, 4)[None],
        card_knowledge=authority.card_knowledge.at[0, 0, 1].set(
            jax.nn.one_hot(12, 25)
        ).at[0, 3, 0].set(rank_four),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 1, 2].set(1)
        .at[0, 3, 0, 3].set(1),
    )
    machine = h_group.HSM(game_topology.Topology.standard(4))
    state = machine.initialize(authority)
    candidates = state.route_candidate_card_ids.at[0, 0, 0, :2].set(
        jnp.asarray([7, 11], dtype=jnp.int8)
    ).at[0, 1, 0, 0].set(1)
    state = candidate_storage.update(state,
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(jnp.asarray([1, 12], dtype=jnp.int8)),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(
            jnp.asarray([4096, 8659208], dtype=jnp.uint32)
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(4),
        route_variant_bits=state.route_variant_bits.at[0, :2].set(4),
        route_group_id=state.route_group_id.at[0, :2].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, :2].set(12),
        route_identity_mask=state.route_identity_mask.at[0, :2].set(
            jnp.asarray([8, 8192], dtype=jnp.uint32)
        ),
        route_final_kind=state.route_final_kind.at[0, :2].set(int(hsm_types.RouteKind.PLAY)),
        route_candidate_card_ids=candidates,
        route_candidate_counts=state.route_candidate_counts.at[0, :2, 0].set(jnp.asarray([2, 1], dtype=jnp.int8)),
        route_candidate_indices=state.route_candidate_indices.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, :2, 0
        ].set(jnp.asarray([4, 4096], dtype=jnp.uint32)),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :2, 0].set(
            jnp.asarray([int(hsm_types.RouteKind.CONDITIONAL_FINESSE), int(hsm_types.RouteKind.PLAY)], dtype=jnp.int8)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :2, 0].set(jnp.asarray([-1, 0], dtype=jnp.int8)),
        route_prerequisite_count=state.route_prerequisite_count.at[0, :2].set(1),
    )
    return machine, authority, state


@pytest.mark.jax
def test_recipient_alternative_does_not_impose_an_impossible_outer_finesse():
    """Keep Donald's R4 possibility without making Cathy answer that branch."""
    # Cathy sees the actual G4 focus, so her own complete explanation uses
    # Alice's G3 and imposes no R3 Finesse on Cathy's original response card.
    machine, authority, state = _established_alternative_after_wait()
    result = test_finesse_connections.profile_actions(
        state, authority, jnp.asarray([[14]]), jnp.asarray([[True]]), machine.topology
    )
    assert result.result.capacity_overflow.tolist() == [[False]]
    assert int(result.evidence.card_note_masks[
        0, 3, 0, int(hsm_types.CardNoteKind.PLAY)
    ]) == 8 | 8192
    assert 11 not in result.evidence.required_finesse_card_ids[0].tolist()
    assert int(result.evidence.ready_masks[0, 2, 3, 2]) == 0
    assert not bool(result.evidence.rule_violations[
        0, 0, int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ])


def _white_response_boundary():
    """Arrange the red waiting window beside Bob's independent W1.

    Returns:
        The five-player HSM, complete authority boundary, and initial state.
    """
    # Bob's W1 is older than his R1, and Cathy's W2 can receive that connector.
    hands = {
        0: (6, 11, 16, 21),
        1: (7, 12, 15, 0),
        2: (8, 13, 16, 0),
        3: (9, 14, 19, 0),
        4: (1, 22, 23, 24),
    }
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(0, 0, 0, 0, 0)
    )
    authority = test_finesse_connections.complete_deck(authority, hands)
    machine = h_group.HSM(game_topology.Topology.standard(5))
    return machine, authority, machine.initialize(authority)


def _establish_independent_white_response(state):
    """Add a separate established obligation after recording the red window.

    Args:
        state: State after Alice's real red clue, with a free final Route row.

    Returns:
        Retained state requiring Bob's original W1 to connect Cathy's W2.
    """
    # This boundary fixture isolates simultaneous retained obligations.
    row = state.route_variant_bits.shape[1] - 1
    assert int(state.route_variant_bits[0, row]) == 0
    variants = jnp.arange(state.variant_outer.shape[1], dtype=jnp.uint32)
    memberships = jnp.bitwise_or.reduce(
        jnp.where(state.variant_outer[0] >= 0, 1 << variants, jnp.uint32(0))
    )
    connector = state.hand_card_ids[0, 1, 2]
    focus = state.hand_card_ids[0, 2, 2]

    # Original IDs retain both meanings when Bob's hand later compacts.
    return candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, row].set(
            memberships
        ),
        route_focus_card_id=state.route_focus_card_id.at[0, row].set(focus),
        route_identity_mask=state.route_identity_mask.at[0, row].set(1 << 16),
        route_final_kind=state.route_final_kind.at[0, row].set(
            int(hsm_types.RouteKind.PLAY)
        ),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, row, 0, 0
        ].set(connector),
        route_candidate_counts=state.route_candidate_counts.at[0, row, 0].set(
            1
        ),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, row, 0].set(1 << 15)
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[
            0, row, 0
        ].set(int(hsm_types.RouteKind.FINESSE)),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, row, 0
        ].set(1),
        route_prerequisite_count=state.route_prerequisite_count.at[0, row].set(
            1
        ),
    )


@pytest.mark.jax
def test_answering_another_finesse_advances_the_conditional_wait():
    """Let Bob answer W1 while Donald inherits the separate R1 response."""
    # Record Alice's red connection before introducing the independent duty.
    machine, authority, state = _white_response_boundary()
    red_card = int(state.hand_card_ids[0, 1, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 23, num_players=5
    )
    assert clue.follows.tolist() == [True]
    state = _establish_independent_white_response(clue.next_state)

    # Bob owes W1 now; his possible R1 belongs to the still-waiting connection.
    bob = test_finesse_connections.profile_actions(
        state,
        authority,
        jnp.asarray([[6, 7]]),
        jnp.asarray([[True, True]]),
        machine.topology,
    )
    assert bob.result.follows.tolist() == [[True, False]]
    assert bob.evidence.rule_violations[
        ..., int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    ].tolist() == [[False, True]]
    authority, answered = semantic_test_fixtures.selected_turn(
        state, authority, 6, num_players=5
    )
    assert answered.follows.tolist() == [True]
    assert int(answered.next_state.hand_card_ids[0, 1, 2]) == red_card

    # Cathy's unrelated clue then leaves Donald as the required red responder.
    authority, waited = semantic_test_fixtures.selected_turn(
        answered.next_state, authority, 19, num_players=5
    )
    actions = jnp.arange(8, dtype=jnp.int32)[None]
    donald = test_finesse_connections.profile_actions(
        waited.next_state,
        authority,
        actions,
        jnp.ones_like(actions, dtype=jnp.bool_),
        machine.topology,
    )
    assert donald.result.follows.tolist() == [[False] * 7 + [True]]
    assert donald.result.violations.tolist() == [[True] * 7 + [False]]
    assert not bool(jnp.any(donald.result.capacity_overflow))


def _hidden_donald_boundary(identity):
    """Exchange Donald's hidden card with the deck without changing observations.

    Args:
        identity: R1 or Y1 at Donald's original finesse position.

    Returns:
        The HSM, consistent authority boundary, and initialized state.
    """
    # Only Donald's hidden card and undrawn deck differ between the two worlds.
    hands = {
        0: (6, 11, 16, 21),
        1: (7, 12, 17, 0),
        2: (8, 13, 18, 0),
        3: (9, 14, 19, 0),
        4: (1, 22, 23, 24),
    }
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(0, 0, 0, 0, 0)
    )
    authority = test_finesse_connections.complete_deck(authority, hands)

    # Exchange a later undrawn card so Bob still draws the original visible R2.
    if identity != 0:
        undrawn = authority.deck[0, 21:].reshape(-1, 25)
        replacement_slot = 21 + jnp.argmax(undrawn[:, identity])
        red_one = authority.player_hands[0, 3, 3]
        replacement = authority.deck[0, replacement_slot]
        authority = authority.replace(
            player_hands=authority.player_hands.at[0, 3, 3].set(replacement),
            deck=authority.deck.at[0, replacement_slot].set(red_one),
        )
    machine = h_group.HSM(game_topology.Topology.standard(5))
    return machine, authority, machine.initialize(authority)


@pytest.mark.jax
def test_conditional_response_does_not_reveal_donalds_hidden_card():
    """Give Donald identical inferences after the same visible clue and waits."""
    # Neither Donald's actual card nor another player's private inference leaks.
    observations = []
    for identity in (0, 5):
        machine, authority, state = _hidden_donald_boundary(identity)
        for action in (23, 0, 19):
            authority, update = semantic_test_fixtures.selected_turn(
                state, authority, action, num_players=5
            )
            state = update.next_state

        # Both visible histories establish R1 on Donald's original last slot.
        actions = jnp.arange(8, dtype=jnp.int32)[None]
        donald = test_finesse_connections.profile_actions(
            state,
            authority,
            actions,
            jnp.ones_like(actions, dtype=jnp.bool_),
            machine.topology,
        )
        assert donald.result.follows.tolist() == [[False] * 7 + [True]]
        assert donald.result.violations.tolist() == [[True] * 7 + [False]]
        assert not bool(jnp.any(donald.result.capacity_overflow))
        observations.append(
            (
                donald.evidence.card_note_masks[0, 3].tolist(),
                donald.evidence.ready_masks[0, 3].tolist(),
                donald.evidence.rule_violations.tolist(),
            )
        )

    # Compare Donald's own beliefs and action checks, not other private views.
    assert observations[0] == observations[1]


@pytest.mark.jax
def test_discarded_finesse_does_not_transfer_to_a_matching_draw():
    """Retire the original response even when its replacement is another R1."""
    # Two original suppliers leave one physical R1 available for a later draw.
    machine, authority, state = (
        test_finesse_connections.three_responder_boundary(bob_has_red=False)
    )
    original_card = int(state.hand_card_ids[0, 3, 3])
    first_draw, second_draw = authority.deck[0, 20], authority.deck[0, 21]
    authority = authority.replace(
        deck=authority.deck.at[0, 20]
        .set(second_draw)
        .at[0, 21]
        .set(first_draw)
    )
    for action in (23, 0, 19):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        state = update.next_state

    # Donald refuses his required original R1 and draws the remaining R1 copy.
    authority, refusal = semantic_test_fixtures.selected_turn(
        state, authority, 3, num_players=5
    )
    assert refusal.follows.tolist() == [False]
    assert refusal.violations.tolist() == [True]
    state = refusal.next_state
    replacement = int(state.hand_card_ids[0, 3, 3])
    assert replacement >= 0 and replacement != original_card
    assert not bool(jnp.any(state.hand_card_ids == original_card))
    assert int(jnp.argmax(authority.player_hands[0, 3, 3])) == 0

    # Emily must see the new card without inheriting the departed card's duty.
    emily = test_finesse_connections.profile_actions(
        state,
        authority,
        jnp.asarray([[4]]),
        jnp.asarray([[True]]),
        machine.topology,
    )
    assert (
        int(
            emily.evidence.card_note_masks[
                0, 3, 3, hsm_types.CardNoteKind.FINESSE
            ]
        )
        == 0
    )
    assert int(emily.evidence.ready_masks[0, 3, 3, 2]) == 0
    assert not bool(
        jnp.any(emily.evidence.conditional_finesses.card_ids == replacement)
    )
    assert not bool(jnp.any(emily.result.capacity_overflow))
