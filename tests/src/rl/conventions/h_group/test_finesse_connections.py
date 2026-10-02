# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check conditional finesse connections through the public HSM interface."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import rule_hierarchy
from rl.conventions.h_group import semantic_model
from tests.src.rl.conventions.h_group import semantic_test_fixtures
from tests.src.rl.conventions.h_group.finesse_connection_test_support import (
    complete_deck,
    three_responder_boundary,
)

profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


@pytest.mark.jax
def test_red_two_clue_accepts_three_possible_finesse_responders() -> None:
    """Accept Alice's red clue when three intervening players hold R1.

    Bob, Cathy, and Donald each have R1 in their original finesse position.
    Emily's otherwise unsupported R2 can therefore receive the connecting
    clue even though its eventual responder is not yet established.
    """
    # The original clue already has enough support to establish a connection.
    machine, authority, state = three_responder_boundary()

    # Alice reveals red to Emily through the same entry point used in training.
    result = jax.jit(machine.evaluate_actions)(
        state,
        authority,
        jnp.asarray([[23]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]
    assert result.capacity_overflow.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("bob_has_red", [True, False])
def test_waiting_players_leave_donald_to_supply_emilys_red_one(
    bob_has_red: bool,
) -> None:
    """Resolve two or three possible suppliers through real turns.

    Args:
        bob_has_red: Whether Bob also has R1 in his original finesse position.
    """
    # Keep the same waiting sequence whether or not Bob can supply R1.
    machine, authority, state = three_responder_boundary(
        bob_has_red=bob_has_red
    )
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 23, num_players=5
    )
    state = clue.next_state
    assert clue.follows.tolist() == [True]

    # Bob discards, then Cathy gives Alice a legal yellow clue at eight tokens.
    for action_id in (0, 19):
        inspected = profile_actions(
            state,
            authority,
            jnp.asarray([[action_id]], dtype=jnp.int32),
            jnp.asarray([[True]]),
            machine.topology,
        )
        assert not bool(
            inspected.evidence.rule_violations[
                0, 0, int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
            ]
        )
        authority, waited = semantic_test_fixtures.selected_turn(
            state, authority, action_id, num_players=5
        )
        state = waited.next_state

    # Donald now has to play his original leftmost R1, with no discard escape.
    actions = jnp.arange(8, dtype=jnp.int32)[None]
    response = jax.jit(machine.evaluate_actions)(
        state, authority, actions, jnp.ones_like(actions, dtype=jnp.bool_)
    )
    assert response.follows.tolist() == [[False] * 7 + [True]]
    assert response.violations.tolist() == [[True] * 7 + [False]]

    # The successful connector makes Emily's original R2 ready immediately.
    authority, connected = semantic_test_fixtures.selected_turn(
        state, authority, 7, num_players=5
    )
    result = jax.jit(machine.evaluate_actions)(
        connected.next_state,
        authority,
        jnp.asarray([[4]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )
    assert result.follows.tolist() == [[True]]
    assert not bool(jnp.any(connected.next_state.capacity_overflow))


def recipient_contingency_boundary(*, focus_identity=0):
    """Place Donald's red focus after Cathy's possible R1 response.

    Args:
        focus_identity: Physical identity of Donald's red focus card.

    Returns:
        The four-player HSM, authority boundary, and initialized state.
    """
    # The focus is off Chop, and Bob has no red cards in any hand position.
    hands = {
        0: (6, 11, 16, 21),
        1: (7, 12, 17, 22),
        2: (8, 13, 18, 0),
        3: (9, 14, 19, focus_identity),
    }
    authority = semantic_test_fixtures.authority_boundary(
        4, hands, fireworks=(0, 0, 0, 0, 0)
    )
    authority = complete_deck(authority, hands)
    machine = h_group.HSM(game_topology.Topology.standard(4))
    return machine, authority, machine.initialize(authority)


def _profile_action(machine, state, authority, action):
    """Inspect one legal action through the production profiler interface.

    Args:
        machine: HSM whose topology selects the public action layout.
        state: Current convention state.
        authority: Matching authority boundary.
        action: Legal canonical action ID at this boundary.

    Returns:
        Public classification and the same calculation's profiler evidence.
    """
    # Keep each observation on the same compiled public interface.
    return profile_actions(
        state,
        authority,
        jnp.asarray([[action]]),
        jnp.asarray([[True]]),
        machine.topology,
    )


def _assert_resolved_recipient_play(profile, focus, identity_mask, *, slot=3):
    """Check that Donald's resolved focus is an ordinary playable card.

    Args:
        profile: Public profile of Donald's selected action.
        focus: Stable card ID of Donald's original focus.
        identity_mask: Expected resolved identity from Cathy's response.
        slot: Current hand slot occupied by the original focus.
    """
    # Resolution tells Donald what to play without imposing a blind response.
    evidence = profile.evidence
    notes = evidence.card_note_masks[0, 3, slot]
    assert int(notes[hsm_types.CardNoteKind.PLAY]) == identity_mask
    assert int(notes[hsm_types.CardNoteKind.FINESSE]) == 0
    assert evidence.ready_masks[0, 3, slot].tolist() == [identity_mask, 0, 0]

    # The same distinction must reach both response priority and action rules.
    assert focus not in evidence.required_finesse_card_ids[0].tolist()
    assert int(evidence.prioritized_finesse_card_id[0]) == -1
    finesse_rule = int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
    assert not bool(evidence.rule_follows[0, 0, finesse_rule])
    assert not bool(evidence.rule_violations[0, 0, finesse_rule])


@pytest.mark.jax
@pytest.mark.parametrize("cathy_plays", [False, True])
def test_recipient_identity_resolves_from_the_prior_response(cathy_plays):
    """Keep Donald's R1/R2 meaning tied to Cathy's original response card.

    Args:
        cathy_plays: Whether Cathy supplies R1 before Donald takes his turn.
    """
    # Alice's red clue leaves Donald's own identity dependent on Cathy's turn.
    machine, authority, state = recipient_contingency_boundary()
    focus = int(state.hand_card_ids[0, 3, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 18, num_players=4
    )
    assert clue.follows.tolist() == [True]
    bob = _profile_action(machine, clue.next_state, authority, 0)
    conditional = bob.evidence.conditional_finesses
    assert not bool(jnp.any(conditional.card_ids == focus))
    assert int(bob.evidence.card_note_masks[0, 3, 3, hsm_types.CardNoteKind.PLAY]) == 3
    assert bob.evidence.ready_masks[0, 3, 3].tolist() == [0, 0, 0]
    assert not bool(jnp.any(bob.evidence.ready_masks[0, 2, :, 2]))

    # Bob passes normally; Cathy can wait because she sees Donald's actual R1.
    authority, waiting = semantic_test_fixtures.selected_turn(
        clue.next_state, authority, 0, num_players=4
    )
    action = 7 if cathy_plays else 14
    cathy = _profile_action(machine, waiting.next_state, authority, action)
    assert not bool(
        cathy.evidence.rule_violations[
            0, 0, int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
        ]
    )
    authority, response = semantic_test_fixtures.selected_turn(
        waiting.next_state, authority, action, num_players=4
    )

    # A successful connector means R2; an unanswered opportunity means R1.
    donald = _profile_action(machine, response.next_state, authority, 7)
    assert donald.result.follows.tolist() == [[True]]
    _assert_resolved_recipient_play(donald, focus, 2 if cathy_plays else 1)
    assert not bool(jnp.any(donald.result.capacity_overflow))


@pytest.mark.jax
def test_resolved_recipient_play_survives_deferral_and_hand_movement():
    """Keep Donald's ordinary R1 after he discards a different card."""
    # Cathy's missed response establishes Donald's original focus as R1.
    machine, authority, state = recipient_contingency_boundary()
    focus = int(state.hand_card_ids[0, 3, 3])
    for action in (18, 0, 14):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=4
        )
        state = update.next_state

    # An ordinary play does not prevent Donald from discarding his chop.
    discard = _profile_action(machine, state, authority, 0)
    assert discard.result.follows.tolist() == [[True]]
    _assert_resolved_recipient_play(discard, focus, 1)
    authority, deferred = semantic_test_fixtures.selected_turn(
        state, authority, 0, num_players=4
    )
    assert deferred.follows.tolist() == [True]
    state = deferred.next_state
    assert int(state.hand_card_ids[0, 3, 2]) == focus

    # Unrelated clues bring the turn back without touching Donald's hand.
    for action in (10, 21, 16):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=4
        )
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state

    # The same original card remains ready in its new hand position.
    donald = _profile_action(machine, state, authority, 6)
    assert int(state.hand_card_ids[0, 3, 2]) == focus
    assert donald.result.follows.tolist() == [[True]]
    _assert_resolved_recipient_play(donald, focus, 1, slot=2)
    assert not bool(jnp.any(donald.result.capacity_overflow))


@pytest.mark.jax
def test_established_conditional_finesse_protects_one_useful_copy():
    """Count Donald's inferred R1 once while marking other copies Duplicated."""
    # The original clue waits for Bob and Cathy before Donald infers his R1.
    machine, authority, state = three_responder_boundary()
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 23, num_players=5
    )
    authority, bob = semantic_test_fixtures.selected_turn(
        clue.next_state, authority, 0, num_players=5
    )
    authority, cathy = semantic_test_fixtures.selected_turn(
        bob.next_state, authority, 19, num_players=5
    )

    # Donald refuses, leaving his physical R1 required after hand compaction.
    authority, refusal = semantic_test_fixtures.selected_turn(
        cathy.next_state, authority, 0, num_players=5
    )
    assert refusal.violations.tolist() == [True]
    # A rank-one clue touches only R1, excluding Donald's newly drawn R3.
    emily = _profile_action(machine, refusal.next_state, authority, 43)
    notes = emily.evidence.card_note_masks[0]
    assert int(notes[3, 2, hsm_types.CardNoteKind.FINESSE]) == 1

    # Donald's promise makes Bob's and Cathy's duplicate R1s redundant.
    assert int(notes[1, 2, hsm_types.CardNoteKind.DUPLICATED]) & 1
    assert int(notes[2, 3, hsm_types.CardNoteKind.DUPLICATED]) & 1
    assert not (int(notes[3, 2, hsm_types.CardNoteKind.DUPLICATED]) & 1)

    # Re-cluing the already gotten R1 must not invent another newly useful card.
    assert emily.evidence.minimum_value.tolist() == [[False]]
    assert not bool(jnp.any(emily.result.capacity_overflow))


@pytest.mark.jax
def test_side_touch_literal_clue_preserves_established_finesse():
    """Keep Donald's R1 finesse when a rank clue focuses his older Y1."""
    # Donald's older Y1 gives the later rank-one clue an independent focus.
    hands = {
        0: (6, 11, 16, 21),
        1: (7, 12, 17, 0),
        2: (8, 13, 18, 0),
        3: (5, 14, 19, 0),
        4: (1, 22, 23, 24),
    }
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(0, 0, 0, 0, 0)
    )
    authority = complete_deck(authority, hands)
    machine = h_group.HSM(game_topology.Topology.standard(5))
    state = machine.initialize(authority)
    original = int(state.hand_card_ids[0, 3, 3])

    # Bob and Cathy wait; Donald refuses by discarding G5 while retaining Y1.
    for action in (23, 0, 19, 1):
        authority, update = semantic_test_fixtures.selected_turn(
            state, authority, action, num_players=5
        )
        assert update.capacity_overflow.tolist() == [False]
        state = update.next_state
    assert int(state.hand_card_ids[0, 3, 2]) == original
    emily = _profile_action(machine, state, authority, 43)
    focuses = emily.evidence.focus_card_ids[0, 0]
    assert bool(jnp.any(focuses >= 0))
    assert bool(jnp.all((focuses < 0) | (focuses == state.hand_card_ids[0, 3, 0])))
    assert int(emily.evidence.card_note_masks[
        0, 3, 2, hsm_types.CardNoteKind.FINESSE
    ]) == 1

    # The literal side touch must preserve the duty on the original R1.
    authority, clarified = semantic_test_fixtures.selected_turn(
        state, authority, 43, num_players=5
    )
    assert int(authority.ranks_revealed[0, 3, 2, 0]) == 1
    alice = _profile_action(machine, clarified.next_state, authority, 0)
    assert int(alice.evidence.card_note_masks[
        0, 3, 2, hsm_types.CardNoteKind.FINESSE
    ]) == 1
    assert int(alice.evidence.ready_masks[0, 3, 2, 2]) == 1
    assert not bool(jnp.any(alice.result.capacity_overflow))


@pytest.mark.jax
def test_other_players_inference_does_not_resolve_the_recipients_own_card():
    """Keep Donald's R1/R2 uncertainty despite Cathy's private R1 inference."""
    # Bob knows his whole hand consists of threes and cannot supply R1.
    machine, authority, _ = recipient_contingency_boundary(focus_identity=1)
    authority = semantic_test_fixtures.after_clue(
        authority, target=1, rank=2, next_player=0
    )
    state = machine.initialize(authority)
    focus = int(state.hand_card_ids[0, 3, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 18, num_players=4
    )
    assert clue.follows.tolist() == [True]
    bob = _profile_action(machine, clue.next_state, authority, 0)

    # Cathy sees Donald's R2 and infers R1; Donald cannot see that own-card fact.
    notes = bob.evidence.card_note_masks[0]
    assert int(notes[2, 3, hsm_types.CardNoteKind.FINESSE]) == 1
    assert int(notes[3, 3, hsm_types.CardNoteKind.PLAY]) == 3
    assert int(notes[3, 3, hsm_types.CardNoteKind.FINESSE]) == 0
    assert bob.evidence.ready_masks[0, 3, 3].tolist() == [0, 0, 0]
    condition = bob.evidence.conditional_finesses
    assert not bool(jnp.any(condition.card_ids == focus))
    assert not bool(jnp.any(bob.result.capacity_overflow))


@pytest.mark.jax
def test_literal_rank_clue_removes_unsupported_recipient_condition():
    """Remove Donald's conditional R1 once a public rank clue proves R2."""
    # Bob's known threes leave Cathy's R1 as Donald's only prior connector.
    machine, authority, _ = recipient_contingency_boundary(focus_identity=1)
    authority = semantic_test_fixtures.after_clue(
        authority, target=1, rank=2, next_player=0
    )
    state = machine.initialize(authority)
    focus = int(state.hand_card_ids[0, 3, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 18, num_players=4
    )
    assert clue.follows.tolist() == [True]
    bob = _profile_action(machine, clue.next_state, authority, 29)
    assert (
        int(bob.evidence.card_note_masks[0, 3, 3, hsm_types.CardNoteKind.PLAY])
        == 3
    )
    before = bob.evidence.conditional_finesses
    assert not bool(jnp.any(before.card_ids == focus))

    # Bob publicly identifies the red focus as rank two before Cathy responds.
    authority, clarified = semantic_test_fixtures.selected_turn(
        clue.next_state, authority, 29, num_players=4
    )
    cathy = _profile_action(machine, clarified.next_state, authority, 7)
    notes = cathy.evidence.card_note_masks[0]
    assert int(notes[3, 3, hsm_types.CardNoteKind.PLAY]) == 2
    assert int(notes[2, 3, hsm_types.CardNoteKind.FINESSE]) == 1

    # The lower identity disappears internally without adding a finesse label.
    after = cathy.evidence.conditional_finesses
    assert not bool(jnp.any(after.card_ids == focus))
    assert int(notes[3, 3, hsm_types.CardNoteKind.FINESSE]) == 0
    assert not bool(jnp.any(cathy.result.capacity_overflow))
