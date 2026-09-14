# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check conditional finesse connections through the public HSM interface."""

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import rule_hierarchy
from obl.obl_train.conventions.h_group import semantic_model
from tests.obl.obl_train.conventions.h_group import semantic_test_fixtures

profile_actions = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def complete_deck(authority, hands):
    """Fill undrawn cards consistently with explicitly arranged full hands.

    Args:
        authority: Initial authority boundary with the arranged hands.
        hands: Complete seat-to-identity mapping for those initial hands.

    Returns:
        Authority whose undrawn deck respects standard physical copy counts.
    """
    # Remove the dealt cards before choosing any card that a later turn draws.
    remaining = [
        identity
        for identity in range(25)
        for _ in range((3, 2, 2, 2, 1)[identity % 5])
    ]
    for hand in hands.values():
        for identity in hand:
            remaining.remove(identity)
    deck = jax.nn.one_hot(jnp.asarray(remaining), 25).reshape(-1, 5, 5)
    dealt = sum(map(len, hands.values()))
    return authority.replace(deck=authority.deck.at[0, dealt:].set(deck))


def three_responder_boundary(
    *, bob_has_red: bool = True
) -> tuple[h_group.HSM, object, object]:
    """Arrange three response positions before Emily's R2.

    Args:
        bob_has_red: Whether Bob joins Cathy and Donald as an R1 supplier.

    Returns:
        The HSM, authority boundary, and initialized convention state.
    """
    # Cathy and Donald can connect; Bob may instead hold an unrelated Y1.
    hands = {
        0: (6, 11, 16, 21),
        1: (7, 12, 17, 0 if bob_has_red else 5),
        2: (8, 13, 18, 0),
        3: (9, 14, 19, 0),
        4: (1, 22, 23, 24),
    }
    authority = semantic_test_fixtures.authority_boundary(
        5, hands, fireworks=(0, 0, 0, 0, 0)
    )

    # Complete a physical deck so real draws respect the standard copy counts.
    authority = complete_deck(authority, hands)
    machine = h_group.HSM(game_topology.Topology.standard(5))
    return machine, authority, machine.initialize(authority)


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


@pytest.mark.jax
@pytest.mark.parametrize("cathy_plays", [False, True])
def test_recipient_identity_resolves_from_the_prior_response(cathy_plays):
    """Keep Donald's R1/R2 meaning tied to Cathy's original response card.

    Args:
        cathy_plays: Whether Cathy supplies R1 before Donald takes his turn.
    """
    # Alice's red clue leaves Donald's own identity dependent on Cathy's turn.
    machine, authority, state = recipient_contingency_boundary()
    blocker = int(state.hand_card_ids[0, 2, 3])
    focus = int(state.hand_card_ids[0, 3, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 18, num_players=4
    )
    assert clue.follows.tolist() == [True]
    bob = _profile_action(machine, clue.next_state, authority, 0)
    conditional = bob.evidence.conditional_finesses
    expected = (
        (conditional.card_ids == focus)
        & (conditional.identity_masks == 1)
        & (conditional.blocker_card_ids == blocker)
    )
    assert bool(jnp.any(expected))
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
    assert int(
        donald.evidence.card_note_masks[0, 3, 3, hsm_types.CardNoteKind.PLAY]
    ) == (2 if cathy_plays else 1)
    assert not bool(jnp.any(donald.result.capacity_overflow))


@pytest.mark.jax
def test_established_conditional_finesse_protects_one_useful_copy():
    """Count Donald's inferred R1 once while making the other copies Trash."""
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
    assert int(notes[1, 2, hsm_types.CardNoteKind.TRASH]) & 1
    assert int(notes[2, 3, hsm_types.CardNoteKind.TRASH]) & 1
    assert not (int(notes[3, 2, hsm_types.CardNoteKind.TRASH]) & 1)

    # Re-cluing the already gotten R1 must not invent another newly useful card.
    assert emily.evidence.minimum_value.tolist() == [[False]]
    assert not bool(jnp.any(emily.result.capacity_overflow))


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
    blocker = int(state.hand_card_ids[0, 2, 3])
    authority, clue = semantic_test_fixtures.selected_turn(
        state, authority, 18, num_players=4
    )
    assert clue.follows.tolist() == [True]
    bob = _profile_action(machine, clue.next_state, authority, 0)

    # Cathy sees Donald's R2 and infers R1; Donald cannot see that own-card fact.
    notes = bob.evidence.card_note_masks[0]
    assert int(notes[2, 3, hsm_types.CardNoteKind.FINESSE]) == 1
    assert int(notes[3, 3, hsm_types.CardNoteKind.PLAY]) == 3
    condition = bob.evidence.conditional_finesses
    expected = (
        (condition.card_ids == focus)
        & (condition.identity_masks == 1)
        & (condition.blocker_card_ids == blocker)
    )
    assert bool(jnp.any(expected))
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
    assert bool(
        jnp.any((before.card_ids == focus) & (before.identity_masks == 1))
    )

    # Bob publicly identifies the red focus as rank two before Cathy responds.
    authority, clarified = semantic_test_fixtures.selected_turn(
        clue.next_state, authority, 29, num_players=4
    )
    cathy = _profile_action(machine, clarified.next_state, authority, 7)
    notes = cathy.evidence.card_note_masks[0]
    assert int(notes[3, 3, hsm_types.CardNoteKind.PLAY]) == 2
    assert int(notes[2, 3, hsm_types.CardNoteKind.FINESSE]) == 1

    # Donald's unsupported lower identity disappears from the paired condition.
    after = cathy.evidence.conditional_finesses
    assert not bool(
        jnp.any((after.card_ids == focus) & ((after.identity_masks & 1) != 0))
    )
    assert not bool(jnp.any(cathy.result.capacity_overflow))
