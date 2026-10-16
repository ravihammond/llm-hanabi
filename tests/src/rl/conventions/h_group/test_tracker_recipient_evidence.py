"""Carry genuine recipient facts across ordinary plays and outside observers."""

import pytest

from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import scenario_support


@pytest.mark.jax
def test_literal_rank_one_permits_play_without_an_accepted_route():
    """Use the literal result of a real violating clue as ordinary play evidence."""

    # First Alice protects Bob's unknown One. Bob's subsequent Rank1 has no
    # fresh useful meaning because his own protected card could be any One.
    scenario = scenario_support.Scenario(
        2, {0: (0, 6, 12, 18, 24), 1: (20, 2, 7, 12, 17)})
    first = scenario.advance(15)
    assert first.follows.tolist() == [True]
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    assert int(scenario.state.ready.role_masks[0, 1, 1, 0, 0]) == ones
    literal_clue = scenario.advance(15)
    assert literal_clue.follows.tolist() == [False]
    assert literal_clue.violations.tolist() == [True]
    assert literal_clue.capacity_overflow.tolist() == [False]
    assert literal_clue.unresolved.tolist() == [False]

    # Its public rank fact still holds. Alice has no accepted original Play,
    # useful touch or readiness for this card, so only ordinary support helps.
    assert int(scenario.state.hand_card_ids[0, 0, 0]) == 0
    assert int(scenario.state.literal_masks[0, 0]) == ones
    assert scenario.state.clues.accepted[0, :, 1].tolist() == [False, False]
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == ones
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 0]) == 0
    assert scenario.state.ready.role_masks[0, 0, 0, 0].tolist() == [0] * 6
    assert scenario.state.ready.ready_masks[0, 0, 0, 0].tolist() == [0] * 3
    verdict = scenario.evaluate((5,))
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_outside_observer_retains_the_recipient_full_rank_one_meaning():
    """Read all five One identities from actual Cathy's next public boundary."""

    # The complete original deal keeps Bob's physical B1 distinct from what
    # Bob knows. Alice's actual Rank1 must preserve every recipient color.
    scenario = scenario_support.Scenario(
        3, {0: (1, 6, 11, 16, 21), 1: (20, 2, 7, 12, 17),
            2: (0, 5, 10, 15, 20)})
    selected = scenario.advance(20)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert int(scenario.state.ready.grounded_masks[0, 2, 1, 0]) == ones
    assert int(scenario.state.ready.good_touch_masks[0, 2, 1, 0]) == ones
    assert int(scenario.state.ready.role_masks[0, 2, 1, 0, 0]) == ones
    assert int(scenario.state.clues.touch_masks[0, 2, 0, 0]) == ones

    # Bob's legal Blue Cathy filler is untrusted because his protected One
    # could already be Blue. Its literal event reaches real Cathy without
    # inventing another useful source or changing the inspection actor.
    filler = scenario.advance(14)
    assert filler.follows.tolist() == [False]
    assert filler.violations.tolist() == [True]
    assert filler.capacity_overflow.tolist() == [False]
    assert filler.unresolved.tolist() == [False]
    boundary = scenario.inspect_cards()
    notes = boundary.card_note_masks[0, 1, 0]
    for kind in (hsm_types.CardNoteKind.GROUNDED, hsm_types.CardNoteKind.GOOD_TOUCH,
                 hsm_types.CardNoteKind.PLAY):
        assert int(notes[kind]) == ones
    assert bool(boundary.complete.card_notes[0, 1, 0].all())


@pytest.mark.jax
def test_outside_observer_stores_recipient_self_two_save_support():
    """Keep all five Two Saves instead of exposing the physical Yellow focus."""

    # The original deal needs no fabricated firework or convention premises.
    # Alice's actual Rank2 gives Bob a Save whose own color remains unknown.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (6, 2, 8, 14, 24)})
    selected = scenario.advance(16)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert bool(scenario.state.literal_positive[0, 5])

    # Alice's outside row keeps Bob's modeled possibilities, even though she
    # sees his physical Y2. Bob's SELF row independently retains the same set.
    twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    assert scenario.state.ready.role_masks[0, :, 1, 0, 4].tolist() == [twos, twos]
    assert scenario.state.ready.role_masks[0, :, 1, 0, 0].tolist() == [0, 0]
    assert scenario.state.ready.ready_masks[0, :, 1, 0].tolist() == [[0] * 3] * 2

    # Identity protection still differs from permission to play. Every retained
    # Two is future at this genuine empty-board boundary, so Bob must wait.
    verdict = scenario.evaluate((5,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_selected_clue_groups_alternative_play_and_save_meanings():
    """Retain the immediately playable R2 without choosing it over sibling Saves."""
    # Source semantic_examples444 preserves its original recipient hand. Alice
    # really plays R1; Bob's future-Five filler reaches her next natural turn.
    scenario = scenario_support.Scenario(
        2, {0: (0, 2, 6, 12, 18), 1: (1, 24, 23, 22, 20)}, draws=(4,))
    for action in (5, 19):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[1, 0, 0, 0, 0]]
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert not bool(scenario.state.literal_positive[0, 5])
    selected = scenario.advance(16)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]

    # Canonical inspection can explain the ready R2 interpretation while the
    # real public verdict still considers every unplayable sibling Save.
    twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    boundary = scenario.inspect_cards()
    focus = boundary.card_note_masks[0, 1, 0]
    assert int(focus[hsm_types.CardNoteKind.GROUNDED]) == twos
    assert int(focus[hsm_types.CardNoteKind.PLAY]) == 2
    assert int(focus[hsm_types.CardNoteKind.TWO_SAVE]) == twos ^ 2
    assert int(boundary.ready_masks[0, 1, 0, 0]) == 2
    assert bool(boundary.complete.card_notes[0, 1, 0].all())
    verdict = scenario.evaluate((5,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]
