"""Preserve recipient Save eligibility and independent public refinement."""

import copy

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import action_diagnostics, hsm_types
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, recipient_meaning_test_support, scenario_support)


def _advance_setup(scenario, actions):
    """Carry genuine setup moves without assuming their convention permission.

    Args:
        scenario: Actual authority and returned tracker state carried together.
        actions: Legal public moves in actual cyclic actor order.
    """
    # Setup may contain untrusted clues or discards. Their public facts still
    # apply, while every next boundary comes from the actual selected operation.
    for action in actions:
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]


@pytest.fixture(scope="module")
def immediate_twos():
    """Share the confirmed untouched Rank2 admission boundary.

    Returns:
        Original Alice boundary before the accepted simultaneous Play/Save.
    """
    # Every test gets its own Scenario holder before applying another move.
    return recipient_meaning_test_support.immediate_two_boundary()


def _changed_two_boundary(recipient, third, draws=(18, 23)):
    """Keep the proven public stacks while changing only initial source geometry.

    Args:
        recipient: Bob's reviewed original cards in original hand-slot order.
        third: Cathy's reviewed original cards in original hand-slot order.
        draws: Physical W4/B4 setup draws, optionally followed by side refunds.

    Returns:
        Actual Alice boundary with both other original hands untouched.
    """
    # Future-Four fillers only mark Alice, preserving the source's unmarked
    # recipient and third-player cards rather than teaching another supplier.
    scenario = scenario_support.Scenario(
        3, {0: (5, 10, 2, 8, 13), 1: recipient, 2: third}, draws=draws)
    _advance_setup(scenario, (5, 28, 23, 5, 28, 23))
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 1, 1, 0, 0]]
    physical = scenario.authority.player_hands[0].reshape((3, 5, 25))
    assert jnp.argmax(physical, axis=-1).tolist() == [
        [2, 8, 13, 18, 23], list(recipient), list(third)]
    assert scenario.state.literal_positive[0, 5:15].tolist() == [False] * 10
    return scenario


@pytest.mark.jax
def test_independent_reclue_removes_save_alternatives_without_changing_rank(
        immediate_twos):
    """Narrow only the convention alternatives through a genuine later clue.

    Args:
        immediate_twos: Confirmed public boundary with all original Two colors.
    """
    # This fixture protects Bob through Alice's actual first Rank2. Cathy repeats
    # that same rank after Bob's future-Four filler, without a forced actor edit.
    scenario = copy.copy(immediate_twos)
    first = scenario.advance(21)
    assert first.follows.tolist() == [True]
    assert int(scenario.state.ready.role_masks[0, 1, 1, 0, 4]) == 2162690
    _advance_setup(scenario, (28,))
    second = scenario.advance(26)
    assert second.follows.tolist() == [True]
    assert second.violations.tolist() == [False]
    assert second.capacity_overflow.tolist() == [False]
    assert second.unresolved.tolist() == [False]
    _advance_setup(scenario, (28,))

    # Actual Alice Rank4 Cathy28 reaches natural Bob while changing no rank
    # information about his focus. The later group, rather than literal rank,
    # removes the unplayable Save and grants an independently safe play.
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert int(scenario.state.literal_masks[0, 5]) == 2164802
    notes = scenario.inspect_cards().card_note_masks[0, 1, 0]
    assert int(notes[hsm_types.CardNoteKind.GROUNDED]) == 2164802
    assert int(notes[hsm_types.CardNoteKind.TWO_SAVE]) == 0
    assert int(notes[hsm_types.CardNoteKind.PLAY]) == 2112
    verdict = scenario.evaluate((5,))
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]


def _duplicate_chop_boundary(slot):
    """Keep the same fourth-player source while moving Cathy's original R2.

    Args:
        slot: Original R2 on unmarked Chop0 or unmarked off-Chop1.

    Returns:
        Genuine four-player Alice boundary after public Y1/G1 plays.
    """
    # Two side B1 discards refund clue tokens and draw only remaining physical
    # B1 copies. No original Cathy or Bob card moves or acquires a clue.
    third = (1, 7, 12, 17) if slot == 0 else (3, 1, 12, 17)
    scenario = scenario_support.Scenario(
        4, {0: (5, 10, 2, 8), 1: (6, 4, 14, 19), 2: third,
            3: (0, 10, 15, 20)}, draws=(13, 20, 18, 20))
    _advance_setup(scenario, (4, 36, 31, 3, 4, 36, 31, 3))
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 1, 1, 0, 0]]
    physical = scenario.authority.player_hands[0].reshape((4, 4, 25))
    assert jnp.argmax(physical, axis=-1).tolist() == [
        [2, 8, 13, 18], [6, 4, 14, 19], list(third), [0, 10, 15, 20]]
    assert int(scenario.state.hand_card_ids[0, 2, slot]) == 8 + slot
    assert scenario.state.literal_positive[0, 4:12].tolist() == [False] * 8
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize("duplicate_slot", (0, 1), ids=("double_chop", "off_chop"))
def test_recipient_two_save_keeps_duplicate_chop_rules(duplicate_slot):
    """Distinguish the same visible duplicate on Chop from its off-Chop control.

    Args:
        duplicate_slot: Original Cathy R2 position in the independently valid deal.
    """
    # This fixture retains both duplicate positions. Real visibility gives Bob's
    # SELF frame the known copy; Cathy's own hidden identity is never installed.
    scenario = _duplicate_chop_boundary(duplicate_slot)
    assert clue_rule_test_support.two_save_blocked(scenario, 24, 1).tolist() == [
        [duplicate_slot == 1]]
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 24)
    saved = action_diagnostics.ACTION_FACT_NAMES.index("two_save_meaning")
    assert diagnostic.facts[..., saved].tolist() == [True]
    assert verdict.follows.tolist() == [True]
    assert verdict.capacity_overflow.tolist() == [False]
    selected = scenario.advance(24)
    assert selected.follows.tolist() == [True]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    expected = 2162690 if duplicate_slot == 0 else 2162688
    notes = scenario.inspect_cards().card_note_masks[0, 1, 0]
    assert int(notes[hsm_types.CardNoteKind.TWO_SAVE]) == expected


def _known_trash_boundary():
    """Identify original Y1 Trash using real literal clues and visible copy counts.

    Returns:
        Genuine Alice boundary with Bob's original Y2 still unmarked Chop.
    """
    # Three physical B1 copies in Cathy's untouched hand remove the Blue option
    # from Bob's literal Y1/B1 intersection. None becomes a hidden donor guess.
    scenario = _changed_two_boundary(
        (6, 5, 3, 13, 18), (20, 20, 20, 7, 24), draws=(18, 23, 23, 4))
    # Bob's unrelated R4/G4 discards refund tokens. Their fresh B4/R5 draws
    # preserve both original front cards and cannot add a rank-one supplier.
    _advance_setup(scenario, (10, 2, 17, 13, 2, 25))
    assert scenario.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert int(scenario.authority.info_tokens.sum()) == 2
    assert int(scenario.state.literal_masks[0, 6]) == (1 << 5) | (1 << 20)
    assert int(scenario.state.ready.support_masks[0, 1, 1, 1]) == 1 << 5
    assert not bool(scenario.state.literal_positive[0, 5])
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize(
    ("case", "saved_two"),
    (("two_color", 0), ("five_color", 0), ("off_chop", 0),
     ("playable_focus", 1 << 21)))
def test_recipient_alternatives_do_not_bypass_save_eligibility(
        immediate_twos, case, saved_two):
    """Keep eligible Plays and Saves while rejecting ineligible Save identities.

    Args:
        immediate_twos: Proven ordinary Rank2 boundary reused by the color control.
        case: Wrong clue color, off-Chop focus, or already playable focus.
        saved_two: Expected future Two Save word, zero for rejected cases.
    """
    # The four controls have separately checked original geometry.
    # The Five-color sibling uses the confirmed independent Five producer.
    scenario, action = copy.copy(immediate_twos), 11
    if case == "five_color":
        scenario = recipient_meaning_test_support.ready_fives_boundary()
    if case == "off_chop":
        scenario = _changed_two_boundary((4, 6, 9, 14, 19), (3, 7, 12, 17, 22))
        action = 21
    if case == "playable_focus":
        # Y2 is playable, but Bob can still consider future B2 beside known Trash.
        scenario, action = _known_trash_boundary(), 21
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, action)
    played = action_diagnostics.ACTION_FACT_NAMES.index("play_meaning")
    assert diagnostic.facts[..., played].tolist() == [True]
    focus = {"two_color": 5, "five_color": 8, "off_chop": 6, "playable_focus": 5}[case]
    assert diagnostic.focus_card_ids.tolist() == [[focus]]
    expected_saves = (0, saved_two, 0)
    assert diagnostic.meaning_identities[0, 2:].tolist() == list(expected_saves)
    if case == "playable_focus":
        assert int(diagnostic.meaning_identities[0, 0]) == 1 << 6  # Y2 Play only.
    for name, word in zip(
            ("five_save_meaning", "two_save_meaning", "critical_save_meaning"),
            expected_saves, strict=True):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [bool(word)]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
def test_recipient_save_does_not_reserve_an_impossible_outer_copy():
    """Accept actual Cathy R2 while Bob still models an uncertain R2 Save."""
    # This fixture keeps the old counterfactual Bob Save without treating it as
    # Alice's known physical copy. Her actual visible Bob card remains Y2.
    scenario = _changed_two_boundary((6, 4, 9, 14, 19), (1, 7, 12, 17, 22))
    first = scenario.advance(21)
    assert first.follows.tolist() == [True]
    assert int(scenario.state.ready.role_masks[0, 0, 1, 0, 4]) & 2
    _advance_setup(scenario, (28, 23))
    assert int(scenario.state.ready.role_masks[0, 0, 1, 0, 4]) & 2
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 26)
    saved = action_diagnostics.ACTION_FACT_NAMES.index("two_save_meaning")
    assert diagnostic.facts[..., saved].tolist() == [True]
    assert diagnostic.focus_card_ids.tolist() == [[10]]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
