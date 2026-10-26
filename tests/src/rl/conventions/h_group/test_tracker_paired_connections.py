"""Retain paired established supplier colors beside independent focus Saves."""

import copy

import pytest

from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, recipient_meaning_test_support)


@pytest.fixture(scope="module")
def paired_two_boundary():
    """Apply the original Rank2 clue through genuine established One knowledge.

    Returns:
        Genuine Bob boundary after the accepted paired Play/Two Save alternatives.
    """
    # The original Blue1 remains a ready unknown R1/W1/B1. This does not select
    # one color merely because the fixture author knows its physical identity.
    scenario = recipient_meaning_test_support.unknown_one_with_declared_white_two()
    assert int(scenario.state.hand_card_ids[0, 2, 1]) == 11
    assert int(scenario.state.literal_masks[0, 11]) == 1 << 16
    assert not bool(scenario.state.literal_positive[0, 11])
    assert scenario.state.ready.support_masks[0, :, 2, 1].tolist() == [1 << 16] * 3
    assert not bool(scenario.state.ready.role_masks[0, :, 2, 1].any())
    assert all(int(word) & (1 << 16)
               for word in scenario.state.ready.duplicated_masks[0, :, 1, 0])
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 21)
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert diagnostic.focus_card_ids.tolist() == [[5]]
    assert int(diagnostic.meaning_identities[0, 0]) == 2112
    assert int(diagnostic.meaning_identities[0, 3]) == 2097154
    update = scenario.advance(21)
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    assert update.unresolved.tolist() == [False]
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize("observer", (0, 1, 2), ids=("giver", "recipient", "third"))
def test_unknown_established_one_keeps_paired_plays_and_independent_saves(
        paired_two_boundary, observer):
    """Keep eligible Two Plays, independent R2/B2 Saves and no supplier duty.

    Args:
        paired_two_boundary: Actual following clue with the source's local pairing.
        observer: Original giver, recipient or third player's knowledge scope.
    """
    # Source conditional_established34 independently specifies all three rows.
    # Its known off-Chop W2 already duplicates a hypothetical W2 focus. Current
    # admission excludes that new Play, preserving every other original color;
    # the donor remains intact rather than hiding the conflict by deleting it.
    scenario = copy.copy(paired_two_boundary)
    categories, ready = recipient_meaning_test_support.recipient_categories(
        scenario.state, scenario.authority)
    assert int(categories[0, observer, 0, 0]) == 2099266
    assert int(categories[0, observer, 0, 4]) == 2097154
    assert int(ready[0, observer, 0, 0]) == 2112
    assert int(scenario.state.ready.duplicated_masks[0, observer, 1, 0]) & (1 << 16)
    assert not int(scenario.state.ready.good_touch_masks[0, observer, 1, 0]) & (1 << 16)
    assert categories[0, observer, 1, 1:3].tolist() == [0, 0]
    assert scenario.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert scenario.evaluate((5,)).follows.tolist() == [[False]]
    assert scenario.evaluate((5,)).capacity_overflow.tolist() == [[False]]
