"""Separate a useful original promise from uncertainty and literal certainty."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import card_rules
from tests.src.rl.conventions.h_group import clue_rule_test_support
from tests.src.rl.conventions.h_group.completion_test_support import (
    duplicate_twos_boundary, unique_twos_boundary,
)


@pytest.mark.jax
def test_original_promised_copy_and_uncertain_duplicate_have_different_permissions():
    """Permit the promised G2 and duplicate discard, rejecting uncertain play."""
    # Source single_useful210 supplied a useful first copy. This history makes
    # that promise through a real rank-two clue, before a later color clue can
    # make the side copy independently certain.
    scenario = duplicate_twos_boundary(pair_at_chop=True)
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 16)
    assert diagnostic.focus_card_ids.tolist() == [[9]]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    selected = scenario.advance(16)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]

    # The second card can still be a played Two. It has no independent play
    # permission, even though its live Green alternative is known redundant.
    facts = scenario.state.ready
    assert facts.good_touch_masks[0, 1, 1, :2].tolist() == [2048, 0]
    assert int(facts.support_masks[0, 1, 1, 1]) == 2164802
    assert int(facts.duplicated_masks[0, 1, 1, 1]) & 2048
    response = scenario.evaluate((5, 6, 1))
    assert response.follows.tolist() == [[True, False, True]]
    assert response.violations.tolist() == [[False, True, False]]
    assert response.capacity_overflow.tolist() == [[False] * 3]
    assert response.unresolved.tolist() == [[False] * 3]


@pytest.mark.jax
def test_independent_literal_certainty_keeps_the_current_known_play_permission():
    """Permit the known duplicate while retaining its missing useful promise."""
    # The certain-play rejection conflicts with the current independently
    # known-play rule. Keep that conflict explicit: this is the current certainty
    # control beside the preserved promised-play and uncertain-play negatives.
    scenario = duplicate_twos_boundary(pair_at_chop=True)
    assert scenario.advance(16).follows.tolist() == [True]
    for action in (15, 12):
        selected = scenario.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 1, :2].tolist() == [9, 11]
    assert scenario.state.literal_masks[0, jnp.asarray((9, 11))].tolist() == [2048, 2048]
    facts = scenario.state.ready
    assert facts.support_masks[0, 1, 1, :2].tolist() == [2048, 2048]
    assert int(facts.good_touch_masks[0, 1, 1, 1]) == 0
    assert int(facts.duplicated_masks[0, 1, 1, 1]) & 2048
    response = scenario.evaluate((5, 6, 1))
    assert response.follows.tolist() == [[True, True, True]]
    assert response.violations.tolist() == [[False] * 3]
    assert response.capacity_overflow.tolist() == [[False] * 3]
    assert response.unresolved.tolist() == [[False] * 3]


@pytest.mark.jax
@pytest.mark.parametrize("reason", ("future-useful", "promised-focus", "all-trash"))
def test_single_useful_exception_requires_a_new_unique_useful_focus(reason):
    """Reject every original way to lose a unique new useful reservation.

    Args:
        reason: A live Blue2 alternative, existing promise, or completed Green2.
    """
    # Source single_useful379 keeps the actual R3/R2/G2/Y3/W3 recipient for all
    # three controls. Unrelated public events create the changed prerequisite.
    scenario = unique_twos_boundary(future_blue=reason == "future-useful")
    if reason == "future-useful":
        assert not int(card_rules.dead_mask(scenario.authority)[0]) & (1 << 21)
        assert int(scenario.state.ready.grounded_masks[0, 0, 1, 1]) & (1 << 21)
    elif reason == "promised-focus":
        assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 0]) == 2048
        assert int(scenario.state.ready.duplicated_masks[0, 0, 1, 2]) & 2048
    else:
        for action in (5, 15):
            selected = scenario.advance(action)
            assert selected.capacity_overflow.tolist() == [False]
            assert selected.unresolved.tolist() == [False]
        assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[2] * 5]
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 16)
    assert diagnostic.focus_card_ids.tolist() == [[13]]
    assert verdict.follows.tolist() == [False]
    assert verdict.violations.tolist() == [True]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
