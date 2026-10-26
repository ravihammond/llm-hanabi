"""Separate prior recipient Trash knowledge from independent Chop protection."""

import pytest

from rl.conventions.h_group import action_diagnostics
from tests.src.rl.conventions.h_group import clue_rule_test_support
from tests.src.rl.conventions.h_group.prior_trash_test_support import prior_trash_boundary


@pytest.mark.jax
@pytest.mark.parametrize("known_before", (False, True), ids=("unknown-trash", "known-trash"))
def test_prior_trash_knowledge_keeps_raw_touch_separate_from_protection(known_before):
    """Retain both this fixture controls without supplying private card knowledge.

    Args:
        known_before: Whether public copy evidence identifies the R1 side.
    """
    # Source authority_projection810 keeps the same actual dead R1 side. Only
    # its prior live G1 possibility changes; neither control positively clues it.
    scenario = prior_trash_boundary(known_before)
    expected_side = 1 if known_before else 1025
    for observer in (0, 1):
        facts = scenario.state.ready
        assert int(facts.grounded_masks[0, observer, 1, 0]) == 2
        assert int(facts.support_masks[0, observer, 1, 0]) == 2
        assert int(facts.grounded_masks[0, observer, 1, 2]) == expected_side
        assert int(facts.support_masks[0, observer, 1, 2]) == expected_side
        assert int(facts.good_touch_masks[0, observer, 1, 2]) == 0
        assert facts.role_masks[0, observer, 1, 2].tolist() == [0] * 6
        assert facts.ready_masks[0, observer, 1, 2].tolist() == [0] * 3

    # Count certainty must not turn newly learned side Trash into prior Trash.
    # The actual singleton useful R2 still supplies independent Chop protection.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 8)
    assert diagnostic.focus_card_ids.tolist() == [[4]]
    for name, expected in (("good_touch", known_before), ("save_principle", True),
                           ("direct_route", True),
                           ("necessary_save_exception", not known_before)):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [expected]
    expected_ids = [-1] * 4
    if not known_before:
        expected_ids[2] = 20
    assert diagnostic.side_bad_touch_card_ids.tolist() == [expected_ids]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
