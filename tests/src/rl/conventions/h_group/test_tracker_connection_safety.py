"""Keep original useful promises separate from a newly proposed connector."""

import pytest

from rl.conventions.h_group import action_diagnostics
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


def _protected_giver_boundary(case):
    """Produce the three original giver-knowledge controls through one round.

    Args:
        case: Protected red/yellow possibility, known yellow, or unmarked giver.

    Returns:
        Genuine Alice turn with Emily's original R2 focus still untouched.
    """
    # Two visible R1 cards leave Alice's Y1 physically compatible with R1.
    # Only Bob's actual Rank1 clue gives it a prior useful-copy commitment.
    scenario = scenario_support.Scenario(
        5, {0: (5, 11, 16, 21), 1: (7, 12, 17, 5),
            2: (8, 13, 18, 0), 3: (9, 14, 19, 0),
            4: (1, 22, 23, 24)})
    history = {"possible-red": (30, 43, 20, 16, 12),
               "yellow-only": (30, 43, 20, 16, 9),
               "unprotected": (30, 31, 32, 40, 41)}[case]
    for turn, action in enumerate(history):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        if turn == 1 and case != "unprotected":
            assert update.follows.tolist() == [True]
    original = 0
    expected = {"possible-red": 33, "yellow-only": 32, "unprotected": 33554431}[case]
    assert int(scenario.state.literal_masks[0, original]) == expected
    assert bool(scenario.state.literal_positive[0, original]) is (case != "unprotected")
    assert not bool(scenario.state.literal_positive[0, 16])
    if case != "unprotected":
        assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 0]) == expected
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize(
    ("case", "following"), (("possible-red", False), ("yellow-only", True),
                             ("unprotected", True)))
def test_finesse_respects_only_existing_protected_possibilities(case, following):
    """Reject an extra R1 promise only when the giver already protects possible R1.

    Args:
        case: Original protected-possible, protected-yellow or unprotected control.
        following: Independently specified original clue permission.
    """
    # Source connection_good_touch61 fixes Emily's R2 and the R1 responders.
    # Actual prior clues vary only Alice's relevant protected-card information.
    scenario = _protected_giver_boundary(case)
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 23)
    assert diagnostic.focus_card_ids.tolist() == [[16]]
    good = action_diagnostics.ACTION_FACT_NAMES.index("good_touch")
    assert diagnostic.facts[..., good].tolist() == [following]
    assert diagnostic.rule_follows[..., RuleKind.GOOD_TOUCH].tolist() == [following]
    assert diagnostic.rule_violations[..., RuleKind.GOOD_TOUCH].tolist() == [not following]
    assert verdict.follows.tolist() == [following]
    assert verdict.violations.tolist() == [not following]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
def test_independent_two_save_survives_a_bad_finesse_alternative():
    """Protect the same original R2 without accepting its extra R1 promise."""
    # Source connection_good_touch88 uses the protected possible-red control.
    # The rank clue can keep an independent Save even though color's chain fails.
    scenario = _protected_giver_boundary("possible-red")
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 44)
    assert diagnostic.focus_card_ids.tolist() == [[16]]
    assert int(diagnostic.meaning_identities[0, 3]) & 2
    assert not int(diagnostic.meaning_identities[0, 1]) & 2
    good = action_diagnostics.ACTION_FACT_NAMES.index("good_touch")
    assert diagnostic.facts[..., good].tolist() == [True]
    assert diagnostic.rule_follows[..., RuleKind.GOOD_TOUCH].tolist() == [True]
    assert diagnostic.rule_violations[..., RuleKind.GOOD_TOUCH].tolist() == [False]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
def test_literal_side_touch_cannot_duplicate_the_new_finesse():
    """Reject a new R1 connector beside the same clue's useful R1 side touch."""
    # Source connection_good_touch152 has two unmarked R1 responders and the
    # original recipient-side R1. Its newest Red touch remains the R2 focus.
    scenario = scenario_support.Scenario(
        5, {0: (6, 11, 16, 21), 1: (7, 12, 17, 5),
            2: (8, 13, 18, 0), 3: (9, 14, 19, 0),
            4: (6, 0, 23, 1)})
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 23)
    assert diagnostic.focus_card_ids.tolist() == [[19]]
    good = action_diagnostics.ACTION_FACT_NAMES.index("good_touch")
    assert diagnostic.facts[..., good].tolist() == [False]
    assert diagnostic.rule_follows[..., RuleKind.GOOD_TOUCH].tolist() == [False]
    assert diagnostic.rule_violations[..., RuleKind.GOOD_TOUCH].tolist() == [True]
    assert verdict.follows.tolist() == [False]
    assert verdict.violations.tolist() == [True]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
def test_visible_protected_connector_is_reused_without_a_new_finesse():
    """Reuse Donald's originally clued R1 rather than promising another copy."""
    # Source connection_good_touch180 gives Donald a real prior Rank1 clue.
    # Irrelevant fillers preserve Emily's R2 and the other unmarked responders.
    scenario = scenario_support.Scenario(
        5, {0: (6, 11, 16, 21), 1: (7, 12, 17, 5),
            2: (8, 13, 18, 0), 3: (9, 14, 19, 0),
            4: (1, 22, 23, 24)})
    for turn, action in enumerate((30, 31, 28, 40, 41)):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        if turn == 2:
            assert update.follows.tolist() == [True]
    assert bool(scenario.state.literal_positive[0, 15])
    assert not bool(scenario.state.literal_positive[0, 16])
    assert int(scenario.state.ready.good_touch_masks[0, 3, 3, 3]) != 0
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 23)
    facts = diagnostic.facts[0]
    names = action_diagnostics.ACTION_FACT_NAMES
    assert bool(facts[names.index("good_touch")])
    assert diagnostic.rule_follows[..., RuleKind.GOOD_TOUCH].tolist() == [True]
    assert diagnostic.rule_violations[..., RuleKind.GOOD_TOUCH].tolist() == [False]
    assert not bool(facts[names.index("finesse_route")])
    assert bool(facts[names.index("direct_route")] | facts[names.index("prompt_route")])
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
