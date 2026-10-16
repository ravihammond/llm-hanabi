"""Keep ordinary duplicate-touch rejection separate from valid clue exceptions."""

import pytest

from rl.conventions.h_group import action_diagnostics
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, scenario_support)


@pytest.mark.jax
def test_duplicate_green_three_clues_violate_documented_good_touch():
    """Reject both original clues to the two independently unmarked Green threes."""
    # Source semantic_examples45 starts at Green2. These actual Green1/Green2
    # plays create that same public stack without injecting a completed board.
    scenario = scenario_support.Scenario(
        2, {0: (10, 11, 0, 5, 20), 1: (12, 18, 12, 1, 17)}, draws=(7, 22))
    for action in (5, 15, 5, 15):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0, 0, 2, 0, 0]]
    assert scenario.state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 9]
    assert not bool(scenario.state.literal_positive[0, 5])
    assert not bool(scenario.state.literal_positive[0, 7])

    # Both source negatives name their own Good Touch mechanism. An unrelated
    # final rejection must not hide an accidentally accepted duplicate touch.
    for action in (12, 17):
        verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, action)
        column = action_diagnostics.ACTION_FACT_NAMES.index("good_touch")
        assert diagnostic.facts[..., column].tolist() == [False]
        assert verdict.follows.tolist() == [False]
        assert verdict.violations.tolist() == [True]
        assert verdict.capacity_overflow.tolist() == [False]
        assert verdict.unresolved.tolist() == [False]
