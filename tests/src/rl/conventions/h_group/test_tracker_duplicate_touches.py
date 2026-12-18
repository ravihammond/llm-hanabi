"""Keep ordinary duplicate-touch rejection separate from valid clue exceptions."""

from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import action_diagnostics, clue_rules
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, scenario_support)


@pytest.mark.jax
@pytest.mark.parametrize("hand", [4, 5])
def test_new_promises_exclude_their_own_copy_and_keep_foreign_witnesses(hand):
    """Distinguish a repeated identity from multiple meanings on one card."""
    # The first two promises share one identity. A third card would repeat
    # the first card's other meaning, but it is already an excused side card.
    cards = jnp.array([3, 6, 1, 24, 16], jnp.uint32)[:hand]
    sources = jnp.zeros((1, 2, 2, hand), jnp.uint32).at[:, :, 1].set(cards)
    sources = sources.at[0, 1, 1, 0].set(1)
    clue = SimpleNamespace(giver=jnp.array([0]), target=jnp.array([1]),
                           identity_mask=jnp.array([31], jnp.uint32))
    # The second observer cannot use its hidden card as a direct witness.
    # Supply an independent promise for identity four in its place.
    context = SimpleNamespace(
        sources=sources, clue=clue, dead=jnp.array([8], jnp.uint32),
        observer_ids=jnp.array([[0, 1]]), existing=None,
        gotten=jnp.zeros_like(sources, bool).at[0, 1, 1, 0].set(True),
        witnesses=jnp.zeros_like(sources).at[0, 1, 1, 0].set(4))
    new = jnp.ones((1, 2, hand), bool).at[:, :, 4:].set(False)
    side = jnp.zeros_like(new).at[:, :, 2].set(True)

    bad, outside = clue_rules._useful(context, new, side)
    assert bad.tolist() == [[[2, 2, 1, 8, 16][:hand], [0, 4, 1, 8, 16][:hand]]]
    assert outside.tolist() == [[[1, 4, 0, 16, 0][:hand], [1, 2, 0, 16, 0][:hand]]]

    # The fused hand reader supplies the same two original promise words.
    context.existing = jnp.array([[0, 4]], jnp.uint32)
    packed = clue_rules._useful(context, new, side)
    assert jnp.array_equal(packed[0], bad)
    assert jnp.array_equal(packed[1], outside)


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
