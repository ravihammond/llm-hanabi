"""Keep genuine giver uncertainty separate from clean Good Touch evidence."""

import pytest

from rl.conventions.h_group import action_diagnostics
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


def _original_uncertain_giver_boundary(known_yellow):
    """Establish Alice's original useful One through genuine selected clues.

    Args:
        known_yellow: Whether Emily's final clue identifies Alice's physical Y1.

    Returns:
        Actual Alice boundary with Donald's original R1 still untouched.
    """
    # Two visible R1s leave Alice's physical Y1 compatible with R1. Bob's
    # actual Rank1 clue protects it before later color clues narrow its word.
    scenario = scenario_support.Scenario(
        5, {0: (5, 11, 16, 21), 1: (7, 12, 17, 5),
            2: (8, 13, 18, 0), 3: (9, 14, 19, 0),
            4: (1, 22, 23, 24)})
    history = (30, 43, 20, 16, 9 if known_yellow else 12)
    for turn, action in enumerate(history):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        if turn == 1:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]

    # No card has moved or supplied a public identity reveal. The final clue
    # changes Alice's knowledge, rather than the physical supplier or target.
    assert scenario.state.hand_card_ids[0].tolist() == [
        list(range(start, start + 4)) for start in range(0, 20, 4)]
    assert int(scenario.authority.fireworks.sum()) == 0
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize(
    ("known_yellow", "source_word", "following"),
    ((False, 33, False), (True, 32, True)),
)
def test_hidden_giver_uncertainty_cannot_certify_a_clean_new_one(
    known_yellow, source_word, following,
):
    """Require the giver's original knowledge to justify a new useful R1 touch.

    Args:
        known_yellow: Whether an actual Yellow clue identified Alice's prior One.
        source_word: Independently specified R1/Y1 or known-Y1 source identities.
        following: Whether the new R1 touch is clean under that original knowledge.
    """
    # Source bounded_clue_rules139 replaces the old injected actor-proof flag
    # with genuine prior clues. Alice physically holds Y1 in both controls.
    scenario = _original_uncertain_giver_boundary(known_yellow)
    assert int(scenario.state.literal_masks[0, 0]) == source_word
    assert bool(scenario.state.literal_positive[0, 0])
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == source_word
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 0]) == source_word
    assert int(scenario.state.hand_card_ids[0, 3, 3]) == 15
    assert not bool(scenario.state.literal_positive[0, 15])

    # Donald's unmarked R1 receives a direct Red clue. His physical card is
    # unchanged; only Alice's genuine knowledge of her protected card differs.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 18)
    assert diagnostic.focus_card_ids.tolist() == [[15]]
    good_touch = action_diagnostics.ACTION_FACT_NAMES.index("good_touch")
    assert diagnostic.facts[..., good_touch].tolist() == [following]
    assert diagnostic.rule_follows[..., RuleKind.GOOD_TOUCH].tolist() == [following]
    assert diagnostic.rule_violations[..., RuleKind.GOOD_TOUCH].tolist() == [not following]
    assert verdict.follows.tolist() == [following]
    assert verdict.violations.tolist() == [not following]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
