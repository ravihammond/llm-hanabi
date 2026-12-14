"""Keep possible supplier roles separate from independent Save protection."""

import pytest

from rl.conventions.h_group import action_diagnostics
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


@pytest.mark.jax
def test_save_exception_cannot_cross_original_play_or_save_meanings():
    """Hold a hidden R2/G2 source ambiguous when rejecting another R2 focus."""

    # Actual plays create R1/Y1 stacks. Real color exclusions and Rank2 then
    # establish original ID2 as R2 Play or G2 Save within one accepted clue.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 11, 17, 22), 1: (1, 0, 5, 12, 18)},
        draws=(2, 7, 12, 17))
    for action in (11, 15, 5, 11, 5, 13, 4, 14, 11):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
    accepted = scenario.advance(16)
    assert accepted.follows.tolist() == [True]
    assert accepted.violations.tolist() == [False]
    assert accepted.capacity_overflow.tolist() == [False]
    assert accepted.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[1, 1, 0, 0, 0]]
    assert int(scenario.state.hand_card_ids[0, 0, 0]) == 2
    assert int(scenario.state.literal_masks[0, 2]) == 2050
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == 2050
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 0]) == 2050
    assert int(scenario.state.ready.role_masks[0, 0, 0, 0, 0]) == 2
    assert int(scenario.state.ready.role_masks[0, 0, 0, 0, 4]) == 2048
    assert scenario.state.ready.ready_masks[0, 0, 0, 0].tolist() == [0] * 3
    assert not bool(scenario.state.literal_positive[0, 5])

    # Alpha can still be the useful R2 herself. Her G2 alternative must not
    # protect Bob's physical R2 focus from that incompatible duplicate reading.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 10)
    expected = {"focus_bad_touch": True, "good_touch": False,
                "save_principle": False, "necessary_save_exception": False}
    for name, value in expected.items():
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [value]
    assert diagnostic.focus_card_ids.tolist() == [[5]]
    assert verdict.follows.tolist() == [False]
    assert verdict.violations.tolist() == [True]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


def _uncertain_red_cohort():
    """Produce two original R1/R3 sources without declaring either ready.

    Returns:
        Actual Alice boundary after the original R3 discard and source clues.
    """
    # Cathy's actual R3 discard leaves the critical Red copy. Accepted Red to
    # Alice then keeps Play R1 and Critical Save R3 as local alternatives.
    scenario = scenario_support.Scenario(
        3, {0: (0, 2, 6, 13, 24), 1: (1, 0, 0, 6, 11),
            2: (16, 21, 7, 12, 2)}, draws=(17, 13, 8))
    # Future rank fillers do not suggest an immediate One or a single blind
    # prerequisite. Color fillers would introduce unrelated response uncertainty
    # before the R3 discard and obscure the intended collective-copy premise.
    for turn, action in enumerate((27, 29, 4, 27, 28, 10, 3, 26, 24, 2, 14, 12)):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False], (turn, action)
        if turn == 5:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
    # Real Rank2/4/5 exclusions remove unrelated red ranks. The off-Chop
    # refunds replace only future side cards; original source IDs0/1 never move.
    assert scenario.state.hand_card_ids[0, 0, :2].tolist() == [0, 1]
    assert scenario.state.literal_masks[0, :2].tolist() == [5, 5]
    assert scenario.state.ready.support_masks[0, 0, 0, :2].tolist() == [5, 5]
    assert scenario.state.ready.good_touch_masks[0, 0, 0, :2].tolist() == [5, 5]
    assert int(scenario.state.ready.required_masks[0, 0, 0]) & 1
    assert scenario.state.ready.ready_masks[0, 0, 0, :2].tolist() == [[0] * 3] * 2
    assert not bool(scenario.state.literal_positive[0, 5])
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0] * 5]
    return scenario


@pytest.mark.jax
def test_collectively_known_one_still_requires_ready_candidates():
    """Keep Two Save without prompting either uncertain R1/R3 supplier."""

    # A physical count requires R1 somewhere, but the full old card domains
    # still contain future R3. The collective proof cannot grant play permission,
    # and saving R2 must not create a new connecting response for those cards.
    scenario = _uncertain_red_cohort()
    assert clue_rule_test_support.two_save_blocked(scenario, 21, 1).tolist() == [[False]]
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 21)
    for name, expected in (("prompt_route", False), ("two_save_meaning", True)):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [expected]
    assert diagnostic.focus_card_ids.tolist() == [[5]]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
@pytest.mark.parametrize("hidden_one", (0, 5), ids=("red", "yellow"))
def test_uncertain_hidden_connector_preserves_two_save(hidden_one):
    """Retain Two Save without choosing the hidden source's actual color.

    Args:
        hidden_one: Original R1 or Y1, concealed from the same acting owner.
    """

    # Public Green/White/Blue negatives and accepted Rank1 produce the original
    # R1/Y1 ambiguity. Neither physical deal independently guarantees a red one.
    scenario = scenario_support.Scenario(
        3, {0: (hidden_one, 2, 12, 17, 22), 1: (1, 6, 11, 16, 21),
            2: (3, 8, 13, 18, 23)})
    for turn, action in enumerate((18, 17, 13, 18, 19, 20)):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
        if turn == 5:
            assert setup.follows.tolist() == [True]
            assert setup.violations.tolist() == [False]
    assert int(scenario.state.hand_card_ids[0, 0, 0]) == 0
    assert int(scenario.state.literal_masks[0, 0]) == 33
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == 33
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 0]) == 33
    assert not int(scenario.state.ready.required_masks[0, 0, 0]) & 1
    assert not bool(scenario.state.literal_positive[0, 5])

    # A useful rank-one source still has two possible colors. The new clue
    # therefore keeps R2 Save without creating a giver-certified R1 Prompt.
    assert clue_rule_test_support.two_save_blocked(scenario, 21, 1).tolist() == [[False]]
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 21)
    expected = {"two_save_meaning": True, "prompt_route": False}
    for name, value in expected.items():
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [value]
    assert int(diagnostic.meaning_identities[0, 3]) & 2
    assert diagnostic.focus_card_ids.tolist() == [[5]]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


def _refined_local_protection(duplicate):
    """Resolve the same original R2/G2 ambiguity through a real color clue.

    Args:
        duplicate: Refine a physical R2 rather than the original physical G2.

    Returns:
        Actual Alice boundary whose original source is now independently known.
    """
    # Both controls first generate the same accepted Play-or-Save source. Their
    # physical deals differ only in the hidden source's original R2/G2 identity.
    identity = 1 if duplicate else 11
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, identity, 17, 22), 1: (1, 0, 5, 12, 18)},
        draws=(2, 7, 12, 17))
    for action in (11, 15, 5, 11, 5, 13, 4, 14, 11):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
    original = scenario.advance(16)
    assert original.follows.tolist() == [True]
    assert original.violations.tolist() == [False]
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == 2050
    assert scenario.state.ready.ready_masks[0, 0, 0, 0].tolist() == [0] * 3

    # Removing only the unrelated newest G3 refunds a token. Bob then gives
    # the true color; even an untrusted clue must retain that public literal fact.
    for action in (4, 10 if duplicate else 12):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[1, 1, 0, 0, 0]]
    assert int(scenario.state.hand_card_ids[0, 0, 0]) == 2
    assert int(scenario.state.literal_masks[0, 2]) == (1 << identity)
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == (1 << identity)
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 0]) == (1 << identity)
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert not bool(scenario.state.literal_positive[0, 5])
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize("duplicate", (False, True), ids=("protected-g2", "duplicate-r2"))
def test_resolved_source_keeps_save_protection_in_its_own_meaning(duplicate):
    """Contrast actual protected and duplicate controls beside the mixed source.

    Args:
        duplicate: Known R2 duplicate rather than a known unrelated G2 Save.
    """
    # The protected/duplicate controls must independently produce the
    # opposite permissions before its unresolved mixed control can be complete.
    scenario = _refined_local_protection(duplicate)
    if duplicate:
        assert int(scenario.state.ready.role_masks[0, 0, 0, 0, 0]) == 2
        assert int(scenario.state.ready.ready_masks[0, 0, 0, 0, 0]) == 2
    else:
        assert int(scenario.state.ready.role_masks[0, 0, 0, 0, 4]) == 2048
        assert scenario.state.ready.ready_masks[0, 0, 0, 0].tolist() == [0] * 3
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 10)
    expected = {"focus_bad_touch": duplicate, "good_touch": False,
                "save_principle": not duplicate,
                "necessary_save_exception": not duplicate}
    for name, value in expected.items():
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [value]
    assert diagnostic.focus_card_ids.tolist() == [[5]]
    assert verdict.follows.tolist() == [not duplicate]
    assert verdict.violations.tolist() == [duplicate]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
