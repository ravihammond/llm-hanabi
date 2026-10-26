"""Preserve independent Bad Touch reasons beside an actual protective Save."""

import pytest

from rl.conventions.h_group import action_diagnostics
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


def _five_save_with_dead_yellow_side():
    """Reach an unmarked R5 Chop beside an original, publicly dead Y5.

    Returns:
        Genuine Alice boundary before the Rank5 clue, with four tokens left.
    """
    # The first three color clues exclude Green, White and Blue from the
    # original R5. Bob then discards R4 and draws a fresh Y5 that never received
    # those exclusions, so its possibilities exceed the focus's reserved R5.
    scenario = scenario_support.Scenario(
        2, {0: (5, 5, 5, 8, 13), 1: (4, 3, 11, 17, 23)}, draws=(9, 2, 2, 3))
    actions = (12, 12, 13, 12, 14, 1, 0, 12, 0, 12, 0, 12)
    remaining = (7, 6, 5, 4, 3, 4, 5, 4, 5, 4, 5, 4)
    for action, tokens in zip(actions, remaining, strict=True):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        assert int(scenario.authority.info_tokens.sum()) == tokens

    # Each real Y1 discard exhausts another physical copy. The real draws
    # replace Alice's cards while Bob's held R5 and fresh Y5 remain unmarked.
    discarded = scenario.authority.discard_pile.sum(axis=1)
    assert int(discarded[0, 1, 0]) == 3
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0] * 5]
    assert scenario.authority.player_hands[0].reshape((2, 5, 25)).argmax(-1).tolist() == [
        [8, 13, 2, 2, 3], [4, 11, 17, 23, 9]]
    assert int(scenario.authority.cur_player_idx.argmax()) == 0
    assert scenario.state.hand_card_ids[0, 1].tolist() == [5, 7, 8, 9, 10]
    assert int(scenario.state.revealed_identities[0, 6]) == 3
    assert scenario.state.literal_masks[0, (5, 10)].tolist() == [1023, 33554431]
    assert scenario.state.literal_positive[0, (5, 10)].tolist() == [False, False]
    return scenario


@pytest.mark.jax
def test_five_save_keeps_bad_side_touch_in_its_actual_explanation():
    """Permit the R5 Save while reporting its publicly dead Y5 side touch."""
    # Source inspection_decisions16 retains the resolved Five Save control.
    # This public history supplies its facts; no old proof bounds are recreated.
    scenario = _five_save_with_dead_yellow_side()
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 19)
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
    assert diagnostic.complete.tolist() == [True]
    assert diagnostic.meaning_identities.tolist() == [[0, 0, 16, 0, 0]]
    assert diagnostic.focus_card_ids.tolist() == [[5]]
    assert diagnostic.focus_bad_touch_card_ids.tolist() == [[-1]]
    assert diagnostic.side_bad_touch_card_ids.tolist() == [[-1, -1, -1, -1, 10]]

    # Save precedence changes the final verdict, not the independent raw law.
    for rule, follows, violates in ((RuleKind.GOOD_TOUCH, False, True),
                                   (RuleKind.SAVE_PRINCIPLE, True, False)):
        assert diagnostic.rule_follows[..., rule].tolist() == [follows]
        assert diagnostic.rule_violations[..., rule].tolist() == [violates]
    for name, expected in (("five_save_meaning", True), ("good_touch", False),
                           ("save_principle", True), ("necessary_save_exception", True)):
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [expected]

    # Actual selected admission keeps the same frozen verdict and original IDs.
    # A protective exception never promises the permanently dead side card.
    ordinal = int(scenario.state.clues.count[0])
    selected = scenario.advance(19)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(verdict, name).tolist()
    assert scenario.state.hand_card_ids[0, 1].tolist() == [5, 7, 8, 9, 10]
    assert scenario.state.ready.role_masks[0, :, 1, 0, 3].tolist() == [16, 16]
    assert scenario.state.ready.role_masks[0, :, 1, 4].tolist() == [[0] * 6] * 2
    assert scenario.state.ready.good_touch_masks[0, :, 1, 4].tolist() == [0, 0]
    assert scenario.state.clues.touch_masks[0, :, ordinal, 4].tolist() == [0, 0]
    assert scenario.state.clues.touch_strength[0, :, ordinal, 4].tolist() == [0, 0]
