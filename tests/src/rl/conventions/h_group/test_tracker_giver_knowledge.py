"""Keep the giver's actual knowledge separate from visible physical suppliers."""

import pytest

from rl.conventions.h_group import action_diagnostics
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


def _giver_one_boundary(color, giver, known):
    """Establish a rank-one giver through actual clues without moving any card.

    Args:
        color: Original color rotation of the One and recipient's Two.
        giver: Actual acting physical seat for the incoming clue.
        known: Whether the third player's actual color clue identifies the One.

    Returns:
        Genuine giver boundary before cluing the untouched original Two Chop.
    """
    # Rotate the original role hands through actual seats and colors. The
    # recipient teaches the giver Rank1; the third player optionally adds color.
    originals = ((0, 7, 13, 18, 22), (1, 8, 12, 17, 23), (2, 9, 14, 19, 24))
    hands = {(giver + role) % 3: tuple(
        ((identity // 5 + color) % 5) * 5 + identity % 5 for identity in hand)
        for role, hand in enumerate(originals)}
    scenario = scenario_support.Scenario(3, hands)
    for turn in range(3 + giver):
        role = (turn % 3 - giver) % 3
        action = (29, 25, 10 + color if known else 23)[role]
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        if role == 1:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]

    # The literal premise, rather than a concealed-card read, distinguishes
    # both controls. The recipient's original Two stays unmarked on Chop.
    ones = sum(1 << identity for identity in range(0, 25, 5))
    expected, target = (1 << (5 * color) if known else ones), (giver + 1) % 3
    assert int(scenario.state.literal_masks[0, giver * 5]) == expected
    assert int(scenario.state.ready.support_masks[0, giver, giver, 0]) == expected
    assert int(scenario.state.hand_card_ids[0, target, 0]) == target * 5
    assert not bool(scenario.state.literal_positive[0, target * 5])
    assert int(scenario.authority.cur_player_idx[0].argmax()) == giver
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0] * 5]
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize("color", range(5))
@pytest.mark.parametrize("giver", range(3))
@pytest.mark.parametrize("known", (False, True), ids=("rank-only", "known-color"))
def test_giver_one_knowledge_controls_two_save(color, giver, known):
    """Require giver certainty before removing the independently valid R2 Save.

    Args:
        color: Every original color of the independently tested One and Two.
        giver: Every original physical giver seat in actual clockwise order.
        known: Original known-color control versus the rank-only One control.
    """
    # Source clue_knowledge_boundaries60 keeps all thirty original controls.
    # Seeing the actual One never teaches its holder the absent color clue.
    scenario = _giver_one_boundary(color, giver, known)
    target, two_bit = (giver + 1) % 3, 1 << (5 * color + 1)
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 21)
    assert diagnostic.focus_card_ids.tolist() == [[target * 5]]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
    two = action_diagnostics.ACTION_FACT_NAMES.index("two_save_meaning")
    # Certainty removes only this color's Save identity. The four others still
    # supply a named Two Save, so that category stays present in both controls.
    assert diagnostic.facts[..., two].tolist() == [True]
    assert bool(int(diagnostic.meaning_identities[0, 3]) & two_bit) is not known

    # Real selected advancement retains the same source distinction for every
    # observer, rather than merely displaying a correct incoming clue label.
    selected = scenario.advance(21)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    for observer in range(3):
        saved = int(scenario.state.ready.role_masks[0, observer, target, 0, 4])
        assert bool(saved & two_bit) is not known
        if known:
            played = int(scenario.state.ready.role_masks[0, observer, target, 0, 0])
            assert played & two_bit


@pytest.mark.jax
def test_possible_connector_in_givers_hand_does_not_establish_follow():
    """Reject the original off-Chop R2 when the giver knows only R1 or B1."""
    # Source conditional_established_plays70 supplied this exact deal and its
    # ambiguous One. Real color exclusions and the accepted final Rank1 now
    # establish that premise while leaving Bob's original Y3 Chop untouched.
    scenario = scenario_support.Scenario(
        3, {0: (20, 8, 13, 18, 23), 1: (7, 1, 12, 17, 22),
            2: (4, 9, 14, 19, 24)})
    for turn, action in enumerate((29, 16, 12, 29, 18, 20)):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
        assert int(scenario.authority.info_tokens.sum()) == 7 - turn
        if turn == 5:
            assert setup.follows.tolist() == [True]
            assert setup.violations.tolist() == [False]
    ones = (1 << 0) | (1 << 20)
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0] * 5]
    assert scenario.state.hand_card_ids[0, 0, 0].item() == 0
    assert int(scenario.state.literal_masks[0, 0]) == ones
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == ones
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 0]) == ones
    assert not int(scenario.state.ready.required_masks[0, 0, 0]) & 1
    assert scenario.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert scenario.state.literal_positive[0, 5:7].tolist() == [False, False]
    assert scenario.evaluate((5,)).follows.tolist() == [[True]]

    # A playable One still need not be Red1. Both the source's actual Rank2
    # request and its Red counterpart must reject the unsupported off-Chop R2;
    # no independent named Save can conceal the missing giver guarantee.
    for action in (21, 10):
        verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, action)
        assert diagnostic.focus_card_ids.tolist() == [[6]]
        assert diagnostic.meaning_identities.tolist() == [[0] * 5]
        for name in ("play_meaning", "direct_route"):
            index = action_diagnostics.ACTION_FACT_NAMES.index(name)
            assert diagnostic.facts[..., index].tolist() == [False]
        assert verdict.follows.tolist() == [False]
        assert verdict.violations.tolist() == [True]
        assert verdict.capacity_overflow.tolist() == [False]
        assert verdict.unresolved.tolist() == [False]
