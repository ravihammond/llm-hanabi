"""Honor a safe old Prompt without allowing rejected routes to narrow a focus."""

import pytest

from rl.conventions.h_group import action_diagnostics
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support


@pytest.mark.jax
@pytest.mark.parametrize("color", (0, 2), ids=("red", "green"))
@pytest.mark.parametrize("case", ("prompt", "unclued", "unsafe"))
def test_new_color_focus_honors_only_a_safe_original_prompt(color, case):
    """Keep the promised connector while preserving lower unpromised readings.

    Args:
        color: Color rotation proving the rule is independent of Yellow or seed.
        case: Whether the older connector is clued, unmarked or behind a misplay.
    """
    # Bob's old One receives literal color information through a rejected clue.
    # The unsafe control also marks a Five ahead of that One in Prompt order.
    hands = {0: (6, 11, 16, 21, 7), 1: (6, 0, 12, 17, 2),
             2: (1, 9, 13, 18, 22)}
    if case == "unsafe":
        hands[1] = (6, 0, 12, 4, 2)
    hands = {seat: tuple((card + 5 * color) % 25 for card in cards)
             for seat, cards in hands.items()}
    draw = 0 if case == "unsafe" else 1
    game = scenario_support.Scenario(3, hands, draws=((draw + 5 * color) % 25,))
    first = 15 + (4 + color) % 5 if case == "unclued" else 10 + color
    for action in (first, 4, 22):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]

    # A newly drawn Two connects through the older One only when that old
    # card was clued and every preceding Prompt attempt can safely be played.
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 10 + color)
    columns = action_diagnostics.ACTION_FACT_NAMES
    assert diagnostic.facts[0, columns.index("prompt_route")].item() == (case == "prompt")
    assert diagnostic.facts[0, columns.index("direct_route")].item() == (case == "unsafe")
    if case == "prompt":
        assert preview.follows.tolist() == [True]
        assert diagnostic.meaning_identities[0, 1].item() == 1 << (5 * color + 1)
        assert diagnostic.meaning_identities[0, 0].item() == 0
    elif case == "unsafe":
        assert diagnostic.meaning_identities[0, 0].item() == 1 << (5 * color)
        assert diagnostic.meaning_identities[0, 1].item() == 0

    # Actual learning must agree with the preview, without moving a Prompt
    # onto the fresh focus or granting one to an unmarked older card.
    selected = game.advance(10 + color)
    assert selected.follows.tolist() == preview.follows.tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    if case == "prompt":
        assert game.state.hand_card_ids[0, 1, 1].item() == 6
        assert game.state.ready.role_masks[0, :, 1, 1, 1].tolist() == [1 << (5 * color)] * 3
        assert game.state.ready.role_masks[0, :, 1, 4, 0].tolist() == [1 << (5 * color + 1)] * 3
