"""Keep possible receiver readings distinct from established response prefixes."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
)


@pytest.mark.jax
@pytest.mark.parametrize("discarded, plays, saves", (
    (3, ["R2", "R3", "R4"], ["R4"]),
    (4, ["R2", "R3", "R4"], []),
), ids=("compatible-save", "required-higher-play"))
def test_observed_higher_play_qualifies_only_required_hidden_prefixes(
        discarded, plays, saves):
    """Let a Save veto duties without deleting a possible receiver Play reading.

    Args:
        discarded: Publicly discarded R4 or R5 before the tested clue.
        plays: Independently expected receiver Play possibilities.
        saves: Independently expected Critical Save possibilities.
    """
    # Bob's first Red clue provides literal information through a violation.
    # After Cathy's actual R1 play, his hidden R2/R3 can explain her R4 clue.
    game = scenario_support.Scenario(3, {
        0: (6, 11, 16, 21, 7),
        1: (6, 2, 12, 1, discarded),
        2: (3, 8, 13, 18, 0),
    }, draws=(22, 23))
    actions = (10, 4, 9, 15)
    for action in actions:
        update = game.advance(action)
        assert update.unresolved.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]
    assert update.follows.tolist() == [True]
    assert update.violations.tolist() == [False]

    # R3 shares the original first Prompt window of the actual R4 route.
    # A compatible stage-free R4 Save prevents treating that window as required,
    # while Bob still models Cathy's possible R3 interpretation of her card.
    report = inspect_scenario_report(game, actions, catalogue_for(3))
    assert report.snapshot["observer_seat"] == 1
    cathy = next(hand for hand in report.snapshot["hands"] if hand["seat"] == 2)
    focus = cathy["cards"][0]
    assert focus["card_id"] == 10
    assert focus["meanings"]["play"] == plays
    assert focus["meanings"]["critical_save"] == saves
    if saves:
        assert not bool(game.state.ready.role_masks[0, 1, 1, :, 1:3].any())
