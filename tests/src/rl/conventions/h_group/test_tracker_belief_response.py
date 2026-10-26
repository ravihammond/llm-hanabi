"""Preserve clue alternatives when a receiver already has an ordinary play."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
)


ACTIONS = (
    20, 6, 0, 13, 6, 23, 10, 6, 14, 3, 5,
    4, 20, 23, 25, 5, 24, 25, 5, 1, 25,
)


def _card(game, boundary, seat, slot):
    """Read one card through the genuine public boundary snapshot.

    Args:
        game: Scenario carrying actual returned tracker state.
        boundary: Number of genuine public moves already completed.
        seat: Physical owner seat.
        slot: Current hand position.

    Returns:
        The owner's canonical card facts in the current actor's perspective.
    """
    # Inspection consumes the same completed state, without substituting facts.
    report = inspect_scenario_report(game, ACTIONS[:boundary], catalogue_for(3))
    hand = next(hand for hand in report.snapshot["hands"] if hand["seat"] == seat)
    return hand["cards"][slot]


@pytest.mark.jax
def test_ordinary_side_play_does_not_select_an_unrelated_prompt_explanation():
    """Keep Cathy's W4/B4 alternatives when Alice already believes she can play."""
    # A necessary B2 Save touches Alice's B3 side. Bob then gives Cathy a
    # four clue before B2 is played, admitting B4 through Alice's B3 Prompt.
    game = scenario_support.Scenario(3, {
        0: (21, 22, 13, 1, 6),
        1: (20, 15, 16, 17, 0),
        2: (21, 24, 23, 4, 9),
    }, draws=(1, 7, 11, 2, 6, 12, 15, 0, 10, 5))
    for action in ACTIONS[:18]:
        update = game.advance(action)
        assert update.unresolved.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]

    # Alice's original side is now ordinarily playable through Good Touch.
    # That earlier evidence is independent of the later four-clue explanation.
    side = _card(game, 18, 0, 0)
    assert side["card_id"] == 1
    assert side["meanings"]["good_touch"] == ["B3"]
    assert side["meanings"]["prompt"] == ["B3"]
    assert _card(game, 18, 2, 1)["meanings"]["play"] == ["W4", "B4"]

    response = game.advance(ACTIONS[18])
    assert response.follows.tolist() == [True]
    for action in ACTIONS[19:]:
        game.advance(action)

    # Returning naturally to Alice's turn must not convert an ordinary play
    # into proof that Cathy's clue needed the Blue4 interpretation.
    focus = _card(game, 21, 2, 1)
    assert focus["card_id"] == 12
    assert focus["meanings"]["play"] == ["W4", "B4"]
