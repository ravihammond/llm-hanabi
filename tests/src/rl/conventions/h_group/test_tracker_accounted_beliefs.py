"""Keep useful-copy beliefs independent when deciding what can be discarded."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
    runtime_for,
)


def _yellow_side_game(played_four):
    """Create two Yellow side beliefs through real clues and predecessor plays.

    Args:
        played_four: Whether Cathy plays the saved Y4 before inspection.

    Returns:
        The public scenario and completed actions with Cathy acting next.
    """
    # Bob plays the Yellow predecessors while Alice discards the spare Y4.
    # Her critical Yellow Save touches Cathy's Y1 and unique Y5. Playing the
    # saved Y4 in the second branch leaves Y5 as the only useful Yellow identity.
    game = scenario_support.Scenario(
        3, {0: (8, 0, 10, 15, 20), 1: (5, 6, 7, 1, 16),
            2: (8, 5, 9, 2, 17)})
    history = (20, 5, 10, 0, 5, 10, 16, 5)
    if played_four:
        history += (5, 21, 25)
    for action in history:
        selected = game.advance(action)
        assert selected.unresolved.tolist() == [False]
        assert selected.capacity_overflow.tolist() == [False]
    return game, history


@pytest.mark.jax
@pytest.mark.parametrize("played_four", (False, True), ids=("ambiguous", "same-five"))
def test_two_useful_side_beliefs_cannot_make_each_other_discardable(played_four):
    """Keep both useful sides when neither identifies a separate useful copy.

    Args:
        played_four: Inspect mixed Y4/Y5 beliefs or their remaining Y5 belief.
    """
    game, history = _yellow_side_game(played_four)

    # Cathy's two sides have the same useful interpretation. Neither belief
    # identifies which physical card is Y5 or makes the other safe to discard.
    snapshot = inspect_scenario_report(game, history, catalogue_for(3)).snapshot
    cathy = next(hand for hand in snapshot["hands"] if hand["seat"] == 2)
    assert snapshot["observer_seat"] == 2
    slots = (0, 1) if played_four else (1, 2)
    expected = ["Y5"] if played_four else ["Y4", "Y5"]
    for slot in slots:
        card = cathy["cards"][slot]
        assert card["meanings"]["good_touch"] == expected
        assert "Y5" in card["grounded"]
        assert "Y5" not in card["meanings"]["duplicated"]
        assert not card["known_trash"]
        assert not card.get("unresolved_evidence")
        discard = next(row for row in snapshot["actions"] if row["action_id"] == slot)
        assert not discard["known_trash"]
        assert not discard["follows"]
        assert discard["violations"]

    # Playing the predecessor changes usefulness without identifying either side.
    assert snapshot["board"]["fireworks"]["Y"] == (4 if played_four else 3)


@pytest.mark.jax
def test_literal_correction_releases_the_other_side_belief():
    """Recognize the corrected Y1 as expendable while preserving useful Y5."""
    game, history = _yellow_side_game(True)

    # Cathy passes with Ones to Alice. Alice's Ones then identifies Cathy's
    # first side as Y1, while the negative information preserves her other side.
    for action in (20, 25, 25):
        selected = game.advance(action)
        history += (action,)
        assert selected.unresolved.tolist() == [False]
    snapshot = inspect_scenario_report(game, history, catalogue_for(3)).snapshot
    cathy = next(hand for hand in snapshot["hands"] if hand["seat"] == 2)
    corrected, useful = cathy["cards"][:2]
    assert corrected["grounded"] == ["Y1"]
    assert corrected["meanings"]["good_touch"] == []
    assert corrected["known_trash"]
    assert useful["meanings"]["good_touch"] == ["Y5"]
    assert not useful["known_trash"]
    assert not useful.get("unresolved_evidence")

    # Only the surviving useful belief justifies the actual Yellow Five play.
    play = next(row for row in snapshot["actions"] if row["action_id"] == 6)
    assert play["follows"] and not play["violations"]
    assert game.advance(6).follows.tolist() == [True]
    history += (6,)
    after = inspect_scenario_report(game, history, catalogue_for(3)).snapshot
    assert after["board"]["fireworks"]["Y"] == 5


@pytest.mark.jax
def test_useful_belief_does_not_make_untouched_cards_discardable():
    """Keep an unclued card's possible W5 beside an older useful W5 belief."""
    # The original public history leaves Alice's clued W2 interpreted as W5.
    # Her three other cards were never touched and retain that physical option.
    runtime = runtime_for(5)
    runtime.reset(4)
    history = (
        39, 20, 7, 7, 9, 12, 8, 11, 6, 29, 7, 7, 7, 39, 5, 6,
        7, 0, 47, 0, 26, 7, 5, 0, 4, 0, 26, 1, 35, 46, 4, 0,
        34, 4, 7, 6, 5, 1, 19, 2, 17, 7, 5, 4, 37, 5, 5, 4,
    )
    for action in history:
        runtime.advance(action)
    snapshot = runtime.snapshot()
    alice = next(hand for hand in snapshot["hands"] if hand["seat"] == 0)
    source = alice["cards"][0]
    assert source["physical_identity"] == "W2"
    assert source["grounded"] == ["W2", "W5"]
    assert source["meanings"]["good_touch"] == ["W5"]

    # A positive clue can invite Good Touch reasoning about its recipient.
    # The older belief alone cannot discard unrelated, never-clued cards.
    for card in alice["cards"][1:]:
        assert not card["literal_clued"]
        assert "W5" in card["grounded"]
        assert "W5" not in card["meanings"]["duplicated"]
        assert not card["known_trash"]
        assert not card.get("unresolved_evidence")
