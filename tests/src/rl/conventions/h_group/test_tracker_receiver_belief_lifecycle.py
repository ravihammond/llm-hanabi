"""Reclassify original receiver beliefs without passing them to replacement cards."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
)


def _advance(game, history, action):
    """Keep one genuine public move and verify its calculation completes.

    Args:
        game: Scenario carrying only actual returned tracker state.
        history: Public actions already completed by this scenario.
        action: Actual legal action to apply next.

    Returns:
        The selected update with its frozen pre-action convention verdict.
    """
    # Every clue, reveal and draw comes from the same public transition path.
    update = game.advance(action)
    history.append(action)
    assert update.unresolved.tolist() == [False]
    assert update.capacity_overflow.tolist() == [False]
    return update


def _bob_card(game, history, slot):
    """Read Bob's original or replacement through the canonical snapshot.

    Args:
        game: Scenario after the supplied public history.
        history: Actual completed actions in their original order.
        slot: Current position in Bob's hand.

    Returns:
        The canonical card record for Bob's requested slot.
    """
    # Inspector turns advance naturally; no observer coordinate is substituted.
    report = inspect_scenario_report(game, history, catalogue_for(3))
    bob = next(hand for hand in report.snapshot["hands"] if hand["seat"] == 1)
    return bob["cards"][slot]


@pytest.mark.jax
@pytest.mark.parametrize("supplier_action", (0, 5), ids=("discard", "successful-play"))
def test_original_belief_survives_duplication_until_its_own_card_leaves(supplier_action):
    """Restore R1 after a discard or retire it as Trash after a successful play.

    Args:
        supplier_action: Alice discards or successfully plays her independent R1.
    """
    # Real color and rank clues identify both copies. Bob's first accepted
    # touch supplies his original interpretation before Alice becomes a donor.
    game = scenario_support.Scenario(
        3, {0: (0, 6, 11, 16, 21), 1: (0, 7, 12, 17, 22),
            2: (5, 8, 13, 18, 23)}, draws=(24,))
    history = []
    for action in (10, 15, 20, 20, 25):
        _advance(game, history, action)
    before = _bob_card(game, history, 0)
    assert before["card_id"] == 5
    assert before["meanings"]["duplicated"] == ["R1"]
    assert before["meanings"]["good_touch"] == []
    assert before["note_identities"] == ["R1"]

    # Cathy's clue passes the turn to Alice. Removing her copy changes Bob's
    # current usefulness while preserving his original card and interpretation.
    for action in (20, supplier_action):
        _advance(game, history, action)
    current = _bob_card(game, history, 0)
    assert current["card_id"] == 5
    assert current["meanings"]["duplicated"] == []
    assert current["meanings"]["good_touch"] == (["R1"] if supplier_action == 0 else [])
    assert current["meanings"]["trash"] == (["R1"] if supplier_action == 5 else [])
    assert current["known_trash"] is (supplier_action == 5)
    assert current["note_identities"] == ["R1"]

    # Bob safely plays the restored R1 or discards its Trash copy. The real
    # replacement may have Trash possibilities, but inherits no accepted meaning.
    departed = _advance(game, history, 5 if supplier_action == 0 else 0)
    assert departed.follows.tolist() == [True]
    assert departed.violations.tolist() == [False]
    replacement = _bob_card(game, history, 4)
    assert replacement["card_id"] == 16
    assert replacement["literal_clued"] is False
    assert replacement["note_identities"] == []
    for meaning in ("good_touch", "play", "prompt", "finesse",
                    "five_save", "two_save", "critical_save"):
        assert replacement["meanings"][meaning] == []
