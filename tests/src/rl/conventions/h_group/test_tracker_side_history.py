"""Keep an earlier side interpretation when another clue reserves its identity."""

import pytest

from tests.src.rl.conventions.h_group.scenario_support import Scenario
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
)


def _advance(game, history, actions):
    """Keep actual public transitions and require complete returned calculations.

    Args:
        game: Arranged authority and its genuinely returned tracker state.
        history: Original actions already completed in chronological order.
        actions: Legal public moves to append to the scenario.
    """
    # The authority supplies every revealed card and replacement draw.
    for action in actions:
        update = game.advance(action)
        history.append(action)
        assert update.unresolved.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]


def _bob_cards(game, history):
    """Read Bob's original cards from the canonical boundary snapshot.

    Args:
        game: Scenario at the completed public boundary.
        history: Every actual move preceding that boundary.

    Returns:
        Canonical snapshot and Bob's card records keyed by their stable IDs.
    """
    # Re-clues and departures can change positions without changing originals.
    snapshot = inspect_scenario_report(game, history, catalogue_for(5)).snapshot
    bob = next(hand for hand in snapshot["hands"] if hand["seat"] == 1)
    return snapshot, {card["card_id"]: card for card in bob["cards"]}


@pytest.mark.jax
def test_later_clue_preserves_independent_side_history_and_current_roles():
    """Keep an old side's beliefs and Bob's own Prompt reading of the next clue."""
    game = Scenario(5, {
        0: (5, 6, 11, 21), 1: (0, 3, 18, 13), 2: (7, 12, 22, 15),
        3: (2, 9, 14, 0), 4: (4, 23, 17, 10),
    }, draws=(1, 16, 6, 11))
    history = []

    # Alice clues Bob's original R1 and R4. Discarding the R1 releases its
    # reservation, while the independently clued R4 keeps its original belief.
    _advance(game, history, (8, 0))
    _, before = _bob_cards(game, history)
    assert before[5]["physical_identity"] == "R4"
    assert "R1" in before[5]["grounded"]
    assert "R1" in before[5]["meanings"]["good_touch"]
    assert before[20]["physical_identity"] == "R2"
    assert before[20]["literal_clued"] is False

    # Donald reads Cathy's Red clue as a finesse through his hidden original
    # R1. Its shared reservation cannot erase the side's earlier interpretation.
    _advance(game, history, (23,))
    snapshot, reclued = _bob_cards(game, history)
    assert snapshot["observer_seat"] == 3
    assert reclued[20]["meanings"]["play"] == ["R1", "R2"]
    assert reclued[5]["meanings"] == before[5]["meanings"]
    assert reclued[5]["grounded"] == before[5]["grounded"]

    # Bob cannot see his R4. Its independent earlier clue lets him read the
    # new clue as a Prompt of that old side, so his new focus is delayed R2.
    # Donald postpones while Emily and Alice play unrelated Ones.
    _advance(game, history, (0, 7, 4))
    snapshot, after = _bob_cards(game, history)
    assert snapshot["observer_seat"] == 1
    assert after[20]["meanings"]["play"] == ["R2"]
    assert after[20]["ready"]["play"] == []
    assert after[20]["literal_clued"] is True

    # Current named duties remain authoritative even when another interpretation
    # accounts for R1. Literal knowledge still leaves the real R4 possible.
    side = after[5]
    assert side["grounded"] == ["R1", "R2", "R3", "R4"]
    assert side["meanings"]["good_touch"] == ["R1"]
    assert side["meanings"]["play"] == []
    assert side["meanings"]["prompt"] == ["R1"]
    assert side["ready"]["prompt"] == ["R1"]
    assert side["meanings"]["finesse"] == []
