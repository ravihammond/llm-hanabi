"""Keep rejected receiver connections usable without inventing obligations."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
)


@pytest.mark.jax
def test_unsupported_false_finesse_keeps_complete_decisions_without_a_duty():
    """Let Bob continue from ordinary knowledge after an unsupported Finesse."""
    # Alice sees that Bob's newest B1 cannot supply R1 for Cathy's R2. Bob
    # cannot see that mismatch. An unsupported connection still cannot create
    # a response obligation or make his independently grounded hand unusable.
    game = scenario_support.Scenario(
        3, {0: (3, 8, 13, 18, 23),
            1: (2, 7, 12, 17, 20),
            2: (1, 6, 11, 16, 21)})
    update = game.advance(15)
    assert update.violations.tolist() == [True]
    assert game.state.unresolved.tolist() == [False]
    report = inspect_scenario_report(game, [15], catalogue_for(3))
    snapshot = report.snapshot
    bob = next(hand for hand in snapshot["hands"] if hand["seat"] == 1)
    card = bob["cards"][4]
    assert card["physical_identity"] == "B1"
    assert card["meanings"]["finesse"] == []
    assert card["ready"]["finesse"] == []
    assert not card.get("unresolved_evidence")
    assert not snapshot.get("unresolved_evidence")
    assert snapshot["required_finesse_cards"] == []

    # Bob's independent clues use their ordinary rules. There is no speculative
    # Finesse priority to make either an action or its explanation incomplete.
    twos = next(row for row in snapshot["actions"] if row["action_id"] == 21)
    assert twos["legal"] and twos["follows"]
    assert not twos.get("unresolved", False)
    assert not bool(game.state.ready.useful_copy_guaranteed[0, 1, 1, 4])

    # A genuinely bad clue remains a complete violation rather than becoming
    # acceptable merely because the earlier connection was discarded.
    red = next(row for row in snapshot["actions"] if row["action_id"] == 10)
    assert red["violations"] and not red.get("unresolved", False)
    assert not red.get("unresolved_evidence")
