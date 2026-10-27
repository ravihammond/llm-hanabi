"""Keep unsupported receiver connections uncertain without corrupting facts."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
)


@pytest.mark.jax
def test_unsupported_false_finesse_reports_uncertainty_without_a_duty():
    """Retain Bob's possible response without certifying his visible wrong card."""
    # Alice sees that Bob's newest B1 cannot supply R1 for Cathy's R2. Bob
    # cannot see that mismatch, so the bounded model must not certify no duty.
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
    assert "meanings.finesse" in card.get("unresolved_evidence", ())
    assert "grounded" not in card.get("unresolved_evidence", ())
    assert "required_finesse_cards" in snapshot.get("unresolved_evidence", ())

    # Missing connection geometry does not establish that an unrelated clue
    # respects the possible response priority. Literal information still works.
    twos = next(row for row in snapshot["actions"] if row["action_id"] == 21)
    assert twos["legal"] and not twos["follows"]
    assert twos.get("unresolved") is True
    assert not bool(game.state.ready.useful_copy_guaranteed[0, 1, 1, 4])

    # A separate definite violation does not settle the unknown response reason.
    # The verdict can be complete while its individual explanation stays partial.
    red = next(row for row in snapshot["actions"] if row["action_id"] == 10)
    assert red["violations"] and not red.get("unresolved", False)
    assert red.get("unresolved_evidence")
