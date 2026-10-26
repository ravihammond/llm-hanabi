"""Keep an owner's useful interpretation separate from a connector guarantee."""

import pytest

from tests.src.rl.conventions.h_group import scenario_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
)


@pytest.mark.jax
def test_a_useful_side_belief_cannot_certify_the_givers_hidden_connector():
    """Reject a Blue5 connection built from Bob's mistaken Blue3 side belief."""
    # Real plays and a discard make Bob's Blue4 critical. The necessary blue
    # Save also touches his Blue1, whose owner can still imagine a useful Blue3.
    game = scenario_support.Scenario(
        2, {0: (20, 21, 21, 23, 24), 1: (23, 20, 1, 6, 11)},
        draws=(16, 7, 0, 12))
    actions = (5, 13, 2, 13, 14, 2, 5)
    for action in actions:
        update = game.advance(action)
        assert update.unresolved.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]

    # Blue2 is now played. Bob may regard his side as Blue3, but he cannot
    # guarantee that hidden card supplies Blue3 for a clue to Alice's Blue5.
    report = inspect_scenario_report(game, actions, catalogue_for(2))
    bob = next(hand for hand in report.snapshot["hands"] if hand["seat"] == 1)
    assert bob["cards"][1]["meanings"]["good_touch"] == ["B3"]
    assert bob["cards"][1]["note_identities"] == ["B3"]
    clue = next(action for action in report.snapshot["actions"]
                if action["action_id"] == 19)
    assert "B5" not in clue.get("meaning_identities", {}).get("delayed_play", [])
