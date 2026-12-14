"""Keep seed zero's ambiguous Five outside the Prompt play exception."""

import pytest

from rl.hsm_profiler import boundary_inspection, configuration


@pytest.mark.jax
def test_seed_zero_boundary_thirty_five_remains_a_violation():
    """Reject the original Five while retaining its Play and Save meanings."""
    # Replay only the stated public actions. The real environment and tracker
    # produce the boundary; no saved convention answers enter the calculation.
    prefix = (
        28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4,
        23, 31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32,
    )
    config = configuration.ProfilerConfig(
        inspect_boundary=True, num_games=1, num_players=5, disable_hsm=False,
        seed=0, game_index=0, turn=len(prefix), preset_actions=prefix,
        json_output=None,
    )
    snapshot = boundary_inspection.inspect_boundary(config).snapshot
    assert snapshot["boundary"] == 30
    assert snapshot["observer_seat"] == 0

    # Y5 is ready, but the other supported meanings still include Saves and
    # waiting W5. One playable interpretation cannot justify this focus play.
    action = next(row for row in snapshot["actions"] if row["action_id"] == 4)
    assert action["follows"] is False
    assert action["violations"] is True
    assert action["known_playable"] is False
    assert action["rules"]["play_response"] == {"follows": False, "violations": True}
    alice = next(hand for hand in snapshot["hands"] if hand["seat"] == 0)
    card = next(card for card in alice["cards"] if card["hand_slot"] == 0)
    assert set(card["grounded"]) == {"Y5", "G5", "W5"}
    assert set(card["meanings"]["play"]) == {"Y5", "W5"}
    assert set(card["meanings"]["five_save"]) == {"G5", "W5"}
    assert card["ready"]["play"] == ["Y5"]
