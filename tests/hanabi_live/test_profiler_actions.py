"""Completed catalogue projection preserves native boundary coordinates."""

import pytest

from hanabi_live.action_codec import ActionCodec, describe_action
from hanabi_live.profiler_actions import project_action_snapshot


def test_canonical_catalogue_hides_illegal_actions_and_noop() -> None:
    """Publish legal verdicts from the canonical snapshot at its own boundary."""
    # Freeze the cards before the next action can move their native coordinates.
    hands = tuple(tuple(hand) for hand in ActionCodec(5).hands)
    report = {
        "acting_seat": 1,
        "snapshot": {
            "boundary": 2,
            "observer_seat": 1,
            "actions": [
                {"action_id": 5, "legal": True, "follows": True, "violations": False},
                {"action_id": 0, "legal": False, "follows": False, "violations": False},
                {
                    "action_id": 48,
                    "legal": False,
                    "follows": False,
                    "violations": False,
                },
            ],
        },
    }

    # The complete HSM catalogue must not expose unavailable buttons in live play.
    assert project_action_snapshot(report, hands) == {
        "boundary": 2,
        "actions": [
            {"type": 0, "target": 5, "value": 0, "follows": True, "violations": False}
        ],
    }


@pytest.mark.parametrize("deck_size, expected_newest", [(50, 20), (20, None)])
def test_completed_catalogue_uses_shifted_boundary_hands(deck_size, expected_newest):
    """Keep a frozen report's targets after later removal and draw operations.

    Args:
        deck_size: Number of cards available before the example play.
        expected_newest: Drawn card order or None when the deck is exhausted.
    """
    # Move one card, freeze the boundary, and then let live play move another.
    codec = ActionCodec(5, deck_size=deck_size)
    codec.decode(5, actor=1)
    hands = tuple(tuple(hand) for hand in codec.hands)
    codec.decode(4, actor=1)
    report = {
        "turn": 2,
        "acting_seat": 1,
        "snapshot": {
            "boundary": 2,
            "observer_seat": 1,
            "actions": [
                {"action_id": 5, "legal": True, "follows": True, "violations": False},
                {"action_id": 0, "legal": True, "follows": False, "violations": True},
                {"action_id": 12, "legal": True, "follows": False, "violations": False},
            ],
        },
    }
    assert project_action_snapshot(report, hands) == {
        "boundary": 2,
        "actions": [
            {"type": 0, "target": 6, "value": 0, "follows": True, "violations": False},
            {"type": 1, "target": 4, "value": 0, "follows": False, "violations": True},
            {"type": 2, "target": 2, "value": 3, "follows": False, "violations": False},
        ],
    }
    assert hands[1] == (4, 6, 7, expected_newest)
    if expected_newest is None:
        with pytest.raises(ValueError, match="empty hand slot"):
            describe_action(7, actor=1, hands=hands)
    else:
        assert describe_action(7, actor=1, hands=hands)["target"] == 20
