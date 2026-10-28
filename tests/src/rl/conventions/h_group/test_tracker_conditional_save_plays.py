# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve Save uncertainty when an ordinary connector's colour is unknown."""

import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    runtime_for,
)


def _advance_complete(runtime, actions):
    """Apply real public moves without assuming filler actions follow conventions.

    Args:
        runtime: Seeded public runtime carrying its actual returned tracker state.
        actions: Physically legal actions for the naturally acting players.
    """
    # Public clues and departures establish the premise; no inferred masks are
    # installed, and an incomplete update cannot masquerade as a missing Save.
    for action in actions:
        runtime.advance(action)
        assert_runtime_complete(runtime)


def _original_card(snapshot, original):
    """Find one original card without relying on its current hand position.

    Args:
        snapshot: Complete canonical facts at the current decision boundary.
        original: Stable ID of the card whose meanings are being checked.

    Returns:
        The original card's current canonical record.
    """
    # Discards can move slots, but cannot transfer an old interpretation to a
    # replacement card. Follow the original through the public snapshot.
    matches = [card for hand in snapshot["hands"] for card in hand["cards"]
               if card["card_id"] == original]
    assert len(matches) == 1
    return matches[0]


@pytest.mark.jax
def test_seed_zero_two_keeps_save_beside_a_colour_conditional_ordinary_play():
    """Keep Bob's Two saved when his playable One might have another colour."""
    # Alice clues Bob's Ones, then Bob plays G1. His remaining One is playable
    # without knowing its colour, exactly the ambiguity in Two Save Question 2.
    runtime = runtime_for(5)
    runtime.reset(0)
    _advance_complete(runtime, (28, 7))
    before = runtime.snapshot()
    assert before["boundary"] == 2
    assert before["observer_seat"] == 2
    one = _original_card(before, 6)
    assert one["literal_clues"] == {"colors": [], "ranks": [1]}
    assert len(one["meanings"]["good_touch"]) > 1

    # Cathy's Two can protect a different colour from Bob's One. Retaining a
    # possible ordinary connection therefore cannot erase the same Save word.
    clue = before["actions"][44]
    assert clue["legal"] is True
    assert clue["follows"] is True
    assert clue["violations"] is False
    assert clue["meaning_identities"] == {
        "immediate_play": ["G2"],
        "delayed_play": ["R2", "Y2", "W2", "B2"],
        "two_save": ["R2", "Y2", "W2"],
    }
    assert clue["two_save_meaning"] is True
    assert clue["direct_route"] is True
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False
    assert runtime.advance(44) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)

    # Donald clues Alice, then Emily and Alice discard. Bob receives no new
    # information about his One, so his Y2 possibility must remain saved.
    _advance_complete(runtime, (33, 0, 0))
    after = runtime.snapshot()
    assert after["boundary"] == 6
    assert after["observer_seat"] == 1
    one = _original_card(after, 6)
    assert one["literal_clues"] == {"colors": [], "ranks": [1]}
    assert len(one["meanings"]["good_touch"]) > 1
    focus = _original_card(after, 4)
    assert focus["physical_identity"] == "Y2"
    assert "Y2" in focus["meanings"]["two_save"]
    assert "Y2" in focus["meanings"]["play"]
    assert "Y2" not in focus["ready"]["play"]
    assert focus["meanings"]["prompt"] == []
    assert focus["meanings"]["finesse"] == []


@pytest.mark.jax
def test_visible_recipient_one_does_not_remove_the_receivers_save_alternative():
    """Keep Bob's B2 Save even when Donald sees Bob's actual Blue One."""
    # The Yellow clue removes a duplicate One possibility, but does not tell
    # Bob the colour of his own One. Donald's sight of B1 cannot fill it in.
    runtime = runtime_for(5)
    runtime.reset(0)
    _advance_complete(runtime, (28, 7, 9))
    snapshot = runtime.snapshot()
    one = _original_card(snapshot, 6)
    assert one["physical_identity"] == "B1"
    assert one["meanings"]["good_touch"] == ["R1", "W1", "B1"]
    clue = snapshot["actions"][39]
    assert clue["meaning_identities"] == {
        "immediate_play": ["G2"],
        "delayed_play": ["R2", "Y2", "W2", "B2"],
        "two_save": ["R2", "B2"],
    }
    assert clue["two_save_meaning"] is True
    assert clue["direct_route"] is True
    assert clue["prompt_route"] is False
    assert clue["finesse_route"] is False
    assert clue["follows"] is False
    assert clue["violations"] is True
