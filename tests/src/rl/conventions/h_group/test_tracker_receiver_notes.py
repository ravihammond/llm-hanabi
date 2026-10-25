"""Publish receiver interpretations through the ordinary canonical card notes."""

import pytest

from hanabi_live.profiler_notes import format_card_note

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    runtime_for,
)


WHITE_SIDE_PREFIX = (
    39, 20, 7, 7, 9, 12, 8, 11, 6, 29, 7, 7, 7,
    39, 5, 6, 7, 0, 47, 0, 26, 7, 5, 0, 4, 0, 26,
)


def _alice_cards(snapshot):
    """Find Alice's cards in the current observer's canonical snapshot.

    Args:
        snapshot: Real profiler snapshot after the original white clue.

    Returns:
        Alice's cards in their current hand order.
    """
    # Physical seats stay fixed even when the next observer changes.
    return next(hand["cards"] for hand in snapshot["hands"] if hand["seat"] == 0)


@pytest.mark.jax
def test_hidden_five_preserves_receiver_notes_through_every_adapter():
    """Let Donald model a useful W5 without creating a separate prediction."""
    # Cathy can see Donald's W5 and therefore establish Alice's side as trash.
    runtime = runtime_for(5)
    runtime.reset(4)
    advance_following(runtime, WHITE_SIDE_PREFIX)
    side = _alice_cards(runtime.snapshot())[1]
    assert side["note_identities"] == ["W1", "W2", "W3"]
    assert side["known_trash"]
    assert "predicted_note" not in side

    # An ordinary discard changes the observer, not the original white meaning.
    advance_following(runtime, (1,))
    report = runtime.inspect()
    side, focus = _alice_cards(report.snapshot)[1:3]
    assert side["meanings"]["trash"] == ["W1", "W2", "W3"]
    assert side["meanings"]["good_touch"] == ["W5"]
    assert side["note_identities"] == ["W5"]
    assert not side["known_trash"]
    assert format_card_note(side) == "p5"
    assert focus["meanings"]["play"] == focus["ready"]["play"] == ["W4"]
    assert report.snapshot == runtime.snapshot()
    for hand in report.snapshot["hands"]:
        for card in hand["cards"]:
            assert "predicted_note" not in card
            assert "observer_sees_trash" not in card

    # Terminal and live adapters read the same ordinary owner interpretation.
    row = next(row for row in report.beliefs
               if row["seat"] == 0 and row["hand_slot"] == 1)
    notes = {note["label"]: note["possibilities"] for note in row["notes"]}
    assert notes["Good Touch"] == "W5"
    assert not any("Predicted" in label or "Observer sees" in label for label in notes)

    # Donald repeats the white clue; Emily then discards. Alice's own view
    # still knows the side is trash, without inheriting Donald's hidden-hand view.
    advance_following(runtime, (16, 0))
    snapshot = runtime.snapshot()
    assert snapshot["observer_seat"] == 0
    side = _alice_cards(snapshot)[1]
    assert side["note_identities"] == ["W1", "W2", "W3"]
    assert side["known_trash"]
    assert "predicted_note" not in side


@pytest.mark.jax
def test_learning_the_hidden_five_reveals_the_original_trash_note():
    """Update Donald's modeled owner knowledge after he learns his own W5."""
    # The same white clue first admits the uncertain foreign interpretation.
    runtime = runtime_for(5)
    runtime.reset(4)
    advance_following(runtime, WHITE_SIDE_PREFIX)

    # Cathy now identifies Donald's W5 through a real clue, instead of discarding.
    advance_following(runtime, (11,))
    snapshot = runtime.snapshot()
    side, focus = _alice_cards(snapshot)[1:3]
    donald = next(hand["cards"] for hand in snapshot["hands"] if hand["seat"] == 3)
    assert donald[3]["meanings"]["play"] == ["W5"]
    assert "predicted_note" not in side
    assert "observer_sees_trash" not in side
    assert side["note_identities"] == ["W1", "W2", "W3"]
    assert side["known_trash"]
    assert format_card_note(side) == "[trash][p1,p2,p3]"
    assert focus["meanings"]["play"] == ["W4"]
