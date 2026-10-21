"""Retain concrete local Good Touch counterexamples through genuine histories."""

import numpy as np
import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    runtime_for,
)


@pytest.mark.jax
def test_public_trash_focus_cannot_excuse_an_unknown_trash_side():
    """Reject new bad side information when the original focus is already dead."""
    # Keep its actual public
    # history, original cards and every adjacent selected-action permission.
    # Only action IDs enter the tracker; no captured notes supply its evidence.
    runtime = runtime_for(5)
    runtime.reset(1)
    history = (28, 4, 21, 45, 7, 6, 5, 33, 40, 6, 41)
    for action in history:
        assert runtime.advance(action) == {"follows": True, "violations": False}
        assert runtime.state.unresolved.tolist() == [False]
        assert runtime.state.capacity_overflow.tolist() == [False]
    snapshot = runtime.snapshot()
    cathy = next(hand for hand in snapshot["hands"] if hand["seat"] == 2)
    focus, side = cathy["cards"][:2]
    clue = next(action for action in snapshot["actions"] if action["action_id"] == 28)

    # This fixture shares this exact history: Donald's new rank-four clue cannot
    # erase Bob's independently useful original Yellow1 while Yellow is empty.
    bob = snapshot["hands"][1]["cards"][1]
    assert bob["card_id"] == 7
    assert bob["meanings"]["good_touch"] == ["Y1"]
    assert bob["known_trash"] is False
    play = next(row for row in snapshot["actions"] if row["action_id"] == 5)
    assert play["follows"] is True

    # Bob sees dead W1 at the focus and dead R1 beside it. Cathy has not
    # independently learned that the original side card is expendable, so a
    # hypothetical useful interpretation cannot erase that new bad touch.
    assert snapshot["board"]["fireworks"] == {"R": 1, "Y": 0, "G": 1, "W": 2, "B": 1}
    assert (focus["card_id"], focus["physical_identity"]) == (8, "W1")
    assert (side["card_id"], side["physical_identity"]) == (9, "R1")
    assert not side["literal_clued"]
    assert not side["known_trash"]
    assert clue["focus_bad_touch"]
    assert not clue["follows"] and clue["violations"]
    assert {"card_id": 9, "seat": 2, "hand_slot": 1} in clue["side_bad_touch_cards"]


def _assert_preserved_white_clue_meanings(before, after):
    """Check the new white meanings without discarding earlier touch evidence.

    Args:
        before: Tracker immediately before Bob's white clue.
        after: Tracker returned by that real selected clue.
    """
    # The new clue keeps W4 as its focus while declining the false side promise.
    group = int(before.clues.count[0])
    white_four = 1 << 18
    white_trash = 7 << 15
    assert after.clues.focus_masks[0, :, group].tolist() == [white_four] * 5
    assert after.clues.touch_masks[0, :, group, 1].tolist() == [0] * 5
    assert after.clues.touch_strength[0, :, group, 1].tolist() == [0] * 5
    assert not bool(after.clues.touch_dependencies[0, :, group, 1].any())
    assert not bool(after.ready.good_touch_masks[0, :, 0, 1].any())
    assert after.ready.role_masks[0, :, 0, 2, 0].tolist() == [white_four] * 5

    # Trash remains an independent identity category in Donald's Alice frame.
    grounded = int(after.ready.grounded_masks[0, 3, 0, 1])
    assert grounded & white_trash == white_trash
    assert int(after.ready.support_masks[0, 3, 0, 1]) & (1 << 16)

    # A new side interpretation cannot rewrite any previously accepted touch.
    for name in ("touch_masks", "touch_strength", "touch_dependencies"):
        np.testing.assert_array_equal(
            getattr(after.clues, name)[0, :, :group],
            getattr(before.clues, name)[0, :, :group],
        )


@pytest.mark.jax
def test_white_side_trash_preserves_all_observers_after_hidden_five():
    """Keep a visible trash side from becoming Donald's useful white promise."""
    # Replay the reported game through public operations, without saved answers.
    runtime = runtime_for(5)
    runtime.reset(4)
    advance_following(runtime, (
        39, 20, 7, 7, 9, 12, 8, 11, 6, 29, 7, 7, 7,
        39, 5, 6, 7, 0, 47, 0, 26, 7, 5, 0, 4, 0,
    ))
    before = runtime.state
    preview = next(row for row in runtime.snapshot()["actions"]
                   if row["action_id"] == 26)
    assert preview["follows"] and not preview["violations"]

    # Bob's accepted clue must leave every observer's next boundary complete.
    advance_following(runtime, (26,))
    _assert_preserved_white_clue_meanings(before, runtime.state)
    snapshot = runtime.snapshot()
    assert "unresolved_evidence" not in snapshot
    assert all(not row.get("unresolved") for row in snapshot["actions"])
    assert all("unresolved_evidence" not in row for row in snapshot["actions"])

    # The ordinary report still names trash and the independent focused Play.
    alice = next(hand for hand in snapshot["hands"] if hand["seat"] == 0)
    side, focus = alice["cards"][1:3]
    assert side["meanings"]["trash"] == ["W1", "W2", "W3"]
    assert side["meanings"]["good_touch"] == []
    assert focus["meanings"]["play"] == ["W4"]
    assert all("unresolved_evidence" not in card
               for hand in snapshot["hands"] for card in hand["cards"])
