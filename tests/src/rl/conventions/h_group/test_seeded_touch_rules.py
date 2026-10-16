"""Retain concrete local Good Touch counterexamples through genuine histories."""

import pytest

from tests.src.rl.hsm_profiler.profiler_generation_test_support import runtime_for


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
