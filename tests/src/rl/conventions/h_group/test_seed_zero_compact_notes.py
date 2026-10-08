"""Keep diagnostic possibilities out of untouched cards' live notes."""

import pytest

from hanabi_live.profiler_notes import format_card_note
from rl.hsm_profiler.configuration import parse_args
from rl.hsm_profiler.runtime import BoundaryRuntime


@pytest.mark.jax
def test_rank_one_clue_and_green_play_do_not_label_untouched_cards():
    """Reproduce seed zero while preserving diagnostics and Bob's clued note."""
    runtime = BoundaryRuntime(parse_args([
        "--inspect-boundary", "--num-players", "5", "--seed", "0",
    ]), measure=False)
    for action in (28, 7):
        assert runtime.advance(action) == {"follows": True, "violations": False}
    snapshot = runtime.snapshot()

    for seat in (0, 2, 3, 4):
        for card in snapshot["hands"][seat]["cards"]:
            assert card["meanings"]["duplicated"] == ["B1"]
            assert not card["literal_clued"]
            assert card["note_identities"] == []
            assert format_card_note(card) == ""

    bob = snapshot["hands"][1]["cards"]
    # Negative information from the one clue does not count as a positive touch.
    for slot in (0, 1):
        assert not bob[slot]["literal_clued"]
        assert "B1" not in bob[slot]["grounded"]
        assert bob[slot]["note_identities"] == []
    assert bob[2]["literal_clued"]
    assert bob[2]["note_identities"] == ["R1", "Y1", "W1", "B1"]
    assert format_card_note(bob[2]) == "r1,y1,p1,b1"
    # The new B5 has a possible dead G1, but no established useless identity.
    assert bob[3]["physical_identity"] == "B5"
    assert bob[3]["meanings"]["trash"] == ["G1"]
    assert not bob[3]["known_trash"]
    assert bob[3]["note_identities"] == []
    assert format_card_note(bob[3]) == ""
