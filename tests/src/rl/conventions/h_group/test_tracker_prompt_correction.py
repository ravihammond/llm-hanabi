"""Correct an inferred Prompt after its original clue receives a blind reply."""

import pytest

from hanabi_live.profiler_notes import format_card_note
from tests.src.rl.hsm_profiler.profiler_generation_test_support import runtime_for


PREFIX = (
    43, 17, 44, 4, 4, 13, 35, 13, 22, 5, 25, 4, 5,
    6, 7, 0, 27, 0, 11, 5, 7, 5, 0, 4, 5, 6,
)


def _original_card(snapshot, seat, card_id):
    """Find the same original card after its owner's hand compacts.

    Args:
        snapshot: Canonical facts produced by the real profiler runtime.
        seat: Physical seat of the card's owner.
        card_id: Stable original card ID from the seeded deal.

    Returns:
        The original card's canonical record at this boundary.
    """
    # Follow the original through slot changes without rebuilding its beliefs.
    hand = next(hand for hand in snapshot["hands"] if hand["seat"] == seat)
    return next(card for card in hand["cards"] if card["card_id"] == card_id)


@pytest.mark.jax
def test_seed_fifteen_blind_white_two_releases_bobs_mistaken_prompt():
    """Keep Bob's G2 useful when Alice answers the White clue with her W2."""
    # The real seed and selected actions establish every clue and response.
    # Emily plays original19 W1, then Alice blindly plays original27 W2.
    runtime = runtime_for(5)
    runtime.reset(15)
    snapshots = {}
    for boundary, action in enumerate(PREFIX, start=1):
        selected = runtime.advance(action)
        assert not selected.get("unresolved", False)
        if boundary == 21:
            assert selected == {"follows": True, "violations": False}
        if boundary in (21, 26):
            snapshots[boundary] = runtime.snapshot()

    # Bob must release the assumed W2 identity as soon as Alice responds.
    # His original G2 then survives the later public plays and hand compaction.
    for boundary, slot in ((21, 2), (26, 1)):
        snapshot = snapshots[boundary]
        assert snapshot["boundary"] == boundary
        assert snapshot["observer_seat"] == 1
        bob = _original_card(snapshot, 1, 7)
        assert bob["physical_identity"] == "G2"
        assert bob["hand_slot"] == slot
        assert "G2" in bob["meanings"]["good_touch"]
        assert bob["known_trash"] is False
        assert bob["meanings"]["prompt"] == []
        assert "W2" not in bob["note_identities"]

    # Correcting the supplier preserves Emily's original White focus meaning.
    emily = _original_card(snapshots[21], 4, 21)
    assert emily["physical_identity"] == "W3"
    assert "W3" in emily["meanings"]["play"]
    assert emily["ready"]["play"] == ["W3"]

    # Once Y2 is publicly played, Bob's remaining useful Two is playable G2.
    bob = _original_card(snapshots[26], 1, 7)
    assert bob["meanings"]["good_touch"] == ["G2"]
    play = next(row for row in snapshots[26]["actions"] if row["action_id"] == 5)
    assert play["follows"] is True
    assert play["violations"] is False

    # Terminal inspection and live notes consume the same corrected snapshot.
    assert runtime.inspect().snapshot == snapshots[26]
    assert format_card_note(bob) == "g2"
