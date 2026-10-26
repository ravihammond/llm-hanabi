"""Keep discardable side-card notes honest about their remaining identities."""

import pytest

from hanabi_live.profiler_notes import format_card_note
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    advance_following,
    assert_runtime_complete,
    runtime_for,
)


def _assert_emily_notes(runtime, observer, original_cards):
    """Follow Emily's original side and focus through the canonical snapshot.

    Args:
        runtime: Genuine profiler runtime after the clue or Donald's response.
        observer: Physical seat whose current perspective is being inspected.
        original_cards: Stable IDs of Emily's side and focus before the clue.
    """
    # R2, Y2 and B2 remain possible even though every identity is expendable.
    facts = runtime.state.ready
    assert int(facts.support_masks[0, observer, 4, 2]) == 2097218
    assert int(facts.good_touch_masks[0, observer, 4, 2]) == 0
    assert not bool(facts.role_masks[0, observer, 4, 2].any())
    assert not bool(facts.ready_masks[0, observer, 4, 2].any())

    # Read the same snapshot used by capture, terminal reports and live notes.
    snapshot = runtime.snapshot()
    assert snapshot["observer_seat"] == observer
    assert "unresolved_evidence" not in snapshot
    emily = next(hand for hand in snapshot["hands"] if hand["seat"] == 4)
    side, focus = emily["cards"][2:4]
    assert [side["card_id"], focus["card_id"]] == original_cards
    assert side["grounded"] == ["R2", "Y2", "B2"]
    assert side["meanings"]["trash"] == ["R2", "B2"]
    assert side["meanings"]["duplicated"] == ["Y2"]
    assert side["meanings"]["good_touch"] == []
    assert side["known_trash"]
    assert "predicted_note" not in side

    # The focus still tells Emily to play Y2; the side's note keeps all choices.
    assert focus["meanings"]["good_touch"] == ["Y2"]
    assert focus["meanings"]["play"] == focus["ready"]["play"] == ["Y2"]
    assert focus["note_identities"] == ["Y2"]
    assert side["note_identities"] == ["R2", "Y2", "B2"]
    assert format_card_note(side) == "[trash][r2,y2,b2]"


@pytest.mark.jax
def test_rank_two_side_note_preserves_trash_and_duplicate_possibilities():
    """Preserve Emily's side uncertainty for Donald and then Emily herself."""
    # Replay the reported history through real moves, without captured answers.
    runtime = runtime_for(5)
    runtime.reset(4)
    prefix = (
        39, 20, 7, 7, 9, 12, 8, 11, 6, 29, 7, 7, 7, 39, 5, 6,
        7, 0, 47, 0, 26, 7, 5, 0, 4, 0, 26, 1, 35, 46, 4, 0,
    )
    for action in prefix:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    original_cards = runtime.state.hand_card_ids[0, 4, 2:4].tolist()

    # Cathy's rank-two clue establishes the focus without identifying the side.
    advance_following(runtime, (34,))
    _assert_emily_notes(runtime, 3, original_cards)

    # Donald plays G4, leaving Emily's original cards for her own inspection.
    advance_following(runtime, (4,))
    _assert_emily_notes(runtime, 4, original_cards)
    actions = {row["action_id"]: row for row in runtime.snapshot()["actions"]}
    assert actions[2]["follows"]
    assert actions[6]["violations"]
    assert actions[7]["follows"]
