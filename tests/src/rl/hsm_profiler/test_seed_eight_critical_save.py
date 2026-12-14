"""Keep the original Blue Four save independent of Emily's known trash."""

import json

import pytest

from hanabi_live.profiler_actions import project_action_snapshot
from hanabi_live.profiler_notes import format_card_note
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import report_text, snapshot_display
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete,
    runtime_for,
)


SEED_EIGHT_PREFIX = (
    12, 4, 38, 24, 37, 7, 13, 4, 29, 13,
    4, 30, 4, 5, 1, 42, 5, 5, 1, 2,
    40, 2, 25, 10, 4, 0, 7, 42, 2, 2,
    33, 12, 6, 2, 4, 11, 5, 2, 8, 21,
    1, 5, 32, 3, 4, 20, 1, 4, 5, 6,
)


def _assert_saved_focus_without_finesse(report, focus_id, supplier_id):
    """Check the same original cards in the canonical snapshot and its notes.

    Args:
        report: Completed public inspection after the original Blue clue.
        focus_id: Emily's original Blue Four, before the clue was given.
        supplier_id: Donald's original unmarked Blue Three.
    """
    # The saved focus stays on its original card as the next players take turns.
    snapshot = report.snapshot
    focus = snapshot["hands"][4]["cards"][0]
    supplier = snapshot["hands"][3]["cards"][3]
    assert focus["card_id"] == focus_id
    assert focus["meanings"]["critical_save"] == ["B4"]
    assert supplier["card_id"] == supplier_id
    assert supplier["meanings"]["finesse"] == supplier["ready"]["finesse"] == []
    assert supplier["conditions"] == []

    # Both displays read those established facts without inventing a connection.
    notes = snapshot_display.card_notes(focus)
    assert any(note["label"] == "Critical Save" and note["possibilities"] == "B4"
               for note in notes)
    assert "\n  Critical Save: B4\n" in report_text.render_boundary(report)
    assert format_card_note(focus) == "b4"
    assert "[f]" not in format_card_note(supplier)


def _assert_snapshot_consumers_agree(report, hands):
    """Keep transported facts and every displayed action verdict consistent.

    Args:
        report: Completed public inspection with its canonical snapshot.
        hands: Frozen current hand IDs used for native action coordinates.
    """
    # JSON transports the completed result; neither display recalculates rules.
    assert report.hsm_call_count == 1
    document = json.loads(json.dumps(report_lib.structured_boundary(report)))
    snapshot = document["result"]["snapshot"]
    assert snapshot == report.snapshot
    assert snapshot_display.belief_rows(snapshot) == report.beliefs
    live = project_action_snapshot(document["result"], hands)
    displayed = {action["action_id"]: action for action in report.actions}
    legal = [action for action in snapshot["actions"] if action["legal"]]
    for source, native in zip(legal, live["actions"], strict=True):
        for field in ("follows", "violations"):
            assert source[field] is displayed[source["action_id"]][field] is native[field]


@pytest.mark.jax
def test_seed_eight_blue_four_save_does_not_create_a_blue_three_finesse():
    """Save Emily's chop B4 despite her trash, through Donald's next real turn."""
    # Replay public actions, not stored convention answers or a fabricated deal.
    runtime = runtime_for(5)
    runtime.reset(8)
    for action in SEED_EIGHT_PREFIX:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    before = runtime.inspect().snapshot
    assert before["boundary"] == 50
    assert before["observer_seat"] == 0
    assert before["board"]["fireworks"]["B"] == 2
    assert before["board"]["discards"].count("B4") == 1
    emily = before["hands"][4]["cards"]
    assert emily[0]["physical_identity"] == "B4"
    assert any(card["known_trash"] for card in emily[1:])
    focus_id = emily[0]["card_id"]
    assert before["hands"][3]["cards"][3]["physical_identity"] == "B3"
    supplier_id = before["hands"][3]["cards"][3]["card_id"]

    # The catalogue and selected clue share the Critical Save interpretation.
    blue = next(action for action in before["actions"] if action["action_id"] == 27)
    assert blue["follows"] is True
    assert blue["critical_save_meaning"] is True
    assert blue["finesse_route"] is False
    assert runtime.advance(27) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    _assert_saved_focus_without_finesse(runtime.inspect(), focus_id, supplier_id)

    # Bob's R5 play and Cathy's discard cannot turn this Save into Donald's duty.
    for action in (4, 0):
        runtime.advance(action)
        assert_runtime_complete(runtime)
    completed = runtime.inspect()
    assert completed.snapshot["boundary"] == 53
    assert completed.snapshot["observer_seat"] == 3
    assert completed.snapshot["required_finesse_cards"] == []
    _assert_saved_focus_without_finesse(completed, focus_id, supplier_id)
    hands = tuple(tuple(hand) for hand in runtime.state.hand_card_ids[0].tolist())
    _assert_snapshot_consumers_agree(completed, hands)
