"""Keep a valid green clue usable across the reported seed-five boundary."""

import json

import pytest

from hanabi_live.profiler_actions import project_action_snapshot
from hanabi_live.profiler_notes import format_card_note
from rl.hsm_profiler import report_text
from tests.src.rl.hsm_profiler.profiler_generation_test_support import runtime_for


PREFIX = (
    28, 6, 9, 8, 28, 5, 5, 10, 4, 7, 12, 29, 42, 5, 0, 39, 5, 5, 7, 0,
    1, 9, 7, 32, 1, 44, 0, 27, 4, 7, 1, 7, 12, 4, 1, 4, 11, 6, 26,
)


def _assert_settled(value):
    """Reject incomplete semantic fields anywhere in a canonical snapshot.

    Args:
        value: A snapshot or one of its nested JSON-compatible values.
    """
    # Optional diagnostic keys must not hide an unusable card or action fact.
    if isinstance(value, dict):
        assert not value.get("unresolved", False)
        assert not value.get("unresolved_evidence", ())
        for child in value.values():
            _assert_settled(child)
    elif isinstance(value, list):
        for child in value:
            _assert_settled(child)


def _assert_adapters(snapshot, report):
    """Check that terminal and live presentation retain the canonical facts.

    Args:
        snapshot: Complete canonical boundary from the public runtime.
        report: Independently requested inspection of the same boundary.
    """
    assert report.snapshot == snapshot
    assert json.loads(json.dumps(snapshot)) == snapshot
    assert "UNKNOWN" not in report_text.render_boundary(report)
    assert not report.existing_capacity_overflow

    # Live translation may rename coordinates, but cannot change a verdict.
    hands = tuple(tuple(card["card_id"] for card in hand["cards"])
                  for hand in snapshot["hands"])
    live = project_action_snapshot({"snapshot": snapshot}, hands)
    legal = [row for row in snapshot["actions"] if row["legal"]]
    assert live["boundary"] == snapshot["boundary"]
    assert len(live["actions"]) == len(legal)
    for actual, expected in zip(live["actions"], legal, strict=True):
        assert expected["follows"] != expected["violations"]
        assert actual["follows"] == expected["follows"]
        assert actual["violations"] == expected["violations"]


def _observer_snapshots(runtime):
    """Inspect every retained observer without advancing or changing its cards.

    Args:
        runtime: Real seeded game at the requested decision boundary.

    Returns:
        Canonical snapshots ordered by physical observer seat.
    """
    # The inspector selects its observer through the actor coordinate. Restore
    # that coordinate before replay continues; no card or HSM fact is replaced.
    original = runtime.authority
    snapshots = []
    try:
        for observer in range(5):
            current = original.cur_player_idx * 0
            runtime.authority = original.replace(
                cur_player_idx=current.at[observer].set(1))
            snapshot = runtime.snapshot()
            _assert_settled(snapshot)
            _assert_adapters(snapshot, runtime.inspect())
            snapshots.append(snapshot)
    finally:
        runtime.authority = original
    return snapshots


def _cards(snapshot):
    """Index canonical cards by their physical owner and current slot.

    Args:
        snapshot: Canonical snapshot containing all five hands.

    Returns:
        Cards keyed by owner seat and hand slot.
    """
    # Stable seat and slot keys let observers compare the same physical cards.
    return {(hand["seat"], card["hand_slot"]): card
            for hand in snapshot["hands"] for card in hand["cards"]}


def _assert_preserved_meanings(before, after):
    """Keep the green focus and independent white meanings through public progress.

    Args:
        before: Reference observer snapshots with the independent white meanings.
        after: Corresponding snapshots after the clue or later public progress.
    """
    for previous, current in zip(before, after, strict=True):
        old, new = _cards(previous), _cards(current)
        focus = new[2, 0]
        assert focus["physical_identity"] == "G3"
        assert "G3" in focus["meanings"]["play"]
        assert "g3" in format_card_note(focus).split(",")

        # These original cards are independent of Cathy's newly touched side.
        for coordinate, meaning, identity in (
            ((2, 2), "play", "W3"),
            ((2, 3), "play", "W4"),
            ((4, 0), "five_save", "W5"),
        ):
            first, second = old[coordinate], new[coordinate]
            assert second["card_id"] == first["card_id"]
            assert identity in second["meanings"][meaning]
            assert second["meanings"][meaning] == first["meanings"][meaning]
            assert format_card_note(second) == format_card_note(first)


@pytest.mark.jax
def test_seed_five_green_clue_preserves_usable_observers_and_canonical_facts():
    """Keep every observer usable through the clue and later ordinary discards."""
    runtime = runtime_for(5)
    runtime.reset(5)
    for action in PREFIX:
        runtime.advance(action)
    assert len(runtime.played_actions) == 39
    before = _observer_snapshots(runtime)
    green = next(row for row in before[4]["actions"] if row["action_id"] == 20)
    assert green["follows"] and not green["violations"]

    # The user-reported failure begins after this accepted two-card green clue.
    assert runtime.advance(20) == {"follows": True, "violations": False}
    after = _observer_snapshots(runtime)
    assert after[0]["boundary"] == 40
    _assert_preserved_meanings(before, after)

    # Alice and Bob each discard their Chop in the real continuation. Every
    # observer must keep settled beliefs and masks after both public events.
    for boundary in (41, 42):
        assert runtime.advance(0) == {"follows": True, "violations": False}
        later = _observer_snapshots(runtime)
        assert all(snapshot["boundary"] == boundary for snapshot in later)
        _assert_preserved_meanings(after, later)
