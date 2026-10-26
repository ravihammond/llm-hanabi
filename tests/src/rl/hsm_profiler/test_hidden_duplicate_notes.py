"""Keep a hidden-duplicate Save through live advancement and prefix replay."""

import pytest

from hanabi_live.profiler_notes import format_card_note
from hanabi_live.profiler_actions import project_action_snapshot
from rl.hsm_profiler import snapshot_display
from rl.hsm_profiler.configuration import parse_args
from rl.hsm_profiler.runtime import BoundaryRuntime

PREFIX = (43, 29, 12, 5, 4, 47, 0, 2, 29)
FINESSE_PREFIX = PREFIX + (4, 0, 0, 2, 17, 21, 13, 7)


def assert_finesse_adapters(snapshot, focus):
    """Project Cathy's corrected canonical facts through existing adapters.

    Args:
        snapshot: Complete canonical boundary after the connecting play.
        focus: Cathy's original focused card in that snapshot.
    """
    # Both displays read the same literal and conventional identity sets.
    notes = {note["label"]: note["possibilities"]
             for note in snapshot_display.card_notes(focus)}
    assert notes["Grounded"] == "R2,R3,R4"
    assert notes["Play"] == notes["Good Touch"] == "R3"
    assert notes["Trash"] == "R2"
    assert "r3" in format_card_note(focus).split(",")

    # Frozen stable IDs map those same verdicts onto the live play/discard buttons.
    hands = tuple(tuple(card["card_id"] for card in hand["cards"])
                  for hand in snapshot["hands"])
    projected = project_action_snapshot({"snapshot": snapshot}, hands)
    actions = {(action["type"], action["target"]): action
               for action in projected["actions"]}
    assert actions[0, focus["card_id"]]["follows"]
    assert not actions[1, focus["card_id"]]["follows"]


def observer_cards(runtime, observer):
    """Inspect one observer without changing the next actor in the replay.

    Args:
        runtime: Running seed-three game at the requested boundary.
        observer: Physical seat whose complete notes should be checked.

    Returns:
        Cards indexed by physical seat and current hand slot.
    """
    original = runtime.authority
    try:
        current = original.cur_player_idx * 0
        runtime.authority = original.replace(
            cur_player_idx=current.at[observer].set(1)
        )
        report = runtime.inspect()
    finally:
        runtime.authority = original
    assert not report.existing_capacity_overflow
    return {(hand["seat"], card["hand_slot"]): card
            for hand in report.snapshot["hands"] for card in hand["cards"]}


def retained_meanings(runtime, *, played_one):
    """Check exact surviving meanings for every observer before and after R1.

    Args:
        runtime: Game after Donald's two clue, optionally followed by Emily's R1.
        played_one: Whether Emily has played her oldest card, shifting her hand.

    Returns:
        Every observer's card meanings for comparison against a fresh replay.
    """
    result = []
    for observer in range(5):
        cards = observer_cards(runtime, observer)
        two = cards[4, 1 if played_one else 2]
        five = cards[4, 0 if played_one else 1]
        assert two["card_id"] == 19
        assert "W2" in two["meanings"]["two_save"]
        assert "W2" in two["meanings"]["good_touch"]
        assert "p2" in format_card_note(two).split(",")
        if played_one:
            assert "W2" not in two["meanings"]["play"]
            assert "W2" not in two["ready"]["play"]
        assert "R5" in five["meanings"]["five_save"]
        assert "G2" in cards[2, 0]["meanings"]["good_touch"]
        assert "Y2" in cards[2, 1]["meanings"]["good_touch"]
        result.append({key: card["meanings"] for key, card in cards.items()})
    return result


@pytest.mark.jax
def test_seed_three_two_save_survives_play_and_restart():
    """Reproduce the exact live prefix and compare all observer notes on restart."""
    runtime = BoundaryRuntime(parse_args([
        "--inspect-boundary", "--num-players", "5", "--seed", "3", "--turn", "0",
    ]))
    runtime.warmup()
    expected = None
    for replay in range(2):
        if replay:
            runtime.reset(3)
        for action in PREFIX:
            runtime.advance(action)
        before = retained_meanings(runtime, played_one=False)
        assert runtime.advance(4)["follows"]
        after = retained_meanings(runtime, played_one=True)
        if expected is None:
            expected = before, after
        else:
            assert (before, after) == expected


@pytest.mark.jax
def test_seed_three_red_finesse_keeps_cathys_original_focus():
    """Retain Cathy's R3 through the red clue and Bob's connecting R2 play."""
    runtime = BoundaryRuntime(parse_args([
        "--inspect-boundary", "--num-players", "5", "--seed", "3", "--turn", "0",
    ]))
    runtime.warmup()
    for action in FINESSE_PREFIX[:15]:
        runtime.advance(action)
    original = observer_cards(runtime, 2)[2, 2]

    # Cathy must retain the finesse when negative red information excludes her twos.
    assert runtime.advance(13)["follows"]
    after_clue = observer_cards(runtime, 2)
    assert runtime.advance(7)["follows"]
    report = runtime.inspect()
    cards = {(hand["seat"], card["hand_slot"]): card
             for hand in report.snapshot["hands"] for card in hand["cards"]}
    focus, replacement = cards[2, 2], cards[1, 3]

    # The diagnostic boundary distinguishes clue interpretation from response loss.
    assert "R3" in after_clue[2, 2]["meanings"]["play"], after_clue[2, 2]
    assert focus["card_id"] == original["card_id"] == after_clue[2, 2]["card_id"]
    for meaning in ("good_touch", "play"):
        assert focus["meanings"][meaning] == ["R3"]
    assert focus["ready"]["play"] == ["R3"]
    assert not focus["known_trash"]
    assert focus["grounded"] == ["R2", "R3", "R4"]
    assert "R2" in focus["meanings"]["trash"]
    actions = {action["action_id"]: action for action in report.snapshot["actions"]}
    assert actions[6]["follows"]
    assert not actions[2]["follows"]

    # A physically matching replacement is a new card with no inherited response.
    assert replacement["card_id"] != after_clue[1, 3]["card_id"]
    for meaning in ("play", "prompt", "finesse"):
        assert not replacement["meanings"][meaning]
        assert not replacement["ready"][meaning]
    assert not replacement["conditions"]
    assert not replacement.get("observed_finesse", [])
    assert_finesse_adapters(report.snapshot, focus)
