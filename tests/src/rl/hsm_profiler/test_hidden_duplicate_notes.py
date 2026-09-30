"""Keep a hidden-duplicate Save through live advancement and prefix replay."""

import pytest

from hanabi_live.profiler_notes import format_card_note
from rl.hsm_profiler.configuration import parse_args
from rl.hsm_profiler.runtime import BoundaryRuntime

PREFIX = (43, 29, 12, 5, 4, 47, 0, 2, 29)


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
