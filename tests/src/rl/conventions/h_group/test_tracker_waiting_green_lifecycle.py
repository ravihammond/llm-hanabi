"""Keep one genuine Green connection while its original cards wait and respond."""

import pytest

from rl.hsm_profiler import report_text
from tests.src.rl.conventions.h_group import assertion_support
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    assert_runtime_complete, runtime_for)


WAITING_PREFIX = (
    28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23,
    31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32, 1,
)
GREEN_FOCUS, GREEN_THREE, GREEN_FOUR = 1, 18, 36


def _original_card(runtime, report, original):
    """Select one held original from its canonical report after hand movement.

    Args:
        runtime: Genuine runtime supplying the current stable-card registry.
        report: Actual public inspection at that same boundary.
        original: Original card ID to read without assuming a current slot.

    Returns:
        The original card's canonical reported facts in its current position.
    """
    # The shared registry reader owns lookup. This helper only selects matching
    # report fields, never reconstructing a physical card or deduction.
    owner, slot = assertion_support.card_location(runtime.state, original)
    card = report.snapshot["hands"][owner]["cards"][slot]
    assert card["card_id"] == original
    return card


def _advance_unrelated_following_action(runtime, protected):
    """Pass a real turn using a following move that preserves the Green originals.

    Args:
        runtime: Genuine game whose current actor may defer the waiting chain.
        protected: Original G3, G4 and G5 cards that this setup may not consume.
    """
    # As in the archived fixture, select a permitted ordinary play or discard.
    # Public verdicts supply legality; stable IDs keep all prerequisites held.
    report = runtime.inspect()
    hand = report.snapshot["hands"][report.snapshot["observer_seat"]]["cards"]
    cards = [row["action_id"] for row in report.snapshot["actions"]
             if row["action_id"] < 8 and row["legal"] and row["follows"]
             and hand[row["action_id"] % 4]["card_id"] not in protected]
    if cards:
        action = min((value for value in cards if value >= 4), default=min(cards))
    else:
        # A full token bank can prevent every discard. A following direct clue
        # may pass that same turn without creating or consuming the blind chain.
        clues = [row["action_id"] for row in report.snapshot["actions"]
                 if row["action_id"] >= 8 and row["legal"] and row["follows"]
                 and row["direct_route"] and not row["finesse_route"]
                 and not row["prompt_route"]
                 and all(card["card_id"] not in protected for card in row["focus"])]
        assert clues, (tuple(runtime.played_actions), report.snapshot["actions"])
        action = min(clues)
    assert runtime.advance(action) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)


def _assert_original_green_four_is_waiting(runtime):
    """Check the original G4 role without inventing current response permission.

    Args:
        runtime: Donald's real turn while the public Green stack is still two.

    Returns:
        Donald's current hand slot for the same original G4.
    """
    # Retained identity and immediate obligation must stay separate throughout
    # each rotation, in both the actual semantic result and its public display.
    report = runtime.inspect()
    assert report.snapshot["observer_seat"] == 3
    assert report.snapshot["board"]["fireworks"]["G"] == 2
    card = _original_card(runtime, report, GREEN_FOUR)
    assert card["physical_identity"] == "G4"
    assert card["meanings"]["finesse"] == ["G4"]
    assert card["ready"]["finesse"] == []
    assert report.snapshot["required_finesse_cards"] == []
    assert all(not row["finesse_blocked"] for row in report.actions)
    output = report_text.render_boundary(report)
    assert "Finesse: G4" in output
    assert "Waiting Finesse" not in output
    return card["hand_slot"]


def _assert_alice_cannot_play_the_waiting_five(runtime):
    """Keep ready Y5 beside waiting G5 without permitting Alice's ambiguous play.

    Args:
        runtime: Alice's actual returned turn before Emily supplies original G3.
    """
    # This fixture checks this returned Alice boundary, rather than borrowing a
    # ready alternative from the earlier clue giver's knowledge of her hand.
    report = runtime.inspect()
    assert report.snapshot["observer_seat"] == 0
    assert report.snapshot["board"]["fireworks"]["G"] == 2
    card = _original_card(runtime, report, GREEN_FOCUS)
    assert card["physical_identity"] == "G5"
    assert {"Y5", "G5"} <= set(card["meanings"]["play"])
    assert "Y5" in card["ready"]["play"]
    assert "G5" not in card["ready"]["play"]
    play = next(row for row in report.snapshot["actions"]
                if row["action_id"] == 4 + card["hand_slot"])
    assert play["legal"] is True
    assert play["known_playable"] is False
    assert play["follows"] is False


@pytest.mark.jax
def test_saved_five_keeps_original_green_chain_until_the_real_predecessor_plays():
    """Preserve all original32/109/230 controls in one genuine waiting history."""
    # Replay once: actual clues, physical plays and returned tracker states
    # establish the original G5focus1, EmilyG3original18 and DonaldG4original36.
    runtime = runtime_for(5)
    runtime.reset(0)
    for action in WAITING_PREFIX:
        runtime.advance(action)
        assert_runtime_complete(runtime)
    before = runtime.inspect()
    assert assertion_support.card_location(runtime.state, GREEN_FOUR) == (3, 3)
    assert _original_card(runtime, before, GREEN_FOUR)["physical_identity"] == "G4"
    assert assertion_support.card_location(runtime.state, GREEN_THREE) == (4, 1)
    assert _original_card(runtime, before, GREEN_THREE)["physical_identity"] == "G3"
    assert assertion_support.card_location(runtime.state, GREEN_FOCUS) == (0, 0)
    clue = next(row for row in before.snapshot["actions"] if row["action_id"] == 47)
    assert clue["follows"] is clue["finesse_route"] is clue["minimum_value"] is True
    assert runtime.advance(47) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    after = runtime.inspect()
    waiting = _original_card(runtime, after, GREEN_FOUR)
    assert waiting["meanings"]["finesse"] == ["G4"]
    assert waiting["ready"]["finesse"] == []
    assert runtime.advance(4) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)

    # Donald gets three real opportunities while the same originals stay held.
    # The first returned Alice turn also preserves the separate Y5/G5 control.
    protected = {GREEN_FOCUS, GREEN_THREE, GREEN_FOUR}
    for rotation in range(3):
        slot = _assert_original_green_four_is_waiting(runtime)
        if rotation < 2:
            for turn in range(5):
                _advance_unrelated_following_action(runtime, protected)
                if rotation == 0 and turn == 1:
                    _assert_alice_cannot_play_the_waiting_five(runtime)
    assert slot < 3

    # Only Emily's actual successful G3 releases original36. Returning to
    # Donald then makes that same compacted G4 the required following response.
    _advance_unrelated_following_action(runtime, protected)
    owner, predecessor_slot = assertion_support.card_location(runtime.state, GREEN_THREE)
    assert owner == 4
    assert runtime.advance(4 + predecessor_slot) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    assert int(runtime.state.revealed_identities[0, GREEN_THREE]) == 12
    for _ in range(3):
        _advance_unrelated_following_action(runtime, protected)
    ready = runtime.inspect()
    assert ready.snapshot["board"]["fireworks"]["G"] == 3
    card = _original_card(runtime, ready, GREEN_FOUR)
    assert card["ready"]["finesse"] == ["G4"]
    assert ready.snapshot["required_finesse_cards"] == [
        {"card_id": GREEN_FOUR, "seat": 3, "hand_slot": card["hand_slot"]}]
    assert runtime.advance(4 + card["hand_slot"]) == {"follows": True, "violations": False}
    assert_runtime_complete(runtime)
    assert int(runtime.state.revealed_identities[0, GREEN_FOUR]) == 13
    assert int(runtime.authority.fireworks[2].sum()) == 4
