# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check that a real connection becomes ready as its cards are played.

Replay a saved game before and after the remaining predecessor plays. Compare
the reported Prompt and Play notes to check that the focus becomes an ordinary
playable card.
"""

from __future__ import annotations

import pytest

from rl.conventions.h_group.profiler import report as report_lib
from tests.rl.conventions.h_group import (
    profiler_test_support as profiler_cases,
)


def _notes(
    report: report_lib.BoundaryReport, seat: int, slot: int
) -> dict[str, int]:
    """Read the named notes for one card in a profiler report.

    Find the belief row at the requested physical seat and slot. Convert its
    note entries into a dictionary from display labels to identity bit masks.

    Args:
        report: Completed profiler report containing the card's belief row.
        seat: Physical player seat of the card to inspect.
        slot: Current hand slot of that card.

    Returns:
        A dictionary mapping each displayed note label to its identity mask.
    """

    # Locate the requested card before returning its named report notes.
    card = next(
        card
        for card in report.beliefs
        if card["seat"] == seat and card["hand_slot"] == slot
    )
    return {note["label"]: note["identity_mask"] for note in card["notes"]}


@pytest.mark.jax
def test_established_predecessor_and_prompt_release_the_delayed_focus() -> None:
    """Check that Y2 and Y3 plays release the delayed Y4 focus.

    Inspect the history after Bob's Y2 and verify Donald's Y3 Prompt and Emily's
    waiting Y4 Play. Continue through Donald's play and check Emily's direct
    response and the removed Prompt note.
    """
    bob_plays = (28, 7, 9, 4, 14, 46, 4)
    waiting = profiler_cases.inspect_prefix(bob_plays)

    assert waiting.acting_seat == 2
    assert _notes(waiting, seat=3, slot=1)["Prompt"] == 1 << 7
    assert _notes(waiting, seat=4, slot=0)["Play"] == 1 << 8
    assert any(
        "Fireworks:" in row and "Y2" in row for row in waiting.game_state_rows
    )
    assert not waiting.existing_capacity_overflow
    assert waiting.hsm_call_count == 1

    # Cathy's intervening discard must preserve the connection for Donald.
    ready = profiler_cases.inspect_prefix(bob_plays + (0, 5))
    emily_play = next(
        action for action in ready.actions if action["action_id"] == 4
    )
    reasons = {
        fact["label"]: fact["established"]
        for fact in emily_play["explanations"][0]["facts"]
    }
    donald_after_play = next(
        card
        for card in ready.beliefs
        if card["seat"] == 3 and card["hand_slot"] == 1
    )

    assert ready.acting_seat == 4
    assert _notes(ready, seat=4, slot=0)["Play"] == 1 << 8
    assert emily_play["follows"] and not emily_play["violations"]
    assert (
        reasons["Direct"] and not reasons["Prompt"] and not reasons["Finesse"]
    )
    assert donald_after_play["physical"] == "B3"
    assert _notes(ready, seat=3, slot=1).get("Prompt", 0) == 0
    assert not ready.existing_capacity_overflow
    assert ready.hsm_call_count == 1
