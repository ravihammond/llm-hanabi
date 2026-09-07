"""Real connected clues survive their predecessors and release the focus."""

from __future__ import annotations

import pytest

from obl.obl_train.conventions.h_group.profiler.configuration import parse_args
from obl.obl_train.conventions.h_group.profiler.inspection import inspect_boundary
from obl.obl_train.conventions.h_group.profiler.report import BoundaryReport


def _inspect_prefix(actions: tuple[int, ...]) -> BoundaryReport:
    """Inspect a real five-player seed-zero prefix through the profiler."""

    return inspect_boundary(
        parse_args(
            [
                "--inspect-boundary",
                "--preset-actions",
                ",".join(str(action) for action in actions),
                "--num-players",
                "5",
                "--seed",
                "0",
                "--turn",
                str(len(actions)),
            ]
        )
    )


def _notes(report: BoundaryReport, seat: int, slot: int) -> dict[str, int]:
    """Read the existing public note labels for one hand card."""

    card = next(
        card
        for card in report.beliefs
        if card["seat"] == seat and card["hand_slot"] == slot
    )
    return {note["label"]: note["identity_mask"] for note in card["notes"]}


@pytest.mark.jax
def test_established_predecessor_and_prompt_release_the_delayed_focus() -> None:
    """Bob's Y2 preserves Donald's Y3 Prompt, whose play releases Emily's Y4."""

    bob_plays = (28, 7, 9, 4, 14, 46, 4)
    waiting = _inspect_prefix(bob_plays)

    assert waiting.acting_seat == 2
    assert _notes(waiting, seat=3, slot=1)["Prompt"] == 1 << 7
    assert _notes(waiting, seat=4, slot=0)["Play"] == 1 << 8
    assert any("Fireworks:" in row and "Y2" in row for row in waiting.game_state_rows)
    assert not waiting.existing_capacity_overflow
    assert waiting.hsm_call_count == 1

    # Cathy's intervening discard must preserve the connection for Donald.
    ready = _inspect_prefix(bob_plays + (0, 5))
    emily_play = next(action for action in ready.actions if action["action_id"] == 4)
    reasons = {
        fact["label"]: fact["established"]
        for fact in emily_play["explanations"][0]["facts"]
    }
    donald_after_play = next(
        card for card in ready.beliefs if card["seat"] == 3 and card["hand_slot"] == 1
    )

    assert ready.acting_seat == 4
    assert _notes(ready, seat=4, slot=0)["Play"] == 1 << 8
    assert emily_play["follows"] and not emily_play["violations"]
    assert reasons["Direct"] and not reasons["Prompt"] and not reasons["Finesse"]
    assert donald_after_play["physical"] == "B3"
    assert _notes(ready, seat=3, slot=1).get("Prompt", 0) == 0
    assert not ready.existing_capacity_overflow
    assert ready.hsm_call_count == 1
