# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep supplied observer evidence on its original card through presentation."""

import copy

from rl.hsm_profiler import snapshot_display
from tests.src.rl.hsm_profiler import profiler_display_test_support


def test_canonical_observation_stays_on_its_card_after_slot_movement() -> None:
    """Present moved original evidence without transferring it to a replacement."""
    # Both physical cards are W1, but only original ID15 carries observer evidence.
    snapshot = profiler_display_test_support.conditional_snapshot()
    card = snapshot["hands"][0]["cards"][0]
    card.update(hand_slot=0, observed_finesse=["W1"])
    replacement = copy.deepcopy(card)
    replacement.update(card_id=49, hand_slot=3, conditions=[])
    del replacement["observed_finesse"]
    snapshot["hands"][0]["cards"].append(replacement)

    # The projected row follows the supplied original reference, not physical identity.
    rows = snapshot_display.belief_rows(snapshot)
    observed = [
        row for row in rows
        if any(note.get("observation") for note in row["notes"])
    ]
    assert [(row["card_id"], row["hand_slot"]) for row in observed] == [(15, 0)]

    # Once the original is absent, an equal-identity draw has no observation to display.
    snapshot["hands"][0]["cards"].remove(card)
    remaining = snapshot_display.belief_rows(snapshot)
    assert not any(
        note.get("observation") for row in remaining for note in row["notes"]
    )
