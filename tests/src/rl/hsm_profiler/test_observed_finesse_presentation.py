# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Publish certified observations through canonical card data and display."""

import copy
import dataclasses
import json

import pytest

from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import report_text
from rl.hsm_profiler import snapshot_display
from tests.src.rl.hsm_profiler.finesse_report_test_support import _conditional_report
from tests.src.rl.hsm_profiler.test_profiler_finesse import _conditional_snapshot


def _observed_report(observer_seat=3):
    """Arrange certified W1 evidence beside two independent owner conditions.

    Args:
        observer_seat: Physical seat whose notebook contains the observation.

    Returns:
        A completed report with canonical observer and owner evidence.
    """
    # Stable references and current slots are deliberately different numbers.
    blocker = {"kind": "non_response", "card_id": 17, "seat": 3, "hand_slot": 1}
    snapshot = _conditional_snapshot(blocker)
    snapshot["observer_seat"] = observer_seat
    snapshot["hands"][0]["seat"] = 4
    card = snapshot["hands"][0]["cards"][0]
    card.update(physical_identity="W1", grounded=["G2", "W1"])
    card["conditions"][0]["identities"] = ["W1"]
    card["conditions"].append({
        "meaning": "finesse", "identities": ["G2"],
        "condition": {
            "kind": "non_response", "card_id": 18, "seat": 2, "hand_slot": 2,
        },
    })

    # Presentation reads already certified identities from their canonical card.
    card["observed_finesse"] = ["W1"]
    beliefs = snapshot_display.belief_rows(snapshot)
    return dataclasses.replace(
        _conditional_report(beliefs, snapshot), observer_seat=observer_seat,
    )


def test_observation_serializes_inside_the_canonical_card():
    """Publish an isolated canonical observation without changing owner meanings."""
    # JSON consumers receive the complete evidence in the canonical v12 snapshot.
    report = _observed_report()
    original = copy.deepcopy(report.snapshot)
    document = report_lib.structured_boundary(report)
    encoded = json.loads(json.dumps(document))
    assert encoded["schema"] == "hsm-profiler-boundary-v12"
    assert encoded["result"]["snapshot"] == original
    assert "observed_finesses" not in encoded["result"]
    assert encoded["result"]["snapshot"]["hands"][0]["cards"][0][
        "observed_finesse"
    ] == ["W1"]

    # Editing a published observation cannot modify the completed report's evidence.
    document["result"]["snapshot"]["hands"][0]["cards"][0][
        "observed_finesse"
    ].append("G2")
    assert report.snapshot == original
    card = original["hands"][0]["cards"][0]
    assert card["meanings"]["finesse"] == card["ready"]["finesse"] == []
    assert original["required_finesse_cards"] == []


@pytest.mark.parametrize("observer_seat", (1, 3))
def test_terminal_keeps_observer_names_and_condition_identity_pairs(observer_seat):
    """Name the outer observer separately from each condition's current blocker.

    Args:
        observer_seat: Observer seat, independent of the blocker and roster index.
    """
    # Shuffled names ensure display follows physical seats, not fixed player labels.
    names = ("Ada", "Ben", "Cleo", "Dara", "Eve")
    report = dataclasses.replace(
        _observed_report(observer_seat), player_names_by_seat=names,
    )
    output = report_text.render_boundary(report)
    observation = f"Finesse ({names[observer_seat]}’s observation): W1"
    assert observation in output
    assert "Conditional Finesse: W1 if Dara does not play card 1" in output
    assert "Conditional Finesse: G2 if Cleo does not play card 2" in output
    assert "Conditional Finesse: W1 if Cleo" not in output
    assert "Conditional Finesse: G2 if Dara" not in output
    assert "Finesse condition:" not in output
    assert output.index(observation) < output.index("Conditional Finesse: W1")
    assert "\n  Finesse: W1\n" not in output


def test_card_without_observations_keeps_only_owner_evidence():
    """Retain conditional display when no certified observation was supplied."""
    # Absence of the optional field means there is no observer attribution.
    snapshot = _observed_report().snapshot
    del snapshot["hands"][0]["cards"][0]["observed_finesse"]
    report = _conditional_report(snapshot_display.belief_rows(snapshot), snapshot)
    output = report_text.render_boundary(report)
    assert "observation)" not in output
    assert "Conditional Finesse: W1 if Donald does not play card 1" in output
    assert "\n  Finesse: W1\n" not in output
    assert report_lib.structured_boundary(report)["result"]["snapshot"] == snapshot


def test_canonical_observation_stays_on_its_card_after_slot_movement():
    """Keep evidence on its stable card and off a matching replacement draw."""
    # The original card moves while a different W1 takes over its previous slot.
    report = _observed_report()
    snapshot = copy.deepcopy(report.snapshot)
    card = snapshot["hands"][0]["cards"][0]
    card["hand_slot"] = 0
    replacement = copy.deepcopy(card)
    replacement.update(card_id=49, hand_slot=3, conditions=[])
    del replacement["observed_finesse"]
    snapshot["hands"][0]["cards"].append(replacement)

    # The original card carries its evidence; matching physical truth proves nothing.
    rows = snapshot_display.belief_rows(snapshot)
    observed = [
        row for row in rows
        if any(note.get("observation") for note in row["notes"])
    ]
    assert [(row["card_id"], row["hand_slot"]) for row in observed] == [(15, 0)]
    snapshot["hands"][0]["cards"].remove(card)
    remaining = snapshot_display.belief_rows(snapshot)
    assert not any(
        note.get("observation") for row in remaining for note in row["notes"]
    )
