# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve conditional card presentation independently of HSM inference."""

import copy
import json

import pytest

from hanabi_live import profiler_notes
from rl.hsm_profiler import report
from rl.hsm_profiler import report_text
from rl.hsm_profiler import snapshot_display
from tests.src.rl.hsm_profiler.profiler_display_test_support import (
    boundary_report as _display_report,
    conditional_snapshot as _conditional_snapshot,
)


def test_observation_serializes_inside_the_canonical_card() -> None:
    """Publish observations without inventing owner permission or shared mutation."""
    # A certified observation belongs to the observer, not the owner's ready roles.
    snapshot = _conditional_snapshot()
    snapshot["hands"][0]["cards"][0]["observed_finesse"] = ["W1"]
    completed = _display_report(snapshot)
    original = copy.deepcopy(snapshot)

    # JSON transport preserves the nested evidence and the current schema.
    document = report.structured_boundary(completed)
    encoded = json.loads(json.dumps(document))
    assert encoded["schema"] == "hsm-profiler-boundary-v12"
    assert encoded["result"]["snapshot"] == original
    assert "observed_finesses" not in encoded["result"]
    card = encoded["result"]["snapshot"]["hands"][0]["cards"][0]
    assert card["observed_finesse"] == ["W1"]
    assert card["meanings"]["finesse"] == card["ready"]["finesse"] == []
    assert encoded["result"]["snapshot"]["required_finesse_cards"] == []

    # A consumer can edit its exported copy without changing the completed report.
    document["result"]["snapshot"]["hands"][0]["cards"][0][
        "observed_finesse"
    ].append("G2")
    assert completed.snapshot == original


@pytest.mark.parametrize("observer_seat", (1, 3))
def test_terminal_keeps_observer_names_and_condition_identity_pairs(
    observer_seat: int,
) -> None:
    """Name the observer separately from each identity's original blocker.

    Args:
        observer_seat: Physical observer seat, distinct from roster coordinates.
    """
    # Custom names expose any accidental reuse of roster or blocker coordinates.
    names = ("Ada", "Ben", "Cleo", "Dara", "Eve")
    snapshot = _conditional_snapshot()
    snapshot["observer_seat"] = observer_seat
    snapshot["hands"][0]["cards"][0]["observed_finesse"] = ["W1"]
    completed = _display_report(snapshot, names)

    # Each condition keeps its own identity, while observation has its own author.
    output = report_text.render_boundary(completed)
    observation = f"Finesse ({names[observer_seat]}’s observation): W1"
    assert observation in output
    assert "Conditional Finesse: W1 if Dara does not play card 1" in output
    assert "Conditional Finesse: G2 if Cleo does not play card 2" in output
    assert "Conditional Finesse: W1 if Cleo" not in output
    assert "Conditional Finesse: G2 if Dara" not in output
    assert "Finesse condition:" not in output
    assert output.index(observation) < output.index("Conditional Finesse: W1")
    assert "\n  Finesse: W1\n" not in output


def test_card_without_observations_keeps_only_owner_evidence() -> None:
    """Keep owner conditions when the optional observation field is absent."""
    # Removing only the observer evidence leaves both owner's conditions intact.
    snapshot = _conditional_snapshot()
    card = snapshot["hands"][0]["cards"][0]
    card["observed_finesse"] = ["W1"]
    del card["observed_finesse"]
    completed = _display_report(snapshot)

    # The terminal cannot promote a conditional owner identity to an obligation.
    output = report_text.render_boundary(completed)
    assert "observation)" not in output
    assert "Conditional Finesse: W1 if Donald does not play card 1" in output
    assert "Conditional Finesse: G2 if Cathy does not play card 2" in output
    assert "\n  Finesse: W1\n" not in output
    assert report.structured_boundary(completed)["result"]["snapshot"] == snapshot


def test_conditional_finesse_renders_its_structured_response_condition() -> None:
    """Keep a conditional identity paired with its original blocker coordinates."""
    # The stable blocker ID is deliberately different from its current hand slot.
    condition = {
        "kind": "non_response", "card_id": 17, "seat": 2, "hand_slot": 2,
    }
    snapshot = _conditional_snapshot()
    card = snapshot["hands"][0]["cards"][0]
    card.update(physical_identity="R1", grounded=["R1"])
    card["conditions"] = [{
        "meaning": "finesse", "identities": ["R1"], "condition": condition,
    }]
    completed = _display_report(snapshot)

    # The worked R1 example has mask one; its condition remains on that same note.
    assert {
        "label": "Conditional Finesse", "identity_mask": 1,
        "possibilities": "R1", "condition": condition,
    } in completed.beliefs[0]["notes"]
    output = report_text.render_boundary(completed)
    assert "  Conditional Finesse: R1 if Cathy does not play card 2" in output
    assert "Finesse condition:" not in output

    # Published data keeps the exact pair while isolating its nested condition.
    document = report.structured_boundary(completed)
    assert document["schema"] == "hsm-profiler-boundary-v12"
    serialized = document["result"]["snapshot"]["hands"][0]["cards"][0][
        "conditions"
    ][0]
    assert serialized == {
        "meaning": "finesse", "identities": ["R1"], "condition": condition,
    }
    assert serialized["condition"] is not condition


@pytest.mark.parametrize("meaning,identity,label", (
    ("play", "Y1", "Play"), ("finesse", "R2", "Finesse"),
))
def test_established_and_conditional_notes_keep_separate_identity_pairs(
    meaning: str, identity: str, label: str,
) -> None:
    """Keep independent roles ahead of separately paired conditional identities.

    Args:
        meaning: Independently established canonical role on the card.
        identity: Identity belonging to that established role.
        label: Corresponding literal display label.
    """
    # The two conditional identities wait for different original blocking cards.
    green_blocker = {
        "kind": "non_response", "card_id": 17, "seat": 2, "hand_slot": 2,
    }
    white_blocker = {
        "kind": "non_response", "card_id": 18, "seat": 3, "hand_slot": 1,
    }
    snapshot = _conditional_snapshot()
    card = snapshot["hands"][0]["cards"][0]
    card["grounded"] = [identity, "G2", "W1"]
    card["meanings"][meaning] = [identity]
    card["conditions"] = [
        {"meaning": "finesse", "identities": ["G2"], "condition": green_blocker},
        {"meaning": "finesse", "identities": ["W1"], "condition": white_blocker},
    ]
    original = copy.deepcopy(card)

    # Display order preserves the independent role and each separate condition pair.
    notes = snapshot_display.card_notes(card)
    assert [note["label"] for note in notes] == [
        "Grounded", label, "Conditional Finesse", "Conditional Finesse",
    ]
    assert notes[1]["possibilities"] == identity
    assert "condition" not in notes[1]
    assert [(note["possibilities"], note["condition"]) for note in notes[2:]] == [
        ("G2", green_blocker), ("W1", white_blocker),
    ]
    assert card == original


@pytest.mark.parametrize("literal_clued", (False, True))
def test_finesse_display_separates_waiting_and_ready_meanings(
    literal_clued: bool,
) -> None:
    """Display exact readiness independently of waiting roles and clue marks.

    Args:
        literal_clued: Whether the supplied card received a positive clue.
    """
    # Bob has two Finesse possibilities, with only R1 currently ready to play.
    snapshot = _conditional_snapshot()
    snapshot["observer_seat"] = 1
    snapshot["hands"][0]["seat"] = 1
    card = snapshot["hands"][0]["cards"][0]
    card.update(
        physical_identity="R1", grounded=["R1", "R2"],
        literal_candidates=["R1", "R2"], literal_clued=literal_clued,
        conditions=[],
    )
    card["meanings"]["finesse"] = ["R1", "R2"]
    card["ready"]["finesse"] = ["R1"]
    card["ready"]["play"] = ["R1"]
    snapshot["required_finesse_cards"] = [{
        "card_id": 15, "seat": 1, "hand_slot": 3,
    }]
    snapshot["prioritized_finesse_card_id"] = 15
    original = copy.deepcopy(snapshot)

    # Waiting possibilities remain visible without expanding the ready identity set.
    output = report_text.render_boundary(_display_report(snapshot))
    assert "\n  Finesse: R1,R2\n" in output
    assert "\n  Ready Finesse: R1\n" in output
    assert "\n  Ready Finesse: R1,R2\n" not in output
    assert "\n  Ready Play: R1\n" in output
    assert ("\n  Clued ✓\n" in output) == literal_clued
    assert "Clued ✗" not in output
    assert "State:" not in output
    assert "Ready Finesse: Card 3 (ID 15)" in output
    assert "First Finesse in response order: Card 3 (ID 15)" in output
    assert "Required Finesse:" not in output
    assert snapshot == original


def test_waiting_finesse_formats_only_the_supplied_evidence_stage() -> None:
    """Render supplied conditional and established G3 without inventing readiness."""
    # These two snapshots are formatter inputs, not a simulated blocker-removal event.
    conditional = _conditional_snapshot()
    conditional["observer_seat"] = 1
    conditional["hands"][0]["seat"] = 2
    card = conditional["hands"][0]["cards"][0]
    card.update(
        physical_identity="G3", grounded=["G3"], literal_candidates=["G3"],
        conditions=[{
            "meaning": "finesse", "identities": ["G3"], "condition": {
                "kind": "non_response", "card_id": 13,
                "seat": 1, "hand_slot": 0,
            },
        }],
    )
    conditional_text = report_text.render_boundary(_display_report(conditional))
    assert "\n  Conditional Finesse: G3 if Bob does not play card 0\n" in (
        conditional_text
    )
    assert "\n  Finesse: G3\n" not in conditional_text
    assert profiler_notes.format_card_note(card) == ""

    # An explicit established role and compact note still supply no ready identity.
    established = copy.deepcopy(conditional)
    established["observer_seat"] = 2
    waiting_card = established["hands"][0]["cards"][0]
    waiting_card["conditions"] = []
    waiting_card["meanings"]["finesse"] = ["G3"]
    waiting_card["note_identities"] = ["G3"]
    established_text = report_text.render_boundary(_display_report(established))
    assert "\n  Finesse: G3\n" in established_text
    assert "Conditional Finesse: G3" not in established_text
    assert "Ready Finesse: G3" not in established_text
    assert "Ready Finesse: none" in established_text
    assert "First Finesse in response order:" not in established_text
    assert profiler_notes.format_card_note(waiting_card) == "[f][g3]"
