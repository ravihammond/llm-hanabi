# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Render finesse explanations and resolve conditional cards in current hands."""

import dataclasses

import pytest
from rl.conventions.h_group import rule_hierarchy
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import report_text
from rl.hsm_profiler import snapshot_display
from rl.hsm_profiler.runtime import BoundaryRuntime
from tests.src.rl.hsm_profiler import (
    profiler_test_support as profiler_cases,
)
from tests.src.rl.conventions.h_group.finesse_boundary_test_support import (
    _red_clue_boundary,
    _reorder_current_hand,
)
from tests.src.rl.hsm_profiler.finesse_report_test_support import (
    _conditional_report,
    _profile_current_boundary,
)
FINESSE_BOUNDARY_PREFIX = (
    28,
    7,
    9,
    4,
    14,
    46,
    4,
    12,
    5,
    26,
    16,
    5,
    0,
    7,
    4,
    23,
    31,
    6,
    2,
    7,
    29,
    7,
    5,
    2,
    17,
    0,
    40,
)


@pytest.mark.jax
def test_seed_one_finesse_displays_observation_and_owner_condition() -> None:
    """Keep Donald's observation separate from Emily's conditional knowledge."""
    # Replay the reported clue through the same public runtime as the profiler.
    config = dataclasses.replace(profiler_cases.boundary_config(), seed=1)
    runtime = BoundaryRuntime(config)
    for action_id in (28, 4, 21):
        runtime.advance(action_id)
    report = runtime.inspect()

    # Donald's own observation coexists with his model of Emily's uncertainty.
    output = report_text.render_boundary(report)
    emily_hand = output.split("Hand: Emily\n", 1)[1].split("Hand: Alice", 1)[0]
    assert "  Finesse (Donald’s observation): W1\n" in emily_hand
    assert "  Conditional Finesse: W1 if Donald does not play card 3\n" in emily_hand
    assert "Finesse condition:" not in emily_hand
    assert "\n  Finesse: W1\n" not in emily_hand

    # Presentation must not create unconditional knowledge or a required play.
    emily = report.snapshot["hands"][4]["cards"][3]
    assert emily["meanings"]["finesse"] == []
    assert emily["ready"]["finesse"] == []
    assert emily["conditions"][0]["identities"] == ["W1"]
    assert emily["conditions"][0]["condition"]["seat"] == 3
    assert report.snapshot["required_finesse_cards"] == []
    assert report.hsm_call_count == 1


@pytest.mark.jax
def test_later_clues_resolve_conditional_finesse_beliefs() -> None:
    """Remove resolved conditions while retaining recipient ambiguity."""
    runtime = BoundaryRuntime(profiler_cases.boundary_config())
    reports = {}

    # Replay one history so every belief follows the same real clues and cards.
    for boundary, action_id in enumerate(FINESSE_BOUNDARY_PREFIX[:11], 1):
        runtime.advance(action_id)
        if boundary in (5, 10, 11):
            reports[boundary] = runtime.inspect()
    snapshots = {
        boundary: report.snapshot for boundary, report in reports.items()
    }

    # Bob already knows Y2 before Alice responds to the earlier finesse route.
    bob = snapshots[5]["hands"][1]["cards"][0]
    assert bob["meanings"]["good_touch"] == ["Y2"]
    assert bob["meanings"]["play"] == ["Y2"]
    assert bob["conditions"] == []

    # Donald's clued focus keeps both Play identities without a blind obligation.
    donald_before = snapshots[10]["hands"][3]["cards"][3]
    assert donald_before["meanings"]["play"] == ["W1", "W2"]
    assert donald_before["meanings"]["finesse"] == []
    assert donald_before["ready"]["finesse"] == []
    assert donald_before["conditions"] == []

    # Cathy's W2 promise resolves Donald's same card without a finesse response.
    donald_after = snapshots[11]["hands"][3]["cards"][3]
    assert donald_after["card_id"] == donald_before["card_id"]
    assert donald_after["meanings"]["good_touch"] == ["W1"]
    assert donald_after["meanings"]["play"] == ["W1"]
    assert donald_after["conditions"] == []
    assert snapshots[11]["hands"][2]["cards"][3]["meanings"]["play"] == ["W2"]
    assert all(
        not snapshot["required_finesse_cards"] for snapshot in snapshots.values()
    )

    # The terminal keeps recipient possibilities in its existing Play line.
    assert "Finesse: Y2" not in (
        report_text.render_boundary(reports[5])
    )
    donald_row = next(row for row in reports[10].beliefs
                      if row["seat"] == 3 and row["hand_slot"] == 3)
    assert profiler_cases.note(donald_row, "Play")["possibilities"] == "W1,W2"
    assert " if Alice does not play card 3" not in (
        report_text.render_boundary(reports[10])
    )
    assert "Finesse: W1" not in (
        report_text.render_boundary(reports[11])
    )


@pytest.mark.jax
def test_boundary_27_explains_every_competing_finesse_action() -> None:
    """Show why Cathy must play G2 instead of her chop or known W4."""
    # Reach the reported game through its exact real action history.
    report = profiler_cases.inspect_prefix(FINESSE_BOUNDARY_PREFIX)
    actions = {action["action_id"]: action for action in report.actions}
    output = report_text.render_boundary(report)

    # The chop remains factual, but the report must explain its refusal.
    assert actions[1].get("finesse_blocked") is True
    assert actions[1]["chop"] is True
    assert set(actions) == set(range(8))
    assert report.hsm_call_count == 1

    # Every competing legal action carries the same final blocking reason.
    expected_blocker = {
        "heading": "Blocked",
        "facts": ({"label": "Finesse", "established": True},),
    }
    for action_id, action in actions.items():
        blocked = action_id != 7
        assert action["finesse_blocked"] is blocked
        assert action["follows"] is (not blocked)
        assert action["violations"] is blocked
        assert (
            action["rule_violations"][
                int(rule_hierarchy.RuleKind.FINESSE_RESPONSE)
            ]
            is blocked
        )
        blocking_rows = [
            row
            for row in action["explanations"]
            if row["heading"] == "Blocked"
        ]
        assert blocking_rows == ([expected_blocker] if blocked else [])

    # A known play keeps its meaning even when the required G2 takes priority.
    white_meaning = actions[4]["explanations"][0]["facts"]
    assert (
        next(fact for fact in white_meaning if fact["label"] == "Direct")[
            "established"
        ]
        is True
    )
    assert output.count("Blocked: Finesse ✓") == 7
    assert "Play card 3 (7)  ✓ FOLLOWS" in output


def _conditional_snapshot(condition: dict) -> dict:
    """Describe one conditional card before any terminal presentation.

    Args:
        condition: The original blocking card and its current coordinates.

    Returns:
        Canonical fixture facts with no unconditional finesse obligation.
    """
    # The promised identity stays paired with the response that would establish it.
    annotation = {
        "meaning": "finesse", "identities": ["R1"], "condition": condition,
    }
    return {
        "boundary": 1, "observer_seat": 1, "actions": [], "board": {},
        "early_game_active": True, "actions_available": False,
        "required_finesse_cards": [], "prioritized_finesse_card_id": None,
        "hands": [{"seat": 3, "cards": [{
            "card_id": 15, "hand_slot": 3, "physical_identity": "R1",
            "grounded": ["R1"], "known_trash": False,
            "literal_clued": False,
            "meanings": {name: [] for name in (
                "good_touch", "play", "prompt", "finesse", "five_save",
                "two_save", "critical_save", "trash",
            )},
            "ready": {"play": [], "prompt": [], "finesse": []},
            "conditions": [annotation],
        }]}],
    }


def test_conditional_finesse_renders_its_structured_response_condition() -> (
    None
):
    """Show a conditional identity with its named current blocking card."""
    # The condition carries a stable ID and separately resolved current slot.
    condition = {
        "kind": "non_response",
        "card_id": 17,
        "seat": 2,
        "hand_slot": 2,
    }
    expected_note = {
        "label": "Conditional Finesse",
        "identity_mask": 1,
        "possibilities": "R1",
        "condition": condition,
    }
    snapshot = _conditional_snapshot(condition)
    report = _conditional_report(snapshot_display.belief_rows(snapshot), snapshot)
    assert expected_note in report.beliefs[0]["notes"]

    # Text explains the wait; JSON keeps the identity and condition paired.
    output = report_text.render_boundary(report)
    assert "  Conditional Finesse: R1 if Cathy does not play card 2" in output
    assert "Finesse condition:" not in output
    document = report_lib.structured_boundary(report)
    assert document["schema"] == "hsm-profiler-boundary-v12"
    card = document["result"]["snapshot"]["hands"][0]["cards"][0]
    serialized = card["conditions"][0]
    assert serialized == {
        "meaning": "finesse", "identities": ["R1"], "condition": condition,
    }
    assert serialized["condition"] is not condition
    assert report.hsm_call_count == 1


@pytest.mark.parametrize(
    ("meaning", "identity", "label"),
    [("play", "Y1", "Play"), ("finesse", "R2", "Finesse")],
)
def test_established_and_conditional_notes_keep_separate_identity_pairs(
    meaning: str, identity: str, label: str,
) -> None:
    """Keep independent meanings ahead of separately paired conditional records.

    Args:
        meaning: Established canonical channel on the same card.
        identity: Identity established independently of either condition.
        label: Existing terminal label for that established channel.
    """
    # Each possible finesse waits for a different original card and current slot.
    green_blocker = {
        "kind": "non_response", "card_id": 17, "seat": 2, "hand_slot": 2,
    }
    white_blocker = {
        "kind": "non_response", "card_id": 18, "seat": 3, "hand_slot": 1,
    }
    snapshot = _conditional_snapshot(green_blocker)
    card = snapshot["hands"][0]["cards"][0]
    card["meanings"][meaning] = [identity]
    card["conditions"] = [
        {"meaning": "finesse", "identities": ["G2"], "condition": green_blocker},
        {"meaning": "finesse", "identities": ["W1"], "condition": white_blocker},
    ]

    # Display order never merges a condition into the independent meaning.
    notes = snapshot_display.card_notes(card)
    labels = [note["label"] for note in notes]
    assert labels == ["Grounded", label, "Conditional Finesse", "Conditional Finesse"]
    assert labels == sorted(labels, key=profiler_cases.CARD_NOTE_ORDER.index)
    assert notes[1]["possibilities"] == identity
    assert "condition" not in notes[1]
    assert [(note["possibilities"], note["condition"]) for note in notes[2:]] == [
        ("G2", green_blocker), ("W1", white_blocker),
    ]


@pytest.mark.parametrize("literal_clued", (False, True))
def test_finesse_display_separates_waiting_and_ready_meanings(
    literal_clued: bool,
) -> None:
    """Show readiness and a clue marker only when the card received a clue.

    Args:
        literal_clued: Whether a positive clue has touched the finesse card.
    """
    # Bob's card retains two meanings, but only R1 is currently ready to play.
    snapshot = _conditional_snapshot({
        "kind": "non_response", "card_id": 17, "seat": 2, "hand_slot": 2,
    })
    snapshot["hands"][0]["seat"] = 1
    card = snapshot["hands"][0]["cards"][0]
    card["grounded"] = ["R1", "R2"]
    card["meanings"]["finesse"] = ["R1", "R2"]
    card["ready"]["finesse"] = ["R1"]
    card["ready"]["play"] = ["R1"]
    card["literal_clued"] = literal_clued
    snapshot["required_finesse_cards"] = [
        {"card_id": 15, "seat": 1, "hand_slot": 3},
    ]
    snapshot["prioritized_finesse_card_id"] = 15
    report = _conditional_report(snapshot_display.belief_rows(snapshot), snapshot)

    # The terminal exposes exact ready sets without replacing waiting notes.
    output = report_text.render_boundary(report)
    assert "\n  Finesse: R1,R2\n" in output
    assert "\n  Ready Finesse: R1\n" in output
    assert "\n  Ready Finesse: R1,R2\n" not in output
    assert "\n  Ready Play: R1\n" in output
    assert ("\n  Clued ✓\n" in output) == literal_clued
    assert "Clued ✗" not in output
    assert "State:" not in output
    assert "Required Finesse: Card 3 (ID 15)" in output
    assert "Prioritized Finesse: Card 3 (ID 15)" in output


@pytest.mark.jax
def test_conditional_report_resolves_original_ids_in_current_slots() -> None:
    """Keep both ends of a condition attached to their current physical cards."""
    # This constructed current boundary checks coordinates, not turn history.
    topology, authority, state = _red_clue_boundary()
    blocker_id = int(state.hand_card_ids[0, 2, 3])
    responder_id = int(state.hand_card_ids[0, 3, 3])
    authority, state = _reorder_current_hand(authority, state, 2, (0, 1, 3, 2))
    authority, state = _reorder_current_hand(authority, state, 3, (3, 0, 1, 2))
    report = _profile_current_boundary(topology, authority, state)

    # Donald's original card now waits for Cathy's original card in slot two.
    assert int(state.hand_card_ids[0, 3, 0]) == responder_id
    by_slot = {
        row["hand_slot"]: row for row in report.beliefs if row["seat"] == 3
    }
    conditional = next(note for note in by_slot[0]["notes"] if "condition" in note)
    assert conditional["label"] == "Conditional Finesse"
    assert conditional["identity_mask"] == 1
    assert conditional["condition"] == {
        "kind": "non_response",
        "card_id": blocker_id,
        "seat": 2,
        "hand_slot": 2,
    }
    assert not any("condition" in note for note in by_slot[3]["notes"])
    assert "  Conditional Finesse: R1 if Cathy does not play card 2" in (
        report_text.render_boundary(report)
    )
    snapshot = report_lib.structured_boundary(report)["result"]["snapshot"]
    hand = next(hand for hand in snapshot["hands"] if hand["seat"] == 3)
    card = next(card for card in hand["cards"] if card["hand_slot"] == 0)
    assert card["card_id"] == responder_id
    assert card["conditions"] == [{
        "meaning": "finesse", "identities": ["R1"],
        "condition": conditional["condition"],
    }]
