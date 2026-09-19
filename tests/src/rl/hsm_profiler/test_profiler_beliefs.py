# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check profiler reader coordinates, report fields, and rendered card notes."""

import dataclasses
import pytest
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import compilation
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import report_text
from tests.src.rl.hsm_profiler import (
    profiler_test_support as profiler_cases,
)


@pytest.mark.jax
def test_boundary_retains_reader_coordinates_and_semantic_snapshot(
    monkeypatch,
) -> None:
    """Check the serialized fields and seats in a reset report.

    Reject selected-step compilation for an empty history, then inspect the
    opening hands. Compare the physical and roster seats, require Python boolean
    Trash flags, and check the report fields and timings.

    Args:
        monkeypatch: Pytest fixture used to replace selected-step compilation
            with a failing callback.
    """

    def unexpected_compile(*_args, **_kwargs):
        """Fail if an empty history compiles a selected step.

        Reject any call through the patched compiler so the reset-report test
        detects unnecessary replay setup. Leave catalogue compilation available
        to build the report.

        Args:
            *_args: Positional compiler arguments, which are unused.
            **_kwargs: Keyword compiler arguments, which are unused.

        Raises:
            AssertionError: Always, because the empty history has no selected
                step to compile.
        """
        # Empty prefixes reach inspection without preparing a selected turn.
        raise AssertionError("an empty prefix must not compile selected_step")

    monkeypatch.setattr(
        compilation, "compile_selected_step", unexpected_compile
    )
    report = boundary_inspection.inspect_boundary(
        profiler_cases.boundary_config()
    )
    document = report_lib.structured_boundary(report)

    assert document["schema"] == "hsm-profiler-boundary-v11"
    _assert_reset_coordinates(report)
    assert all(
        set(belief)
        == {
            "seat", "hand_slot", "card_id", "physical", "notes", "known_trash",
            "literal_clued", "ready",
        }
        for belief in report.beliefs
    )
    assert all(
        set(note) == {"label", "identity_mask", "possibilities"}
        and isinstance(note["identity_mask"], int)
        for belief in report.beliefs
        for note in belief["notes"]
    )
    assert all(
        belief["notes"][0]["label"] == "Grounded" for belief in report.beliefs
    )
    assert document["result"]["snapshot"] == report.snapshot
    assert "beliefs" not in document["result"]
    # Serialized flags must retain the exact Python bool type.
    # pylint: disable=unidiomatic-typecheck
    assert all(
        type(belief["known_trash"]) is bool for belief in report.beliefs
    )
    # pylint: enable=unidiomatic-typecheck
    assert all(
        field not in belief
        for belief in report.beliefs
        for field in (
            "slot",
            "candidate_identity_mask",
            "possibilities",
            "explanations",
        )
    )
    assert all("explanations" in action for action in report.actions)
    _assert_reset_timings(report)


def _assert_reset_timings(report: report_lib.BoundaryReport) -> None:
    """Check the timing fields for an empty action history.

    Compare the complete set of timing keys with the expected report schema.
    Require zero selected-step compilation and prefix replay time at the opening
    boundary.

    Args:
        report: Opening boundary report whose timing dictionary is checked.
    """
    # An empty history has catalogue work but no selected-step replay.
    assert set(report.timings) == {
        "initialization",
        "selected_step_compilation",
        "prefix_replay",
        "catalogue_compilation",
        "catalogue_hsm_call",
        "host_projection",
        "rendering",
    }
    assert report.timings["selected_step_compilation"] == 0.0
    assert report.timings["prefix_replay"] == 0.0


def _assert_note_order_and_contents(report: report_lib.BoundaryReport) -> None:
    """Check that card notes have contents and a consistent order.

    Compare each hand's note labels with the shared note ordering. Require every
    displayed note to contain at least one possibility and a positive identity
    mask.

    Args:
        report: Boundary report containing the beliefs to check.
    """
    # Check the shared display order without accepting empty meaning labels.
    note_rank = {
        label: rank
        for rank, label in enumerate(profiler_cases.CARD_NOTE_ORDER)
    }
    assert all(
        [note_rank[note["label"]] for note in belief["notes"]]
        == sorted(note_rank[note["label"]] for note in belief["notes"])
        for belief in report.beliefs
    )
    assert all(
        note["possibilities"] and note["identity_mask"] > 0
        for belief in report.beliefs
        for note in belief["notes"]
    )


@pytest.mark.jax
def test_beliefs_render_authoritative_nonempty_card_notes() -> None:
    """Check the notes and hand order after a yellow clue.

    Inspect the first action from Bob's viewpoint and compare the structured and
    printed card notes. Check physical seat order in the saved data,
    observer-first order in the text, and the literal yellow-clue masks.
    """
    # Compare structured notes with the same report's observer-first text.
    report = boundary_inspection.inspect_boundary(
        dataclasses.replace(
            profiler_cases.boundary_config(),
            turn=1,
            preset_actions=(19,),
        )
    )
    output = report_text.render_boundary(report)
    labels = {
        note["label"] for belief in report.beliefs for note in belief["notes"]
    }

    assert report.observer_seat == 1
    assert labels <= set(profiler_cases.CARD_NOTE_ORDER)
    assert "Play" in labels
    _assert_note_order_and_contents(report)
    assert [belief["seat"] for belief in report.beliefs] == [
        seat for seat in range(5) for _ in range(4)
    ]
    headings = [
        line for line in output.splitlines() if line.startswith("Hand: ")
    ]
    assert headings == [
        "Hand: Bob <- current player",
        "Hand: Cathy",
        "Hand: Donald",
        "Hand: Emily",
        "Hand: Alice",
    ]
    assert [
        line.split(" — ")[0]
        for line in report.game_state_rows
        if " — Player " in line
    ] == [
        line.removeprefix("Hand: ").removesuffix(" <- current player")
        for line in headings
    ]
    assert "Perspective: Bob" in output
    assert "  Grounded: " in output
    assert "  Play: " in output
    assert "Ready to play" not in output
    assert "Known to be useless if it is" not in output
    _assert_yellow_clue_grounded(report)


def _assert_reset_coordinates(report) -> None:
    """Check the opening report against the fixed seed-zero deal.

    Compare the game and boundary fields, physical player names, shuffled
    roster, and player records. Check every physical hand against the expected
    cards for the recorded seed.

    Args:
        report: Seed-zero five-player report at the opening boundary.
    """
    # Anchor every displayed name and card to the known seed-zero deal.
    assert (report.run_seed, report.game_index, report.game_seed) == (0, 0, 0)
    assert report.replay_boundary == 0
    assert report.played_actions == ()
    assert (report.observer_seat, report.acting_seat) == (0, 0)
    assert report.physical_turn_order == (
        "Alice",
        "Bob",
        "Cathy",
        "Donald",
        "Emily",
    )
    assert report.roster_player_by_seat == (2, 3, 1, 0, 4)
    assert report.players == (
        {"name": "Alice", "seat": 0, "roster_player": 2},
        {"name": "Bob", "seat": 1, "roster_player": 3},
        {"name": "Cathy", "seat": 2, "roster_player": 1},
        {"name": "Donald", "seat": 3, "roster_player": 0},
        {"name": "Emily", "seat": 4, "roster_player": 4},
    )
    assert tuple(
        tuple(card["physical_identity"] for card in hand["cards"])
        for hand in report.authority_hands
    ) == (
        ("W3", "G5", "G4", "G1"),
        ("Y2", "R3", "B1", "G1"),
        ("R4", "W4", "W3", "W2"),
        ("Y1", "B2", "Y3", "B3"),
        ("Y4", "R4", "G3", "B3"),
    )


def _assert_yellow_clue_grounded(report) -> None:
    """Check the literal possibilities left by the yellow clue.

    Compare Bob's unknown card with the visible-copy exclusions and Donald's
    cards with the touched or untouched yellow masks. Keep yellow cards
    uncertain within their color.

    Args:
        report: Report after action 19, containing the Grounded notes for Bob
            and Donald.
    """
    # Keep hidden identities that the literal clue and visible copies allow.
    by_coordinate = {
        (belief["seat"], belief["hand_slot"]): profiler_cases.note(
            belief, "Grounded"
        )["identity_mask"]
        for belief in report.beliefs
    }
    full = (1 << 25) - 1
    yellow = sum(1 << identity for identity in range(5, 10))
    visibly_exhausted = sum(1 << identity for identity in (3, 14, 17, 22))
    assert by_coordinate[(1, 0)] == full ^ visibly_exhausted
    assert by_coordinate[(1, 0)] != 1 << 6
    donald_visible_exhausted = sum(1 << identity for identity in (3, 14, 17))
    assert [by_coordinate[(3, slot)] for slot in range(4)] == [
        yellow,
        full ^ yellow ^ donald_visible_exhausted,
        yellow,
        full ^ yellow ^ donald_visible_exhausted,
    ]
