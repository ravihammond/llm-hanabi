# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check the card notes and hand coordinates in profiler reports.

Build reports from fixed action histories and compare their card notes,
serialized fields, and printed hands. Check that known Trash requires agreement
across the active views for the observer.
"""

import dataclasses
import types

import jax.numpy as jnp
import pytest

from hanabi_live import profiler_notes
from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import trash_semantics
from obl.obl_train.conventions.h_group.profiler import boundary_inspection
from obl.obl_train.conventions.h_group.profiler import compilation
from obl.obl_train.conventions.h_group.profiler import report as report_lib
from obl.obl_train.conventions.h_group.profiler import report_text
from tests.obl.obl_train.conventions.h_group import (
    profiler_test_support as profiler_cases,
)


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_known_trash_requires_every_active_observer_variant(
    num_players,
) -> None:
    """Check when every active view marks a card as known Trash.

    Build three views with full, partial, empty, and missing-card support.
    Change their activity and subject seats to check that only matching active
    self-views can establish known Trash.

    Args:
        num_players: Player count from two through five, which selects a four-
            or five-card hand.
    """
    views = _known_trash_views(num_players)
    # Each hand covers agreement, partial Trash, empty support, and an absent
    # card.
    expected = [True, False, False, False] + (
        [True] if num_players <= 3 else []
    )
    assert trash_semantics.known_trash_for_subject(views).tolist() == [
        [expected] * num_players
    ]
    views.semantic_identity_masks = views.semantic_identity_masks.at[
        0, 1, 0, 0
    ].set(33)
    assert not bool(trash_semantics.known_trash_for_subject(views)[0, 0, 0])
    views.variant_active = jnp.array([[True, False, False]])
    assert bool(trash_semantics.known_trash_for_subject(views)[0, 0, 0])
    views.variant_active = jnp.array([[False, False, False]])
    assert not bool(jnp.any(trash_semantics.known_trash_for_subject(views)))
    views.variant_active = jnp.array([[True, True, True]])
    views.subject_player = jnp.array([[1, 1, 1]])
    assert not bool(jnp.any(trash_semantics.known_trash_for_subject(views)))


def _known_trash_views(num_players):
    """Build card views that separate Trash notes from card support.

    Fill three views with the same card identities and different Trash notes.
    Include a fully redundant card, a partly redundant card, an empty support
    mask, and a missing physical card.

    Args:
        num_players: Player count used to choose the number of seats and hand
            slots.

    Returns:
        A namespace containing one game with three active views and card arrays
        shaped [1, 3, num_players, hand_size].
    """
    hand_size = 5 if num_players <= 3 else 4
    shape = (1, 3, num_players, hand_size)
    identities = [1, 33, 0, 1] + ([1] if hand_size == 5 else [])
    card_ids = [0, 1, 2, -1] + ([4] if hand_size == 5 else [])
    support = jnp.broadcast_to(jnp.array(identities, dtype=jnp.uint32), shape)
    masks = jnp.zeros((*shape, len(hsm_types.CardNoteKind)), dtype=jnp.uint32)
    masks = masks.at[..., hsm_types.CardNoteKind.GROUNDED].set(33554431)
    masks = masks.at[..., hsm_types.CardNoteKind.TRASH].set(1)
    # A different subject frame must not veto the inspected observer's
    # agreement.
    masks = masks.at[:, 2, ..., hsm_types.CardNoteKind.TRASH].set(0)
    return types.SimpleNamespace(
        variant_active=jnp.array([[True, True, True]]),
        outer_observer=jnp.array([[0, 0, 0]]),
        subject_player=jnp.array([[0, 0, 1]]),
        hand_card_ids=jnp.broadcast_to(jnp.array(card_ids), shape),
        semantic_identity_masks=support,
        card_notes=types.SimpleNamespace(masks=masks),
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

    assert document["schema"] == "hsm-profiler-boundary-v10"
    _assert_reset_coordinates(report)
    assert all(
        set(belief)
        == {
            "seat", "hand_slot", "card_id", "physical", "notes", "known_trash",
            "literal_clued", "gotten", "ready",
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


def _yellow_play_expected_notes(beliefs: dict) -> dict:
    """Build expected note masks for the yellow Play clue.

    Assign the specific Grounded, Good Touch, Play, and Trash masks for the
    clued cards. Derive the remaining Trash masks from each card's reported
    Grounded possibilities and its owner.

    Args:
        beliefs: Mapping from seat and hand-slot pairs to mappings of note
            labels to identity masks.

    Returns:
        A mapping from seat and hand-slot pairs to expected note masks, with
        None indicating that a note must be absent.
    """
    # Separate the focused Y1 from the later yellow cards and redundant copies.
    yellow = sum(1 << identity for identity in range(5, 10))
    yellow_one = 1 << 5
    yellow_later = yellow ^ yellow_one
    rank_ones = sum(1 << identity for identity in range(0, 25, 5))
    bob_supported = sum(1 << identity for identity in (0, 15, 20))
    bob_trash = sum(1 << identity for identity in (5, 10))
    expected = {
        (3, 0): {
            "Grounded": yellow,
            "Good Touch": yellow_one,
            "Play": yellow_one,
            "Trash": None,
        },
        (3, 2): {
            "Grounded": yellow,
            "Good Touch": yellow_later,
            "Trash": yellow_one,
        },
        (1, 2): {
            "Grounded": rank_ones,
            "Good Touch": bob_supported,
            "Trash": bob_trash,
        },
    }
    for coordinate, notes in beliefs.items():
        if coordinate not in expected:
            redundant = (
                bob_trash if coordinate[0] == 1 else bob_trash | (1 << 20)
            )
            expected[coordinate] = {
                "Trash": notes["Grounded"] & redundant or None
            }
    return expected


@pytest.mark.jax
def test_trusted_yellow_play_publishes_grounded_and_meaning_notes() -> None:
    """Check the notes after a rank-one play and a yellow clue.

    Replay actions 28, 7, and 9 and compare every expected card-note mask in the
    serialized report. Require the current schema, canonical labels, and one
    catalogue HSM call.
    """
    # Replay the clues before comparing literal and convention meanings.
    report = boundary_inspection.inspect_boundary(
        dataclasses.replace(
            profiler_cases.boundary_config(),
            turn=3,
            preset_actions=(28, 7, 9),
        )
    )
    document = report_lib.structured_boundary(report)
    beliefs = {
        (belief["seat"], belief["hand_slot"]): {
            note["label"]: note["identity_mask"] for note in belief["notes"]
        }
        for belief in report.beliefs
    }
    expected = _yellow_play_expected_notes(beliefs)
    _assert_belief_labels(report)
    assert document["schema"] == "hsm-profiler-boundary-v10"
    assert report.hsm_call_count == 1
    for coordinate, wanted in expected.items():
        for label, mask in wanted.items():
            assert beliefs[coordinate].get(label) == mask, (coordinate, label)


@pytest.mark.jax
def test_visible_unique_blue_five_is_removed_from_other_self_beliefs() -> None:
    """Check how a visible blue five limits the other hands.

    Inspect the seed-one opening with a blue five in Donald's first slot.
    Require every other player's Grounded notes to exclude that identity while
    Donald's own hand keeps it possible.
    """
    # Use the visible unique copy to distinguish each owner's information.
    report = boundary_inspection.inspect_boundary(
        dataclasses.replace(profiler_cases.boundary_config(), seed=1)
    )
    blue_five = 1 << 24
    masks_by_seat = {
        seat: [
            profiler_cases.note(belief, "Grounded")["identity_mask"]
            for belief in report.beliefs
            if belief["seat"] == seat
        ]
        for seat in range(5)
    }

    assert report.authority_hands[3]["cards"][0]["physical_identity"] == "B5"
    for seat in (0, 1, 2, 4):
        assert all(mask & blue_five == 0 for mask in masks_by_seat[seat])
    assert all(mask & blue_five for mask in masks_by_seat[3])
    assert report.hsm_call_count == 1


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


@pytest.mark.jax
def test_following_clue_propagates_play_and_good_touch_meanings() -> None:
    """Check the meanings given to two rank-one cards by a clue.

    Replay the opening rank-one clue and keep both clued cards' full literal
    rank-one possibilities. Check their distinct Good Touch and Play notes and
    the matching play-action explanations.
    """
    # The rank clue keeps literal uncertainty while giving the focus Play.
    config = dataclasses.replace(
        profiler_cases.boundary_config(), turn=1, preset_actions=(28,)
    )
    report = boundary_inspection.inspect_boundary(config)
    actions = {action["action_id"]: action for action in report.actions}
    reasons = {
        (belief["seat"], belief["hand_slot"]): {
            note["label"] for note in belief["notes"]
        }
        for belief in report.beliefs
    }
    beliefs = {
        (belief["seat"], belief["hand_slot"]): profiler_cases.note(
            belief, "Grounded"
        )["identity_mask"]
        for belief in report.beliefs
    }
    rank_ones = sum(1 << identity for identity in range(0, 25, 5))

    assert reasons[(1, 2)] == {"Grounded", "Good Touch"}
    assert reasons[(1, 3)] == {
        "Grounded",
        "Good Touch",
        "Play",
    }
    assert beliefs[(1, 2)] == rank_ones
    assert beliefs[(1, 3)] == rank_ones
    assert [actions[action_id]["follows"] for action_id in range(4, 8)] == [
        False,
        False,
        True,
        True,
    ]
    assert [actions[action_id]["violations"] for action_id in range(4, 8)] == [
        True,
        True,
        False,
        False,
    ]
    _assert_clued_play_meanings(actions)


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


def _assert_belief_labels(report) -> None:
    """Check that each card starts with a Grounded note.

    Require Grounded to appear first on every reported card. Reject any note
    label outside the shared set used by the profiler.

    Args:
        report: Boundary report whose card-note labels are checked.
    """
    # Require literal Grounded support before any convention-specific notes.
    for belief in report.beliefs:
        labels = [note["label"] for note in belief["notes"]]
        assert labels[0] == "Grounded"
        assert set(labels) <= set(profiler_cases.CARD_NOTE_ORDER)


def _assert_clued_play_meanings(actions) -> None:
    """Check the different reasons for the two following plays.

    Read the first explanation for play actions 6 and 7. Require Good Touch for
    both cards and Direct only for the clue focus, with neither Prompt nor
    Finesse.

    Args:
        actions: Mapping from action IDs to action reports after the rank-one
            clue.
    """
    # Both cards can play, but only the focused card carries Direct meaning.
    meanings = {
        action_id: {
            fact["label"]: fact["established"]
            for fact in actions[action_id]["explanations"][0]["facts"]
        }
        for action_id in (6, 7)
    }
    assert meanings[6] == {
        "Direct": False,
        "Prompt": False,
        "Finesse": False,
        "Good Touch": True,
    }
    assert meanings[7] == {
        "Direct": True,
        "Prompt": False,
        "Finesse": False,
        "Good Touch": True,
    }


@pytest.mark.jax
def test_late_prefix_retains_partial_trash_without_marking_cards() -> None:
    """Check that partial Trash notes do not mark whole cards.

    Replay the clue and following play, then compare the remaining Good Touch
    and Trash identity masks. Check the exported Bob notes and require every
    whole-card known-Trash flag to remain false.
    """
    # A redundant identity stays a partial note until the whole card is trash.
    report = boundary_inspection.inspect_boundary(
        dataclasses.replace(
            profiler_cases.boundary_config(),
            turn=2,
            preset_actions=(28, 7),
        )
    )
    bob = {
        belief["hand_slot"]: belief
        for belief in report.beliefs
        if belief["seat"] == 1
    }
    rank_ones = sum(1 << identity for identity in range(0, 25, 5))
    green_one = 1 << 10
    assert (
        profiler_cases.note(bob[2], "Grounded")["identity_mask"] == rank_ones
    )
    assert (
        profiler_cases.note(bob[2], "Good Touch")["identity_mask"]
        == rank_ones ^ green_one
    )
    assert profiler_cases.note(bob[2], "Trash")["identity_mask"] == green_one
    assert profiler_cases.note(bob[3], "Trash")["identity_mask"] == green_one
    assert "Good Touch" not in {note["label"] for note in bob[3]["notes"]}
    for belief in report.beliefs:
        if belief["seat"] != 1:
            grounded = profiler_cases.note(belief, "Grounded")["identity_mask"]
            assert profiler_cases.note(belief, "Trash")[
                "identity_mask"
            ] == grounded & (green_one | (1 << 20))
    assert [
        profiler_notes.format_card_note(card)
        for hand in report.snapshot["hands"]
        if hand["seat"] == 1
        for card in hand["cards"]
    ] == [
        "",
        "",
        "rypb1",
        "",
    ]
    assert not any(row["known_trash"] for row in report.beliefs)
