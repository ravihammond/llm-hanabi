# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve grounded card support and trusted Play, Good Touch, and Trash meanings."""

import dataclasses
import types

import jax.numpy as jnp
import pytest

from hanabi_live import profiler_notes
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import trash_semantics
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import report as report_lib
from tests.src.rl.hsm_profiler import (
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
    assert document["schema"] == "hsm-profiler-boundary-v11"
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
        "r1,y1,p1,b1",
        "",
    ]
    assert not any(row["known_trash"] for row in report.beliefs)
