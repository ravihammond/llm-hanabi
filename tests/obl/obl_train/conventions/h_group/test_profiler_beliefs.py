"""Structured and rendered multi-hand profiler beliefs."""

from dataclasses import replace
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from hanabi_live.profiler_notes import format_card_note
from obl.obl_train.conventions.h_group.trash_semantics import known_trash_for_subject
from obl.obl_train.conventions.h_group.profiler.inspection import inspect_boundary
from obl.obl_train.conventions.h_group.profiler.report import structured_boundary
from obl.obl_train.conventions.h_group.profiler.text import render_boundary
from profiler_test_support import _boundary_config, _note, _CARD_NOTE_ORDER


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_known_trash_requires_every_active_observer_variant(num_players) -> None:
    """Known trash uses semantic support for every hand and rejects empty facts."""
    views = _known_trash_views(num_players)
    # Each hand covers agreement, partial Trash, empty support, and an absent card.
    expected = [True, False, False, False] + ([True] if num_players <= 3 else [])
    assert known_trash_for_subject(views).tolist() == [[expected] * num_players]
    views.semantic_identity_masks = views.semantic_identity_masks.at[0, 1, 0, 0].set(33)
    assert not bool(known_trash_for_subject(views)[0, 0, 0])
    views.variant_active = jnp.array([[True, False, False]])
    assert bool(known_trash_for_subject(views)[0, 0, 0])
    views.variant_active = jnp.array([[False, False, False]])
    assert not bool(jnp.any(known_trash_for_subject(views)))
    views.variant_active = jnp.array([[True, True, True]])
    views.subject_player = jnp.array([[1, 1, 1]])
    assert not bool(jnp.any(known_trash_for_subject(views)))


def _known_trash_views(num_players):
    """Supply existing projection facts with broader Grounded than semantic support."""
    from obl.obl_train.conventions.h_group.types import CardNoteKind

    hand_size = 5 if num_players <= 3 else 4
    shape = (1, 3, num_players, hand_size)
    identities = [1, 33, 0, 1] + ([1] if hand_size == 5 else [])
    card_ids = [0, 1, 2, -1] + ([4] if hand_size == 5 else [])
    support = jnp.broadcast_to(jnp.array(identities, dtype=jnp.uint32), shape)
    masks = jnp.zeros((*shape, len(CardNoteKind)), dtype=jnp.uint32)
    masks = masks.at[..., CardNoteKind.GROUNDED].set(33554431)
    masks = masks.at[..., CardNoteKind.TRASH].set(1)
    # A different subject frame must not veto the inspected observer's agreement.
    masks = masks.at[:, 2, ..., CardNoteKind.TRASH].set(0)
    return SimpleNamespace(
        variant_active=jnp.array([[True, True, True]]),
        outer_observer=jnp.array([[0, 0, 0]]),
        subject_player=jnp.array([[0, 0, 1]]),
        hand_card_ids=jnp.broadcast_to(jnp.array(card_ids), shape),
        semantic_identity_masks=support,
        card_notes=SimpleNamespace(masks=masks),
    )


@pytest.mark.jax
def test_boundary_v7_retains_reader_coordinates_and_authority_hands(
    monkeypatch,
) -> None:
    """The structured report keeps physical and roster coordinates separate."""

    from obl.obl_train.conventions.h_group.profiler import inspection

    def unexpected_compile(*_args, **_kwargs):
        """Reject selected-step compilation for an empty prefix."""
        raise AssertionError("an empty prefix must not compile selected_step")

    monkeypatch.setattr(inspection, "compile_selected_step", unexpected_compile)
    report = inspection.inspect_boundary(_boundary_config())
    document = structured_boundary(report)

    assert document["schema"] == "hsm-profiler-boundary-v7"
    _assert_reset_coordinates(report)
    assert all(
        set(belief) == {"seat", "hand_slot", "physical", "notes", "known_trash"}
        for belief in report.beliefs
    )
    assert all(
        set(note) == {"label", "identity_mask", "possibilities"}
        and isinstance(note["identity_mask"], int)
        for belief in report.beliefs
        for note in belief["notes"]
    )
    assert all(belief["notes"][0]["label"] == "Grounded" for belief in report.beliefs)
    assert document["result"]["beliefs"] == report.beliefs
    assert all(type(belief["known_trash"]) is bool for belief in report.beliefs)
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


@pytest.mark.jax
def test_trusted_yellow_play_publishes_grounded_and_meaning_notes() -> None:
    """A trusted play promise publishes meanings without a generic belief row."""

    report = inspect_boundary(
        replace(_boundary_config(), turn=3, preset_actions=(28, 7, 9))
    )
    document = structured_boundary(report)
    beliefs = {
        (belief["seat"], belief["hand_slot"]): {
            note["label"]: note["identity_mask"] for note in belief["notes"]
        }
        for belief in report.beliefs
    }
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
            redundant = bob_trash if coordinate[0] == 1 else bob_trash | (1 << 20)
            expected[coordinate] = {"Trash": notes["Grounded"] & redundant or None}
    _assert_belief_labels(report)
    assert document["schema"] == "hsm-profiler-boundary-v7"
    assert report.hsm_call_count == 1
    for coordinate, wanted in expected.items():
        for label, mask in wanted.items():
            assert beliefs[coordinate].get(label) == mask, (coordinate, label)


@pytest.mark.jax
def test_visible_unique_blue_five_is_removed_from_other_self_beliefs() -> None:
    """Alice grounds every modeled self-belief against Donald's visible B5."""

    report = inspect_boundary(replace(_boundary_config(), seed=1))
    blue_five = 1 << 24
    masks_by_seat = {
        seat: [
            _note(belief, "Grounded")["identity_mask"]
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
def test_beliefs_render_authoritative_nonempty_card_notes() -> None:
    """Bob's same-call model renders every named hand in game-state order."""

    report = inspect_boundary(replace(_boundary_config(), turn=1, preset_actions=(19,)))
    output = render_boundary(report)
    labels = {note["label"] for belief in report.beliefs for note in belief["notes"]}

    assert report.observer_seat == 1
    assert labels <= set(_CARD_NOTE_ORDER)
    assert "Play" in labels
    note_rank = {label: rank for rank, label in enumerate(_CARD_NOTE_ORDER)}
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
    assert [belief["seat"] for belief in report.beliefs] == [
        seat for seat in range(5) for _ in range(4)
    ]
    headings = [line for line in output.splitlines() if line.startswith("Hand: ")]
    assert headings == [
        "Hand: Bob <- current player",
        "Hand: Cathy",
        "Hand: Donald",
        "Hand: Emily",
        "Hand: Alice",
    ]
    assert [
        line.split(" — ")[0] for line in report.game_state_rows if " — Player " in line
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
    """Bob trusts Alice's clue without learning either card's physical color."""

    config = replace(_boundary_config(), turn=1, preset_actions=(28,))
    report = inspect_boundary(config)
    actions = {action["action_id"]: action for action in report.actions}
    reasons = {
        (belief["seat"], belief["hand_slot"]): {
            note["label"] for note in belief["notes"]
        }
        for belief in report.beliefs
    }
    beliefs = {
        (belief["seat"], belief["hand_slot"]): _note(belief, "Grounded")[
            "identity_mask"
        ]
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
    """Retain the independently audited seed-zero physical and roster layout."""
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
    """Literal yellow knowledge retains all authority-safe alternatives."""
    by_coordinate = {
        (belief["seat"], belief["hand_slot"]): _note(belief, "Grounded")[
            "identity_mask"
        ]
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
    """Detailed terminal meanings remain concrete and begin with Grounded."""
    for belief in report.beliefs:
        labels = [note["label"] for note in belief["notes"]]
        assert labels[0] == "Grounded"
        assert set(labels) <= set(_CARD_NOTE_ORDER)


def _assert_clued_play_meanings(actions) -> None:
    """A Good Touch play and the direct focus retain distinct action reasons."""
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
    """Cathy keeps Bob's surviving Good Touch while partial Trash stays omitted."""
    report = inspect_boundary(
        replace(_boundary_config(), turn=2, preset_actions=(28, 7))
    )
    bob = {
        belief["hand_slot"]: belief for belief in report.beliefs if belief["seat"] == 1
    }
    rank_ones = sum(1 << identity for identity in range(0, 25, 5))
    green_one = 1 << 10
    assert _note(bob[2], "Grounded")["identity_mask"] == rank_ones
    assert _note(bob[2], "Good Touch")["identity_mask"] == rank_ones ^ green_one
    assert _note(bob[2], "Trash")["identity_mask"] == green_one
    assert _note(bob[3], "Trash")["identity_mask"] == green_one
    assert "Good Touch" not in {note["label"] for note in bob[3]["notes"]}
    for belief in report.beliefs:
        if belief["seat"] != 1:
            grounded = _note(belief, "Grounded")["identity_mask"]
            assert _note(belief, "Trash")["identity_mask"] == grounded & (
                green_one | (1 << 20)
            )
    assert [format_card_note(row) for row in report.beliefs if row["seat"] == 1] == [
        "",
        "",
        "rypb1",
        "",
    ]
    assert not any(row["known_trash"] for row in report.beliefs)
