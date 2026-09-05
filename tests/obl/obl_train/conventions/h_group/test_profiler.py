"""Installed forward-HSM profiler behavior tests."""

from __future__ import annotations

import io
import re
import sys
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed
from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.profiler.command import main
from obl.obl_train.conventions.h_group.profiler.configuration import ProfilerConfig
from obl.obl_train.conventions.h_group.profiler.inspection import inspect_boundary
from obl.obl_train.conventions.h_group.profiler.report import structured_boundary
from obl.obl_train.conventions.h_group.profiler.rollout import (
    _validate_corpus,
    time_rollout,
)
from obl.obl_train.conventions.h_group.profiler.text import render_boundary


class _FakeTerminal(io.StringIO):
    """In-memory stream with a controllable terminal capability."""

    def __init__(self, *, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        """Return the configured terminal capability."""

        return self._tty

    def fileno(self) -> int:
        """Force the renderer's portable 80-column fallback."""

        raise OSError("no file descriptor")


_TERMINAL_REPORT = """HANABI CONVENTION PROFILER

RUN CONTEXT
───────────
Observer: Alice — seat 0 — Player 2

BELIEF
──────
Hand: Alice
Card 0 (R1):
  Grounded: R1,Y2,G3,W4,B5,R2,Y3,G4,W5,B1,R3,Y4,G5,W1,B2

ACTIONS
───────
Actor: Alice

Clue Green to Bob (10)  ✓ FOLLOWS
  Checks: Good Touch ✓, Save Principle ✗

TECHNICAL APPENDIX
──────────────────
HSM catalogue calls: 1
"""


def _boundary_config(*, num_players: int = 5) -> ProfilerConfig:
    """Return the seed-zero reset boundary used by profiler regressions."""

    return ProfilerConfig(
        inspect_boundary=True,
        num_games=1,
        num_players=num_players,
        disable_hsm=False,
        seed=0,
        game_index=0,
        turn=0,
        preset_actions=(),
        json_output=None,
    )


_CARD_NOTE_ORDER = (
    "Grounded",
    "Good Touch",
    "Play",
    "Prompt",
    "Finesse",
    "5 Save",
    "2 Save",
    "Critical Save",
    "Trash",
)


def _note(belief: dict[str, Any], label: str) -> dict[str, Any]:
    """Return one named authoritative note from a belief row."""

    return next(note for note in belief["notes"] if note["label"] == label)


def test_rollout_batch_width_cycles_committed_games_for_scale_checks() -> None:
    """Widths beyond the corpus repeat exact seed/history pairs."""

    games = _validate_corpus([[1, 2], [3]], num_players=2, num_games=5)

    assert [game["game_seed"] for game in games] == [0, 1, 0, 1, 0]
    assert [game["actions"] for game in games] == [[1, 2], [3], [1, 2], [3], [1, 2]]


@pytest.mark.jax
def test_seed_zero_names_follow_physical_seats_not_shuffled_roster() -> None:
    """Unified display names stay physical while legality uses Seat Order."""

    report = inspect_boundary(_boundary_config())
    output = render_boundary(report)

    assert report.player_names_by_seat == (
        "Alice",
        "Bob",
        "Cathy",
        "Donald",
        "Emily",
    )
    assert report.acting_seat == 0
    assert report.acting_roster_player == 2
    assert report.game_state_rows[5::5] == (
        "Alice — Player 2 seat 0 <- current player",
        "Bob — Player 3 seat 1",
        "Cathy — Player 1 seat 2",
        "Donald — Player 0 seat 3",
        "Emily — Player 4 seat 4",
    )
    assert "Perspective: Alice" in output
    clue_targets = {
        action["description"].rsplit(" to ", maxsplit=1)[1]
        for action in report.actions
        if action["description"].startswith("Clue ")
    }
    assert clue_targets == {"Bob", "Cathy", "Donald", "Emily"}


@pytest.mark.jax
def test_boundary_v6_retains_reader_coordinates_and_authority_hands(
    monkeypatch,
) -> None:
    """The structured report keeps physical and roster coordinates separate."""

    from obl.obl_train.conventions.h_group.profiler import inspection

    def unexpected_compile(*_args, **_kwargs):
        raise AssertionError("an empty prefix must not compile selected_step")

    monkeypatch.setattr(inspection, "compile_selected_step", unexpected_compile)
    report = inspection.inspect_boundary(_boundary_config())
    document = structured_boundary(report)

    assert document["schema"] == "hsm-profiler-boundary-v6"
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
    assert all(
        set(belief) == {"seat", "hand_slot", "physical", "notes"}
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
def test_boundary_prefix_compiles_selected_step_once_and_reuses_it(
    monkeypatch,
) -> None:
    """One compiled selected step advances every action in the real prefix."""

    from obl.obl_train.conventions.h_group.profiler import inspection

    compile_count = 0
    execution_count = 0
    catalogue_count = 0
    inputs = []
    outputs = []
    catalogue_shapes = []
    compile_selected_step = inspection.compile_selected_step
    compile_catalogue = inspection._compile_and_run_catalogue

    def tracked_compile(*args, **kwargs):
        nonlocal compile_count
        compile_count += 1
        selected_step = compile_selected_step(*args, **kwargs)

        def tracked_step(*step_args, **step_kwargs):
            nonlocal execution_count
            execution_count += 1
            inputs.append(step_args[:3])
            result = selected_step(*step_args, **step_kwargs)
            outputs.append(result.next_state)
            return result

        return tracked_step

    def tracked_catalogue(*args, **kwargs):
        nonlocal catalogue_count
        catalogue_count += 1
        catalogue_shapes.append((args[3].shape, args[4].shape))
        return compile_catalogue(*args, **kwargs)

    monkeypatch.setattr(inspection, "compile_selected_step", tracked_compile)
    monkeypatch.setattr(inspection, "_compile_and_run_catalogue", tracked_catalogue)
    report = inspection.inspect_boundary(
        replace(_boundary_config(), turn=2, preset_actions=(28, 7))
    )

    assert compile_count == 1
    assert execution_count == 2
    assert catalogue_count == 1
    assert catalogue_shapes == [((1, 49), (1, 49))]
    assert [(int(before.turn[0]), int(after.turn[0])) for _, before, after in inputs] == [
        (0, 1),
        (1, 2),
    ]
    assert all(
        jnp.array_equal(observed, expected)
        for observed, expected in zip(
            jax.tree.leaves(inputs[1][0]), jax.tree.leaves(outputs[0])
        )
    )
    assert report.played_actions == (28, 7)
    assert report.replay_boundary == 2
    assert report.timings["selected_step_compilation"] > 0.0
    assert report.timings["prefix_replay"] > 0.0
    assert report.hsm_call_count == 1
    bob = {
        belief["hand_slot"]: belief
        for belief in report.beliefs
        if belief["seat"] == 1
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
            assert _note(belief, "Trash")["identity_mask"] == grounded & (green_one | (1 << 20))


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
    labels = {
        (belief["seat"], belief["hand_slot"]): [
            note["label"] for note in belief["notes"]
        ]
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
    bad_grounded = [
        coordinate
        for coordinate, order in labels.items()
        if not order or order[0] != "Grounded"
    ]
    generic_beliefs = [
        coordinate
        for coordinate, order in labels.items()
        if any(label not in _CARD_NOTE_ORDER for label in order)
    ]
    mismatches = {
        coordinate: {
            label: (beliefs[coordinate].get(label), mask)
            for label, mask in wanted.items()
            if beliefs[coordinate].get(label) != mask
        }
        for coordinate, wanted in expected.items()
    }

    failures = {}
    if document["schema"] != "hsm-profiler-boundary-v6":
        failures["schema"] = document["schema"]
    if report.hsm_call_count != 1:
        failures["hsm_call_count"] = report.hsm_call_count
    if bad_grounded:
        failures["cards_without_grounded_first"] = bad_grounded
    if generic_beliefs:
        failures["generic_belief_rows"] = generic_beliefs
    if any(mismatches.values()):
        failures["belief_mismatches"] = mismatches

    assert not failures, repr(failures)


@pytest.mark.jax
def test_compiled_prefix_replay_matches_direct_selected_step() -> None:
    """Compilation changes scheduling but not the real replay transition."""

    from obl.obl_train.conventions.h_group.profiler.execution import (
        compile_selected_step,
    )
    from obl.obl_train.conventions.h_group.profiler.inspection import _replay_prefix

    environment = jaxmarl.make("hanabi", num_agents=5)
    _, authority = environment.reset(key_from_game_seed(0))
    topology = Topology.standard(5)
    machine = HSM(topology)
    batched_authority = jax.tree.map(lambda value: value[None], authority)
    state = machine.initialize(batched_authority)
    compiled = compile_selected_step(machine, state, batched_authority)
    arguments = (
        environment,
        authority,
        state,
        (28,),
        runtime_key_from_game_seed(0),
    )
    compiled_result = _replay_prefix(
        arguments[0], compiled, *arguments[1:]
    )
    direct_result = _replay_prefix(
        arguments[0], machine.step_selected, *arguments[1:]
    )

    assert all(
        jnp.array_equal(observed, expected)
        for observed, expected in zip(
            jax.tree.leaves(compiled_result), jax.tree.leaves(direct_result)
        )
    )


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
def test_rich_profile_evidence_reduces_to_narrow_headers_in_one_call() -> None:
    """Profiler evidence comes from the catalogue call behind each header."""

    report = inspect_boundary(_boundary_config())

    assert report.hsm_call_count == 1
    for action in report.actions:
        rule_follows = action["rule_follows"]
        rule_violations = action["rule_violations"]
        assert len(rule_follows) == 8
        assert len(rule_violations) == 8
        assert action["violations"] is any(rule_violations)
        assert action["follows"] is (any(rule_follows) and not any(rule_violations))
        for field in (
            "known_trash",
            "chop",
            "focus_card_id",
            "focus_slot",
            "direct_route",
            "prompt_route",
            "finesse_route",
            "good_touch",
            "save_principle",
            "play_meaning",
            "five_save_meaning",
            "two_save_meaning",
            "critical_save_meaning",
            "capacity_overflow",
        ):
            assert field in action


@pytest.mark.jax
def test_beliefs_render_authoritative_nonempty_card_notes() -> None:
    """Bob's same-call model renders every named hand in game-state order."""

    report = inspect_boundary(replace(_boundary_config(), turn=1, preset_actions=(19,)))
    output = render_boundary(report)
    labels = {
        note["label"]
        for belief in report.beliefs
        for note in belief["notes"]
    }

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


@pytest.mark.jax
def test_actions_restore_discard_play_and_clue_breakdowns() -> None:
    """Every action kind exposes the same concise algorithmic evidence."""

    report = inspect_boundary(replace(_boundary_config(), turn=1, preset_actions=(28,)))
    actions = {action["action_id"]: action for action in report.actions}
    bob = {
        belief["hand_slot"]: belief
        for belief in report.beliefs
        if belief["seat"] == 1
    }
    rank_ones = sum(1 << identity for identity in range(0, 25, 5))

    for slot in (2, 3):
        assert _note(bob[slot], "Grounded")["identity_mask"] == rank_ones
        assert _note(bob[slot], "Good Touch")["identity_mask"] == rank_ones
    assert _note(bob[3], "Play")["identity_mask"] == rank_ones
    output = render_boundary(report)

    assert tuple(row["heading"] for row in actions[0]["explanations"]) == (
        "Target",
        "Priority",
    )
    assert tuple(
        fact["label"] for row in actions[0]["explanations"] for fact in row["facts"]
    ) == (
        "Known trash",
        "Chop",
        "Trash before chop",
        "Play/clue before first chop",
    )
    assert all(
        tuple(row["heading"] for row in actions[action_id]["explanations"])
        == ("Target", "Priority")
        for action_id in range(4)
    )
    assert tuple(row["heading"] for row in actions[4]["explanations"]) == ("Meaning",)
    assert tuple(fact["label"] for fact in actions[4]["explanations"][0]["facts"]) == (
        "Direct",
        "Prompt",
        "Finesse",
        "Good Touch",
    )
    assert all(
        tuple(row["heading"] for row in actions[action_id]["explanations"])
        == ("Meaning",)
        for action_id in range(4, 8)
    )
    assert tuple(row["heading"] for row in actions[8]["explanations"]) == (
        "Focus",
        "Meaning",
        "Play via",
        "Checks",
    )
    assert actions[8]["explanations"][0]["facts"] == ({"label": "Card 0 (R4)"},)
    assert "  Target: Known trash " in output
    assert "  Priority: Trash before chop " in output
    assert "  Meaning: Direct " in output
    assert "Play/clue before first chop —" in output
    assert "  Focus: Card 0 (R4)" in output
    assert "  Meaning: Play " in output
    assert "  Play via: Direct " in output
    assert "  Checks: Good Touch " in output
    assert output.count("✗ VIOLATES") == sum(
        action["violations"] for action in report.actions
    )


@pytest.mark.jax
def test_reset_boundary_unsupported_plays_are_violations() -> None:
    """Every legal play without a convention response is invalid."""

    report = inspect_boundary(_boundary_config())
    actions = {action["action_id"]: action for action in report.actions}

    for action_id in range(4, 8):
        assert actions[action_id]["follows"] is False
        assert actions[action_id]["violations"] is True


@pytest.mark.jax
def test_seed_zero_action_29_is_unique_two_save() -> None:
    """Alice's opening rank-2 clue to Bob is a clean 2 Save."""

    report = inspect_boundary(_boundary_config())
    action = next(item for item in report.actions if item["action_id"] == 29)

    assert action["focus_slot"] == 0
    assert action["explanations"][0]["facts"] == ({"label": "Card 0 (Y2)"},)
    assert action["play_meaning"] is False
    assert action["direct_route"] is False
    assert action["prompt_route"] is False
    assert action["finesse_route"] is False
    assert action["good_touch"] is True
    assert action["two_save_meaning"] is True
    assert action["save_principle"] is True
    assert action["follows"] is True
    assert action["violations"] is False
    assert action["capacity_overflow"] is False

    output = render_boundary(report)
    assert "Clue 2 to Bob (29)  ✓ FOLLOWS" in output
    assert "  Meaning: Play ✗, 5 Save ✗, 2 Save ✓, Critical Save ✗" in output
    assert "  Checks: Good Touch ✓, Save Principle ✓" in output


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
def test_following_play_blocks_later_early_game_chop_discard() -> None:
    """Bob must use a following play before making the first chop discard."""

    config = replace(_boundary_config(), turn=1, preset_actions=(28,))
    discard = next(
        action
        for action in inspect_boundary(config).actions
        if action["action_id"] == 0
    )
    checks = discard["explanations"][1]["facts"]

    assert {fact["label"]: fact["established"] for fact in checks} == {
        "Trash before chop": True,
        "Play/clue before first chop": False,
    }
    assert discard["follows"] is False
    assert discard["violations"] is True


@pytest.mark.jax
def test_prompt_clues_require_actor_known_prerequisites() -> None:
    """A hidden card's possible identity is not proof of Prompt support."""

    config = replace(_boundary_config(), turn=1, preset_actions=(28,))
    actions = {
        action["action_id"]: action for action in inspect_boundary(config).actions
    }

    for action_id in (11, 29, 34):
        action = actions[action_id]
        assert action["prompt_route"] is False
        assert action["play_meaning"] is False
        assert action["follows"] is False
        assert action["violations"] is True


@pytest.mark.jax
def test_actions_are_recipient_major_with_group_separators() -> None:
    """Host display groups each recipient's color and rank clues together."""

    report = inspect_boundary(_boundary_config())
    action_ids = {action["action_id"] for action in report.actions}
    color_start = 2 * report.hand_size
    rank_start = color_start + 5 * (report.num_players - 1)
    expected = [*range(report.hand_size), *range(report.hand_size, color_start)]
    for recipient in range(report.num_players - 1):
        expected.extend(
            range(color_start + 5 * recipient, color_start + 5 * (recipient + 1))
        )
        expected.extend(
            range(rank_start + 5 * recipient, rank_start + 5 * (recipient + 1))
        )
    expected = [action_id for action_id in expected if action_id in action_ids]

    assert [action["action_id"] for action in report.actions] == expected

    lines = render_boundary(report).splitlines()
    header_indices = [
        index
        for index, line in enumerate(lines)
        if re.match(r"^(?:Discard|Play|Clue) .+ \(\d+\)(?:  .+)?$", line)
    ]

    def group(action_id: int) -> int:
        if action_id < report.hand_size:
            return 0
        if action_id < color_start:
            return 1
        base = color_start if action_id < rank_start else rank_start
        return 2 + (action_id - base) // 5

    for previous, current in zip(header_indices[:-1], header_indices[1:], strict=True):
        previous_id = int(re.search(r"\((\d+)\)", lines[previous]).group(1))
        current_id = int(re.search(r"\((\d+)\)", lines[current]).group(1))
        separated = "" in lines[previous + 1 : current]
        assert separated is (group(previous_id) != group(current_id))


@pytest.mark.jax
def test_boundary_text_restores_full_context_and_keeps_compact_appendix() -> None:
    """Reader coordinates return without changing the new technical appendix."""

    report = inspect_boundary(_boundary_config())
    output = render_boundary(report)

    assert (
        "RUN CONTEXT\n"
        "───────────\n"
        "Status: completed successfully\n"
        "Reproducible run number: 0\n"
        "Game number within the run: 0\n"
        "Reproducible game number: 0\n"
        "Played actions: none\n"
        "Inspected state: boundary 0\n"
        "Players: 5\n"
        "Observer: Alice — seat 0 — Player 2\n"
        "Acting now: Alice — seat 0 — Player 2\n"
        "Turn order: Alice → Bob → Cathy → Donald → Emily"
    ) in output
    assert "ACTIONS\n───────\nActor: Alice\n\n" in output
    appendix = output.split("TECHNICAL APPENDIX\n──────────────────\n", maxsplit=1)[1]
    assert appendix.splitlines()[:4] == [
        f"HSM state bytes per game: {report.hsm_state_bytes}",
        f"Legal action count: {report.legal_action_count}",
        f"Existing capacity overflow: {report.existing_capacity_overflow}",
        "HSM catalogue calls: 1",
    ]
    assert tuple(
        line.split(":", maxsplit=1)[0] for line in appendix.splitlines()[4:11]
    ) == (
        "Initialization time",
        "Selected-step compilation time",
        "Warm prefix replay time",
        "Catalogue compilation time",
        "Catalogue HSM call time",
        "Host projection time",
        "Rendering time",
    )
    assert all(
        re.fullmatch(r"[^:]+: \d+\.\d{6} s", line)
        for line in appendix.splitlines()[4:11]
    )


def test_terminal_presents_coloured_panels_and_width_safe_wrapping(
    monkeypatch,
) -> None:
    """Interactive output restores panels, semantic colours, and safe wrapping."""

    from obl.obl_train.conventions.h_group.profiler.terminal import present

    stream = _FakeTerminal(tty=True)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)

    present(_TERMINAL_REPORT, success=True)
    output = stream.getvalue()
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output)

    assert "\x1b[34m╭─ \x1b[0m\x1b[1;37mRUN CONTEXT\x1b[0m" in output
    assert "\x1b[1;31mR1\x1b[0m" in output
    assert "\x1b[1;33mY2\x1b[0m" in output
    assert "\x1b[1;32mG3\x1b[0m" in output
    assert "\x1b[1;97mW4\x1b[0m" in output
    assert "\x1b[1;34mB5\x1b[0m" in output
    assert "\x1b[32m✓ FOLLOWS\x1b[0m" in output
    assert "\x1b[31m✗\x1b[0m" in output
    assert "\x1b[2;37m  Checks:" in output
    assert "Clue Green to Bob \x1b[2;37m(10)\x1b[0m" in output
    assert "\x1b[2;37m(R1)\x1b[0m" not in output
    assert "\x1b[34m╰" in output
    assert max(map(len, plain.splitlines())) <= 79
    assert "  Grounded: R1,Y2,G3,W4,B5,R2,Y3,G4,W5,B1,R3,Y4,G5," in plain


@pytest.mark.parametrize(
    ("tty", "term", "environment"),
    (
        (False, "xterm-256color", {}),
        (True, "xterm-256color", {"CI": "1"}),
        (True, "xterm-256color", {"NO_COLOR": "1"}),
        (True, "dumb", {}),
    ),
)
def test_terminal_uses_plain_output_when_colour_is_disabled(
    monkeypatch, tty: bool, term: str, environment: dict[str, str]
) -> None:
    """Noninteractive and explicitly disabled output remains byte-for-byte plain."""

    from obl.obl_train.conventions.h_group.profiler.terminal import present

    stream = _FakeTerminal(tty=tty)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setenv("TERM", term)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    present(_TERMINAL_REPORT, success=True)

    assert stream.getvalue() == _TERMINAL_REPORT


@pytest.mark.jax
def test_boundary_command_prints_forward_catalogue_without_search(capsys) -> None:
    """Boundary inspection retains useful sections and removes search output."""

    status = main(
        [
            "--inspect-boundary",
            "--num-players",
            "2",
            "--seed",
            "0",
            "--turn",
            "0",
        ]
    )
    output = capsys.readouterr().out

    assert status == 0
    for heading in (
        "HANABI CONVENTION PROFILER",
        "RUN CONTEXT",
        "GAME STATE",
        "BELIEF",
        "ACTIONS",
        "TECHNICAL APPENDIX",
    ):
        assert heading in output
    assert "HSM catalogue calls: 1" in output
    assert "HSM SEARCH" not in output
    action_section = output.split("ACTIONS\n───────\n", maxsplit=1)[1].split(
        "\nTECHNICAL APPENDIX", maxsplit=1
    )[0]
    printed_ids = {
        int(match.group(1))
        for line in action_section.splitlines()
        if (match := re.search(r"\((\d+)\)", line)) is not None
    }
    environment = jaxmarl.make("hanabi", num_agents=2)
    _, authority = environment.reset(key_from_game_seed(0))
    acting_seat = int(jnp.argmax(authority.cur_player_idx))
    acting_roster = int(authority.seat_order[acting_seat])
    legal = environment.get_legal_moves(authority)[
        environment.agents[acting_roster]
    ].astype(jnp.bool_)
    expected_ids = set(map(int, jnp.nonzero(legal)[0].tolist()))

    assert printed_ids == expected_ids


@pytest.mark.jax
def test_selected_timing_reports_one_hsm_call_per_synchronized_turn() -> None:
    """The timed rollout exposes exactly one selected HSM call per turn row."""

    document = time_rollout(
        ProfilerConfig(
            inspect_boundary=False,
            num_games=2,
            num_players=2,
            disable_hsm=False,
            seed=0,
            game_index=0,
            turn=0,
            preset_actions=(),
            json_output=None,
        )
    )
    result = document["result"]

    assert document["schema"] == "hsm-profiler-selected-rollout-v2"
    assert result["hsm_enabled"] is True
    assert result["hsm_call_count"] == len(result["timed_turns"])
    assert result["hsm_call_count"] == max(
        game["action_count"] for game in result["games"]
    )
