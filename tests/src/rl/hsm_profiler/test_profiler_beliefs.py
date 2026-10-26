# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check profiler reader coordinates, report fields, and rendered card notes."""

import dataclasses
import jax
import numpy as np
import pytest
from hanabi_live import profiler_notes
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import compilation
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import report_text
from tests.src.rl.hsm_profiler import (
    profiler_test_support as profiler_cases,
)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    BoundaryReportInputs,
    advance_following,
    assert_runtime_complete,
    catalogue_for,
    inspect_scenario_report,
    runtime_for,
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

    assert document["schema"] == "hsm-profiler-boundary-v12"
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


def _genuine_belief_report(seed: int, actions: tuple[int, ...]):
    """Generate one report from actual accepted moves and one public inspection.

    Args:
        seed: Actual public game seed used only to arrange the genuine history.
        actions: Independently reviewed accepted moves preceding the boundary.

    Returns:
        Current canonical report generated by the shared production runtime.
    """
    # Reuse executable geometry, then clear every game-specific record before
    # advancing the real history. The report receives no captured card notes.
    runtime = runtime_for(5)
    runtime.reset(seed)
    advance_following(runtime, actions)
    report = runtime.inspect()
    assert_runtime_complete(runtime)
    assert report.hsm_call_count == 1
    assert report.snapshot["boundary"] == len(actions)
    return report


def _reported_note_masks(report):
    """Read each current reported category without manufacturing missing notes.

    Args:
        report: Actual canonical boundary report generated from a real history.

    Returns:
        Coordinate-to-category mapping of the produced identity words.
    """
    # Grounded stays first and every displayed category must contain a fact.
    for belief in report.beliefs:
        labels = [note["label"] for note in belief["notes"]]
        assert labels[0] == "Grounded"
        assert set(labels) <= set(profiler_cases.CARD_NOTE_ORDER)
        assert all(note["identity_mask"] > 0 for note in belief["notes"])
    return {
        (belief["seat"], belief["hand_slot"]): {
            note["label"]: note["identity_mask"] for note in belief["notes"]
        } for belief in report.beliefs
    }


@pytest.mark.jax
def test_genuine_yellow_play_keeps_literal_and_meaning_notes_separate() -> None:
    """Retain historical beliefs147's exact focused, side and partial-Trash notes."""
    # Three actual approved moves establish the public Green1 and Yellow clue.
    # Literal yellow possibilities must survive its stronger useful meanings.
    report = _genuine_belief_report(0, (28, 7, 9))
    beliefs = _reported_note_masks(report)
    yellow, ones = 992, 1 | (1 << 5) | (1 << 10) | (1 << 15) | (1 << 20)
    expected = {
        (3, 0): {"Grounded": yellow, "Good Touch": 32, "Play": 32, "Trash": None},
        (3, 2): {"Grounded": yellow, "Good Touch": 960, "Trash": 32},
        (1, 2): {"Grounded": ones, "Good Touch": 1 | (1 << 15) | (1 << 20),
                 "Trash": 32 | 1024},
    }
    for coordinate, wanted in expected.items():
        for label, word in wanted.items():
            if label == "Trash":
                expendable = beliefs[coordinate].get("Trash", 0) | beliefs[coordinate].get("Duplicated", 0)
                assert expendable == (word or 0), coordinate
            else:
                assert beliefs[coordinate].get(label) == word, (coordinate, label)

    # Old Trash combined public dead cards and independent duplicate suppliers.
    # Retain that exact union while checking both current categories separately.
    for coordinate, notes in beliefs.items():
        duplicated = 0 if coordinate == (3, 0) else 32 | (0 if coordinate[0] == 1 else 1 << 20)
        assert notes.get("Trash") == (notes["Grounded"] & 1024 or None), coordinate
        assert notes.get("Duplicated") == (notes["Grounded"] & duplicated or None), coordinate
        if coordinate not in expected:
            redundant = 32 | 1024 | (0 if coordinate[0] == 1 else 1 << 20)
            expendable = notes.get("Trash", 0) | notes.get("Duplicated", 0)
            assert expendable == notes["Grounded"] & redundant, coordinate
    document = report_lib.structured_boundary(report)
    assert document["schema"] == "hsm-profiler-boundary-v12"
    assert document["result"]["snapshot"] == report.snapshot


@pytest.mark.jax
def test_genuine_unique_blue_five_remains_hidden_only_from_its_owner() -> None:
    """Keep historical beliefs179's unique visible-copy observer counterexample."""
    # The actual seed-one deal holds its only B5 in Donald's original first slot.
    # Every other owner's self knowledge can see that exhausted physical copy.
    report = _genuine_belief_report(1, ())
    masks = _reported_note_masks(report)
    assert report.authority_hands[3]["cards"][0]["physical_identity"] == "B5"
    assert report.snapshot["hands"][3]["cards"][0]["card_id"] == 12
    for seat in (0, 1, 2, 4):
        assert all(masks[(seat, slot)]["Grounded"] & (1 << 24) == 0
                   for slot in range(4))
    assert all(masks[(3, slot)]["Grounded"] & (1 << 24) for slot in range(4))


@pytest.mark.jax
def test_genuine_rank_one_clue_distinguishes_focus_play_from_side_touch() -> None:
    """Preserve historical beliefs208's two permissions and four refusing controls."""
    # Bob's side and focus keep exactly the same literal rank-one uncertainty.
    # Only the original focus carries Direct; both safe cards may still play.
    report = _genuine_belief_report(0, (28,))
    masks = _reported_note_masks(report)
    ones = 1 | (1 << 5) | (1 << 10) | (1 << 15) | (1 << 20)
    assert set(masks[(1, 2)]) == {"Grounded", "Good Touch"}
    assert set(masks[(1, 3)]) == {"Grounded", "Good Touch", "Play"}
    assert masks[(1, 2)]["Grounded"] == ones
    assert masks[(1, 3)]["Grounded"] == ones
    rows = {row["action_id"]: row for row in report.actions}
    assert [rows[action]["follows"] for action in range(4, 8)] == [False, False, True, True]
    assert [rows[action]["violations"] for action in range(4, 8)] == [True, True, False, False]
    for action, direct in ((6, False), (7, True)):
        facts = {fact["label"]: fact["established"]
                 for fact in rows[action]["explanations"][0]["facts"]}
        assert facts == {"Direct": direct, "Prompt": False, "Finesse": False,
                         "Good Touch": True}


@pytest.mark.jax
def test_genuine_play_keeps_partial_trash_out_of_whole_card_flags() -> None:
    """Keep historical beliefs308's exact remaining notes and live Purple alias."""
    # Bob plays the original Green1 focus. The surviving rank-one side card
    # excludes G1 only from usefulness, while literal possibility still keeps it.
    report = _genuine_belief_report(0, (28, 7))
    masks = _reported_note_masks(report)
    ones = 1 | (1 << 5) | (1 << 10) | (1 << 15) | (1 << 20)
    assert masks[(1, 2)]["Grounded"] == ones
    assert masks[(1, 2)]["Good Touch"] == ones ^ 1024
    assert masks[(1, 2)]["Trash"] == 1024
    assert masks[(1, 3)]["Trash"] == 1024
    assert "Good Touch" not in masks[(1, 3)]

    # Source seed_zero_identity19 shares this exact genuine prefix. Historical
    # G1 remains possible in every observer scope, while only its useful live
    # One alternatives support the independent Good Touch playability proof.
    state = runtime_for(5).state
    assert int(state.hand_card_ids[0, 1, 2]) == 6
    assert ((state.ready.support_masks[0, :, 1, 2] & 1024) != 0).tolist() == [True] * 5
    useful = state.ready.good_touch_masks[0, :, 1, 2]
    assert ((useful != 0) & ((useful & (ones ^ 1024)) == useful)).tolist() == [True] * 5
    actions = {row["action_id"]: row for row in report.snapshot["actions"]}
    assert actions[29]["prompt_route"] is False
    assert actions[44]["prompt_route"] is False
    assert actions[44]["meaning_identities"]["delayed_play"] == ["R2", "Y2", "W2", "B2"]
    for (seat, _), notes in masks.items():
        if seat != 1:
            assert notes.get("Trash", 0) == notes["Grounded"] & 1024
            assert notes.get("Duplicated", 0) == notes["Grounded"] & (1 << 20)
            expendable = notes.get("Trash", 0) | notes.get("Duplicated", 0)
            assert expendable == notes["Grounded"] & (1024 | (1 << 20))
        else:
            assert notes.get("Duplicated", 0) == 0
    bob = report.snapshot["hands"][1]["cards"]
    assert [profiler_notes.format_card_note(card) for card in bob] == [
        "", "", "r1,y1,p1,b1", "",
    ]
    assert not any(belief["known_trash"] for belief in report.beliefs)
    _assert_original_untouched_note_controls(report.snapshot)


def _assert_original_untouched_note_controls(snapshot):
    """Keep source seed_zero_compact_notes11's full original note controls.

    Args:
        snapshot: Actual canonical snapshot after the genuine Rank1 and G1 play.
    """
    # Broad diagnostic duplication never writes a note on an untouched card.
    # Bob's negative clue also stays separate from his positive original side.
    for seat in (0, 2, 3, 4):
        for card in snapshot["hands"][seat]["cards"]:
            assert card["meanings"]["duplicated"] == ["B1"]
            assert not card["literal_clued"]
            assert card["note_identities"] == []
            assert profiler_notes.format_card_note(card) == ""
    bob = snapshot["hands"][1]["cards"]
    for slot in (0, 1):
        assert not bob[slot]["literal_clued"]
        assert "B1" not in bob[slot]["grounded"]
        assert bob[slot]["note_identities"] == []
    assert bob[2]["literal_clued"]
    assert bob[2]["note_identities"] == ["R1", "Y1", "W1", "B1"]
    assert bob[3]["physical_identity"] == "B5"
    assert bob[3]["meanings"]["trash"] == ["G1"]
    assert not bob[3]["known_trash"]


def _inspect_measured_runtime(runtime):
    """Read one actual runtime through the measured host report adapter.

    Args:
        runtime: Genuine five-player runtime carrying its returned state.

    Returns:
        Actual report with measured array bytes and one observed catalogue call.
    """
    # Only the authority gains a batch axis. This immutable adapter borrows the
    # real arrays and environment; it is neither another world nor saved answers.
    inputs = BoundaryReportInputs(runtime.state,
        boundary_inspection.batch(runtime.authority), runtime.environment)
    calls = []

    def calculate(*arguments):
        """Count one real catalogue execution without replacing any calculation.

        Args:
            *arguments: Actual state, authority and canonical action legality.

        Returns:
            The unchanged actual current profiler result.
        """
        # Report metadata alone does not prove that only one calculation ran.
        calls.append(True)
        return catalogue_for(5)(*arguments)

    completed = inspect_scenario_report(inputs, runtime.played_actions, calculate,
                                         measure_state=True)
    assert calls == [True]
    assert completed.hsm_call_count == 1
    return completed


@pytest.mark.jax
def test_rank_two_reserves_original_green_two_and_separates_its_expendable_side():
    """Keep single-useful233's real reservation, exact notes and final verdicts."""
    # The original accepted history reaches boundary26. The final Rank2 clue
    # differs from the approved next move and is genuinely evaluated and chosen.
    prefix = (28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0,
              7, 4, 23, 31, 6, 2, 7, 29, 7, 5, 2, 13, 0)
    runtime = runtime_for(5)
    runtime.reset(0)
    advance_following(runtime, prefix)
    before = runtime.inspect()
    clue = next(row for row in before.actions if row["action_id"] == 29)
    assert clue["follows"] is True and clue["violations"] is False
    assert clue["good_touch"] is True and clue["focus_slot"] == 3
    assert clue["play_meaning"] is True and clue["direct_route"] is True
    advance_following(runtime, (29,))
    leaves = [np.asarray(value).copy() for value in jax.tree.leaves(runtime.state)]
    after = _inspect_measured_runtime(runtime)

    # The original focus reserves useful G2. Its side card may be four twos,
    # but three are publicly dead and the remaining G2 is independently supplied.
    cards = {row["hand_slot"]: row for row in after.beliefs if row["seat"] == 2}
    assert profiler_cases.note(cards[3], "Good Touch")["identity_mask"] == 2048
    assert profiler_cases.note(cards[3], "Play")["identity_mask"] == 2048
    expected = {"Grounded": 67650, "Trash": 65602, "Duplicated": 2048}
    assert {note["label"]: note["identity_mask"] for note in cards[2]["notes"]} == expected
    actions = {row["action_id"]: row for row in after.actions}
    assert actions[7]["follows"] is True
    assert actions[6]["violations"] is True
    assert actions[2]["follows"] is True and actions[2]["known_trash"] is True
    assert not after.existing_capacity_overflow
    assert_runtime_complete(runtime)
    assert after.hsm_state_bytes == sum(value.nbytes for value in leaves)
    for original, current in zip(leaves, jax.tree.leaves(runtime.state), strict=True):
        np.testing.assert_array_equal(original, current)
    assert ("Card 2 (R2):\n  Grounded: R2,Y2,G2,W2\n  Trash: R2,Y2,W2\n"
            "  Duplicated: G2\n  Clued ✓\nCard 3") in report_text.render_boundary(after)


@pytest.mark.jax
def test_opening_discard_report_keeps_valuable_actions_and_independent_reasons():
    """Keep profiler-discard121's complete real boundary-four decision controls."""
    # The genuine opening leaves Emily a permitted valuable clue. Availability
    # blocks every opening discard even though original slot0 is still Chop.
    completed = _genuine_belief_report(0, (28, 7, 9, 4))
    actions = {row["action_id"]: row for row in completed.actions}
    for action in (14, 34, 27, 44):
        assert actions[action]["follows"] is True
        assert actions[action]["minimum_value"] is True
    assert actions[33]["follows"] is True
    assert actions[33]["minimum_value"] is False
    assert actions[0]["chop"] is True
    assert actions[0]["known_trash"] is False
    assert actions[0]["trash_before_chop"] is True

    # Canonical facts and each human explanation describe that same frozen
    # refusal. Neither the factual Chop nor its discard priority is erased.
    document = report_lib.structured_boundary(completed)
    assert document["schema"] == "hsm-profiler-boundary-v12"
    snapshot = document["result"]["snapshot"]
    assert snapshot["early_game_active"] is True
    assert snapshot["actions_available"] is True
    for action_id in range(4):
        action = actions[action_id]
        canonical = snapshot["actions"][action_id]
        assert all(action[key] == value for key, value in canonical.items())
        assert action["follows"] is False and action["violations"] is True
        assert action["early_game_active"] is True
        assert action["actions_available"] is True
        assert "early_game_blocked" not in action
        assert tuple(row["heading"] for row in action["explanations"]) == ("Target", "Checks")
    assert completed.hsm_call_count == 1
    assert not completed.existing_capacity_overflow
    output = report_text.render_boundary(completed)
    assert "Early game ✓, Actions available ✓" in output
    assert "Blocked:" not in output


@pytest.fixture(scope="module")
def original_discard_reports():
    """Capture the original discard checkpoints from one actual public replay.

    Returns:
        Immutable produced reports keyed by each independently reviewed boundary.
    """
    # The original late history differs from the approved selected continuation.
    # These legal events use their actual trust, without presuming compliance.
    prefix = (
        28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23,
        31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32, 1, 47,
        4, 4, 5, 1, 4, 0, 6, 16, 31, 7, 47, 4, 4,
    )
    runtime = runtime_for(5)
    runtime.reset(0)
    reports = {}
    for boundary, action in enumerate(prefix, 1):
        runtime.advance(action)
        assert_runtime_complete(runtime)
        if boundary in (7, 8, 11, 13, 14, 16, 45):
            reports[boundary] = runtime.inspect()
    return reports


def _assert_original_discard_reasons(action, canonical, chop, early_game, available):
    """Compare an original human discard explanation with its frozen facts.

    Args:
        action: Actual human report row including the same-call explanation groups.
        canonical: The corresponding actual canonical action record.
        chop: Independently reviewed original Chop slot at this checkpoint.
        early_game: Independently expected retained opening phase.
        available: Independently expected valuable-play/clue availability.
    """
    # Keep factual Chop and priority visible even when Early Game blocks it.
    # The original source has no known expendable card at these checkpoints.
    selected_chop = action["action_id"] == chop
    assert all(action[key] == value for key, value in canonical.items())
    assert [row["heading"] for row in action["explanations"]] == ["Target", "Checks"]
    facts = {fact["label"]: fact["established"]
             for row in action["explanations"] for fact in row["facts"]}
    assert facts == {
        "Known trash": False, "Chop": selected_chop,
        "Trash discard order": selected_chop, "Early game": early_game,
        "Actions available": available,
    }
    assert [fact["label"] for fact in action["explanations"][1]["facts"]] == [
        "Trash discard order", "Early game", "Actions available",
    ]
    assert action["early_game_active"] is early_game
    assert action["actions_available"] is available
    assert action["follows"] is (selected_chop and not (early_game and available))
    assert action["violations"] is (not selected_chop or (early_game and available))


@pytest.mark.jax
def test_original_late_discard_report_keeps_the_lowest_trash_priority(original_discard_reports):
    """Keep profiler-discard81's four targets, unique priority and printed facts.

    Args:
        original_discard_reports: Genuine same-call reports from the original prefix.
    """
    # Preserve the original branch's three expendable cards and one allowed
    # lowest slot. Keep current public Trash and Duplicated separate in failures.
    completed = original_discard_reports[45]
    actions = {row["action_id"]: row for row in completed.actions}
    discarded = [actions[slot] for slot in range(4)]
    trash = [False, True, True, True]
    allowed = [False, True, False, False]
    assert [row["known_trash"] for row in discarded] == trash
    categories = [(card["meanings"]["trash"], card["meanings"]["duplicated"])
                  for card in completed.snapshot["hands"][0]["cards"]]
    assert [row["follows"] for row in discarded] == allowed, categories
    assert [row["violations"] for row in discarded] == [True, False, True, True]
    assert [row["trash_before_chop"] for row in discarded] == allowed
    assert actions[4]["follows"] is True and actions[4]["violations"] is False
    snapshot = report_lib.structured_boundary(completed)["result"]["snapshot"]
    for slot, action in enumerate(discarded):
        canonical = snapshot["actions"][slot]
        assert all(action[key] == value for key, value in canonical.items())
        facts = {fact["label"]: fact["established"]
                 for row in action["explanations"] for fact in row["facts"]}
        assert facts["Known trash"] is trash[slot]
        assert facts["Trash discard order"] is allowed[slot]
    output = report_text.render_boundary(completed)
    assert output.count("Known trash ✓") == 3
    assert output.count("Trash discard order ✓") == 1
    assert output.count("Trash discard order ✗") == 3
    assert not completed.existing_capacity_overflow
    assert completed.hsm_call_count == 1


@pytest.mark.jax
@pytest.mark.parametrize(
    "boundary,chop,early_game,available", (
        (7, 0, True, True), (8, 3, True, True), (11, 0, True, True),
        (13, 2, False, True), (14, 2, False, True), (16, 0, False, False),
    ),
)
def test_original_discard_checkpoints_keep_each_phase_and_explanation(
    original_discard_reports, boundary, chop, early_game, available,
):
    """Retain all six profiler-discard175 checkpoints and independent controls.

    Args:
        original_discard_reports: Reports produced by the genuine original replay.
        boundary: Exact historical completed-move count selecting the checkpoint.
        chop: Independently expected current Chop slot.
        early_game: Independently expected original opening phase.
        available: Independently expected valuable play or clue availability.
    """
    # The same generated boundary feeds canonical publication and human rows.
    # A tempo clue may Follow without becoming a valuable Early Game alternative.
    completed = original_discard_reports[boundary]
    snapshot = report_lib.structured_boundary(completed)["result"]["snapshot"]
    assert snapshot["early_game_active"] is early_game
    assert snapshot["actions_available"] is available
    discards = [row for row in completed.actions if row["action_id"] < 4]
    assert len(discards) == 4
    for action in discards:
        _assert_original_discard_reasons(action, snapshot["actions"][action["action_id"]],
                                         chop, early_game, available)
    output = report_text.render_boundary(completed)
    for obsolete in ("Blocked:", "Priority:", "Play/clue before first chop"):
        assert obsolete not in output
    assert not completed.existing_capacity_overflow
    assert completed.hsm_call_count == 1
    if boundary == 16:
        tempo = next(row for row in completed.actions if row["action_id"] == 11)
        assert tempo["follows"] is True
        assert tempo["minimum_value"] is False
