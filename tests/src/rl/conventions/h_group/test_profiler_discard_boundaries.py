# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep canonical and terminal discard facts consistent along a real prefix."""

import pytest

from rl.hsm_profiler import configuration
from rl.hsm_profiler import report as report_lib
from rl.hsm_profiler import report_text
from rl.hsm_profiler import runtime as runtime_lib


def _assert_discard_facts(action, canonical, chop, early_game, actions_available):
    """Compare one displayed discard with canonical facts and expected policy.

    Args:
        action: Displayed discard with its explanation groups.
        canonical: Matching canonical snapshot action.
        chop: Expected Chop slot.
        early_game: Expected public opening phase.
        actions_available: Whether a qualifying play or clue remains.
    """
    # Check the presentation and final verdict against the same reviewed facts.
    early_blocked = early_game and actions_available
    checks = ["Trash discard order", "Early game", "Actions available"]
    assert all(action[key] == value for key, value in canonical.items())
    selected_chop = action["action_id"] == chop
    explanations = action["explanations"]
    assert [row["heading"] for row in explanations] == ["Target", "Checks"]
    facts = {
        fact["label"]: fact["established"]
        for row in explanations
        for fact in row["facts"]
    }
    assert facts["Known trash"] is False
    assert facts["Chop"] is selected_chop
    assert facts["Trash discard order"] is selected_chop
    assert facts["Early game"] is early_game
    assert facts["Actions available"] is actions_available
    assert action["early_game_active"] is early_game
    assert action["actions_available"] is actions_available
    assert [fact["label"] for fact in explanations[1]["facts"]] == checks
    assert action["follows"] is (selected_chop and not early_blocked)
    assert action["violations"] is (not selected_chop or early_blocked)


@pytest.fixture(scope="module")
def reported_boundaries():
    """Replay the reported history and collect selected inspections.

    Create and warm the seed-zero five-player runtime, then advance its real
    action prefix. Save reports at the turns used by the parameterized
    discard checks.

    Returns:
        A dictionary of BoundaryReport values keyed by turns 4, 7, 8, 11, 13,
        14, 16, and 45.
    """
    # Replay the fixed prefix through the production profiler runner.
    prefix = (
        28, 7, 9, 4, 14, 46, 4, 12, 5, 26, 16, 5, 0, 7, 4, 23,
        31, 6, 2, 7, 29, 7, 5, 2, 13, 0, 20, 7, 2, 32, 1, 47,
        4, 4, 5, 1, 4, 0, 6, 16, 31, 7, 47, 4, 4,
    )
    runtime = runtime_lib.BoundaryRuntime(
        configuration.parse_args(
            ["--inspect-boundary", "--num-players", "5", "--seed", "0"]
        )
    )
    runtime.warmup()
    reports = {}
    for turn, action in enumerate(prefix, start=1):
        runtime.advance(action)
        if turn in (4, 7, 8, 11, 13, 14, 16, 45):
            reports[turn] = runtime.inspect()
    return reports


@pytest.mark.jax
def test_reported_known_trash_discards_choose_lowest_slot(reported_boundaries):
    """Allow only Alice's first known-trash discard at boundary 45.

    Args:
        reported_boundaries: Reports from the supplied five-player history.
    """
    # Preserve every trash fact while allowing only slot one's discard.
    report = reported_boundaries[45]
    actions = {row["action_id"]: row for row in report.actions}
    discards = [actions[slot] for slot in range(4)]
    expected_trash = [False, True, True, True]
    expected_follows = [False, True, False, False]
    assert [row["known_trash"] for row in discards] == expected_trash
    assert [row["follows"] for row in discards] == expected_follows
    assert [row["violations"] for row in discards] == [True, False, True, True]
    assert [row["trash_before_chop"] for row in discards] == expected_follows
    assert actions[4]["follows"] is True
    assert actions[4]["violations"] is False

    # Canonical, structured, and rendered explanations must describe one result.
    snapshot = report_lib.structured_boundary(report)["result"]["snapshot"]
    for slot, action in enumerate(discards):
        canonical = snapshot["actions"][slot]
        assert all(action[key] == value for key, value in canonical.items())
        facts = {
            fact["label"]: fact["established"]
            for row in action["explanations"]
            for fact in row["facts"]
        }
        assert facts["Known trash"] is expected_trash[slot]
        assert facts["Trash discard order"] is expected_follows[slot]
    output = report_text.render_boundary(report)
    assert output.count("Known trash ✓") == 3
    assert output.count("Trash discard order ✓") == 1
    assert output.count("Trash discard order ✗") == 3
    assert not report.existing_capacity_overflow
    assert report.hsm_call_count == 1


@pytest.mark.jax
def test_reported_opening_requires_a_valuable_action(reported_boundaries):
    """Reject the opening Chop discard while valuable Play clues remain.

    Args:
        reported_boundaries: Reports from the supplied five-player history.
    """
    # Read the action facts at the known opening boundary.
    report = reported_boundaries[4]
    actions = {row["action_id"]: row for row in report.actions}
    for action_id in (14, 34, 27, 44):
        assert actions[action_id]["follows"] is True
        assert actions[action_id]["minimum_value"] is True
    assert actions[33]["follows"] is True
    assert actions[33]["minimum_value"] is False
    assert actions[0]["chop"] is True
    assert actions[0]["known_trash"] is False
    assert actions[0]["trash_before_chop"] is True
    for action_id in range(4):
        assert actions[action_id]["follows"] is False
        assert actions[action_id]["violations"] is True
    assert report.hsm_call_count == 1
    assert not report.existing_capacity_overflow
    document = report_lib.structured_boundary(report)
    assert document["schema"] == "hsm-profiler-boundary-v11"
    snapshot = document["result"]["snapshot"]
    assert snapshot["early_game_active"] is True
    assert snapshot["actions_available"] is True
    for action in report.actions[:4]:
        canonical = snapshot["actions"][action["action_id"]]
        assert all(action[key] == value for key, value in canonical.items())
        assert action["early_game_active"] is True
        assert action["actions_available"] is True
        assert "early_game_blocked" not in action
        assert tuple(row["heading"] for row in action["explanations"]) == (
            "Target",
            "Checks",
        )
    output = report_text.render_boundary(report)
    assert "Early game ✓, Actions available ✓" in output
    assert "Blocked:" not in output


@pytest.mark.jax
@pytest.mark.parametrize(
    "turn, chop, early_game, actions_available",
    [
        (7, 0, True, True),
        (8, 3, True, True),
        (11, 0, True, True),
        (13, 2, False, True),
        (14, 2, False, True),
        (16, 0, False, False),
    ],
)
def test_reported_discard_boundaries_are_consistent(
    reported_boundaries, turn, chop, early_game, actions_available
):
    """Check real discard reports against their expected Chop and phase.

    Read the chosen replay report and compare every discard's targets, checks,
    and final decision. Check factual phase and availability, explanation labels,
    lack of overflow, and the single catalogue-call count.

    Args:
        reported_boundaries: Shared mapping from selected real-history turns to
            profiler reports.
        turn: Completed-action count selecting the report to check.
        chop: Expected Chop slot in the selected report.
        early_game: Expected public phase after the prefix.
        actions_available: Whether a qualifying play or clue remains.
    """
    # Compare each discard with its phase and availability facts.
    report = reported_boundaries[turn]
    snapshot = report_lib.structured_boundary(report)["result"]["snapshot"]
    assert snapshot["early_game_active"] is early_game
    assert snapshot["actions_available"] is actions_available
    actions = report.actions
    discards = [action for action in actions if action["action_id"] < 4]
    assert len(discards) == 4
    for action in discards:
        canonical = snapshot["actions"][action["action_id"]]
        _assert_discard_facts(action, canonical, chop, early_game, actions_available)
    text = report_text.render_boundary(report)
    assert "Blocked:" not in text
    assert "Priority:" not in text
    assert "Play/clue before first chop" not in text
    assert not report.existing_capacity_overflow
    assert report.hsm_call_count == 1
    if turn == 16:
        tempo_clue = next(row for row in actions if row["action_id"] == 11)
        assert tempo_clue["follows"] is True
        assert tempo_clue["minimum_value"] is False
