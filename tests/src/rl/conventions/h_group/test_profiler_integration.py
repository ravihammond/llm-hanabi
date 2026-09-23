# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve semantic evidence and action verdicts through profiler inspection."""

from __future__ import annotations

import dataclasses

import pytest

from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import report_text
from tests.src.rl.hsm_profiler import (
    profiler_test_support as profiler_cases,
)


@pytest.mark.jax
def test_rich_profile_evidence_reduces_to_narrow_headers_in_one_call() -> None:
    """Check action headers against their detailed rule evidence.

    Inspect the opening report and require one catalogue HSM call. Compare each
    action's follow and violation flags with its eight rule flags, and check
    that all detailed evidence fields are present.
    """

    # Request detailed evidence and compare its reduced verdicts with the action
    # headers.
    report = boundary_inspection.inspect_boundary(
        profiler_cases.boundary_config()
    )

    assert report.hsm_call_count == 1
    for action in report.actions:
        rule_follows = action["rule_follows"]
        rule_violations = action["rule_violations"]
        assert len(rule_follows) == 8
        assert len(rule_violations) == 8
        assert action["violations"] is any(rule_violations)
        assert action["follows"] is (
            any(rule_follows) and not any(rule_violations)
        )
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
def test_reset_boundary_unsupported_plays_are_violations() -> None:
    """Check that opening plays lack a convention to follow.

    Inspect the four legal play actions at the seed-zero opening. Require each
    action to have a false follow flag and a true violation flag.
    """

    # Inspect opening play candidates and require violations when no convention supports
    # them.
    report = boundary_inspection.inspect_boundary(
        profiler_cases.boundary_config()
    )
    actions = {action["action_id"]: action for action in report.actions}

    for action_id in range(4, 8):
        assert actions[action_id]["follows"] is False
        assert actions[action_id]["violations"] is True


@pytest.mark.jax
def test_seed_zero_action_29_is_unique_two_save() -> None:
    """Check the opening rank-two clue as a two Save.

    Inspect action 29 and compare its yellow-two focus, Save checks, and overall
    follow result. Require no Play route or overflow, then check the printed
    clue and explanation details.
    """

    # Locate the opening rank-two clue and inspect its unique Save explanation.
    report = boundary_inspection.inspect_boundary(
        profiler_cases.boundary_config()
    )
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

    output = report_text.render_boundary(report)
    assert "Clue 2 to Bob (29)  ✓ FOLLOWS" in output
    assert "  Meaning: Play ✗, 5 Save ✗, 2 Save ✓, Critical Save ✗" in output
    assert "  Checks: Good Touch ✓, Good Touch Focus ✓, Save Principle ✓" in output


@pytest.mark.jax
def test_following_play_blocks_later_early_game_chop_discard() -> None:
    """Check that the clued play blocks an early chop discard.

    Replay the opening rank-one clue and inspect Bob's first discard. Keep its
    trash-discard-order check, public phase, and action availability true while
    requiring a violation because a following play is available.
    """

    # Advance to the clued play and check that the later Chop remains blocked.
    config = dataclasses.replace(
        profiler_cases.boundary_config(), turn=1, preset_actions=(28,)
    )
    discard = next(
        action
        for action in boundary_inspection.inspect_boundary(config).actions
        if action["action_id"] == 0
    )
    checks = discard["explanations"][1]["facts"]

    assert {fact["label"]: fact["established"] for fact in checks} == {
        "Trash discard order": True,
        "Early game": True,
        "Actions available": True,
    }
    assert discard["follows"] is False
    assert discard["violations"] is True


@pytest.mark.jax
def test_prompt_clues_require_actor_known_prerequisites() -> None:
    """Keep justified immediate Plays without speculative giver connections.

    Replay the opening rank-one clue and inspect its later clue actions.
    Unsupported clues have no Play meaning; independently justified immediate
    Plays retain their identities without the giver's speculative delayed Plays.
    """

    # Inspect both canonical identities and the action facts used by rendering.
    config = dataclasses.replace(
        profiler_cases.boundary_config(), turn=1, preset_actions=(28,)
    )
    report = boundary_inspection.inspect_boundary(config)
    actions = {
        action["action_id"]: action
        for action in report.actions
    }

    for action_id in (11, 29, 34):
        action = actions[action_id]
        assert action["direct_route"] is False
        assert action["prompt_route"] is False
        assert action["finesse_route"] is False
        assert action["play_meaning"] is False
        assert action["follows"] is False
        assert action["violations"] is True
        assert "meaning_identities" not in report.snapshot["actions"][action_id]

    # An immediate Play cannot justify a different, uncertain prerequisite.
    rendered = report_text.render_boundary(report)
    for action_id, identity in ((14, "Y1"), (25, "G1")):
        action = actions[action_id]
        assert report.snapshot["actions"][action_id]["meaning_identities"] == {
            "immediate_play": [identity],
        }
        assert action["direct_route"] is True
        assert action["play_meaning"] is True
        assert action["good_touch"] is False
        assert action["follows"] is False
        assert action["violations"] is True
        section = rendered.split(action["description"], 1)[1].split("\nClue ", 1)[0]
        assert f"Meaning: Play ✓ ({identity}), 5 Save ✗, 2 Save ✗, Critical Save ✗" in section
        assert "delayed" not in section
