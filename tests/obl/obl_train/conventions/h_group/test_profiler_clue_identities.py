# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Expose accepted clue identities through the canonical profiler report."""

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group import profiler_evidence
from obl.obl_train.conventions.h_group.profiler import report as report_lib
from obl.obl_train.conventions.h_group.profiler import report_text
from obl.obl_train.conventions.h_group.profiler.runtime import BoundaryRuntime
from tests.obl.obl_train.conventions.h_group import test_conditional_established_plays
from tests.obl.obl_train.conventions.h_group import test_profiler_focus
from tests.obl.obl_train.conventions.h_group.profiler_test_support import boundary_config


@pytest.fixture(scope="module")
def recipient_runtime():
    """Reuse one three-player production catalogue across arranged boundaries.

    Returns:
        A profiler runtime whose public authority/state fields host each fixture.
    """
    # Every case supplies its own boundary; only the compiled operation is reused.
    return BoundaryRuntime(boundary_config(num_players=3))


def _inspect_arranged_boundary(runtime, authority, state):
    """Inspect a fixture through the same complete production catalogue.

    Args:
        runtime: Reusable three-player profiler.
        authority: Batched engine fixture with names anchored at seat zero.
        state: Matching retained convention state.

    Returns:
        Canonical and terminal report from one ordinary runtime inspection.
    """
    # Only the fixture boundary changes; the runtime owns classification and output.
    runtime.authority = jax.tree.map(lambda value: value[0], authority)
    runtime.state = state
    runtime.first_seat = 0
    return runtime.inspect()


@pytest.mark.jax
def test_report_keeps_immediate_delayed_and_save_identity_sets(recipient_runtime):
    """Serialize and render the accepted recipient meanings from one catalogue.

    Args:
        recipient_runtime: Reusable production profiler for three-player fixtures.
    """
    # Bob's unknown established one supplies three delayed colors beside the
    # immediately playable colors and the independent red/blue Two Saves.
    machine, authority = (
        test_conditional_established_plays._unknown_established_one_boundary()
    )
    report = _inspect_arranged_boundary(
        recipient_runtime, authority, machine.initialize(authority)
    )
    document = report_lib.structured_boundary(report)
    action = document["result"]["snapshot"]["actions"][21]
    assert action["meaning_identities"] == {
        "immediate_play": ["Y2", "G2"],
        "delayed_play": ["R2", "W2", "B2"],
        "two_save": ["R2", "B2"],
    }
    assert document["schema"] == "hsm-profiler-boundary-v11"
    assert report.hsm_call_count == 1
    rendered = report_text.render_boundary(report)
    assert (
        "Meaning: Play ✓ (Y2,G2; delayed R2,W2,B2), "
        "5 Save ✗, 2 Save ✓ (R2,B2), Critical Save ✗"
    ) in rendered


_MEANING_CASES = (
    ("five", 24, {
        "immediate_play": ["Y5", "G5"],
        "delayed_play": ["R5", "W5", "B5"],
        "five_save": ["R5", "W5", "B5"],
    }, "Play ✓ (Y5,G5; delayed R5,W5,B5), 5 Save ✓ (R5,W5,B5), "
       "2 Save ✗, Critical Save ✗"),
    ("critical", 22, {
        "immediate_play": ["Y3", "G3"],
        "delayed_play": ["R3", "W3", "B3"],
        "critical_save": ["R3", "B3"],
    }, "Play ✓ (Y3,G3; delayed R3,W3,B3), 5 Save ✗, 2 Save ✗, "
       "Critical Save ✓ (R3,B3)"),
    ("ordinary", 14, {"immediate_play": ["B1"]},
     "Play ✓ (B1), 5 Save ✗, 2 Save ✗, Critical Save ✗"),
    ("connected", 27, {"delayed_play": ["R3"]},
     "Play ✓ (delayed R3), 5 Save ✗, 2 Save ✗, Critical Save ✗"),
)


def _meaning_boundary(case):
    """Select a previously verified semantic fixture for presentation coverage.

    Args:
        case: Save class, ordinary color clue, or multistage connected Play.

    Returns:
        Batched authority and matching retained HSM state.
    """
    # Reuse independently tested meanings instead of rebuilding convention rules.
    fixtures = test_conditional_established_plays
    if case == "connected":
        _, state, authority = fixtures._two_stage_established_boundary()
        return authority, state
    if case in ("five", "critical"):
        machine, authority, *_ = fixtures._delayed_save_boundary(case)
    else:
        machine, authority = fixtures._unknown_established_one_boundary()
    return authority, machine.initialize(authority)


@pytest.mark.jax
@pytest.mark.parametrize("case, action_id, expected, meaning_text", _MEANING_CASES)
def test_report_renders_each_save_class_and_clues_without_saves(
    recipient_runtime, case, action_id, expected, meaning_text
):
    """Render each accepted set while keeping absent meanings and records sparse.

    Args:
        recipient_runtime: Reusable production profiler.
        case: Independently verified fixture configuration.
        action_id: Canonical clue to inspect.
        expected: Literal expected sparse identity object.
        meaning_text: Exact positive and negative terminal meaning row.
    """
    # The canonical action and terminal row must agree for every Save class and
    # for both immediate-only and delayed-only clues with no Save interpretation.
    authority, state = _meaning_boundary(case)
    report = _inspect_arranged_boundary(recipient_runtime, authority, state)
    actions = report_lib.structured_boundary(report)["result"]["snapshot"]["actions"]
    assert actions[action_id]["meaning_identities"] == expected
    assert f"Meaning: {meaning_text}" in report_text.render_boundary(report)
    topology = recipient_runtime.topology
    for action in actions:
        if (not action["legal"] or action["action_id"] < 2 * topology.hand_size
                or action["action_id"] == topology.noop_action_id):
            assert "meaning_identities" not in action
        if not any(action[key] for key in (
            "play_meaning", "five_save_meaning", "two_save_meaning", "critical_save_meaning"
        )):
            assert "meaning_identities" not in action


@pytest.mark.jax
@pytest.mark.parametrize("has_actor", [True, False], ids=["actor", "no-actor"])
def test_identity_evidence_excludes_foreign_and_inactive_variants(has_actor):
    """Reduce accepted sets using only active interpretations of the actor.

    Args:
        has_actor: Whether the two actor interpretations remain active.
    """
    # Supply distinct accepted identities at the completed-analysis seam. The
    # third row belongs to another observer and the fourth is inactive.
    work = test_profiler_focus._completed_focus_work()
    analysis = work.variants.analysis
    fields = (
        (analysis, "direct_play_lanes", [0, 5, 10, 15]),
        (analysis, "connection_lanes", [1, 6, 11, 16]),
        (analysis.save, "five_save", [4, 9, 14, 19]),
        (analysis.save, "two_save", [1, 6, 11, 16]),
        (analysis.save, "critical_save", [2, 7, 12, 17]),
    )
    for owner, name, identities in fields:
        setattr(owner, name, jax.nn.one_hot(jnp.asarray(identities), 25, dtype=bool))
    active = jnp.asarray([has_actor, has_actor, True, False])
    work.variants.pre.active = active
    work.views.variant_active = active[None]

    # Every class uses the same actor filter, including the empty-actor case.
    evidence = profiler_evidence.profile_evidence(work)
    expected = [33, 66, 528, 66, 132] if has_actor else [0] * 5
    assert [int(mask[0, 0]) for mask in evidence.meaning_identities] == expected
    for name in (
        "play_meaning", "five_save_meaning", "two_save_meaning", "critical_save_meaning"
    ):
        assert getattr(evidence, name).tolist() == [[has_actor]]
