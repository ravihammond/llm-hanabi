# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Exclude foreign and inactive views from HSM clue identity evidence."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import profiler_evidence
from rl.conventions.h_group import rule_hierarchy
from tests.src.rl.conventions.h_group import focus_test_support as test_profiler_focus


@pytest.mark.jax
@pytest.mark.parametrize(
    "proof, has_actor, expected",
    [
        ([True, True, False, False], True, True),
        ([True, False, True, True], True, False),
        ([False, False, True, True], True, False),
        ([True, True, True, True], False, False),
    ],
    ids=["universal", "partial", "foreign-only", "no-actor"],
)
def test_identity_evidence_requires_every_active_giver(proof, has_actor, expected):
    """Require giver agreement before reporting any recipient meaning or route.

    Args:
        proof: Completed focused-clue proof for each interpretation.
        has_actor: Whether the two actor interpretations remain active.
        expected: Whether all five meanings and three routes should survive.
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
    focus_rule = int(rule_hierarchy.RuleKind.FOCUSED_CLUE)
    work.variants.rule_follows = work.variants.rule_follows.at[:, focus_rule].set(
        jnp.asarray(proof)
    )
    plan = analysis.connection_plan
    plan.valid = analysis.connection_lanes
    plan.prerequisite_count = jnp.full((4, 25), 2, dtype=jnp.int8)
    plan.prerequisite_kinds = jnp.broadcast_to(jnp.asarray([
        int(hsm_types.RouteKind.PROMPT), int(hsm_types.RouteKind.FINESSE)
    ], dtype=jnp.int8), (4, 25, 2))

    # Every class uses the same actor filter, including the empty-actor case.
    evidence = profiler_evidence.profile_evidence(
        work, jnp.zeros_like(work.discard.known_trash_by_card)
    )
    masks = [33, 66, 528, 66, 132] if expected else [0] * 5
    assert [int(mask[0, 0]) for mask in evidence.meaning_identities] == masks
    for name in (
        "play_meaning", "five_save_meaning", "two_save_meaning", "critical_save_meaning",
        "direct_route", "prompt_route", "finesse_route",
    ):
        assert getattr(evidence, name).tolist() == [[expected]]


@pytest.mark.jax
@pytest.mark.parametrize("blocking_rule", [
    rule_hierarchy.RuleKind.GOOD_TOUCH, rule_hierarchy.RuleKind.FINESSE_RESPONSE,
])
def test_different_giver_justifications_survive_another_rule_veto(blocking_rule):
    """Keep Play and Save alternatives even when another rule rejects the clue.

    Args:
        blocking_rule: Independent convention rule causing the final rejection.
    """
    # One actor interpretation justifies Play and the other justifies a Two Save.
    work = test_profiler_focus._completed_focus_work()
    analysis = work.variants.analysis
    analysis.direct_play_lanes = analysis.direct_play_lanes.at[0, 0].set(True)
    analysis.save.two_save = analysis.save.two_save.at[1, 1].set(True)
    focus_rule = int(rule_hierarchy.RuleKind.FOCUSED_CLUE)
    work.variants.rule_follows = work.variants.rule_follows.at[:2, focus_rule].set(True)
    work.variants.rule_violations = work.variants.rule_violations.at[
        :2, int(blocking_rule)
    ].set(True)
    work.result = work.result._replace(violations=jnp.asarray([[True]]))

    # The final veto does not erase either independently justified interpretation.
    evidence = profiler_evidence.profile_evidence(
        work, jnp.zeros_like(work.discard.known_trash_by_card)
    )
    assert work.result.follows.tolist() == [[False]]
    assert evidence.rule_violations[0, 0, int(blocking_rule)]
    assert [int(mask[0, 0]) for mask in evidence.meaning_identities] == [1, 0, 0, 2, 0]
    assert evidence.play_meaning.tolist() == [[True]]
    assert evidence.two_save_meaning.tolist() == [[True]]
    assert evidence.direct_route.tolist() == [[True]]


@pytest.mark.jax
@pytest.mark.parametrize("supplier_view", [2, 3], ids=["foreign", "inactive"])
@pytest.mark.parametrize("route_kind", [
    hsm_types.RouteKind.PLAY, hsm_types.RouteKind.PROMPT, hsm_types.RouteKind.FINESSE,
])
def test_irrelevant_views_cannot_add_clue_routes(supplier_view, route_kind):
    """Keep an actor's Save without borrowing another view's connection.

    Args:
        supplier_view: Foreign or inactive interpretation offering a connection.
        route_kind: Connection kind that must not leak into the actor's report.
    """
    # Both actor interpretations justify the Save; only an excluded view has Play.
    work = test_profiler_focus._completed_focus_work()
    analysis = work.variants.analysis
    analysis.save.two_save = analysis.save.two_save.at[:2, 1].set(True)
    focus_rule = int(rule_hierarchy.RuleKind.FOCUSED_CLUE)
    work.variants.rule_follows = work.variants.rule_follows.at[:2, focus_rule].set(True)
    analysis.connection_lanes = analysis.connection_lanes.at[supplier_view, 1].set(True)
    plan = analysis.connection_plan
    plan.valid = analysis.connection_lanes
    plan.prerequisite_count = plan.prerequisite_count.at[supplier_view, 1].set(1)
    plan.prerequisite_kinds = plan.prerequisite_kinds.at[supplier_view, 1, 0].set(
        int(route_kind)
    )

    # Excluded connection facts cannot add a route or a delayed identity.
    evidence = profiler_evidence.profile_evidence(
        work, jnp.zeros_like(work.discard.known_trash_by_card)
    )
    assert [int(mask[0, 0]) for mask in evidence.meaning_identities] == [0, 0, 0, 2, 0]
    for name in ("direct_route", "prompt_route", "finesse_route"):
        assert getattr(evidence, name).tolist() == [[False]]
