# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compare reused omission support with complete independent group traversals."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import batching
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import convention_trash
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
from rl.conventions.h_group import owner_grounding
from rl.conventions.h_group import hsm_types
from tests.src.rl.conventions.h_group import test_redundancy_projection as cases


def _alternative_inputs(scenario):
    """Keep two mutually exclusive supplier identities beside an unrelated card.

    Args:
        scenario: Alternatives, a fact, a restrictive, implied or impossible guard,
            or overflow.

    Returns:
        Original owner-query inputs with the literal witness as their baseline.
    """
    # Every target remains in the real hand, including the focus in the other hand.
    unrestricted = int(hsm_types.FULL_IDENTITY_MASK)
    guard = 4 if scenario in ("guard", "implied_guard") else unrestricted
    case = cases._Case(
        scenario, groups=(((0, 1), 0),),
        domains=(7, 7, 4) if scenario == "implied_guard" else (7, 7, 7),
        records=((2, 4, "good_touch"),) if scenario == "fact" else (),
        guards=(unrestricted, unrestricted, guard),
    )
    state, grid, literal, physical, unreachable = cases._projection_inputs(case)
    first = len(case.records)
    second = first + 1
    fields = {
        name: getattr(state, name).at[0, second].set(getattr(state, name)[0, first])
        for name in state.__dataclass_fields__ if name.startswith("route_")
    }
    state = candidate_storage.update(state, **fields)
    # Either group member may supply its own identity; useful support must be unioned.
    state = state.replace(
        route_group_id=state.route_group_id.at[0, first:second + 1].set(7),
        route_prerequisite_identity_masks=(
            state.route_prerequisite_identity_masks.at[0, second, 0].set(2)
        ),
    )
    if scenario == "reopened":
        # Start from a physically possible hand, then make only this retained
        # observer explanation impossible until the target's guard is omitted.
        state = state.replace(
            variant_guard_masks=state.variant_guard_masks.at[0, 0, 2].set(0)
        )
    comparisons = convention_trash.prepare_redundancy_baseline(
        state, grid, literal, physical, unreachable
    )
    return state, grid, literal, physical, unreachable, literal, comparisons


@pytest.mark.jax
@pytest.mark.parametrize(
    "scenario", ("alternatives", "fact", "guard", "implied_guard", "overflow")
)
def test_grouped_omissions_match_independent_complete_traversals(scenario, monkeypatch):
    """Preserve useful alternatives, target exemptions, witnesses, and overflow.

    Args:
        scenario: Controlled target restriction or complete-traversal limit.
        monkeypatch: Fixture reducing the traversal capacity for the overflow case.
    """
    # A tiny traversal limit exercises failure without generating a large state.
    if scenario == "overflow":
        monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", 1)
        grouped_grounding._repair_frame.clear_cache()
    inputs = _alternative_inputs(scenario)
    actual = jax.jit(
        lambda *args: owner_grounding.repair_owner_queries(*args)
    )(*inputs)

    # Independent public queries start from literal facts every time. They know
    # nothing about the owner's scheduling or its shortcut for unchanged targets.
    state, grid, literal, physical, unreachable = inputs[:5]
    bank = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
    frame, witness = jax.tree.map(lambda value: value[:, :, :1], (grid, literal))
    query = lambda target: grouped_grounding.repair_query_frame(
        bank, frame, witness, physical, unreachable, jnp.int32(0),
        omitted_card_id=target, target_positions=jnp.arange(2 * bank.hand_card_ids.shape[-1]),
    )
    normal = query(jnp.int32(-2))
    observed = jax.tree.map(lambda value: value[0, 0, 0], actual[0].grounding)
    for result, expected in zip(jax.tree.leaves(observed), jax.tree.leaves(normal.grounding)):
        np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(actual[0].established_live[0, 0, 0], normal.established_live)
    for slot, target in enumerate(state.hand_card_ids[0, 0]):
        independent = query(target)
        np.testing.assert_array_equal(actual[1][0, 0, 0, slot], [
            independent.grounding.identity_masks[slot], independent.useful_masks[slot],
        ])
    assert bool(jnp.any(actual[0].overflow)) is (scenario == "overflow")
    if scenario == "alternatives":
        assert int(actual[1][0, 0, 0, 2, 1]) == 7
    if scenario == "overflow":
        grouped_grounding._repair_frame.clear_cache()


@pytest.mark.jax
def test_omitted_target_reopens_owner_after_normal_guard_failure():
    """Keep a target's independent answer after ordinary owner reasoning fails."""
    # The third card's impossible guard defeats the normal explanation and every
    # question that retains it. Omitting that card restores all three literal
    # identities. The alternative suppliers leave each of those identities useful.
    inputs = jax.jit(lambda: _alternative_inputs("reopened"))()
    support, comparisons = jax.block_until_ready(jax.jit(
        lambda *arguments: batching.map_games(
            owner_grounding.repair_owner_queries, *arguments,
        )
    )(*inputs))

    # Foreign owners still depend on the failed ordinary observer proof. Only
    # the question that removes this exact guard can reopen the explanation.
    assert not np.any(support.grounding.feasible)
    assert not np.any(support.overflow)
    np.testing.assert_array_equal(comparisons[0, 0, 0, 2], (7, 7))
    np.testing.assert_array_equal(comparisons[0, 0, 0, :2], 0)
    np.testing.assert_array_equal(comparisons[0, 0, 1], 0)


def _literal_choice_inputs(scenario):
    """Keep a visible useful copy beside otherwise unrestricted hidden cards.

    Args:
        scenario: Visible-only, hidden-promise, guarded, or invalid-visible case.

    Returns:
        Scalar query arguments with an exact physical witness.
    """
    # Two physical copies allow identity five in this hand and the visible hand.
    full = int(hsm_types.FULL_IDENTITY_MASK)
    state, grid, _, physical, unreachable = cases._projection_inputs(
        cases._Case("literal-choice", guards=(full, full, full))
    )
    grid = jax.tree.map(lambda value: value[:, :, :1], grid)
    grid = grid._replace(
        domains=grid.domains.at[0, 0, 0, :3].set(jnp.uint32(39)),
        capacities=grid.capacities.at[0, 0, 0, 5].set(1),
    )
    literal = copy_grounding.ground_domains(
        grid.domains, grid.valid, grid.capacities
    )
    visible_mask = 64 if scenario == "infeasible" else 32
    state = cases._install_focus(
        state, 0, 5, visible_mask, hsm_types.RouteKind.PLAY
    )
    if scenario == "hidden":
        state = cases._install_focus(state, 1, 0, 1, hsm_types.RouteKind.PLAY)
    if scenario == "guard":
        state = state.replace(
            variant_guard_masks=state.variant_guard_masks.at[0, 0, 0].set(1)
        )
    bank = grouped_grounding.prepare_query_bank(state, jnp.int32(0), jnp.int32(0))
    return bank, grid, literal, physical, unreachable, jnp.int32(0)


def _require_full_matching(domains, promised, minimums, valid, literal_masks):
    """Keep the existing complete matcher as this oracle's independent path.

    Args:
        domains: Current frame-card masks supplying the leading shape.
        promised: Unused useful-card flags.
        minimums: Unused useful-copy lower bounds.
        valid: Unused occupied-position flags.
        literal_masks: Unused saved physical support.

    Returns:
        False for every frame, requiring the original matching traversal.
    """
    # Disabling only witness reuse leaves every real constraint and solver intact.
    del promised, minimums, valid, literal_masks
    return jnp.zeros(domains.shape[:-1], dtype=jnp.bool_)


@pytest.mark.jax
@pytest.mark.parametrize("scenario", ("visible", "hidden", "guard", "infeasible"))
def test_grouped_literal_support_matches_full_repair(scenario, monkeypatch):
    """Preserve complete support, useful-copy exclusions, witnesses, and failure.

    Args:
        scenario: Which real restriction prevents or permits literal reuse.
        monkeypatch: Fixture disabling only reuse in the reference calculation.
    """
    # Visible useful copies still exclude promotion even when literal reuse works.
    inputs = _literal_choice_inputs(scenario)
    actual = grouped_grounding.repair_query_frame(
        *inputs, target_positions=jnp.arange(2 * inputs[0].hand_card_ids.shape[-1])
    )
    monkeypatch.setattr(
        copy_grounding, "literal_support_is_complete", _require_full_matching
    )
    grouped_grounding._repair_frame.clear_cache()
    try:
        expected = grouped_grounding.repair_query_frame(
            *inputs, target_positions=jnp.arange(2 * inputs[0].hand_card_ids.shape[-1])
        )
        for observed, reference in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected)
        ):
            np.testing.assert_array_equal(np.asarray(observed), np.asarray(reference))
        assert bool(actual.grounding.feasible) is (scenario != "infeasible")
        if scenario == "visible":
            assert int(actual.grounding.identity_masks[0]) == 39
            assert int(actual.useful_masks[0]) == 7
    finally:
        # Do not leave a compiled reference specialization for later tests.
        grouped_grounding._repair_frame.clear_cache()


@pytest.mark.jax
@pytest.mark.parametrize("scenario", ("visible", "hidden", "guard", "infeasible"))
def test_additional_query_projections_preserve_complete_grounding(scenario):
    """Keep matching and route evidence exact when additional notes are requested.

    Args:
        scenario: Visible, hidden, guarded, or infeasible original query.
    """
    # Reporting useful identities and observer certainty cannot change the proof.
    inputs = _literal_choice_inputs(scenario)
    ordinary = grouped_grounding.repair_query_frame(*inputs)
    projected = grouped_grounding.repair_query_frame(
        *inputs, target_positions=jnp.arange(2 * inputs[0].hand_card_ids.shape[-1]), demand=QueryDemand.REPORT,
    )
    for field in ("grounding", "focus_masks", "candidate_bits", "overflow"):
        actual_field = getattr(projected, field)
        expected_field = getattr(ordinary, field)
        assert jax.tree.structure(actual_field) == jax.tree.structure(expected_field)
        for actual, expected in zip(
            jax.tree.leaves(actual_field), jax.tree.leaves(expected_field), strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    assert projected.useful_masks is not None
    assert projected.observation_masks is not None
