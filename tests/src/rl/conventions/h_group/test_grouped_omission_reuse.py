# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compare reused omission support with complete independent group traversals."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import convention_trash
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from tests.src.rl.conventions.h_group import test_redundancy_projection as cases


def _alternative_inputs(scenario):
    """Keep two mutually exclusive supplier identities beside an unrelated card.

    Args:
        scenario: Alternatives, a fact, a restrictive or implied guard, or overflow.

    Returns:
        Original owner-query inputs with the literal witness as their baseline.
    """
    # Every target remains in the real hand, including the focus in the other hand.
    unrestricted = int(hsm_types.FULL_IDENTITY_MASK)
    case = cases._Case(
        scenario, groups=(((0, 1), 0),),
        domains=(7, 7, 4) if scenario == "implied_guard" else (7, 7, 7),
        records=((2, 4, "good_touch"),) if scenario == "fact" else (),
        guards=(unrestricted, unrestricted,
                4 if scenario in ("guard", "implied_guard") else unrestricted),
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
    comparisons = convention_trash.prepare_redundancy_baseline(
        state, grid, literal, physical, unreachable
    )
    return state, grid, literal, physical, unreachable, literal, comparisons


def _complete_owner_mode(
    mode, carry, *, bank, frame, literal, physical, unreachable, owner,
    conditional, hand_ids, **unused,
):
    """Force an independent complete traversal for every present omitted target.

    Args:
        mode: Zero for ordinary support, otherwise the target hand slot plus one.
        carry: Ordinary support, comparisons, and accumulated overflow.
        bank: Original scalar observer bank.
        frame: Original joint hand coordinates.
        literal: Original literal witness.
        physical: Visible physical identities.
        unreachable: Publicly unusable identities.
        owner: Modeled owner seat.
        conditional: Whether this observer requires complete group traversal.
        hand_ids: Stable IDs in the modeled hand.
        **unused: Optimization hints intentionally ignored by this oracle.

    Returns:
        Original per-target traversal results with no omission reuse.
    """
    # Every target starts from literal facts, including targets unrelated to a group.
    del unused
    normal, comparisons, overflow = carry
    is_normal = mode == 0
    slot = jnp.maximum(mode - 1, 0)
    target = jnp.where(is_normal, jnp.int32(-2), hand_ids[slot])
    enabled = conditional & (
        is_normal | (literal.feasible[0, 0, 0] & (target >= 0))
    )
    repaired = jax.lax.cond(
        enabled,
        lambda: grouped_grounding.repair_query_frame(
            bank, frame, literal, physical, unreachable, owner,
            omitted_card_id=target, project_duplicate_trash=True,
        ),
        lambda: normal,
    )
    normal = jax.tree.map(
        lambda old, new: jnp.where(is_normal, new, old), normal, repaired
    )
    cards = jnp.concatenate((frame.outer_cards, frame.owner_cards), axis=-1)
    target_slots = ((cards == target) & frame.valid)[0, 0, 0]
    possible = mask_reductions.union(
        jnp.where(target_slots, repaired.grounding.identity_masks, 0), axis=-1
    )
    useful = mask_reductions.union(
        jnp.where(target_slots, repaired.useful_masks, 0), axis=-1
    )
    comparisons = comparisons.at[slot].set(jnp.where(
        enabled & ~is_normal, jnp.stack((possible, useful)), comparisons[slot]
    ))
    return normal, comparisons, overflow | (enabled & repaired.overflow)


@pytest.mark.jax
@pytest.mark.parametrize(
    "scenario", ("alternatives", "fact", "guard", "implied_guard", "overflow")
)
def test_grouped_omissions_match_independent_complete_traversals(scenario, monkeypatch):
    """Preserve useful alternatives, target exemptions, witnesses, and overflow.

    Args:
        scenario: Controlled target restriction or complete-traversal limit.
        monkeypatch: Fixture selecting the independent reference traversal.
    """
    # A tiny traversal limit exercises failure without generating a large state.
    if scenario == "overflow":
        monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", 1)
        grouped_grounding._repair_frame.clear_cache()
    inputs = _alternative_inputs(scenario)
    if scenario == "implied_guard":
        # A rank already excluded literally cannot reopen when its guard is omitted.
        state, grid, literal = inputs[:3]
        bank = grouped_grounding.select_query_bank(state, jnp.int32(0), jnp.int32(0))
        reusable = grouped_grounding._unchanged_omissions(
            bank, jnp.int32(0), state.hand_card_ids[0, 0],
            literal.identity_masks[0, 0, 0], grid.valid[0, 0, 0],
        )
        assert bool(reusable[2])
    actual = jax.jit(
        lambda *args: grouped_grounding.repair_owner_queries(*args)
    )(*inputs)
    monkeypatch.setattr(
        grouped_grounding, "_repair_owner_query_mode", _complete_owner_mode
    )
    expected = jax.jit(
        lambda *args: grouped_grounding.repair_owner_queries(*args)
    )(*inputs)
    # Compare the complete published owner result, including deterministic matching.
    for observed, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(np.asarray(observed), np.asarray(reference))
    assert bool(jnp.any(actual[0].overflow)) is (scenario == "overflow")
    if scenario == "alternatives":
        assert int(actual[1][0, 0, 0, 2, 1]) == 7
    if scenario == "overflow":
        grouped_grounding._repair_frame.clear_cache()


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
        *inputs, project_duplicate_trash=True
    )
    monkeypatch.setattr(
        copy_grounding, "literal_support_is_complete", _require_full_matching
    )
    grouped_grounding._repair_frame.clear_cache()
    try:
        expected = grouped_grounding.repair_query_frame(
            *inputs, project_duplicate_trash=True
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
        *inputs, project_duplicate_trash=True, project_observer_finesses=True,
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
