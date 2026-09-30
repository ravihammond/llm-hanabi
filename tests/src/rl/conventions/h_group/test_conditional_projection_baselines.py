# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve complete projection when grouped repair replaces ordinary baselines."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import belief_projection
from rl.conventions.h_group import action_projection
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.conventions.h_group import semantic_queries
from tests.src.rl.conventions.h_group.established_play_test_support import (
    _two_stage_established_boundary,
)
from tests.src.rl.conventions.h_group import test_redundancy_projection as cases
from tests.src.rl.conventions.h_group.test_grouped_omission_reuse import (
    _alternative_inputs,
)


def _mixed_projection_inputs():
    """Keep ordinary observers beside conditional, missing, and impossible rows.

    Returns:
        Complete belief-projection inputs for one game and four observer slots.
    """
    # Reuse the mutually exclusive supplier groups and retain an ordinary observer.
    state, _, _, physical, _, _, _ = _alternative_inputs("alternatives")
    unrestricted = int(hsm_types.FULL_IDENTITY_MASK)
    owner, _, capacities = cases._literal_arrays(cases._Case(
        "literal", groups=(((0, 1), 0),), guards=(unrestricted,) * 3,
    ))
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[:, :, -1].set(-1),
        variant_outer=state.variant_outer.at[0, 3].set(0),
        variant_guard_masks=(
            state.variant_guard_masks.at[0, 3].set(state.variant_guard_masks[0, 0])
            .at[0, 3, 0].set(0)
        ),
        route_variant_bits=jnp.where(state.route_variant_bits != 0, jnp.uint32(9), 0),
    )
    # Removing the impossible target's guard can reopen its omission comparison.
    owner = owner.at[:, :, -1].set(0)
    physical = physical.at[:, :, -1].set(0)
    return (
        state, owner, physical, capacities, jnp.zeros((1, 5), jnp.int8),
        jnp.zeros((1, 25), jnp.int8), jnp.asarray([0]), jnp.asarray([1]),
    )


def _retain_literal_baseline(state, literal):
    """Keep original feasibility so the reference computes every baseline.

    Args:
        state: Unused convention bank supplied by the projection seam.
        literal: Original literal support and deterministic matching witnesses.

    Returns:
        The original literal object without disabling any baseline repair.
    """
    # The reference shares actual grouped traversal but never skips baseline work.
    del state
    return literal


@pytest.mark.jax
@pytest.mark.parametrize(
    "overflow, retained",
    ((False, True), (True, True), (False, False)),
    ids=("complete", "overflow", "no-records"),
)
def test_conditional_projection_matches_complete_baselines(overflow, retained, monkeypatch):
    """Keep all published notes, assignments, omitted targets, and overflow exact.

    Args:
        overflow: Whether complete choices exceed a controlled traversal limit.
        retained: Whether any retained meaning enables grouped owner repair.
        monkeypatch: Fixture restoring the unconditional baseline reference.
    """
    # The same four rows include an interior hole and an impossible guarded observer.
    if overflow:
        monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", 1)
        grouped_grounding._repair_frame.clear_cache()
    inputs = _mixed_projection_inputs()
    # Without records, every owner still needs its ordinary baseline results.
    if not retained:
        state = inputs[0]
        inputs = (state.replace(
            route_variant_bits=jnp.zeros_like(state.route_variant_bits),
            good_touch_variant_bits=jnp.zeros_like(state.good_touch_variant_bits),
        ),) + inputs[1:]
    belief_projection._project_convention_beliefs.clear_cache()
    actual = jax.jit(lambda *args: belief_projection.project_beliefs(
        *args, variant_limit=4
    ))(*inputs)
    monkeypatch.setattr(
        belief_projection, "_ordinary_literal", _retain_literal_baseline
    )
    belief_projection._project_convention_beliefs.clear_cache()
    expected = jax.jit(lambda *args: belief_projection.project_beliefs(
        *args, variant_limit=4
    ))(*inputs)
    # Compare every publication, including owner matching and per-card comparisons.
    for observed, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(np.asarray(observed), np.asarray(reference))
    assert bool(jnp.any(actual.capacity_overflow)) is overflow
    assert not bool(actual.variant_feasible[0, 2])
    if not overflow:
        assert not bool(actual.variant_feasible[0, 3])
        assert int(actual.card_notes.redundancy_possible_masks[0, 0, 0, 2]) != 0
    if overflow:
        grouped_grounding._repair_frame.clear_cache()
    belief_projection._project_convention_beliefs.clear_cache()


def _clue_baseline_inputs():
    """Keep conditional and ordinary observers beside mixed candidate actions.

    Returns:
        Shared views, decoded actions, canonical IDs, legality, topology and context.
    """
    # Bob keeps paired alternatives; the other observers exercise ordinary repairs.
    machine, state, authority = _two_stage_established_boundary()
    state = state.replace(route_variant_bits=jnp.where(
        state.route_variant_bits != 0, jnp.uint32(2), jnp.uint32(0)
    ))
    actions = jnp.asarray([[27, 24, 5, 27]], jnp.int32)
    legal = jnp.asarray([[True, True, True, False]])
    views, decoded = authority_lib.project_safe_actions(
        state, authority, actions, machine.topology, all_outer=True, variant_limit=3,
    )
    context = semantic_model._boundary_facts(
        views, action_projection.boundary_context(views)
    )
    return views, decoded, actions, legal, machine.topology, context


def _retain_query_feasibility(grounding, applies, feasible):
    """Restore ordinary matching work while leaving exact group repairs unchanged.

    Args:
        grounding: Unused original group and matching coordinates.
        applies: Unused flags identifying rows whose baseline will be replaced.
        feasible: Original baseline feasibility before any work is skipped.

    Returns:
        Original feasibility for the complete ordinary-baseline reference.
    """
    # Only the optimization gate changes; all exact query inputs stay identical.
    del grounding, applies
    return feasible


@pytest.mark.jax
@pytest.mark.parametrize("overflow", (False, True))
def test_conditional_clue_queries_match_complete_baselines(overflow, monkeypatch):
    """Preserve every action fact when exact repairs replace ordinary baselines.

    Args:
        overflow: Whether the complete retained plan exceeds its capacity.
        monkeypatch: Fixture enabling the original unskipped baseline reference.
    """
    # Compare complete publications for clues, a card action and an inactive clue.
    if overflow:
        monkeypatch.setattr(group_choices, "MAX_COMBINATIONS", 1)
    jax.clear_caches()
    try:
        inputs = _clue_baseline_inputs()
        classify = jax.jit(
            semantic_model._classify_projected_actions, static_argnums=(4,)
        )
        actual = classify(*inputs)
        monkeypatch.setattr(
            semantic_queries, "ordinary_query_feasibility",
            _retain_query_feasibility, raising=False,
        )
        jax.clear_caches()
        expected = classify(*inputs)
        for observed, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
            np.testing.assert_array_equal(np.asarray(observed), np.asarray(reference))
        assert not bool(jnp.any(actual.variants.pre.active.reshape(1, 4, 3)[:, -1]))
    finally:
        # Restore ordinary capacity and traced helper bindings for later tests.
        jax.clear_caches()
