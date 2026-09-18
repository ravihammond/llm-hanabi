# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep prepared literal boundaries independent of changing convention state."""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import authority as authority_lib
from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import observer_state
from tests.obl.obl_train.conventions.h_group import (
    semantic_test_fixtures as semantic_cases,
)


def _boundary_with_good_touch():
    """Build a literal boundary with one observer's stored Good Touch.

    Returns:
        Matching topology, engine state, and convention state for two players.
    """
    # Leave the hands literally unknown while one convention promises Y1.
    topology = game_topology.Topology.standard(2)
    authority = semantic_cases.authority_boundary(
        2,
        {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)},
        fireworks=(0, 0, 0, 0, 0),
    )
    state = h_group.HSM(topology).initialize(authority)
    state = observer_state.insert_good_touch_facts(
        state,
        valid=jnp.asarray([True]),
        card_id=state.hand_card_ids[:, 0, 1],
        identity_mask=jnp.asarray([1 << 5], dtype=jnp.uint32),
        variant_bits=jnp.asarray([1], dtype=jnp.uint32),
    )
    return topology, authority, state


def _split_first_observer(state):
    """Allocate two differently restricted children and inherit their promise.

    Args:
        state: Convention state with Alice and Bob in its first two rows.

    Returns:
        State with Alice's second child allocated after Bob's existing row.
    """
    # The parent keeps R1 while its new child requires G1 in the same slot.
    guards = jnp.broadcast_to(
        state.variant_guard_masks[:, :2, None, :], (1, 2, 2, 5)
    )
    guards = guards.at[0, 0, :, 0].set(
        jnp.asarray([1, 1 << 10], dtype=jnp.uint32)
    )
    split, _ = observer_state.split_all_variants_with_membership(
        state,
        partition_guard_masks=guards,
        partition_valid=jnp.asarray([[[True, True], [False, False]]]),
        selected_parents=jnp.asarray([[True, False]]),
    )
    return split


def test_prepared_boundary_reprojects_guards_and_allocated_memberships():
    """Reuse literal facts while rebuilding restricted and newly allocated rows."""
    topology, authority, state = _boundary_with_good_touch()
    action_ids = jnp.asarray([[10]], dtype=jnp.int32)
    # Preparing once must not freeze semantic support or membership row mapping.
    prepare = jax.jit(
        functools.partial(authority_lib.prepare_action_boundary, topology=topology)
    )
    prepared = prepare(state, authority, action_ids)
    project = jax.jit(
        functools.partial(
            authority_lib.project_prepared_actions, all_outer=True, variant_limit=3
        )
    )
    original, _ = project(state, prepared)
    assert int(original.semantic_identity_masks[0, 0, 0, 0]) != 1

    guarded = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0, 0].set(1)
    )
    split = _split_first_observer(state)
    assert int(split.variant_outer[0, 2]) == 0
    assert int(split.good_touch_variant_bits[0, 0]) == 5
    for current in (guarded, split):
        reused = project(current, prepared)
        fresh = semantic_cases.project_views(
            current, authority, action_ids, topology,
            all_outer=True, variant_limit=3,
        )
        # Compare every public field, including the current grounding program.
        for actual, expected in zip(jax.tree.leaves(reused), jax.tree.leaves(fresh)):
            np.testing.assert_array_equal(actual, expected)
        assert int(reused[0].semantic_identity_masks[0, 0, 0, 0]) == 1

    # The allocated child must receive its own restriction and inherited fact.
    assert int(reused[0].semantic_identity_masks[0, 2, 0, 0]) == 1 << 10
    assert int(reused[0].semantic_identity_masks[0, 2, 0, 1]) == 1 << 5
