# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Separate expired planning links from certified original supplier identities."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import relationship_lifecycle
from rl.conventions.h_group import route_constraints
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store


@pytest.mark.jax
@pytest.mark.parametrize("conditional", [False, True], ids=["play", "conditional"])
def test_expired_plans_clear_only_uncertified_identity_conditions(conditional):
    """Retain certified relations when their prerequisite or focus becomes dead."""
    kind = int(
        hsm_types.RouteKind.CONDITIONAL_FINESSE if conditional else hsm_types.RouteKind.PLAY
    )
    state = hsm_types.HSMState(
        hand_card_ids=jnp.arange(10, dtype=jnp.int8).reshape(1, 2, 5),
        variant_outer=jnp.asarray([[0, 1] + [-1] * 30], jnp.int8),
        variant_guard_masks=jnp.full((1, 32, 5), hsm_types.FULL_IDENTITY_MASK),
        early_game_active=jnp.ones((1,), jnp.bool_),
        capacity_overflow=jnp.zeros((1,), jnp.bool_),
        **observer_state.empty_good_touch_facts(1),
        **candidate_storage.pack_fields(route_store.empty_routes(1, 2, 5)),
    )
    state = candidate_storage.update(state,
        route_variant_bits=jnp.asarray([[3, 3]], jnp.uint32),
        route_focus_card_id=jnp.asarray([[5, 6]], jnp.int8),
        route_identity_mask=jnp.full((1, 2), 1 << (3 if conditional else 11), jnp.uint32),
        route_final_kind=jnp.full((1, 2), int(hsm_types.RouteKind.PLAY), jnp.int8),
        route_prerequisite_count=jnp.ones((1, 2), jnp.int8),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, :, 0].set(
            kind
        ),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, :, 0].set(
            1 << (1 if conditional else 10)
        ),
        route_candidate_counts=state.route_candidate_counts.at[0, :, 0].set(1),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, :, 0, 0].set(0),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, :, 0].set(0),
        route_constraint_unavailable=state.route_constraint_unavailable.at[0, 1].set(
            route_constraints.FROZEN | jnp.uint32(0 if conditional else 1 << 25)
        ),
        route_constraint_starts=state.route_constraint_starts.at[0, 1].set(1 << 12),
    )
    # The first row has no certified supplier identity. The second preserves
    # either an original Prompt now displayed as Play or a certified deferred
    # supplier. In the conditional case R2 remains live while exhausted R3
    # blocks the R4 focus; exhausted identities themselves are physically absent.
    retired = relationship_lifecycle.retire_public_roles(
        state, jnp.zeros((1, 5), jnp.int8),
        jnp.zeros((1, 25), jnp.int8).at[0, 2 if conditional else 10].set(
            2 if conditional else 3
        ),
    )
    assert retired.route_prerequisite_kinds[0, :, 0].tolist() == [
        int(hsm_types.RouteKind.NONE),
        kind | hsm_types.ROUTE_IDENTITY_ONLY_FLAG,
    ]
    assert route_state.evidence_prerequisites(retired)[0, :, 0].tolist() == [False, True]
