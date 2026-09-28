# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Construct and reconcile complete accepted focus prescriptions once."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import connection_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import route_compaction
from rl.conventions.h_group import route_replacement
from rl.conventions.h_group import route_store
from rl.conventions.h_group import save_semantics


class FocusMeanings(NamedTuple):
    """Carry the accepted fields needed to construct current focus Routes.

    Attributes:
        direct_play_lanes: Immediate Play identities.
        connection_plan: Complete delayed Play prescriptions.
        save: Accepted protective alternatives and their existing reason flags.
    """

    direct_play_lanes: jax.Array
    connection_plan: connection_semantics.ConnectionPlan
    save: save_semantics.SaveProjection


def _simple_routes(analysis):
    """Pack immediate Play and named Save meanings in their insertion order.

    Args:
        analysis: Accepted focus meanings for one explanation per game.

    Returns:
        Identity masks [B, 4] and encoded route kinds [4].
    """
    # Immediate Play precedes connections; the named Saves follow them.
    masks = identity_masks.pack_membership(jnp.stack((
        analysis.direct_play_lanes, analysis.save.five_save,
        analysis.save.two_save, analysis.save.critical_save,
    ), axis=1))
    kinds = jnp.array((
        int(hsm_types.RouteKind.PLAY),
        int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_FIVE_FLAG,
        int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_TWO_FLAG,
        int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_CRITICAL_FLAG,
    ), dtype=jnp.int8)
    return masks, kinds


def _insert_routes(state, focus, analysis, enabled, memberships, support, group_id):
    """Insert every accepted route through one bounded storage loop.

    Args:
        state: Original compact route bank.
        focus: Stable focus card IDs [B].
        analysis: Accepted direct, connected, and named Save meanings.
        enabled: Following explanation flags [B].
        memberships: Exact child membership bits [B].
        support: Focus identities allowed by the group and recipient [B].
        group_id: Shared clue-group IDs [B].

    Returns:
        Storage with routes inserted in the established order and sticky overflow.
    """
    # One compiled insertion serves direct Play, connections, then named Saves.
    masks, kinds = _simple_routes(analysis)
    plan = analysis.connection_plan
    count = connection_semantics.MAX_CONNECTION_LANES

    def insert(index, carry):
        """Choose the next prescription without copying the retained bank.

        Args:
            index: Direct, connection, or named Save position.
            carry: Storage after preceding prescriptions.

        Returns:
            Storage with this complete prescription merged or inserted.
        """
        # Plain routes have no prerequisites; connected routes retain their proof.
        connected = (index > 0) & (index <= count)
        lane = jnp.clip(index - 1, 0, count - 1)
        simple = jnp.clip(index - count, 0, 3)
        identity = jnp.where(connected, plan.identity_mask[:, lane], masks[:, simple])
        identity &= support
        valid = enabled & (identity != 0) & (~connected | plan.valid[:, lane])
        # Empty alternatives leave storage untouched, so avoid scanning its rows.
        return jax.lax.cond(jnp.any(valid), lambda: route_store.insert_route(
            carry, valid=valid,
            variant_bits=memberships, focus_card_id=focus, identity_mask=identity,
            final_kind=jnp.full(focus.shape, jnp.where(
                connected, int(hsm_types.RouteKind.PLAY), kinds[simple]
            ), dtype=jnp.int8),
            prerequisite_masks=jnp.where(connected, plan.prerequisite_masks[:, lane], 0),
            candidate_card_ids=jnp.where(connected, plan.candidate_card_ids[:, lane], -1),
            candidate_counts=jnp.where(connected, plan.candidate_counts[:, lane], 0),
            candidate_indices=jnp.zeros_like(plan.candidate_counts[:, lane]),
            prerequisite_kinds=jnp.where(connected, plan.prerequisite_kinds[:, lane], 0),
            prerequisite_owners=jnp.where(connected, plan.prerequisite_owners[:, lane], -1),
            prerequisite_count=jnp.where(connected, plan.prerequisite_count[:, lane], 0),
            group_id=group_id,
        ), lambda: carry)

    return jax.lax.fori_loop(0, count + 4, insert, state)


def insert_group(
    state: hsm_types.HSMState,
    focus: jax.Array,
    analysis: FocusMeanings,
    enabled: jax.Array,
    variant_bits: jax.Array,
    identity_filter: jax.Array,
    recipient_support: jax.Array,
    group_id: jax.Array,
) -> hsm_types.HSMState:
    """Add direct Play, connection, and Save meanings for one focus group.

    Keep accepted direct Play identities for this child, then add accepted
    connections and Saves with the same clue-group ID and child memberships.

    Args:
        state: Batched state carrying this clue group's Good Touch facts.
        focus: Stable focused card IDs with leading axis B.
        analysis: Accepted canonical focus meanings with B rows.
        enabled: Boolean insertion gates shaped [B].
        variant_bits: uint32 exact child memberships shaped [B].
        identity_filter: uint32 group focus-identity filters shaped [B].
        recipient_support: uint32 recipient-frame focus support shaped [B].
        group_id: Shared clue-group IDs shaped [B].

    Returns:
        A new state after direct Play, connection, and Save insertions. Direct
        support uses accepted identities; connections and Saves retain their
        own constraints.
        Storage failures are recorded for the selected-update rollback owner.
    """
    # Apply one shared focus restriction to every kind of accepted route.
    state = _insert_routes(
        state, focus, analysis, enabled, variant_bits,
        identity_filter & recipient_support, group_id,
    )

    memberships = jnp.where(enabled, variant_bits, jnp.uint32(0))
    state = route_replacement.replace_focus_meanings(
        state, group_id, focus, memberships
    )
    return route_compaction.coalesce_focus_groups(state, group_id, focus, memberships)
