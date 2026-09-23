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


def _empty_route_fields(
    batch_size: int, hand_size: int
) -> tuple[jax.Array, ...]:
    """Create empty prerequisite arrays for a direct Play or Save.

    Make zero identity masks, counts, and kinds, and fill candidate card IDs and
    owners with -1. These arrays let a direct Play or Save use the shared Route
    storage without requiring any earlier connection steps.

    Args:
        batch_size: Number B of games receiving one prospective Route each.
        hand_size: Number H of candidate slots per prerequisite.

    Returns:
        A tuple (masks, cards, counts, kinds, owners). masks is uint32 [B, K];
        cards is int8 [B, K, H]; the remaining arrays are int8 [B, K]. Masks,
        counts, and kinds are zero, while cards and owners are -1.
    """

    # Make zero identity masks, counts, and kinds, and fill candidate card IDs and owners
    # with -1.
    shape = (batch_size, hsm_types.MAX_PREREQUISITES)
    return (
        jnp.zeros(shape, dtype=jnp.uint32),
        jnp.full(shape + (hand_size,), -1, dtype=jnp.int8),
        jnp.zeros(shape, dtype=jnp.int8),
        jnp.zeros(shape, dtype=jnp.int8),
        jnp.full(shape, -1, dtype=jnp.int8),
    )


def _insert_identity_route(
    state: hsm_types.HSMState,
    focus: jax.Array,
    *,
    valid_lanes: jax.Array,
    enabled: jax.Array,
    variant_bits: jax.Array,
    kind: hsm_types.RouteKind,
    group_id: jax.Array,
    reason_flags: int = 0,
) -> hsm_types.HSMState:
    """Add one direct Play or Save Route for each enabled game.

    Pack the supported focus identities into a mask and attach the requested
    Play or Save kind and reason flags. Supply empty prerequisite arrays and
    pass the complete record to the Route store, skipping empty identity masks.

    Args:
        state: Batched state with compact Route storage.
        focus: Stable focused card IDs with leading axis B.
        valid_lanes: Boolean supported identity flags shaped [B, 25].
        enabled: Boolean insertion gates shaped [B].
        variant_bits: uint32 exact child membership bitsets shaped [B].
        kind: Final RouteKind.PLAY or RouteKind.SAVE prescription.
        group_id: Shared clue-group IDs shaped [B].
        reason_flags: Save provenance flags to encode alongside kind.

    Returns:
        A new state with supported identities packed into a Route without
        prerequisites. Empty identity sets do not insert. Compatible Routes
        merge; unavailable storage sets overflow for the caller's rollback.
    """

    # Pack the supported focus identities into a mask and attach the requested Play or
    # Save kind and reason flags.
    batch_size = focus.shape[0]
    masks, cards, counts, kinds, owners = _empty_route_fields(
        batch_size, state.hand_card_ids.shape[2]
    )
    identity_mask = identity_masks.pack_membership(valid_lanes)
    return route_store.insert_route(
        state,
        valid=enabled & (identity_mask != 0),
        variant_bits=variant_bits,
        focus_card_id=focus,
        identity_mask=identity_mask,
        final_kind=jnp.full(
            (batch_size,), int(kind) | reason_flags, dtype=jnp.int8
        ),
        prerequisite_masks=masks,
        candidate_card_ids=cards,
        candidate_counts=counts,
        candidate_indices=counts,
        prerequisite_kinds=kinds,
        prerequisite_owners=owners,
        prerequisite_count=jnp.zeros((batch_size,), dtype=jnp.int8),
        group_id=group_id,
    )


def _insert_save_routes(
    state: hsm_types.HSMState,
    focus: jax.Array,
    analysis: FocusMeanings,
    enabled: jax.Array,
    variant_bits: jax.Array,
    allowed: jax.Array,
    recipient_support: jax.Array,
    group_id: jax.Array,
) -> hsm_types.HSMState:
    """Add the accepted five, two, and critical Save meanings.

    Store each accepted Save identity set with its reason flag. The child and
    recipient filters may narrow it; insertion never reconstructs a meaning.

    Args:
        state: Batched state carrying earlier insertions for this clue group.
        focus: Stable focused card IDs with leading axis B.
        analysis: Accepted focus meanings with B rows and Save classes.
        enabled: Boolean insertion gates shaped [B].
        variant_bits: uint32 child memberships shaped [B].
        allowed: Boolean focus identities belonging to this group, shaped [B,
            25].
        recipient_support: uint32 recipient-frame focus support shaped [B].
        group_id: Shared clue-group IDs shaped [B].

    Returns:
        A new state after five, two, and critical Save insertions in that order.
        Each stored mask is the accepted meaning intersected with this child's
        recipient support. Capacity failures remain recorded for outer rollback.
    """

    # Store each accepted Save identity set with its reason flag.
    membership = (recipient_support[:, None] & hsm_types.IDENTITY_BITS) != 0
    groups = (
        (analysis.save.five_save, hsm_types.SAVE_FIVE_FLAG),
        (analysis.save.two_save, hsm_types.SAVE_TWO_FLAG),
        (analysis.save.critical_save, hsm_types.SAVE_CRITICAL_FLAG),
    )
    for accepted_lanes, reason_flags in groups:
        state = _insert_identity_route(
            state,
            focus,
            valid_lanes=membership & allowed & accepted_lanes,
            enabled=enabled,
            variant_bits=variant_bits,
            kind=hsm_types.RouteKind.SAVE,
            reason_flags=reason_flags,
            group_id=group_id,
        )
    return state


def _insert_connection_routes(
    state: hsm_types.HSMState,
    focus: jax.Array,
    analysis: FocusMeanings,
    enabled: jax.Array,
    variant_bits: jax.Array,
    identity_filter: jax.Array,
    recipient_support: jax.Array,
    group_id: jax.Array,
) -> hsm_types.HSMState:
    """Add the supported connection plans for the focus card.

    Visit each planned connection and intersect its focus identities with the
    group filter and recipient support. Add nonempty enabled plans as final Play
    Routes, keeping their prerequisite order and candidate lists and starting
    each candidate index at zero.

    Args:
        state: Batched state carrying previous clue-group insertions.
        focus: Stable focused card IDs with leading axis B.
        analysis: Accepted focus meanings with bounded connection plans for B rows.
        enabled: Boolean insertion gates shaped [B].
        variant_bits: uint32 child membership bitsets shaped [B].
        identity_filter: uint32 group focus-identity filters shaped [B].
        recipient_support: uint32 recipient-frame focus support shaped [B].
        group_id: Shared clue-group IDs shaped [B].

    Returns:
        A new state after a bounded JAX loop over connection plans. Each valid
        nonempty plan inserts a final Play Route with its ordered prerequisites
        and candidate indices initialized to zero. Existing capacity failures
        are preserved and new failures recorded for outer rollback.
    """

    # Visit each planned connection and intersect its focus identities with the group
    # filter and recipient support.
    plan = analysis.connection_plan

    def insert(lane: int, carry: hsm_types.HSMState) -> hsm_types.HSMState:
        """Add the connection plan at the current loop index.

        Read this plan's focus identities, prerequisites, and candidate cards.
        Apply the captured group and recipient filters, then pass the enabled
        complete Route to storage and return the updated state.

        Args:
            lane: Scalar connection-plan index supplied by the enclosing JAX
                loop.
            carry: Batched state after earlier plan columns have been
                considered.

        Returns:
            A new state with this column's enabled support inserted for the
            captured focus and variant memberships; unsupported plans leave
            storage unchanged.
        """

        # Read this plan's focus identities, prerequisites, and candidate cards.
        identity_mask = (
            plan.identity_mask[:, lane] & identity_filter & recipient_support
        )
        return route_store.insert_route(
            carry,
            valid=(enabled & plan.valid[:, lane] & (identity_mask != 0)),
            variant_bits=variant_bits,
            focus_card_id=focus,
            identity_mask=identity_mask,
            final_kind=jnp.full(
                focus.shape, int(hsm_types.RouteKind.PLAY), dtype=jnp.int8
            ),
            prerequisite_masks=plan.prerequisite_masks[:, lane],
            candidate_card_ids=plan.candidate_card_ids[:, lane],
            candidate_counts=plan.candidate_counts[:, lane],
            candidate_indices=jnp.zeros_like(plan.candidate_counts[:, lane]),
            prerequisite_kinds=plan.prerequisite_kinds[:, lane],
            prerequisite_owners=plan.prerequisite_owners[:, lane],
            prerequisite_count=plan.prerequisite_count[:, lane],
            group_id=group_id,
        )

    return jax.lax.fori_loop(
        0, connection_semantics.MAX_CONNECTION_LANES, insert, state
    )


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
    allowed = (identity_filter[:, None] & hsm_types.IDENTITY_BITS) != 0
    # Store exactly the accepted masks; insertion does not interpret the clue.
    direct = (
        ((recipient_support[:, None] & hsm_types.IDENTITY_BITS) != 0)
        & allowed & analysis.direct_play_lanes
    )
    state = _insert_identity_route(
        state,
        focus,
        valid_lanes=direct,
        enabled=enabled,
        variant_bits=variant_bits,
        kind=hsm_types.RouteKind.PLAY,
        group_id=group_id,
    )
    state = _insert_connection_routes(
        state,
        focus,
        analysis,
        enabled,
        variant_bits,
        identity_filter,
        recipient_support,
        group_id,
    )
    state = _insert_save_routes(
        state,
        focus,
        analysis,
        enabled,
        variant_bits,
        allowed,
        recipient_support,
        group_id,
    )

    memberships = jnp.where(enabled, variant_bits, jnp.uint32(0))
    state = route_replacement.replace_focus_meanings(
        state, group_id, focus, memberships
    )
    return route_compaction.coalesce_focus_groups(state, group_id, focus, memberships)
