# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Add accepted clue meanings to stored facts and Routes.

Use prepare_following_clue_variants to keep literal clue knowledge and allocate
the accepted observer children. Then call apply_following_clue for each child to
add its meanings. Storage failures set overflow; the selected-action caller
decides which changes to undo. Shapes use B games, P players, V variants, H hand
slots, G meaning groups, and K=MAX_PREREQUISITES stages. Preparation uses B*V
rows; insertion uses one row per game.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import clue_analysis
from rl.conventions.h_group import clue_promises
from rl.conventions.h_group import connection_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store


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
    pre: hsm_types.PreAction,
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
        pre: One focused clue PreAction per game, with leading axis B.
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
    batch_size = pre.active.shape[0]
    masks, cards, counts, kinds, owners = _empty_route_fields(
        batch_size, state.hand_card_ids.shape[2]
    )
    identity_mask = identity_masks.pack_membership(valid_lanes)
    return route_store.insert_route(
        state,
        valid=enabled & (identity_mask != 0),
        variant_bits=variant_bits,
        focus_card_id=pre.focus_card_id,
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
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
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
        pre: One focused clue PreAction per game.
        analysis: ClueAnalysis with leading axis B and Save acceptance classes.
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
            pre,
            valid_lanes=membership & allowed & accepted_lanes,
            enabled=enabled,
            variant_bits=variant_bits,
            kind=hsm_types.RouteKind.SAVE,
            reason_flags=reason_flags,
            group_id=group_id,
        )
    return state


def _recipient_focus_support(
    pre: hsm_types.PreAction,
    identity_filter: jax.Array,
    recipient_masks: jax.Array,
) -> jax.Array:
    """Read the recipient's possible focus identities for this group.

    Find the focus card's current hand slot through its Stable Card ID. Read
    that slot from the recipient's identity masks, then keep only identities
    allowed by the group's focus filter.

    Args:
        pre: One focused PreAction per game, with current hand IDs [B, P, H].
        identity_filter: uint32 group focus-identity filters shaped [B].
        recipient_masks: uint32 recipient-hand support shaped [B, H].

    Returns:
        uint32 support shaped [B]. The focus slot is found through Stable Card
        IDs and clipped before gathering; callers must disable missing focuses.
    """

    # Find the focus card's current hand slot through its Stable Card ID.
    _, slots = route_state.card_owner_and_slot(pre.view.hand_card_ids)
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    focus_slot = slots[
        batch, jnp.clip(pre.focus_card_id, 0, hsm_types.MAX_CARDS - 1)
    ]
    support = jnp.take_along_axis(
        recipient_masks,
        jnp.clip(focus_slot, 0, recipient_masks.shape[1] - 1)[:, None],
        axis=1,
    )[:, 0]
    return support & identity_filter


def _insert_connection_routes(
    state: hsm_types.HSMState,
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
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
        pre: One focused clue PreAction per game.
        analysis: ClueAnalysis with bounded connection plans for B rows.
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
            focus_card_id=pre.focus_card_id,
            identity_mask=identity_mask,
            final_kind=jnp.full(
                pre.active.shape, int(hsm_types.RouteKind.PLAY), dtype=jnp.int8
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


def _insert_good_touch_facts(
    state: hsm_types.HSMState,
    pre: hsm_types.PreAction,
    enabled: jax.Array,
    variant_bits: jax.Array,
    touch_masks: jax.Array,
) -> hsm_types.HSMState:
    """Add useful-card promises for the recipient's touched slots.

    Read the recipient's current Stable Card IDs, then visit each hand slot. For
    an enabled slot with a nonempty validated identity mask, add or merge a Good
    Touch fact using the exact child membership bits.

    Args:
        state: Batched state with compact Good Touch storage.
        pre: One clue PreAction per game, identifying the recipient hand.
        enabled: Boolean insertion gates shaped [B].
        variant_bits: uint32 exact child membership bitsets shaped [B].
        touch_masks: uint32 validated useful-identity masks shaped [B, H].

    Returns:
        A new state after a bounded JAX loop over recipient hand slots. Each
        nonempty enabled mask becomes a fact for that slot's Stable Card ID.
        Identical facts merge memberships; insufficient storage records
        overflow.
    """

    # Read the recipient's current Stable Card IDs, then visit each hand slot.
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    max_player = pre.view.hand_card_ids.shape[1] - 1
    target = jnp.clip(pre.target_player.astype(jnp.int32), 0, max_player)
    cards = pre.view.hand_card_ids[batch, target]

    def insert(slot: int, carry: hsm_types.HSMState) -> hsm_types.HSMState:
        """Add the useful-card fact for the current recipient slot.

        Read the captured card ID and useful-identity mask at this slot. Pass
        them to the shared Good Touch store only when the slot is enabled and
        its mask is nonempty, then return the carried state.

        Args:
            slot: Scalar hand-slot index supplied by the enclosing JAX loop.
            carry: Batched state after earlier recipient slots were processed.

        Returns:
            A new state with the slot's enabled, nonempty fact merged or stored
            using the captured exact variant membership.
        """

        # Read the captured card ID and useful-identity mask at this slot.
        return observer_state.insert_good_touch_facts(
            carry,
            valid=enabled & (touch_masks[:, slot] != 0),
            card_id=cards[:, slot],
            identity_mask=touch_masks[:, slot],
            variant_bits=variant_bits,
        )

    return jax.lax.fori_loop(0, cards.shape[1], insert, state)


def _insert_focus_routes(
    state: hsm_types.HSMState,
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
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
        pre: One focused clue PreAction per game, including public fireworks.
        analysis: ClueAnalysis with B rows and canonical focus meanings.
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
        pre,
        valid_lanes=direct,
        enabled=enabled,
        variant_bits=variant_bits,
        kind=hsm_types.RouteKind.PLAY,
        group_id=group_id,
    )
    state = _insert_connection_routes(
        state,
        pre,
        analysis,
        enabled,
        variant_bits,
        identity_filter,
        recipient_support,
        group_id,
    )
    return _insert_save_routes(
        state,
        pre,
        analysis,
        enabled,
        variant_bits,
        allowed,
        recipient_support,
        group_id,
    )


def _apply_identity_group(
    state: hsm_types.HSMState,
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    variant_bits: jax.Array,
    follows: jax.Array,
    touch_identity_masks: jax.Array,
    identity_filter: jax.Array,
    recipient_masks: jax.Array,
    group_id: jax.Array,
) -> hsm_types.HSMState:
    """Add the facts and Routes for one accepted focus-identity group.

    Enable only following active clues with allocated child memberships. Read
    the recipient's focus support, add the group's useful-touch facts, then add
    its direct Play, connection, and Save Routes.

    Args:
        state: Batched state with child memberships already allocated.
        pre: One selected parent PreAction per game.
        analysis: Corresponding parent ClueAnalysis with B rows.
        variant_bits: uint32 allocated child memberships shaped [B].
        follows: Boolean trusted-following gates shaped [B].
        touch_identity_masks: Validated useful-touch masks shaped [B, H].
        identity_filter: uint32 group focus-identity filters shaped [B].
        recipient_masks: uint32 accepted recipient-hand support shaped [B, H].
        group_id: Shared clue-group IDs shaped [B].

    Returns:
        A new state with useful-touch facts followed by focus Routes. Insertion
        requires follows, an active clue row, and nonzero child membership.
        Capacity failures remain sticky for the enclosing atomic update.
    """

    # Enable only following active clues with allocated child memberships.
    enabled = (
        follows & pre.active & (pre.action_kind >= 2) & (variant_bits != 0)
    )
    recipient_support = _recipient_focus_support(
        pre, identity_filter, recipient_masks
    )
    state = _insert_good_touch_facts(
        state,
        pre,
        enabled,
        variant_bits,
        touch_identity_masks,
    )
    return _insert_focus_routes(
        state,
        pre,
        analysis,
        enabled,
        variant_bits,
        identity_filter,
        recipient_support,
        group_id,
    )


def retain_literal_clue_knowledge(
    state: hsm_types.HSMState,
    pre: hsm_types.PreAction,
    projection: hsm_types.CluePromiseProjection,
    accepted_clue: jax.Array,
    batch_size: int,
) -> tuple[hsm_types.HSMState, jax.Array]:
    """Keep observer variants allowed by the literal clue.

    Remove variants with impossible literal card assignments when an accepted
    clue targets the outer observer. Intersect the guards of rows with feasible
    observer and recipient assignments with the literal clue guards. That guard
    intersection is not itself gated by accepted_clue.

    Args:
        state: Batched state at the selected clue boundary.
        pre: Selected-action PreAction flattened to B*V rows, game then variant.
        projection: Matching literal and recipient clue witnesses for B*V rows.
        accepted_clue: Boolean accepted-clue flags shaped [B*V].
        batch_size: Number B of independent games in the flattened inputs.

    Returns:
        A tuple (next_state, literal_rows), where literal_rows is boolean [B, V]
        and requires both literal observer and recipient feasibility. Accepted
        clues retract targeted outer observers without a literal witness and
        clear their memberships. Feasible targeted observer/recipient rows
        intersect current guards with literal_guards; this intersection itself
        is not gated by accepted_clue. No semantic child is allocated here.
    """

    # Remove variants with impossible literal card assignments when an accepted clue
    # targets the outer observer.
    variants = pre.active.shape[0] // batch_size
    literal_rows = (
        projection.literal_feasible & projection.recipient_feasible
    ).reshape(batch_size, variants)
    accepted_rows = accepted_clue.reshape(batch_size, variants)
    observer_rows = projection.observer_applies.reshape(batch_size, variants)
    observer_feasible_rows = projection.literal_feasible.reshape(
        batch_size, variants
    )
    keep_rows = ~accepted_rows | ~observer_rows | observer_feasible_rows
    state = observer_state.retain_variants(state, keep_rows, variants)
    literal_guard_rows = projection.literal_guards.reshape(
        batch_size, variants, -1
    )
    current_guards = state.variant_guard_masks[:, :variants]
    conditioned_guards = jnp.where(
        (observer_rows & literal_rows)[..., None],
        current_guards & literal_guard_rows,
        current_guards,
    )
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[:, :variants].set(
            conditioned_guards
        )
    )
    return state, literal_rows


def prepare_following_clue_variants(
    state: hsm_types.HSMState,
    pre: hsm_types.PreAction,
    projection: hsm_types.CluePromiseProjection,
    accepted: jax.Array,
    follows: jax.Array,
    batch_size: int,
) -> tuple[hsm_types.HSMState, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Keep literal knowledge and allocate the accepted clue children.

    Apply the literal clue restrictions first. Select active accepted clues that
    follow and have feasible meaning groups, then allocate those groups as
    observer children. Return the child memberships, focus filters, recipient
    support, and useful-touch masks needed for insertion.

    Args:
        state: Batched state before selected clue insertion.
        pre: Selected-action PreAction flattened to B*V rows.
        projection: Exact clue witnesses with B*V leading rows and G groups.
        accepted: Boolean authority acceptance flags shaped [B*V].
        follows: Boolean trusted-following flags shaped [B*V].
        batch_size: Number B of games represented by the flattened rows.

    Returns:
        A tuple (next_state, memberships, filters, recipient_masks,
        touch_masks).
        Literal knowledge is retained first; accepted active following clues
        with feasible witnesses then allocate exact children atomically.
        memberships is uint32 [B, V, G] with allocated bits; filters is uint32
        [B, V, G]. recipient_masks is uint32 [B*V, H], zero for infeasible
        recipients; touch_masks is uint32 [B*V, G, H]. Failed splits preserve
        the post-literal state, return zero memberships, and record overflow.
    """

    # Apply the literal clue restrictions first.
    accepted_clue = accepted & pre.active & (pre.action_kind >= 2)
    state, literal_rows = retain_literal_clue_knowledge(
        state, pre, projection, accepted_clue, batch_size
    )
    variants = pre.active.shape[0] // batch_size
    group_shape = (batch_size, variants, clue_promises.MAX_SEMANTIC_GROUPS)
    guard_rows = projection.guards.reshape(
        group_shape + (projection.guards.shape[2],)
    )
    valid_rows = projection.valid.reshape(group_shape)
    filter_rows = projection.identity_filters.reshape(group_shape)
    participates_rows = (follows & accepted_clue).reshape(batch_size, variants)
    selected_rows = (
        participates_rows & literal_rows & jnp.any(valid_rows, axis=2)
    )
    split_state, memberships = (
        observer_state.split_all_variants_with_membership(
            state,
            partition_guard_masks=guard_rows,
            partition_valid=valid_rows,
            selected_parents=selected_rows,
        )
    )
    recipient_masks = jnp.where(
        projection.recipient_feasible[:, None],
        projection.recipient_masks,
        jnp.uint32(0),
    )
    return (
        split_state,
        memberships,
        filter_rows,
        recipient_masks,
        projection.touch_identity_masks,
    )


def apply_following_clue(
    state: hsm_types.HSMState,
    pre: hsm_types.PreAction,
    analysis: clue_analysis.ClueAnalysis,
    follows: jax.Array,
    membership: jax.Array,
    touch_identity_masks: jax.Array,
    identity_filter: jax.Array,
    recipient_masks: jax.Array,
    group_id: jax.Array,
) -> hsm_types.HSMState:
    """Add the stored meanings of one prepared clue child.

    Pass the selected parent's analysis and the child's memberships, focus
    filter, and useful-card masks to the shared group insertion helper. It adds
    the enabled facts and Routes and records any storage failure in the returned
    state.

    Args:
        state: Batched state with exact child memberships already allocated.
        pre: One selected parent PreAction per game.
        analysis: Corresponding parent ClueAnalysis with B leading rows.
        follows: Boolean trusted-following gates shaped [B].
        membership: uint32 exact allocated child memberships shaped [B].
        touch_identity_masks: Validated useful-touch masks shaped [B, H].
        identity_filter: uint32 child focus-identity filters shaped [B].
        recipient_masks: uint32 accepted recipient-hand support shaped [B, H].
        group_id: Shared clue-group IDs shaped [B].

    Returns:
        A new state with enabled active clue meanings merged or inserted into
        compact facts and Routes. Empty memberships insert nothing. Storage
        failures set overflow; the caller owns complete semantic rollback.
    """

    # Pass the selected parent's analysis and the child's memberships, focus filter, and
    # useful-card masks to the shared group insertion helper.
    return _apply_identity_group(
        state,
        pre,
        analysis,
        membership,
        follows,
        touch_identity_masks,
        identity_filter,
        recipient_masks,
        group_id,
    )
