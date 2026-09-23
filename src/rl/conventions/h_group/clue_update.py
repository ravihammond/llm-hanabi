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
from rl.conventions.h_group import clue_routes
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_store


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
    return clue_routes.insert_group(
        state,
        pre.focus_card_id,
        clue_routes.FocusMeanings(
            analysis.direct_play_lanes, analysis.connection_plan, analysis.save
        ),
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
