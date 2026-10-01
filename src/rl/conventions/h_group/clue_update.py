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

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import clue_promises
from rl.conventions.h_group import clue_routes
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import observer_state


class ClueInsertion(NamedTuple):
    """Carry only validated facts needed to store a clue's explanations.

    Attributes:
        active: Active clue rows [N].
        focus: Stable focus card IDs [N].
        cards: Recipient stable card IDs [N, H].
        meanings: Accepted direct, connected, and named Save focus meanings.
        recipient_support: Recipient focus possibilities [N].
        touches: Validated positive touch masks [N, G, H].
        touch_requires_useful_copy: Useful-copy guarantees [N, G, H].
        filters: Focus identities for each group [N, G].
    """

    active: jax.Array
    focus: jax.Array
    cards: jax.Array
    meanings: clue_routes.FocusMeanings
    recipient_support: jax.Array
    touches: jax.Array
    touch_requires_useful_copy: jax.Array
    filters: jax.Array


def prepare_insertion(pre, analysis, projection):
    """Prepare compact insertion facts once, before visiting observer children.

    Args:
        pre: Original clue and observer coordinates [N].
        analysis: Validated focus and connection meanings.
        projection: Exact recipient support and group-specific positive touches.

    Returns:
        Compact facts with the same N parent rows and existing group axes.
    """
    # Only the recipient's cards and focus support are needed inside insertion.
    rows = jnp.arange(pre.active.size)
    target = jnp.clip(pre.target_player, 0, pre.view.hand_card_ids.shape[1] - 1)
    cards = pre.view.hand_card_ids[rows, target]
    focus = (cards == pre.focus_card_id[:, None]) & (cards >= 0)
    support = mask_reductions.union(jnp.where(
        focus, projection.recipient_masks, jnp.uint32(0)
    ), axis=-1)
    return ClueInsertion(
        pre.active & (pre.action_kind >= 2), pre.focus_card_id, cards,
        clue_routes.FocusMeanings(
            analysis.direct_play_lanes, analysis.connection_plan, analysis.save
        ),
        support, projection.touch_identity_masks,
        projection.touch_requires_useful_copy, projection.identity_filters,
    )


def _insert_good_touch_facts(
    state, cards, enabled, variant_bits, touch_masks, requires_useful_copy,
):
    """Store positive touch facts using their exact child memberships.

    Args:
        state: Bounded convention storage for B games.
        cards: Recipient stable card IDs [B, H].
        enabled: Following clue flags [B].
        variant_bits: Allocated child memberships [B].
        touch_masks: This group's validated positive identities [B, H].
        requires_useful_copy: This group's useful-copy guarantees [B, H].

    Returns:
        Updated storage with merged facts or an explicit capacity failure.
    """
    # Visit recipient slots without gathering full hands or matching evidence.
    def insert(slot, carry):
        """Merge one recipient slot's positive touch fact into bounded storage.

        Args:
            slot: Recipient hand position.
            carry: Storage after earlier recipient slots.

        Returns:
            Storage with this fact inserted and any overflow retained.
        """
        # Identical card-and-mask facts share storage across interpretations.
        return observer_state.insert_good_touch_facts(
            carry, valid=enabled & (touch_masks[:, slot] != 0),
            card_id=cards[:, slot], identity_mask=touch_masks[:, slot],
            variant_bits=variant_bits,
            requires_useful_copy=requires_useful_copy[:, slot],
        )

    return jax.lax.fori_loop(0, cards.shape[1], insert, state)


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

    Apply literal restrictions first. When an observer has a supported meaning,
    replace every participating parent with its valid children, removing parents
    without an explanation. Otherwise retain that observer's literal fallback.
    Return the memberships and identity masks needed for insertion.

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
        with feasible witnesses then replace observer alternatives atomically.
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
    outer = state.variant_outer[:, :variants]
    participating = participates_rows & literal_rows & (outer >= 0)
    supported = participating & jnp.any(valid_rows, axis=-1)

    # Trust a supported explanation without rescuing its unsupported siblings.
    # An observer with no explanation keeps the existing literal-only fallback.
    same_observer = outer[:, :, None] == outer[:, None, :]
    observer_has_support = jnp.any(
        same_observer & supported[:, None, :], axis=-1
    )
    selected_rows = participating & observer_has_support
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


def apply_following_clue(state, insertion, follows, membership, group, group_id):
    """Store one allocated explanation using its validated compact facts.

    Args:
        state: Bounded storage with child memberships already allocated.
        insertion: Selected parent insertion facts, one row per game.
        follows: Following parent flags [B].
        membership: Exact allocated child memberships [B].
        group: Selected meaning-group positions [B].
        group_id: Shared clue-group IDs [B].

    Returns:
        Storage containing this group's positive touch facts and focus routes.
        Failure sets overflow; the enclosing update owns atomic rollback.
    """
    # Select the matching focus filter and positive side facts together.
    rows = jnp.arange(follows.size)
    identity_filter = insertion.filters[rows, group]
    touches = insertion.touches[rows, group]
    enabled = follows & insertion.active & (membership != 0)
    state = _insert_good_touch_facts(
        state, insertion.cards, enabled, membership, touches,
        insertion.touch_requires_useful_copy[rows, group],
    )
    return clue_routes.insert_group(
        state, insertion.focus, insertion.meanings, enabled, membership,
        identity_filter, insertion.recipient_support & identity_filter, group_id,
    )
