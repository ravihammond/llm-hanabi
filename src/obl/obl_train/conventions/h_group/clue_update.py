"""Follow-gated compact fact and Route advancement."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .clue_analysis import ClueAnalysis
from .clue_promises import (
    MAX_SEMANTIC_GROUPS,
    _pack_identity_lanes,
    condition_clue_analysis as condition_clue_analysis,
    project_clue_promises as project_clue_promises,
)
from .connection_semantics import MAX_CONNECTION_LANES
from .perspective_state import (
    insert_good_touch_facts,
    retain_variants,
    split_all_variants_with_membership,
)
from .route_state import card_owner_and_slot
from .route_store import insert_route
from .types import (
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_RANKS,
    MAX_CARDS,
    MAX_PREREQUISITES,
    SAVE_CRITICAL_FLAG,
    SAVE_FIVE_FLAG,
    SAVE_TWO_FLAG,
    HSMState,
    RouteKind,
    _CluePromiseProjection,
    _PreAction,
)


def _empty_route_fields(batch_size: int, hand_size: int) -> tuple[jnp.ndarray, ...]:
    """Return empty prerequisite arrays for direct and Save Routes."""

    shape = (batch_size, MAX_PREREQUISITES)
    return (
        jnp.zeros(shape, dtype=jnp.uint32),
        jnp.full(shape + (hand_size,), -1, dtype=jnp.int8),
        jnp.zeros(shape, dtype=jnp.int8),
        jnp.zeros(shape, dtype=jnp.int8),
        jnp.full(shape, -1, dtype=jnp.int8),
    )


def _insert_identity_route(
    summary: HSMState,
    pre: _PreAction,
    *,
    valid_lanes: jnp.ndarray,
    enabled: jnp.ndarray,
    variant_bits: jnp.ndarray,
    kind: RouteKind,
    reason_flags: int = 0,
) -> HSMState:
    """Insert one packed direct Play or Save Route."""

    batch_size = pre.active.shape[0]
    masks, cards, counts, kinds, owners = _empty_route_fields(
        batch_size, summary.hand_card_ids.shape[2]
    )
    identity_mask = _pack_identity_lanes(valid_lanes)
    return insert_route(
        summary,
        valid=enabled & (identity_mask != 0),
        variant_bits=variant_bits,
        focus_card_id=pre.focus_card_id,
        identity_mask=identity_mask,
        final_kind=jnp.full((batch_size,), int(kind) | reason_flags, dtype=jnp.int8),
        prerequisite_masks=masks,
        candidate_card_ids=cards,
        candidate_counts=counts,
        candidate_indices=counts,
        prerequisite_kinds=kinds,
        prerequisite_owners=owners,
        prerequisite_count=jnp.zeros((batch_size,), dtype=jnp.int8),
    )


def _insert_save_routes(
    summary: HSMState,
    pre: _PreAction,
    analysis: ClueAnalysis,
    enabled: jnp.ndarray,
    variant_bits: jnp.ndarray,
    allowed: jnp.ndarray,
    recipient_support: jnp.ndarray,
) -> HSMState:
    """Insert exact Save-reason groups without adding persistent fields."""

    membership = (recipient_support[:, None] & IDENTITY_BITS) != 0
    groups = (
        (
            analysis.save.five_save,
            analysis.save.five_class,
            SAVE_FIVE_FLAG,
        ),
        (
            analysis.save.two_save,
            analysis.save.two_class,
            SAVE_TWO_FLAG,
        ),
        (
            analysis.save.critical_save,
            analysis.save.critical_class,
            SAVE_CRITICAL_FLAG,
        ),
    )
    for accepted_lanes, identity_class, reason_flags in groups:
        accepted = jnp.any(accepted_lanes & allowed, axis=1)
        summary = _insert_identity_route(
            summary,
            pre,
            valid_lanes=membership & identity_class & accepted[:, None],
            enabled=enabled,
            variant_bits=variant_bits,
            kind=RouteKind.SAVE,
            reason_flags=reason_flags,
        )
    return summary


def _recipient_focus_support(
    pre: _PreAction,
    identity_filter: jnp.ndarray,
    recipient_masks: jnp.ndarray,
) -> jnp.ndarray:
    """Return the recipient's accepted support for the focused card."""

    _, slots = card_owner_and_slot(pre.view.hand_card_ids)
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    focus_slot = slots[batch, jnp.clip(pre.focus_card_id, 0, MAX_CARDS - 1)]
    support = jnp.take_along_axis(
        recipient_masks,
        jnp.clip(focus_slot, 0, recipient_masks.shape[1] - 1)[:, None],
        axis=1,
    )[:, 0]
    return support & identity_filter


def _insert_connection_routes(
    summary: HSMState,
    pre: _PreAction,
    analysis: ClueAnalysis,
    enabled: jnp.ndarray,
    variant_bits: jnp.ndarray,
    identity_filter: jnp.ndarray,
    recipient_support: jnp.ndarray,
) -> HSMState:
    """Insert bounded connection configurations with ordered cursors."""

    plan = analysis.connection_plan

    def insert(lane: int, carry: HSMState) -> HSMState:
        identity_mask = (
            plan.identity_mask[:, lane] & identity_filter & recipient_support
        )
        return insert_route(
            carry,
            valid=(enabled & plan.valid[:, lane] & (identity_mask != 0)),
            variant_bits=variant_bits,
            focus_card_id=pre.focus_card_id,
            identity_mask=identity_mask,
            final_kind=jnp.full(pre.active.shape, int(RouteKind.PLAY), dtype=jnp.int8),
            prerequisite_masks=plan.prerequisite_masks[:, lane],
            candidate_card_ids=plan.candidate_card_ids[:, lane],
            candidate_counts=plan.candidate_counts[:, lane],
            candidate_indices=jnp.zeros_like(plan.candidate_counts[:, lane]),
            prerequisite_kinds=plan.prerequisite_kinds[:, lane],
            prerequisite_owners=plan.prerequisite_owners[:, lane],
            prerequisite_count=plan.prerequisite_count[:, lane],
        )

    return jax.lax.fori_loop(0, MAX_CONNECTION_LANES, insert, summary)


def _insert_good_touch_facts(
    summary: HSMState,
    pre: _PreAction,
    analysis: ClueAnalysis,
    enabled: jnp.ndarray,
    variant_bits: jnp.ndarray,
    identity_filter: jnp.ndarray,
    recipient_masks: jnp.ndarray,
) -> HSMState:
    """Insert useful new touches using modeled-owner self-belief masks."""

    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    max_player = pre.view.hand_card_ids.shape[1] - 1
    target = jnp.clip(pre.target_player.astype(jnp.int32), 0, max_player)
    cards = pre.view.hand_card_ids[batch, target]
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    touched = pre.touched_card_mask[batch[:, None], safe_cards]
    newly_touched = (
        (cards >= 0) & touched & ~pre.view.gotten[batch[:, None], safe_cards]
    )
    useful = analysis.good_touch.useful_identity_masks[:, 0] & recipient_masks
    useful = jnp.where(
        cards == pre.focus_card_id[:, None],
        useful & identity_filter[:, None],
        useful,
    )

    def insert(slot: int, carry: HSMState) -> HSMState:
        return insert_good_touch_facts(
            carry,
            valid=enabled & newly_touched[:, slot] & (useful[:, slot] != 0),
            card_id=cards[:, slot],
            identity_mask=useful[:, slot],
            variant_bits=variant_bits,
        )

    return jax.lax.fori_loop(0, cards.shape[1], insert, summary)


def _insert_focus_routes(
    summary: HSMState,
    pre: _PreAction,
    analysis: ClueAnalysis,
    enabled: jnp.ndarray,
    variant_bits: jnp.ndarray,
    identity_filter: jnp.ndarray,
    recipient_support: jnp.ndarray,
) -> HSMState:
    """Insert direct, connected, and saved focus meanings for one group."""

    allowed = (identity_filter[:, None] & IDENTITY_BITS) != 0
    playable = pre.view.public_fireworks[:, IDENTITY_COLORS] == IDENTITY_RANKS
    direct_accepted = jnp.any(analysis.direct_play_lanes & allowed, axis=1)
    direct = (
        ((recipient_support[:, None] & IDENTITY_BITS) != 0)
        & playable
        & direct_accepted[:, None]
    )
    summary = _insert_identity_route(
        summary,
        pre,
        valid_lanes=direct,
        enabled=enabled,
        variant_bits=variant_bits,
        kind=RouteKind.PLAY,
    )
    summary = _insert_connection_routes(
        summary,
        pre,
        analysis,
        enabled,
        variant_bits,
        identity_filter,
        recipient_support,
    )
    return _insert_save_routes(
        summary,
        pre,
        analysis,
        enabled,
        variant_bits,
        allowed,
        recipient_support,
    )


def _apply_identity_group(
    summary: HSMState,
    pre: _PreAction,
    analysis: ClueAnalysis,
    variant_bits: jnp.ndarray,
    follows: jnp.ndarray,
    good_touch_trusted: jnp.ndarray,
    identity_filter: jnp.ndarray,
    recipient_masks: jnp.ndarray,
) -> HSMState:
    """Insert convention facts for one exact focus-semantic group."""

    enabled = follows & pre.active & (pre.action_kind >= 2) & (variant_bits != 0)
    recipient_support = _recipient_focus_support(pre, identity_filter, recipient_masks)
    summary = _insert_good_touch_facts(
        summary,
        pre,
        analysis,
        enabled & good_touch_trusted,
        variant_bits,
        identity_filter,
        recipient_masks,
    )
    return _insert_focus_routes(
        summary,
        pre,
        analysis,
        enabled,
        variant_bits,
        identity_filter,
        recipient_support,
    )


def _retain_literal_clue_knowledge(
    summary: HSMState,
    pre: _PreAction,
    projection: _CluePromiseProjection,
    accepted_clue: jnp.ndarray,
    batch_size: int,
) -> tuple[HSMState, jnp.ndarray]:
    """Retain observer-feasible variants and apply their literal clue guards."""

    variants = pre.active.shape[0] // batch_size
    literal_rows = (
        projection.literal_feasible & projection.recipient_feasible
    ).reshape(batch_size, variants)
    accepted_rows = accepted_clue.reshape(batch_size, variants)
    observer_rows = projection.observer_applies.reshape(batch_size, variants)
    observer_feasible_rows = projection.literal_feasible.reshape(batch_size, variants)
    keep_rows = ~accepted_rows | ~observer_rows | observer_feasible_rows
    summary = retain_variants(summary, keep_rows, variants)
    literal_guard_rows = projection.literal_guards.reshape(batch_size, variants, -1)
    current_guards = summary.variant_guard_masks[:, :variants]
    conditioned_guards = jnp.where(
        (observer_rows & literal_rows)[..., None],
        current_guards & literal_guard_rows,
        current_guards,
    )
    summary = summary.replace(
        variant_guard_masks=summary.variant_guard_masks.at[:, :variants].set(
            conditioned_guards
        )
    )
    return summary, literal_rows


def prepare_following_clue_variants(
    summary: HSMState,
    pre: _PreAction,
    projection: _CluePromiseProjection,
    accepted: jnp.ndarray,
    follows: jnp.ndarray,
    batch_size: int,
) -> tuple[HSMState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Commit the exact child meanings projected during classification."""

    accepted_clue = accepted & pre.active & (pre.action_kind >= 2)
    summary, literal_rows = _retain_literal_clue_knowledge(
        summary, pre, projection, accepted_clue, batch_size
    )
    variants = pre.active.shape[0] // batch_size
    group_shape = (batch_size, variants, MAX_SEMANTIC_GROUPS)
    guard_rows = projection.guards.reshape(group_shape + (projection.guards.shape[2],))
    valid_rows = projection.valid.reshape(group_shape)
    filter_rows = projection.identity_filters.reshape(group_shape)
    participates_rows = (follows & accepted_clue).reshape(batch_size, variants)
    selected_rows = participates_rows & literal_rows & jnp.any(valid_rows, axis=2)
    split_state, memberships = split_all_variants_with_membership(
        summary,
        partition_guard_masks=guard_rows,
        partition_valid=valid_rows,
        selected_parents=selected_rows,
    )
    recipient_masks = jnp.where(
        projection.recipient_feasible[:, None],
        projection.recipient_masks,
        jnp.uint32(0),
    )
    return split_state, memberships, filter_rows, recipient_masks


def apply_following_clue(
    summary: HSMState,
    pre: _PreAction,
    analysis: ClueAnalysis,
    follows: jnp.ndarray,
    membership: jnp.ndarray,
    good_touch_trusted: jnp.ndarray,
    identity_filter: jnp.ndarray,
    recipient_masks: jnp.ndarray,
) -> HSMState:
    """Add one prepared following semantic group's compact facts."""

    return _apply_identity_group(
        summary,
        pre,
        analysis,
        membership,
        follows,
        good_touch_trusted,
        identity_filter,
        recipient_masks,
    )
