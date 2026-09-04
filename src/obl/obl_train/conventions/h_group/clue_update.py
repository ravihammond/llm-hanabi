"""Follow-gated compact fact and Route advancement."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .clue_analysis import ClueAnalysis
from .connection_semantics import MAX_CONNECTION_LANES
from .copy_grounding import GroundedDomains, repair_grounding
from .perspective_state import (
    insert_good_touch_facts,
    retain_variants,
    split_all_variants_with_membership,
)
from .route_state import card_owner_and_slot
from .route_store import insert_route
from .types import (
    FULL_IDENTITY_MASK,
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_INDEX,
    IDENTITY_RANKS,
    MAX_CARDS,
    MAX_PREREQUISITES,
    NUM_IDENTITIES,
    SAVE_CRITICAL_FLAG,
    SAVE_FIVE_FLAG,
    SAVE_TWO_FLAG,
    HSMState,
    RouteKind,
    _GroundingContext,
    _PreAction,
)

MAX_SEMANTIC_GROUPS = 5


def _pack_identity_lanes(valid: jnp.ndarray) -> jnp.ndarray:
    """Pack final Boolean identity lanes into uint32 masks."""

    return jnp.bitwise_or.reduce(
        jnp.where(valid, IDENTITY_BITS[None, :], jnp.uint32(0)), axis=-1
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
            valid=(
                enabled
                & plan.valid[:, lane]
                & (identity_mask != 0)
            ),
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
    target = jnp.clip(
        pre.target_player.astype(jnp.int32), 0, pre.view.hand_card_ids.shape[1] - 1
    )
    cards = pre.view.hand_card_ids[batch, target]
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    newly_touched = (
        (cards >= 0)
        & pre.touched_card_mask[batch[:, None], safe_cards]
        & ~pre.view.gotten[batch[:, None], safe_cards]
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


def _same_lane_semantics(
    pre: _PreAction, analysis: ClueAnalysis
) -> tuple[jnp.ndarray, ...]:
    """Compare exact future behavior across the five supported clue lanes."""

    recognized = (
        analysis.direct_play_lanes | analysis.connection_lanes | analysis.save.valid
    )
    ordered = jnp.sort(
        jnp.where(
            analysis.supported_focus_lanes & recognized,
            IDENTITY_INDEX[None, :],
            NUM_IDENTITIES,
        ),
        axis=1,
    )[:, :MAX_SEMANTIC_GROUPS]
    lane_valid = ordered < NUM_IDENTITIES
    identities = jnp.clip(ordered, 0, NUM_IDENTITIES - 1)

    def gather(field: jnp.ndarray) -> jnp.ndarray:
        indices = identities.reshape(
            identities.shape + (1,) * (field.ndim - identities.ndim)
        )
        return jnp.take_along_axis(
            field,
            jnp.broadcast_to(indices, identities.shape + field.shape[2:]),
            axis=1,
        )

    plan = analysis.connection_plan

    def route_field(field: jnp.ndarray, fill: int) -> jnp.ndarray:
        mask = plan.valid.reshape(plan.valid.shape + (1,) * (field.ndim - 2))
        return jnp.where(mask, field, fill)

    fields = (
        gather(analysis.direct_play_lanes),
        gather(analysis.save.valid),
        gather(analysis.save.five_save),
        gather(analysis.save.two_save),
        gather(analysis.save.critical_save),
        plan.valid,
        route_field(plan.prerequisite_count, 0),
        route_field(plan.prerequisite_masks, 0),
        route_field(plan.candidate_card_ids, -1),
        route_field(plan.candidate_counts, 0),
        route_field(plan.prerequisite_kinds, 0),
        route_field(plan.prerequisite_owners, -1),
    )
    same = lane_valid[:, :, None] & lane_valid[:, None, :]
    for field in fields:
        equal = field[:, :, None, ...] == field[:, None, :, ...]
        if equal.ndim > 3:
            equal = jnp.all(equal, axis=tuple(range(3, equal.ndim)))
        same &= equal
    _, card_slot = card_owner_and_slot(pre.view.hand_card_ids)
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    safe_focus = jnp.clip(pre.focus_card_id, 0, MAX_CARDS - 1)
    focus_slot = card_slot[batch, safe_focus]
    useful = jnp.take_along_axis(
        analysis.good_touch.useful_identity_masks,
        jnp.clip(focus_slot, 0, pre.view.hand_card_ids.shape[2] - 1)[:, None, None],
        axis=2,
    )[..., 0]
    useful_support = (useful[..., None] & IDENTITY_BITS) != 0
    useful_support = jnp.take_along_axis(
        useful_support,
        identities[:, None, :],
        axis=2,
    )
    same &= jnp.all(
        useful_support[:, :, :, None] == useful_support[:, :, None, :], axis=1
    )
    return identities, lane_valid, same


def _semantic_partitions(
    pre: _PreAction, analysis: ClueAnalysis, follows: jnp.ndarray
) -> tuple[jnp.ndarray, ...]:
    """Build up to five exact guard groups for distinct clue meanings."""

    identities, lane_valid, same = _same_lane_semantics(pre, analysis)
    lanes = jnp.arange(MAX_SEMANTIC_GROUPS, dtype=jnp.int32)
    earlier = lanes[None, None, :] < lanes[None, :, None]
    representative = lane_valid & ~jnp.any(same & earlier, axis=2)
    ordered = jnp.sort(
        jnp.where(representative, lanes[None, :], MAX_SEMANTIC_GROUPS), axis=1
    )
    group_valid = ordered < MAX_SEMANTIC_GROUPS
    safe_group = jnp.clip(ordered, 0, MAX_SEMANTIC_GROUPS - 1)
    members = jnp.take_along_axis(same, safe_group[..., None], axis=1)
    identity_bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    group_masks = jnp.bitwise_or.reduce(
        jnp.where(members, identity_bits[:, None, :], jnp.uint32(0)), axis=2
    )
    card_owner, card_slot = card_owner_and_slot(pre.view.hand_card_ids)
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    safe_focus = jnp.clip(pre.focus_card_id, 0, MAX_CARDS - 1)
    focus_owner = card_owner[batch, safe_focus]
    focus_slot = card_slot[batch, safe_focus]
    group_count = jnp.sum(group_valid, axis=1)
    needs_split = (
        follows
        & pre.active
        & (pre.action_kind >= 2)
        & (focus_owner == pre.view.outer_observer)
        & (group_count > 0)
    )
    first = jnp.arange(MAX_SEMANTIC_GROUPS) == 0
    valid = jnp.where(
        needs_split[:, None],
        group_valid,
        first[None, :] & (group_count > 0)[:, None],
    )
    filters = jnp.where(
        needs_split[:, None],
        group_masks,
        jnp.where(first[None, :], FULL_IDENTITY_MASK, jnp.uint32(0)),
    )
    guards = jnp.full(
        (pre.active.shape[0], MAX_SEMANTIC_GROUPS, pre.view.hand_card_ids.shape[2]),
        FULL_IDENTITY_MASK,
        dtype=jnp.uint32,
    )
    group = jnp.arange(MAX_SEMANTIC_GROUPS, dtype=jnp.int32)[None, :]
    guards = guards.at[
        batch[:, None], group, jnp.clip(focus_slot, 0, guards.shape[2] - 1)[:, None]
    ].set(filters)
    return guards, valid, filters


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

    is_clue = pre.action_kind >= 2
    enabled = follows & pre.active & is_clue & (variant_bits != 0)
    allowed = (identity_filter[:, None] & IDENTITY_BITS) != 0
    recipient_support = _recipient_focus_support(
        pre, identity_filter, recipient_masks
    )
    playable = (
        pre.view.public_fireworks[:, IDENTITY_COLORS] == IDENTITY_RANKS
    )
    direct_accepted = jnp.any(analysis.direct_play_lanes & allowed, axis=1)
    direct = (
        (recipient_support[:, None] & IDENTITY_BITS) != 0
    ) & playable & direct_accepted[:, None]
    summary = _insert_good_touch_facts(
        summary,
        pre,
        analysis,
        enabled & good_touch_trusted,
        variant_bits,
        identity_filter,
        recipient_masks,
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


def _literal_hand_restriction(
    pre: _PreAction, owner: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return current hand cards and complete literal clue restrictions."""

    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    safe_owner = jnp.clip(
        owner.astype(jnp.int32), 0, pre.view.hand_card_ids.shape[1] - 1
    )
    cards = pre.view.hand_card_ids[batch, safe_owner]
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    touched = pre.touched_card_mask[batch[:, None], safe_cards]
    matches = jnp.where(
        pre.clue_is_color[:, None],
        IDENTITY_INDEX[None, :] // 5 == pre.clue_value[:, None],
        IDENTITY_INDEX[None, :] % 5 == pre.clue_value[:, None],
    )
    clue_mask = _pack_identity_lanes(matches)
    restriction = jnp.where(
        touched, clue_mask[:, None], FULL_IDENTITY_MASK ^ clue_mask[:, None]
    )
    return cards, restriction


def _literal_clue_grounding(
    pre: _PreAction,
    grounding: _GroundingContext,
    accepted: jnp.ndarray,
) -> tuple[GroundedDomains, jnp.ndarray, jnp.ndarray]:
    """Apply the complete literal clue to each recipient O/O frame."""

    outer = jnp.clip(
        pre.view.outer_observer.astype(jnp.int32),
        0,
        pre.view.hand_card_ids.shape[1] - 1,
    )
    cards, restriction = _literal_hand_restriction(pre, outer)
    applies = (
        accepted
        & pre.active
        & (pre.action_kind >= int(2))
        & (pre.target_player == pre.view.outer_observer)
    )
    restrictions = jnp.where(applies[:, None], restriction, FULL_IDENTITY_MASK)
    hand_size = cards.shape[-1]
    domains = grounding.observer_domains.at[..., :hand_size].set(
        grounding.observer_domains[..., :hand_size] & restrictions
    )
    repaired = repair_grounding(
        domains,
        grounding.observer_valid,
        grounding.observer_capacities,
        pre.active & grounding.observer_feasible,
        grounding.observer_matching,
        max_repairs=hand_size,
    )
    guards = jnp.where(
        applies[:, None],
        repaired.identity_masks[..., :hand_size],
        FULL_IDENTITY_MASK,
    )
    return repaired, guards, applies


def _literal_recipient_grounding(
    pre: _PreAction,
    grounding: _GroundingContext,
    accepted: jnp.ndarray,
) -> tuple[GroundedDomains, jnp.ndarray]:
    """Ground the recipient's modeled self-belief after the literal clue."""

    target = jnp.clip(
        pre.target_player.astype(jnp.int32),
        0,
        pre.view.hand_card_ids.shape[1] - 1,
    )
    cards, restriction = _literal_hand_restriction(pre, target)
    hand_size = cards.shape[-1]
    same = pre.target_player == pre.view.outer_observer
    applies = accepted & pre.active & (pre.action_kind >= int(2))
    domains = grounding.recipient_domains
    first = domains[..., :hand_size] & jnp.where(
        (applies & same)[:, None], restriction, FULL_IDENTITY_MASK
    )
    second = domains[..., hand_size:] & jnp.where(
        (applies & ~same)[:, None], restriction, FULL_IDENTITY_MASK
    )
    domains = jnp.concatenate((first, second), axis=-1)
    repaired = repair_grounding(
        domains,
        grounding.recipient_valid,
        grounding.recipient_capacities,
        pre.active & grounding.recipient_feasible,
        grounding.recipient_matching,
        max_repairs=hand_size,
    )
    recipient = jnp.where(
        same[:, None],
        repaired.identity_masks[..., :hand_size],
        repaired.identity_masks[..., hand_size:],
    )
    return repaired, recipient


def _repair_partition_validity(
    grounding: _GroundingContext,
    literal: GroundedDomains,
    partition_guards: jnp.ndarray,
    partition_valid: jnp.ndarray,
) -> jnp.ndarray:
    """Repair independent semantic groups from the literal O/O witness."""

    group_count = partition_guards.shape[1]
    hand_size = partition_guards.shape[2]
    candidates = jnp.broadcast_to(
        literal.identity_masks[:, None],
        (literal.identity_masks.shape[0], group_count)
        + literal.identity_masks.shape[1:],
    )
    candidates = candidates.at[..., :hand_size].set(
        candidates[..., :hand_size] & partition_guards
    )
    valid = jnp.broadcast_to(grounding.observer_valid[:, None], candidates.shape)
    capacities = jnp.broadcast_to(
        grounding.observer_capacities[:, None],
        candidates.shape[:-1] + (NUM_IDENTITIES,),
    )
    feasible = jnp.broadcast_to(literal.feasible[:, None], partition_valid.shape)
    matching = jnp.broadcast_to(literal.matching[:, None], candidates.shape)
    repaired = repair_grounding(
        candidates,
        valid,
        capacities,
        feasible,
        matching,
        max_repairs=1,
    )
    return partition_valid & literal.feasible[:, None] & repaired.feasible


def prepare_following_clue_variants(
    summary: HSMState,
    pre: _PreAction,
    analysis: ClueAnalysis,
    grounding: _GroundingContext,
    accepted: jnp.ndarray,
    follows: jnp.ndarray,
    batch_size: int,
) -> tuple[HSMState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Partition every following parent with one atomic vector allocation."""

    accepted_clue = accepted & pre.active & (pre.action_kind >= 2)
    participates = follows & accepted_clue
    guards, valid, filters = _semantic_partitions(pre, analysis, participates)
    literal, literal_guards, observer_applies = _literal_clue_grounding(
        pre, grounding, accepted
    )
    recipient, recipient_masks = _literal_recipient_grounding(
        pre, grounding, accepted
    )
    guards &= literal_guards[:, None, :]
    valid = _repair_partition_validity(grounding, literal, guards, valid)
    valid &= recipient.feasible[:, None]
    variants = pre.active.shape[0] // batch_size
    guard_rows = guards.reshape(
        batch_size, variants, MAX_SEMANTIC_GROUPS, guards.shape[2]
    )
    valid_rows = valid.reshape(batch_size, variants, MAX_SEMANTIC_GROUPS)
    filter_rows = filters.reshape(batch_size, variants, MAX_SEMANTIC_GROUPS)
    literal_rows = (literal.feasible & recipient.feasible).reshape(
        batch_size, variants
    )
    accepted_rows = accepted_clue.reshape(batch_size, variants)
    observer_rows = observer_applies.reshape(batch_size, variants)
    observer_feasible_rows = literal.feasible.reshape(batch_size, variants)
    keep_rows = ~accepted_rows | ~observer_rows | observer_feasible_rows
    summary = retain_variants(summary, keep_rows, variants)
    participates_rows = participates.reshape(batch_size, variants)
    literal_guard_rows = literal_guards.reshape(batch_size, variants, -1)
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
    selected_rows = participates_rows & literal_rows & jnp.any(valid_rows, axis=2)
    split_state, memberships = split_all_variants_with_membership(
        summary,
        partition_guard_masks=guard_rows,
        partition_valid=valid_rows,
        selected_parents=selected_rows,
    )
    recipient_masks = jnp.where(
        recipient.feasible[:, None], recipient_masks, jnp.uint32(0)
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
