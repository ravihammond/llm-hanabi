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
from .promise_constraints import apply_prompt_group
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
    CardNoteKind,
    HSMState,
    RouteKind,
    _CluePromiseProjection,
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
    max_player = pre.view.hand_card_ids.shape[1] - 1
    target = jnp.clip(pre.target_player.astype(jnp.int32), 0, max_player)
    cards = pre.view.hand_card_ids[batch, target]
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    touched = pre.touched_card_mask[batch[:, None], safe_cards]
    newly_touched = (cards >= 0) & touched & ~pre.view.gotten[batch[:, None], safe_cards]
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
    meanings = jnp.where(valid, group_masks, jnp.uint32(0))
    guards = jnp.full(
        (pre.active.shape[0], MAX_SEMANTIC_GROUPS, pre.view.hand_card_ids.shape[2]),
        FULL_IDENTITY_MASK,
        dtype=jnp.uint32,
    )
    group = jnp.arange(MAX_SEMANTIC_GROUPS, dtype=jnp.int32)[None, :]
    guards = guards.at[
        batch[:, None], group, jnp.clip(focus_slot, 0, guards.shape[2] - 1)[:, None]
    ].set(filters)
    return guards, valid, filters, meanings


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
        promised=grounding.observer_promised,
        promise_capacities=grounding.observer_promise_capacities,
        promise_minimums=grounding.observer_promise_minimums,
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
        promised=grounding.recipient_promised,
        promise_capacities=grounding.recipient_promise_capacities,
        promise_minimums=grounding.recipient_promise_minimums,
    )
    recipient = jnp.where(
        same[:, None],
        repaired.identity_masks[..., :hand_size],
        repaired.identity_masks[..., hand_size:],
    )
    return repaired, recipient


def _connection_promises(
    analysis: ClueAnalysis, identity_filters: jnp.ndarray
) -> tuple[jnp.ndarray, ...]:
    """Select each semantic group's installed Route prerequisites."""

    plan = analysis.connection_plan
    belongs = (
        plan.valid[:, None]
        & ((plan.identity_mask[:, None] & identity_filters[..., None]) != 0)
    )
    lane = jnp.argmax(belongs, axis=2)
    row = jnp.arange(identity_filters.shape[0], dtype=jnp.int32)[:, None]
    cards = plan.candidate_card_ids[row, lane]
    masks = plan.prerequisite_masks[row, lane]
    kinds = plan.prerequisite_kinds[row, lane]
    positions = jnp.arange(masks.shape[2], dtype=jnp.int8)
    counts = plan.prerequisite_count[row, lane]
    valid = jnp.any(belongs, axis=2)[..., None] & (positions < counts[..., None])
    return cards, masks, kinds, plan.candidate_counts[row, lane], valid


def _recipient_frame_cards(
    pre: _PreAction, valid: jnp.ndarray, groups: int
) -> jnp.ndarray:
    """Return Stable Card IDs aligned with recipient grounding frames."""

    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    max_player = pre.view.hand_card_ids.shape[1] - 1
    outer = jnp.clip(pre.view.outer_observer.astype(jnp.int32), 0, max_player)
    target = jnp.clip(pre.target_player.astype(jnp.int32), 0, max_player)
    cards = jnp.concatenate(
        (pre.view.hand_card_ids[batch, outer], pre.view.hand_card_ids[batch, target]),
        axis=1,
    )
    cards = jnp.where(valid, cards, jnp.int8(-1))
    return jnp.broadcast_to(
        cards[:, None], (cards.shape[0], groups, cards.shape[1])
    )


def _add_connection_promises(
    pre: _PreAction,
    cards: jnp.ndarray,
    masks: jnp.ndarray,
    kinds: jnp.ndarray,
    counts: jnp.ndarray,
    valid: jnp.ndarray,
    frame_cards: jnp.ndarray,
    local: jnp.ndarray,
    promised: jnp.ndarray,
    eligible: jnp.ndarray,
    minimums: jnp.ndarray,
    promise_capacities: jnp.ndarray,
    existing_promised: jnp.ndarray,
) -> tuple[jnp.ndarray, ...]:
    """Overlay exact Finesses and complete Prompt candidate groups."""

    rows, groups, stage_count, candidate_count = cards.shape
    row = jnp.arange(rows, dtype=jnp.int32)[:, None, None, None]
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    visible_domains = pre.view.subject_identity_masks[row, safe_cards]
    in_frame = jnp.any(
        frame_cards[..., None, :, None] == cards[..., None, :], axis=3
    )
    candidate_axis = jnp.arange(candidate_count, dtype=jnp.int8)
    candidate_valid = valid[..., None] & (candidate_axis < counts[..., None])
    visible = candidate_valid & ~in_frame
    exact = (visible_domains != 0) & (
        visible_domains & (visible_domains - jnp.uint32(1)) == 0
    )
    supports = (visible_domains & masks[..., None]) != 0
    stable_promised = jnp.broadcast_to(
        existing_promised[:, None, None], (rows, groups, stage_count, MAX_CARDS)
    )
    already = jnp.take_along_axis(
        stable_promised, safe_cards, axis=3
    )
    feasible = jnp.ones((rows, groups), dtype=jnp.bool_)
    loads = jnp.zeros((rows, groups, NUM_IDENTITIES), dtype=jnp.int8)

    def apply(position: int, carry: tuple[jnp.ndarray, ...]):
        local, promised, eligible, minimums, loads, feasible = carry
        active = valid[:, :, position]
        required = masks[:, :, position]
        finesse = active & (kinds[:, :, position] == int(RouteKind.FINESSE))
        prompt = active & (kinds[:, :, position] == int(RouteKind.PROMPT))
        fine_card = cards[:, :, position, 0]
        fine_match = frame_cards == fine_card[..., None]
        fine_applies = finesse[..., None] & fine_match
        local &= jnp.where(fine_applies, required[..., None], FULL_IDENTITY_MASK)
        promised |= fine_applies
        base_minimums = minimums
        promised, eligible, minimums = apply_prompt_group(
            promised,
            eligible,
            minimums,
            frame_cards,
            cards[:, :, position],
            candidate_valid[:, :, position],
            required,
            prompt,
        )
        fine_visible = finesse & visible[:, :, position, 0]
        fine_ok = exact[:, :, position, 0] & supports[:, :, position, 0]
        feasible &= ~fine_visible | fine_ok
        prompt_match = prompt & jnp.any(
            visible[:, :, position] & exact[:, :, position] & supports[:, :, position],
            axis=2,
        )
        has_frame = jnp.any(
            candidate_valid[:, :, position] & in_frame[:, :, position], axis=2
        )
        feasible &= ~prompt | has_frame | prompt_match
        restore = prompt_match[..., None] & (
            (required[..., None] & IDENTITY_BITS) != 0
        )
        minimums = jnp.where(restore, base_minimums, minimums)
        fine_new = fine_visible & fine_ok & ~already[:, :, position, 0]
        prompt_old = jnp.any(
            visible[:, :, position] & exact[:, :, position]
            & supports[:, :, position] & already[:, :, position], axis=2
        )
        prompt_new = prompt_match & ~prompt_old
        load_mask = jnp.where(fine_new | prompt_new, required, jnp.uint32(0))
        loads += ((load_mask[..., None] & IDENTITY_BITS) != 0).astype(jnp.int8)
        return local, promised, eligible, minimums, loads, feasible

    carry = (local, promised, eligible, minimums, loads, feasible)
    local, promised, eligible, minimums, loads, feasible = jax.lax.fori_loop(
        0, stage_count, apply, carry
    )
    feasible &= jnp.all(loads <= promise_capacities, axis=2)
    capacities = jnp.maximum(promise_capacities - loads, jnp.int8(0))
    local &= jnp.where(promised, eligible, FULL_IDENTITY_MASK)
    return local, promised, capacities, minimums, feasible


def _prospective_promise_validity(
    pre: _PreAction,
    analysis: ClueAnalysis,
    grounding: _GroundingContext,
    recipient: GroundedDomains,
    recipient_masks: jnp.ndarray,
    identity_filters: jnp.ndarray,
    good_touch_trusted: jnp.ndarray,
) -> jnp.ndarray:
    """Check each clue meaning with focus and side promises together."""

    rows, groups = identity_filters.shape
    hand_size = recipient_masks.shape[1]
    batch = jnp.arange(rows, dtype=jnp.int32)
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
    side_promised = newly_touched & (useful != 0) & good_touch_trusted[:, None]
    focus = cards == pre.focus_card_id[:, None]
    has_meaning = identity_filters != 0
    target_promised = side_promised[:, None] | (focus[:, None] & has_meaning[..., None])
    target_local = jnp.where(side_promised[:, None], useful[:, None], FULL_IDENTITY_MASK)
    target_local &= jnp.where(
        focus[:, None] & has_meaning[..., None],
        identity_filters[..., None],
        FULL_IDENTITY_MASK,
    )
    frame_shape = (rows, groups, 2 * hand_size)
    local = jnp.full(frame_shape, FULL_IDENTITY_MASK, dtype=jnp.uint32)
    eligible = jnp.full(frame_shape, FULL_IDENTITY_MASK, dtype=jnp.uint32)
    promised = jnp.broadcast_to(grounding.recipient_promised[:, None], frame_shape)
    minimums = jnp.broadcast_to(
        grounding.recipient_promise_minimums[:, None],
        (rows, groups, NUM_IDENTITIES),
    )
    same = pre.target_player == pre.view.outer_observer
    slots = jnp.arange(hand_size, dtype=jnp.int32)[None] + jnp.where(
        same[:, None], 0, hand_size
    )
    group = jnp.arange(groups, dtype=jnp.int32)[None, :, None]
    row = batch[:, None, None]
    frame_slots = slots[:, None, :]
    local = local.at[row, group, frame_slots].set(target_local)
    promised = promised.at[row, group, frame_slots].set(
        promised[row, group, frame_slots] | target_promised
    )
    connection = _connection_promises(analysis, identity_filters)
    promise_capacities = jnp.broadcast_to(
        grounding.recipient_promise_capacities[:, None],
        (rows, groups, NUM_IDENTITIES),
    )
    frame_cards = _recipient_frame_cards(
        pre, grounding.recipient_valid, groups
    )
    (
        local,
        promised,
        promise_capacities,
        minimums,
        connection_feasible,
    ) = (
        _add_connection_promises(
            pre,
            *connection,
            frame_cards,
            local,
            promised,
            eligible,
            minimums,
            promise_capacities,
            grounding.stable_promised,
        )
    )
    domains = recipient.identity_masks[:, None] & local
    valid = jnp.broadcast_to(grounding.recipient_valid[:, None], frame_shape)
    capacities = jnp.broadcast_to(
        grounding.recipient_capacities[:, None],
        (rows, groups, NUM_IDENTITIES),
    )
    repaired = repair_grounding(
        domains,
        valid,
        capacities,
        jnp.broadcast_to(recipient.feasible[:, None], (rows, groups)),
        jnp.broadcast_to(recipient.matching[:, None], frame_shape),
        max_repairs=2 * hand_size,
        promised=promised,
        promise_capacities=promise_capacities,
        promise_minimums=minimums,
    )
    return connection_feasible & repaired.feasible


def project_clue_promises(
    pre: _PreAction,
    analysis: ClueAnalysis,
    grounding: _GroundingContext,
    good_touch_trusted: jnp.ndarray,
) -> _CluePromiseProjection:
    """Project one hypothetical clue into exact feasible child meanings."""

    guards, valid, filters, _ = _semantic_partitions(pre, analysis, pre.active)
    literal, literal_guards, observer_applies = _literal_clue_grounding(
        pre, grounding, pre.active
    )
    recipient, recipient_masks = _literal_recipient_grounding(
        pre, grounding, pre.active
    )
    guards &= literal_guards[:, None]
    valid &= literal.feasible[:, None]
    promise_filters = jnp.concatenate(
        (filters, jnp.zeros((filters.shape[0], 1), dtype=jnp.uint32)), axis=1
    )
    promise_feasible = _prospective_promise_validity(
        pre,
        analysis,
        grounding,
        recipient,
        recipient_masks,
        promise_filters,
        good_touch_trusted,
    )
    valid &= promise_feasible[:, :MAX_SEMANTIC_GROUPS]
    valid &= recipient.feasible[:, None]
    return _CluePromiseProjection(
        guards,
        valid,
        filters,
        literal_guards,
        literal.feasible,
        observer_applies,
        recipient_masks,
        recipient.feasible,
        good_touch_trusted,
        promise_feasible[:, -1] & recipient.feasible,
    )


def condition_clue_analysis(
    analysis: ClueAnalysis, projection: _CluePromiseProjection
) -> ClueAnalysis:
    """Remove semantic lanes without an exact feasible child witness."""

    supported = jnp.bitwise_or.reduce(
        jnp.where(projection.valid, projection.identity_filters, jnp.uint32(0)),
        axis=1,
    )
    allowed = (supported[:, None] & IDENTITY_BITS) != 0
    plan = analysis.connection_plan
    plan = plan.replace(
        valid=plan.valid & ((plan.identity_mask & supported[:, None]) != 0)
    )
    save = analysis.save.replace(
        valid=analysis.save.valid & allowed,
        protective=analysis.save.protective & allowed,
        five_class=analysis.save.five_class & allowed,
        two_class=analysis.save.two_class & allowed,
        critical_class=analysis.save.critical_class & allowed,
        five_save=analysis.save.five_save & allowed,
        two_save=analysis.save.two_save & allowed,
        critical_save=analysis.save.critical_save & allowed,
    )
    good_touch_failed = (
        analysis.effective_gtp_follow & ~projection.good_touch_feasible
    )
    return analysis.replace(
        direct_play_lanes=analysis.direct_play_lanes & allowed,
        connection_plan=plan,
        connection_lanes=analysis.connection_lanes & allowed,
        save=save,
        effective_gtp_follow=(
            analysis.effective_gtp_follow & projection.good_touch_feasible
        ),
        effective_gtp_violation=(
            analysis.effective_gtp_violation | good_touch_failed
        ),
    )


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
    participates = follows & accepted_clue
    guards = projection.guards
    valid = projection.valid
    variants = pre.active.shape[0] // batch_size
    guard_rows = guards.reshape(
        batch_size, variants, MAX_SEMANTIC_GROUPS, guards.shape[2]
    )
    valid_rows = valid.reshape(batch_size, variants, MAX_SEMANTIC_GROUPS)
    filter_rows = projection.identity_filters.reshape(
        batch_size, variants, MAX_SEMANTIC_GROUPS
    )
    literal_rows = (
        projection.literal_feasible & projection.recipient_feasible
    ).reshape(batch_size, variants)
    accepted_rows = accepted_clue.reshape(batch_size, variants)
    observer_rows = projection.observer_applies.reshape(batch_size, variants)
    observer_feasible_rows = projection.literal_feasible.reshape(
        batch_size, variants
    )
    keep_rows = ~accepted_rows | ~observer_rows | observer_feasible_rows
    summary = retain_variants(summary, keep_rows, variants)
    participates_rows = participates.reshape(batch_size, variants)
    literal_guard_rows = projection.literal_guards.reshape(
        batch_size, variants, -1
    )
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
