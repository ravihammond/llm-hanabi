"""Exact prospective clue meanings and shared connection promise constraints."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .clue_analysis import ClueAnalysis
from .copy_grounding import GroundedDomains, repair_grounding
from .good_touch_semantics import selected_clue_geometry
from .promise_constraints import apply_supplier_group
from .route_state import card_owner_and_slot
from .types import (
    FULL_IDENTITY_MASK,
    IDENTITY_BITS,
    IDENTITY_INDEX,
    MAX_CARDS,
    NUM_IDENTITIES,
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


def _comparison_fields(
    analysis: ClueAnalysis, identities: jnp.ndarray
) -> tuple[jnp.ndarray, ...]:
    """Gather the exact direct, Save, and connection behavior of clue lanes."""

    def gather(field: jnp.ndarray) -> jnp.ndarray:
        """Select the supported clue identities from one semantic field."""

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
        """Ignore inactive connection fields when comparing clue meanings."""

        mask = plan.valid.reshape(plan.valid.shape + (1,) * (field.ndim - 2))
        return jnp.where(mask, field, fill)

    return (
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


def _same_focus_usefulness(
    pre: _PreAction, analysis: ClueAnalysis, identities: jnp.ndarray
) -> jnp.ndarray:
    """Compare each lane's focused Good Touch support in both owner views."""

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
    return jnp.all(
        useful_support[:, :, :, None] == useful_support[:, :, None, :], axis=1
    )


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
    same = lane_valid[:, :, None] & lane_valid[:, None, :]
    for field in _comparison_fields(analysis, identities):
        equal = field[:, :, None, ...] == field[:, None, :, ...]
        if equal.ndim > 3:
            equal = jnp.all(equal, axis=tuple(range(3, equal.ndim)))
        same &= equal
    same &= _same_focus_usefulness(pre, analysis, identities)
    return identities, lane_valid, same


def _focus_group_guards(
    pre: _PreAction, focus_slot: jnp.ndarray, filters: jnp.ndarray
) -> jnp.ndarray:
    """Place each semantic partition's filter on the focused hand slot."""

    guards = jnp.full(
        (pre.active.shape[0], MAX_SEMANTIC_GROUPS, pre.view.hand_card_ids.shape[2]),
        FULL_IDENTITY_MASK,
        dtype=jnp.uint32,
    )
    batch = jnp.arange(pre.active.shape[0], dtype=jnp.int32)
    group = jnp.arange(MAX_SEMANTIC_GROUPS, dtype=jnp.int32)[None, :]
    return guards.at[
        batch[:, None], group, jnp.clip(focus_slot, 0, guards.shape[2] - 1)[:, None]
    ].set(filters)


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
    guards = _focus_group_guards(pre, focus_slot, filters)
    return guards, valid, filters, meanings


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


def _literal_observer_guards(
    pre: _PreAction,
    grounding: _GroundingContext,
    recipient: GroundedDomains,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Reuse literal recipient support for the identical observer frame.

    Args:
        pre: Flattened action and observer inputs.
        grounding: Existing observer and recipient witnesses before the clue.
        recipient: Recipient witness after applying the complete literal clue.

    Returns:
        Observer hand guards, literal feasibility, and whether the clue applies
        to the observer's own hand.
    """

    applies = (
        pre.active
        & (pre.action_kind >= int(2))
        & (pre.target_player == pre.view.outer_observer)
    )
    hand_size = pre.view.hand_card_ids.shape[-1]
    # Equal owners share the same witness; a clue to another owner leaves the
    # observer-only frame unchanged.
    guards = jnp.where(
        applies[:, None],
        recipient.identity_masks[..., :hand_size],
        FULL_IDENTITY_MASK,
    )
    feasible = pre.active & jnp.where(
        applies, recipient.feasible, grounding.observer_feasible
    )
    return guards, feasible, applies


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
    belongs = plan.valid[:, None] & (
        (plan.identity_mask[:, None] & identity_filters[..., None]) != 0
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
    return jnp.broadcast_to(cards[:, None], (cards.shape[0], groups, cards.shape[1]))


class _ConnectionEvidence(NamedTuple):
    """Candidate visibility and existing promises for every proposed stage."""

    valid: jnp.ndarray
    in_frame: jnp.ndarray
    visible: jnp.ndarray
    visible_match: jnp.ndarray
    already_promised: jnp.ndarray


def _connection_evidence(
    pre: _PreAction,
    cards: jnp.ndarray,
    masks: jnp.ndarray,
    counts: jnp.ndarray,
    valid: jnp.ndarray,
    frame_cards: jnp.ndarray,
    existing_promised: jnp.ndarray,
) -> _ConnectionEvidence:
    """Collect observer-safe candidate evidence without creating new promises."""

    rows, groups, stage_count, candidate_count = cards.shape
    row = jnp.arange(rows, dtype=jnp.int32)[:, None, None, None]
    safe_cards = jnp.clip(cards, 0, MAX_CARDS - 1)
    domains = pre.view.subject_identity_masks[row, safe_cards]
    in_frame = jnp.any(frame_cards[..., None, :, None] == cards[..., None, :], axis=3)
    candidate_axis = jnp.arange(candidate_count, dtype=jnp.int8)
    candidate_valid = valid[..., None] & (candidate_axis < counts[..., None])
    visible = candidate_valid & ~in_frame
    exact = (domains != 0) & (domains & (domains - jnp.uint32(1)) == 0)
    visible_match = visible & exact & ((domains & masks[..., None]) != 0)
    stable_promised = jnp.broadcast_to(
        existing_promised[:, None, None], (rows, groups, stage_count, MAX_CARDS)
    )
    already = jnp.take_along_axis(stable_promised, safe_cards, axis=3)
    return _ConnectionEvidence(
        candidate_valid, in_frame, visible, visible_match, already
    )


def _visible_stage_promises(
    evidence: _ConnectionEvidence,
    position: int,
    required: jnp.ndarray,
    finesse: jnp.ndarray,
    supplier_mask: jnp.ndarray,
    minimums: jnp.ndarray,
    previous_minimums: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Account for visible Finesse and supplier groups without charging old donors."""

    visible = evidence.visible[:, :, position]
    matches = evidence.visible_match[:, :, position]
    already = evidence.already_promised[:, :, position]
    fine_visible = finesse & visible[..., 0]
    fine_ok = matches[..., 0]
    supplier_match = supplier_mask & jnp.any(matches, axis=2)
    has_frame = jnp.any(
        evidence.valid[:, :, position] & evidence.in_frame[:, :, position], axis=2
    )
    feasible = (~fine_visible | fine_ok) & (~supplier_mask | has_frame | supplier_match)
    restore = supplier_match[..., None] & ((required[..., None] & IDENTITY_BITS) != 0)
    minimums = jnp.where(restore, previous_minimums, minimums)
    fine_new = fine_visible & fine_ok & ~already[..., 0]
    supplier_old = jnp.any(matches & already, axis=2)
    supplier_new = supplier_match & ~supplier_old
    load_mask = jnp.where(fine_new | supplier_new, required, jnp.uint32(0))
    loads = ((load_mask[..., None] & IDENTITY_BITS) != 0).astype(jnp.int8)
    return minimums, loads, feasible


def _apply_connection_stage(
    position: int,
    carry: tuple[jnp.ndarray, ...],
    cards: jnp.ndarray,
    masks: jnp.ndarray,
    kinds: jnp.ndarray,
    valid: jnp.ndarray,
    frame_cards: jnp.ndarray,
    evidence: _ConnectionEvidence,
) -> tuple[jnp.ndarray, ...]:
    """Apply Finesse obligations and eligible suppliers at one proposed stage."""

    local, promised, eligible, minimums, loads, feasible = carry
    required = masks[:, :, position]
    kind = kinds[:, :, position]
    active = valid[:, :, position]
    finesse = active & (kind == int(RouteKind.FINESSE))
    fine_match = frame_cards == cards[:, :, position, 0, None]
    fine_applies = finesse[..., None] & fine_match
    local &= jnp.where(fine_applies, required[..., None], FULL_IDENTITY_MASK)
    promised |= fine_applies
    previous_minimums = minimums
    promised, eligible, minimums, supplier_mask = apply_supplier_group(
        promised,
        eligible,
        minimums,
        frame_cards,
        cards[:, :, position],
        evidence.valid[:, :, position],
        required,
        active,
        kinds=kind,
        candidate_promised=evidence.already_promised[:, :, position],
    )
    minimums, stage_loads, stage_feasible = _visible_stage_promises(
        evidence,
        position,
        required,
        finesse,
        supplier_mask,
        minimums,
        previous_minimums,
    )
    return (
        local,
        promised,
        eligible,
        minimums,
        loads + stage_loads,
        feasible & stage_feasible,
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
    """Overlay new obligations while retaining established Play dependencies."""

    evidence = _connection_evidence(
        pre, cards, masks, counts, valid, frame_cards, existing_promised
    )
    shape = cards.shape[:2]
    loads = jnp.zeros(shape + (NUM_IDENTITIES,), dtype=jnp.int8)
    feasible = jnp.ones(shape, dtype=jnp.bool_)

    def apply(position: int, carry: tuple[jnp.ndarray, ...]):
        """Add the next prerequisite to the prospective promise constraints."""

        return _apply_connection_stage(
            position, carry, cards, masks, kinds, valid, frame_cards, evidence
        )

    carry = (local, promised, eligible, minimums, loads, feasible)
    local, promised, eligible, minimums, loads, feasible = jax.lax.fori_loop(
        0, cards.shape[2], apply, carry
    )
    feasible &= jnp.all(loads <= promise_capacities, axis=2)
    capacities = jnp.maximum(promise_capacities - loads, jnp.int8(0))
    local &= jnp.where(promised, eligible, FULL_IDENTITY_MASK)
    return local, promised, capacities, minimums, feasible


def _touch_identity_masks(
    pre: _PreAction,
    analysis: ClueAnalysis,
    recipient_masks: jnp.ndarray,
    identity_filters: jnp.ndarray,
    good_touch_trusted: jnp.ndarray,
) -> jnp.ndarray:
    """Project useful-touch promises for proposed clue meanings.

    Args:
        pre: Observer-safe facts before the clue.
        analysis: Existing clue meanings and Good Touch support.
        recipient_masks: Supported identities in the recipient's hand.
        identity_filters: Focus identity restrictions for each meaning.
        good_touch_trusted: Whether the giver establishes Good Touch.

    Returns:
        Identity masks per observer row, meaning, and recipient hand slot.
        Zero indicates that the clue creates no useful-touch promise.
    """

    geometry = selected_clue_geometry(pre.view, pre)
    useful = analysis.good_touch.useful_identity_masks[:, 0] & recipient_masks
    accepted = geometry.newly_touched & good_touch_trusted[:, None]
    # The zero-filter lane checks Good Touch without imposing a focus meaning.
    focus_filters = jnp.where(
        identity_filters != 0, identity_filters, FULL_IDENTITY_MASK
    )
    focus = geometry.card_ids[:, None] == pre.focus_card_id[:, None, None]
    restrictions = jnp.where(focus, focus_filters[..., None], FULL_IDENTITY_MASK)
    return jnp.where(accepted[:, None], useful[:, None] & restrictions, jnp.uint32(0))


def _target_promise_masks(
    pre: _PreAction,
    touch_identity_masks: jnp.ndarray,
    identity_filters: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Conjoin projected useful touches with independent focus meanings."""

    rows = touch_identity_masks.shape[0]
    batch = jnp.arange(rows, dtype=jnp.int32)
    target = jnp.clip(
        pre.target_player.astype(jnp.int32), 0, pre.view.hand_card_ids.shape[1] - 1
    )
    cards = pre.view.hand_card_ids[batch, target]
    touch_promised = touch_identity_masks != 0
    focus = cards == pre.focus_card_id[:, None]
    has_meaning = identity_filters != 0
    promised = touch_promised | (focus[:, None] & has_meaning[..., None])
    local = jnp.where(touch_promised, touch_identity_masks, FULL_IDENTITY_MASK)
    local &= jnp.where(
        focus[:, None] & has_meaning[..., None],
        identity_filters[..., None],
        FULL_IDENTITY_MASK,
    )
    return local, promised


def _recipient_promise_frame(
    pre: _PreAction,
    grounding: _GroundingContext,
    target_local: jnp.ndarray,
    target_promised: jnp.ndarray,
) -> tuple[jnp.ndarray, ...]:
    """Place target restrictions into its observer-relative joint frame."""

    rows, groups, hand_size = target_local.shape
    frame_shape = (rows, groups, 2 * hand_size)
    local = jnp.full(frame_shape, FULL_IDENTITY_MASK, dtype=jnp.uint32)
    promised = jnp.broadcast_to(grounding.recipient_promised[:, None], frame_shape)
    same = pre.target_player == pre.view.outer_observer
    slots = jnp.arange(hand_size, dtype=jnp.int32)[None] + jnp.where(
        same[:, None], 0, hand_size
    )
    group = jnp.arange(groups, dtype=jnp.int32)[None, :, None]
    row = jnp.arange(rows, dtype=jnp.int32)[:, None, None]
    frame_slots = slots[:, None, :]
    local = local.at[row, group, frame_slots].set(target_local)
    promised = promised.at[row, group, frame_slots].set(
        promised[row, group, frame_slots] | target_promised
    )
    eligible = jnp.full(frame_shape, FULL_IDENTITY_MASK, dtype=jnp.uint32)
    minimums = jnp.broadcast_to(
        grounding.recipient_promise_minimums[:, None], (rows, groups, NUM_IDENTITIES)
    )
    capacities = jnp.broadcast_to(
        grounding.recipient_promise_capacities[:, None], (rows, groups, NUM_IDENTITIES)
    )
    return local, promised, eligible, minimums, capacities


def _repair_prospective_promises(
    grounding: _GroundingContext,
    recipient: GroundedDomains,
    local: jnp.ndarray,
    promised: jnp.ndarray,
    promise_capacities: jnp.ndarray,
    minimums: jnp.ndarray,
) -> jnp.ndarray:
    """Validate all proposed meaning groups with the shared matching repair."""

    rows, groups, card_count = local.shape
    domains = recipient.identity_masks[:, None] & local
    valid = jnp.broadcast_to(grounding.recipient_valid[:, None], local.shape)
    capacities = jnp.broadcast_to(
        grounding.recipient_capacities[:, None], (rows, groups, NUM_IDENTITIES)
    )
    repaired = repair_grounding(
        domains,
        valid,
        capacities,
        jnp.broadcast_to(recipient.feasible[:, None], (rows, groups)),
        jnp.broadcast_to(recipient.matching[:, None], local.shape),
        max_repairs=card_count,
        promised=promised,
        promise_capacities=promise_capacities,
        promise_minimums=minimums,
    )
    return repaired.feasible


def _prospective_promise_validity(
    pre: _PreAction,
    analysis: ClueAnalysis,
    grounding: _GroundingContext,
    recipient: GroundedDomains,
    touch_identity_masks: jnp.ndarray,
    identity_filters: jnp.ndarray,
) -> jnp.ndarray:
    """Check each clue meaning with focus and side promises together."""

    target_local, target_promised = _target_promise_masks(
        pre, touch_identity_masks, identity_filters
    )
    local, promised, eligible, minimums, capacities = _recipient_promise_frame(
        pre, grounding, target_local, target_promised
    )
    connection = _connection_promises(analysis, identity_filters)
    frame_cards = _recipient_frame_cards(
        pre, grounding.recipient_valid, identity_filters.shape[1]
    )
    local, promised, capacities, minimums, connection_feasible = (
        _add_connection_promises(
            pre,
            *connection,
            frame_cards,
            local,
            promised,
            eligible,
            minimums,
            capacities,
            grounding.stable_promised,
        )
    )
    feasible = _repair_prospective_promises(
        grounding, recipient, local, promised, capacities, minimums
    )
    return connection_feasible & feasible


def project_clue_promises(
    pre: _PreAction,
    analysis: ClueAnalysis,
    grounding: _GroundingContext,
    good_touch_trusted: jnp.ndarray,
    *,
    semantic_group_limit: int = MAX_SEMANTIC_GROUPS,
) -> _CluePromiseProjection:
    """Project one hypothetical clue into exact feasible child meanings.

    Args:
        pre: Flattened legal action inputs and enabled observer variants.
        analysis: Canonical clue meanings before promise conditioning.
        grounding: Existing observer and recipient matching witnesses.
        good_touch_trusted: Whether the actor accepts the clue across variants.
        semantic_group_limit: Static number of child groups required by the
            caller. One is valid only when active observers cannot be recipients.

    Returns:
        Exact literal, semantic, and independent Good Touch feasibility.
    """

    guards, valid, filters, _ = _semantic_partitions(pre, analysis, pre.active)
    guards = guards[:, :semantic_group_limit]
    valid = valid[:, :semantic_group_limit]
    filters = filters[:, :semantic_group_limit]
    recipient, recipient_masks = _literal_recipient_grounding(
        pre, grounding, pre.active
    )
    literal_guards, literal_feasible, observer_applies = _literal_observer_guards(
        pre, grounding, recipient
    )
    guards &= literal_guards[:, None]
    valid &= literal_feasible[:, None]
    promise_filters = jnp.concatenate(
        (filters, jnp.zeros((filters.shape[0], 1), dtype=jnp.uint32)), axis=1
    )
    touch_identity_masks = _touch_identity_masks(
        pre, analysis, recipient_masks, promise_filters, good_touch_trusted
    )
    promise_feasible = _prospective_promise_validity(
        pre,
        analysis,
        grounding,
        recipient,
        touch_identity_masks,
        promise_filters,
    )
    valid &= promise_feasible[:, :semantic_group_limit]
    valid &= recipient.feasible[:, None]
    return _CluePromiseProjection(
        guards,
        valid,
        filters,
        literal_guards,
        literal_feasible,
        observer_applies,
        recipient_masks,
        recipient.feasible,
        touch_identity_masks[:, :semantic_group_limit],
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
    good_touch_failed = analysis.effective_gtp_follow & ~projection.good_touch_feasible
    return analysis.replace(
        direct_play_lanes=analysis.direct_play_lanes & allowed,
        connection_plan=plan,
        connection_lanes=analysis.connection_lanes & allowed,
        save=save,
        effective_gtp_follow=(
            analysis.effective_gtp_follow & projection.good_touch_feasible
        ),
        effective_gtp_violation=(analysis.effective_gtp_violation | good_touch_failed),
    )
