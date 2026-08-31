"""One-pass analysis shared by clue reward and accepted-state advancement."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from .connection_semantics import (
    ConnectionPlan,
    connection_plan,
    expand_connection_lanes,
    unique_connection_count,
)
from .good_touch_semantics import (
    GoodTouchClueGeometry,
    GoodTouchContext,
    GoodTouchProjection,
    good_touch_context,
    project_good_touch,
    selected_clue_geometry,
)
from .types import (
    MAX_CARDS,
    MAX_PREREQUISITES,
    NUM_IDENTITIES,
    ActionKind,
    _PreAction,
    _SafeProjection,
)
from .save_semantics import SaveProjection, save_principle_lanes
from .topology import Topology
from .route_state import card_owner_and_slot


@struct.dataclass
class ClueAnalysis:
    """All fixed-shape facts computed once for one selected clue."""

    direct_play_lanes: jnp.ndarray
    supported_focus_lanes: jnp.ndarray
    connection_plan: ConnectionPlan
    connection_lanes: jnp.ndarray
    good_touch: GoodTouchProjection
    save: SaveProjection
    side_bad_save_override: jnp.ndarray
    effective_gtp_follow: jnp.ndarray
    effective_gtp_violation: jnp.ndarray
    capacity_ok: jnp.ndarray


def empty_clue_analysis(summary: _SafeProjection) -> ClueAnalysis:
    """Return a cheap neutral analysis for homogeneous non-clue batches."""

    batch_size = summary.early_game.shape[0]
    hand_size = summary.hand_card_ids.shape[2]
    lanes = (batch_size, NUM_IDENTITIES)
    connections = (batch_size, 5)
    prerequisites = connections + (MAX_PREREQUISITES,)
    candidates = prerequisites + (hand_size,)
    false = jnp.zeros((batch_size,), dtype=jnp.bool_)
    good_touch = GoodTouchProjection(
        follow=false,
        violation=false,
        focus_bad=false,
        side_bad_by_card=jnp.zeros((batch_size, hand_size), dtype=jnp.bool_),
        known_trash_by_card=jnp.zeros((batch_size, hand_size), dtype=jnp.bool_),
        useful_identity_masks=jnp.zeros((batch_size, 2, hand_size), dtype=jnp.uint32),
        source_accepted=false,
    )
    plan = ConnectionPlan(
        identity=jnp.zeros(connections, dtype=jnp.int8),
        identity_mask=jnp.zeros(connections, dtype=jnp.uint32),
        valid=jnp.zeros(connections, dtype=jnp.bool_),
        prerequisite_count=jnp.zeros(connections, dtype=jnp.int8),
        prerequisite_masks=jnp.zeros(prerequisites, dtype=jnp.uint32),
        candidate_card_ids=jnp.full(candidates, -1, dtype=jnp.int8),
        candidate_counts=jnp.zeros(prerequisites, dtype=jnp.int8),
        prerequisite_kinds=jnp.zeros(prerequisites, dtype=jnp.uint8),
        prerequisite_owners=jnp.full(prerequisites, -1, dtype=jnp.int8),
    )
    save = SaveProjection(
        valid=jnp.zeros(lanes, dtype=jnp.bool_),
        supported=jnp.zeros(lanes, dtype=jnp.bool_),
        protective=jnp.zeros(lanes, dtype=jnp.bool_),
        five_save=jnp.zeros(lanes, dtype=jnp.bool_),
        two_save=jnp.zeros(lanes, dtype=jnp.bool_),
        critical_save=jnp.zeros(lanes, dtype=jnp.bool_),
    )
    return ClueAnalysis(
        direct_play_lanes=jnp.zeros(lanes, dtype=jnp.bool_),
        supported_focus_lanes=jnp.zeros(lanes, dtype=jnp.bool_),
        connection_plan=plan,
        connection_lanes=jnp.zeros(lanes, dtype=jnp.bool_),
        good_touch=good_touch,
        save=save,
        side_bad_save_override=false,
        effective_gtp_follow=false,
        effective_gtp_violation=false,
        capacity_ok=false,
    )


def direct_clue_routes(
    summary: _SafeProjection, pre: _PreAction
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return supported identity lanes and recognized direct-Play lanes."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    supported = (pre.focus_visible_identity_mask[:, None] & bits[None, :]) != 0
    colors = identity_axis // 5
    ranks = identity_axis % 5
    playable = summary.public_fireworks[:, colors] == ranks[None, :]
    is_clue = pre.action_kind >= int(ActionKind.REVEAL_COLOR)
    focus_valid = (
        (pre.focus_card_id >= 0)
        & jnp.any(pre.touched_card_mask, axis=1)
        & (pre.target_player >= 0)
    )
    route_valid = is_clue[:, None] & focus_valid[:, None] & supported & playable
    recognized = jnp.any(supported, axis=1) & jnp.all(~supported | playable, axis=1)
    return route_valid, recognized & is_clue & focus_valid, supported


def _canonical_focus(
    summary: _SafeProjection,
    pre: _PreAction,
    touched_cards: jnp.ndarray,
) -> jnp.ndarray:
    """Return the canonical focus Stable Card for derived sibling touches."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)
    hand_size = summary.hand_card_ids.shape[2]
    target = jnp.clip(
        pre.target_player.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1
    )
    hands = summary.hand_card_ids[batch, target]
    safe_cards = jnp.clip(hands, 0, MAX_CARDS - 1)
    touched = (hands >= 0) & touched_cards[batch[:, None], safe_cards]
    gotten = summary.gotten[batch[:, None], safe_cards]
    newly_touched = touched & ~gotten
    slots = jnp.arange(hand_size, dtype=jnp.int32)
    chop_slot = jnp.min(
        jnp.where((hands >= 0) & ~gotten, slots[None, :], hand_size), axis=1
    )
    new_count = jnp.sum(newly_touched, axis=1)
    leftmost_new = jnp.max(jnp.where(newly_touched, slots[None, :], -1), axis=1)
    leftmost_retouch = jnp.max(jnp.where(touched, slots[None, :], -1), axis=1)
    chop_touched = jnp.take_along_axis(
        touched, jnp.clip(chop_slot, 0, hand_size - 1)[:, None], axis=1
    )[:, 0]
    focus_slot = jnp.where(
        new_count == 0,
        leftmost_retouch,
        jnp.where((new_count >= 2) & chop_touched, chop_slot, leftmost_new),
    )
    focus = jnp.take_along_axis(
        hands, jnp.clip(focus_slot, 0, hand_size - 1)[:, None], axis=1
    )[:, 0]
    return jnp.where(focus_slot >= 0, focus, -1).astype(jnp.int8)


def _sibling_clue_pre(
    summary: _SafeProjection, pre: _PreAction
) -> tuple[_PreAction, jnp.ndarray]:
    """Construct the focus card's other literal color/rank clue."""

    identity = jnp.argmax(
        (
            (pre.focus_visible_identity_mask[:, None] >> jnp.arange(NUM_IDENTITIES)) & 1
        ).astype(jnp.int8),
        axis=1,
    )
    sibling_is_color = ~pre.clue_is_color
    sibling_value = jnp.where(sibling_is_color, identity // 5, identity % 5)
    identities = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    support = (summary.identity_masks[:, :, None] & bits) != 0
    matches = jnp.where(
        sibling_is_color[:, None],
        identities[None, :] // 5 == sibling_value[:, None],
        identities[None, :] % 5 == sibling_value[:, None],
    )
    target = jnp.clip(
        pre.target_player.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1
    )
    card_owner, _ = card_owner_and_slot(summary.hand_card_ids)
    target_card = card_owner == target[:, None]
    touched = target_card & jnp.any(support & matches[:, None, :], axis=2)
    focus = _canonical_focus(summary, pre, touched)
    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)
    safe_focus = jnp.clip(focus.astype(jnp.int32), 0, MAX_CARDS - 1)
    focus_mask = summary.identity_masks[batch, safe_focus]
    action_kind = jnp.where(
        sibling_is_color,
        int(ActionKind.REVEAL_COLOR),
        int(ActionKind.REVEAL_RANK),
    ).astype(jnp.uint8)
    sibling = pre.replace(
        action_kind=action_kind,
        clue_value=sibling_value.astype(jnp.int8),
        clue_is_color=sibling_is_color,
        touched_card_mask=touched,
        focus_card_id=focus,
        focus_visible_identity_mask=focus_mask,
    )
    exact_focus = (pre.focus_visible_identity_mask != 0) & (
        pre.focus_visible_identity_mask
        & (pre.focus_visible_identity_mask - jnp.uint32(1))
        == 0
    )
    return sibling, exact_focus


def _stack_geometry(
    selected: GoodTouchClueGeometry, sibling: GoodTouchClueGeometry
) -> GoodTouchClueGeometry:
    """Stack selected and sibling clues on one fixed candidate axis."""

    return jax.tree_util.tree_map(
        lambda left, right: jnp.stack((left, right), axis=1),
        selected,
        sibling,
    )


def _projection_at(
    projection: GoodTouchProjection, candidate: int
) -> GoodTouchProjection:
    """Select one clue from a jointly projected candidate axis."""

    return jax.tree_util.tree_map(lambda value: value[:, candidate], projection)


def analyze_clue(
    summary: _SafeProjection,
    pre: _PreAction,
    topology: Topology,
    context: GoodTouchContext | None = None,
) -> ClueAnalysis:
    """Compute every selected-clue projection once from pre-action evidence."""

    sibling_pre, exact_focus = _sibling_clue_pre(summary, pre)
    geometry = _stack_geometry(
        selected_clue_geometry(summary, pre),
        selected_clue_geometry(summary, sibling_pre),
    )
    context = good_touch_context(summary, pre) if context is None else context
    paired_good_touch = project_good_touch(summary, pre, geometry, context)
    good_touch = _projection_at(paired_good_touch, 0)
    sibling_good_touch = _projection_at(paired_good_touch, 1)
    direct, _, supported = direct_clue_routes(summary, pre)
    plan = connection_plan(summary, pre, topology, context)
    connections = expand_connection_lanes(plan)
    save = save_principle_lanes(
        summary,
        pre,
        direct | connections,
        good_touch,
    )
    sibling_direct, _, _ = direct_clue_routes(summary, sibling_pre)
    sibling_plan = connection_plan(summary, sibling_pre, topology, context)
    sibling_save = save_principle_lanes(
        summary,
        sibling_pre,
        sibling_direct | expand_connection_lanes(sibling_plan),
        sibling_good_touch,
    )
    urgent_save = jnp.any(save.valid, axis=1)
    same_protection = jnp.any(save.valid & sibling_save.valid, axis=1)
    clean_sibling = (
        (sibling_pre.focus_card_id == pre.focus_card_id)
        & same_protection
        & sibling_good_touch.follow
    )
    side_bad = jnp.any(good_touch.side_bad_by_card, axis=1)
    side_override = (
        exact_focus & urgent_save & side_bad & ~good_touch.focus_bad & ~clean_sibling
    )
    required_slots = (
        jnp.any(direct, axis=1).astype(jnp.int8)
        + unique_connection_count(plan)
        + jnp.any(save.valid, axis=1).astype(jnp.int8)
    )
    capacity_ok = (required_slots <= summary.route_slots_available) & (
        summary.good_touch_slots_available > 0
    )
    return ClueAnalysis(
        direct_play_lanes=direct,
        supported_focus_lanes=supported,
        connection_plan=plan,
        connection_lanes=connections,
        good_touch=good_touch,
        save=save,
        side_bad_save_override=side_override,
        effective_gtp_follow=good_touch.follow,
        effective_gtp_violation=good_touch.violation & ~side_override,
        capacity_ok=capacity_ok,
    )
