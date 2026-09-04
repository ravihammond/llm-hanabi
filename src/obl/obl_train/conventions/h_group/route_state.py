"""Shared projections from compact observer-tagged routes."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from .types import (
    MAX_CARDS,
    MAX_OBSERVER_VARIANTS,
    MAX_PREREQUISITES,
    ROUTE_KIND_MASK,
    ROUTE_PRIORITY_TABLE,
    SAVE_REASON_MASK,
    HSMState,
)


class CurrentRoutes(NamedTuple):
    """Transient current route prescription fields."""

    active: jnp.ndarray
    kind: jnp.ndarray
    priority: jnp.ndarray
    owner: jnp.ndarray
    candidate_card_id: jnp.ndarray
    identity_mask: jnp.ndarray
    save_reasons: jnp.ndarray


def card_owner_and_slot(hand_card_ids: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Derive inverse Stable Card ID projections from current hands."""

    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int8)
    matches = hand_card_ids[..., None] == card_axis
    present = jnp.any(matches, axis=(1, 2))
    players = jnp.arange(hand_card_ids.shape[1], dtype=jnp.int8)
    slots = jnp.arange(hand_card_ids.shape[2], dtype=jnp.int8)
    owner = jnp.max(
        jnp.where(matches, players[None, :, None, None], jnp.int8(-1)),
        axis=(1, 2),
    )
    slot = jnp.max(
        jnp.where(matches, slots[None, None, :, None], jnp.int8(-1)),
        axis=(1, 2),
    )
    return jnp.where(present, owner, -1), jnp.where(present, slot, -1)


def current_routes(summary: HSMState, variant_index: jnp.ndarray) -> CurrentRoutes:
    """Derive current route prescriptions for selected observer variants."""

    batch = jnp.arange(summary.hand_card_ids.shape[0], dtype=jnp.int32)
    bit = jnp.left_shift(jnp.uint32(1), variant_index.astype(jnp.uint32))
    active = (summary.route_variant_bits & bit[:, None]) != 0
    cursor = jnp.clip(summary.route_cursor.astype(jnp.int32), 0, MAX_PREREQUISITES - 1)
    stage = summary.route_cursor < summary.route_prerequisite_count
    kind = jnp.take_along_axis(
        summary.route_prerequisite_kinds, cursor[..., None], axis=2
    )[..., 0]
    owner = jnp.take_along_axis(
        summary.route_prerequisite_owners, cursor[..., None], axis=2
    )[..., 0]
    candidates = jnp.take_along_axis(
        summary.route_candidate_card_ids, cursor[..., None, None], axis=2
    )[..., 0, :]
    indices = jnp.take_along_axis(
        summary.route_candidate_indices, cursor[..., None], axis=2
    )[..., 0]
    candidate = jnp.take_along_axis(
        candidates,
        jnp.clip(indices, 0, candidates.shape[2] - 1)[..., None],
        axis=2,
    )[..., 0]
    required = jnp.take_along_axis(
        summary.route_prerequisite_identity_masks, cursor[..., None], axis=2
    )[..., 0]
    card_owner, _ = card_owner_and_slot(summary.hand_card_ids)
    safe_focus = jnp.clip(summary.route_focus_card_id, 0, MAX_CARDS - 1)
    final_owner = card_owner[batch[:, None], safe_focus]
    final_kind = summary.route_final_kind & jnp.int8(ROUTE_KIND_MASK)
    current_kind = jnp.where(stage, kind, final_kind).astype(jnp.int8)
    save_reasons = jnp.where(
        stage,
        jnp.int8(0),
        summary.route_final_kind & jnp.int8(SAVE_REASON_MASK),
    )
    return CurrentRoutes(
        active,
        current_kind,
        ROUTE_PRIORITY_TABLE[current_kind.astype(jnp.int32)],
        jnp.where(stage, owner, final_owner).astype(jnp.int8),
        jnp.where(stage, candidate, summary.route_focus_card_id).astype(jnp.int8),
        jnp.where(stage, required, summary.route_identity_mask),
        save_reasons,
    )


def effective_gotten(
    summary: HSMState,
    literal_gotten: jnp.ndarray,
    variant_limit: int = MAX_OBSERVER_VARIANTS,
) -> jnp.ndarray:
    """Project literal and Prompt/Finesse gotten state for every variant."""

    batch_size = summary.hand_card_ids.shape[0]
    variants = jnp.arange(variant_limit, dtype=jnp.int32)
    bit = jnp.left_shift(jnp.uint32(1), variants.astype(jnp.uint32))
    active = (summary.route_variant_bits[:, None, :] & bit[None, :, None]) != 0
    routes = current_routes(summary, jnp.zeros((batch_size,), dtype=jnp.int32))
    relationship = active & (routes.kind[:, None, :] >= 3)
    cards = jnp.where(relationship, routes.candidate_card_id[:, None, :], MAX_CARDS)
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None, None]
    variant = variants[None, :, None]
    obligated = jnp.zeros((batch_size, variant_limit, MAX_CARDS), dtype=jnp.bool_)
    obligated = obligated.at[batch, variant, cards].set(relationship, mode="drop")
    return literal_gotten[:, None, :] | obligated
