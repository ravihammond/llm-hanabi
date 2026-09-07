"""Shared projections from compact observer-tagged routes."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .types import (
    MAX_CARDS,
    MAX_OBSERVER_VARIANTS,
    MAX_PREREQUISITES,
    ROUTE_KIND_MASK,
    ROUTE_PRIORITY_TABLE,
    SAVE_REASON_MASK,
    HSMState,
    RouteKind,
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


def remaining_prerequisites(state: HSMState) -> jax.Array:
    """Return unfinished dependency stages for each stored route."""

    positions = jnp.arange(state.route_candidate_indices.shape[-1])
    return (positions >= state.route_cursor[..., None]) & (
        positions < state.route_prerequisite_count[..., None]
    )


def effective_gotten(
    summary: HSMState,
    literal_gotten: jnp.ndarray,
    variant_limit: int = MAX_OBSERVER_VARIANTS,
) -> jnp.ndarray:
    """Protect retained Finesse cards as invisible clues in their variants."""

    variants = jnp.arange(variant_limit, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), variants.astype(jnp.uint32))
    membership = (summary.route_variant_bits[:, None] & bits[None, :, None]) != 0
    finesse = remaining_prerequisites(summary) & (
        summary.route_prerequisite_kinds == int(RouteKind.FINESSE)
    )
    candidate_count = summary.route_candidate_card_ids.shape[-1]
    candidates = jnp.take_along_axis(
        summary.route_candidate_card_ids,
        jnp.clip(summary.route_candidate_indices, 0, candidate_count - 1)[..., None],
        axis=-1,
    )[..., 0]
    active = membership[..., None] & finesse[:, None] & (candidates[:, None] >= 0)
    cards = jnp.where(active, candidates[:, None], MAX_CARDS)
    batch = jnp.arange(summary.hand_card_ids.shape[0])[:, None, None, None]
    variant = variants[None, :, None, None]
    obligated = jnp.zeros(
        (summary.hand_card_ids.shape[0], variant_limit, MAX_CARDS), dtype=jnp.bool_
    )
    obligated = obligated.at[batch, variant, cards].set(active, mode="drop")
    return literal_gotten[:, None] | obligated


def gather_card_values(
    hand_card_ids: jax.Array,
    values: jax.Array,
    card_ids: jax.Array,
) -> jax.Array:
    """Gather owner/slot values for arbitrary Stable Card IDs."""

    owner, slot = card_owner_and_slot(hand_card_ids)
    batch = jnp.arange(values.shape[0], dtype=jnp.int32).reshape(
        (values.shape[0],) + (1,) * (card_ids.ndim - 1)
    )
    safe_cards = jnp.clip(card_ids, 0, MAX_CARDS - 1)
    selected_owner = owner[batch, safe_cards]
    selected_slot = slot[batch, safe_cards]
    gathered = values[
        batch,
        jnp.clip(selected_owner, 0, values.shape[1] - 1),
        jnp.clip(selected_slot, 0, values.shape[2] - 1),
    ]
    valid = (card_ids >= 0) & (selected_owner >= 0) & (selected_slot >= 0)
    valid = valid.reshape(valid.shape + (1,) * (gathered.ndim - valid.ndim))
    return jnp.where(valid, gathered, jnp.zeros((), gathered.dtype))
