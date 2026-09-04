"""Authoritative observer-relative card-note projection."""

from __future__ import annotations

import jax.numpy as jnp

from .perspective_state import _variant_membership
from .route_state import card_owner_and_slot, current_routes
from .types import (
    MAX_CARDS,
    ROUTE_KIND_MASK,
    SAVE_CRITICAL_FLAG,
    SAVE_FIVE_FLAG,
    SAVE_TWO_FLAG,
    HSMState,
    RouteKind,
    _CardNoteProjection,
)


def _stable_reason(
    active: jnp.ndarray,
    card_ids: jnp.ndarray,
    identity_masks: jnp.ndarray,
) -> jnp.ndarray:
    """Project compact route or fact masks onto Stable Card IDs."""

    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int8)
    owns_card = card_ids[:, None, :, None] == card_axis[None, None, None, :]
    contributions = jnp.where(
        active[..., None] & owns_card,
        identity_masks[:, None, :, None],
        jnp.uint32(0),
    )
    return jnp.bitwise_or.reduce(contributions, axis=2)


def _gather_stable(
    values: jnp.ndarray, hand_card_ids: jnp.ndarray
) -> jnp.ndarray:
    """Gather Stable Card-indexed values into modeled hand slots."""

    batch_size, variant_count = values.shape[:2]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None, None, None]
    variant = jnp.arange(variant_count, dtype=jnp.int32)[None, :, None, None]
    safe_cards = jnp.clip(hand_card_ids, 0, MAX_CARDS - 1)
    gathered = values[batch, variant, safe_cards]
    valid = hand_card_ids >= 0
    valid = valid.reshape(valid.shape + (1,) * (gathered.ndim - valid.ndim))
    return jnp.where(valid, gathered, jnp.zeros((), gathered.dtype))


def gather_card_values(
    hand_card_ids: jnp.ndarray,
    values: jnp.ndarray,
    card_ids: jnp.ndarray,
) -> jnp.ndarray:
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


def project_card_notes(
    summary: HSMState,
    *,
    grounded_masks: jnp.ndarray,
    trash_identity_masks: jnp.ndarray,
    hand_card_ids: jnp.ndarray,
    active: jnp.ndarray,
    variant_limit: int,
) -> _CardNoteProjection:
    """Project the complete current note vocabulary into hand slots."""

    batch_size = summary.hand_card_ids.shape[0]
    routes = current_routes(summary, jnp.zeros((batch_size,), dtype=jnp.int32))
    route_active = _variant_membership(summary.route_variant_bits, variant_limit)

    def route_reason(kind: RouteKind, flag: int = 0) -> jnp.ndarray:
        applies = route_active & (routes.kind[:, None, :] == int(kind))
        if flag:
            applies &= (routes.save_reasons[:, None, :] & jnp.int8(flag)) != 0
        stable = _stable_reason(
            applies, routes.candidate_card_id, routes.identity_mask
        )
        return _gather_stable(stable, hand_card_ids) & grounded_masks

    ready = route_reason(RouteKind.PLAY)
    prompt = route_reason(RouteKind.PROMPT)
    finesse = route_reason(RouteKind.FINESSE)
    waiting_active = route_active & (
        summary.route_cursor[:, None, :]
        < summary.route_prerequisite_count[:, None, :]
    ) & (
        (summary.route_final_kind[:, None, :] & jnp.int8(ROUTE_KIND_MASK))
        == int(RouteKind.PLAY)
    )
    waiting = _gather_stable(
        _stable_reason(
            waiting_active,
            summary.route_focus_card_id,
            summary.route_identity_mask,
        ),
        hand_card_ids,
    ) & grounded_masks
    stored_good_touch = _gather_stable(
        _stable_reason(
            _variant_membership(summary.good_touch_variant_bits, variant_limit),
            summary.good_touch_card_id,
            summary.good_touch_identity_mask,
        ),
        hand_card_ids,
    )
    trash = grounded_masks & trash_identity_masks[..., None]
    good_touch = grounded_masks & stored_good_touch & ~trash_identity_masks[..., None]
    notes = jnp.stack(
        (
            grounded_masks,
            good_touch,
            ready | waiting,
            prompt,
            finesse,
            route_reason(RouteKind.SAVE, SAVE_FIVE_FLAG),
            route_reason(RouteKind.SAVE, SAVE_TWO_FLAG),
            route_reason(RouteKind.SAVE, SAVE_CRITICAL_FLAG),
            trash,
        ),
        axis=-1,
    )
    enabled = active[..., None, None]
    return _CardNoteProjection(
        masks=jnp.where(enabled, notes, jnp.uint32(0)),
        play_ready=jnp.where(active[..., None], ready, jnp.uint32(0)),
    )
