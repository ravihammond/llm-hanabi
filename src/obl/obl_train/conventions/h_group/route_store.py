"""Canonical fixed-capacity storage for observer-tagged Routes."""

from __future__ import annotations

import jax.numpy as jnp

from .types import MAX_PREREQUISITES, HSMState


def empty_routes(
    batch_size: int, route_capacity: int, hand_size: int
) -> dict[str, jnp.ndarray]:
    """Create canonical empty compact Route arrays."""

    shape = (batch_size, route_capacity)
    prerequisites = shape + (MAX_PREREQUISITES,)
    return {
        "route_variant_bits": jnp.zeros(shape, dtype=jnp.uint32),
        "route_focus_card_id": jnp.full(shape, -1, dtype=jnp.int8),
        "route_identity_mask": jnp.zeros(shape, dtype=jnp.uint32),
        "route_final_kind": jnp.zeros(shape, dtype=jnp.int8),
        "route_candidate_card_ids": jnp.full(
            prerequisites + (hand_size,), -1, dtype=jnp.int8
        ),
        "route_candidate_counts": jnp.zeros(prerequisites, dtype=jnp.int8),
        "route_candidate_indices": jnp.zeros(prerequisites, dtype=jnp.int8),
        "route_prerequisite_identity_masks": jnp.zeros(prerequisites, dtype=jnp.uint32),
        "route_prerequisite_kinds": jnp.zeros(prerequisites, dtype=jnp.int8),
        "route_prerequisite_owners": jnp.full(prerequisites, -1, dtype=jnp.int8),
        "route_prerequisite_count": jnp.zeros(shape, dtype=jnp.int8),
        "route_cursor": jnp.zeros(shape, dtype=jnp.int8),
    }


def _write_slot(
    array: jnp.ndarray,
    slot: jnp.ndarray,
    enabled: jnp.ndarray,
    value: jnp.ndarray,
) -> jnp.ndarray:
    """Conditionally write one Route slot in each game lane."""

    batch = jnp.arange(array.shape[0], dtype=jnp.int32)
    current = array[batch, slot]
    mask = enabled.reshape((enabled.shape[0],) + (1,) * (current.ndim - 1))
    return array.at[batch, slot].set(
        jnp.where(mask, value.astype(array.dtype), current)
    )


def _equal_field(stored: jnp.ndarray, incoming: jnp.ndarray) -> jnp.ndarray:
    """Compare every stored row with one incoming batched value."""

    equal = stored == incoming[:, None, ...]
    if equal.ndim > 2:
        equal = jnp.all(equal, axis=tuple(range(2, equal.ndim)))
    return equal


def _matching_route(
    summary: HSMState,
    *,
    variant_bits: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    final_kind: jnp.ndarray,
    prerequisite_masks: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
    candidate_counts: jnp.ndarray,
    candidate_indices: jnp.ndarray,
    prerequisite_kinds: jnp.ndarray,
    prerequisite_owners: jnp.ndarray,
    prerequisite_count: jnp.ndarray,
) -> jnp.ndarray:
    """Match identical future behavior and exact guard applicability."""

    fields = (
        (summary.route_variant_bits, variant_bits),
        (summary.route_focus_card_id, focus_card_id),
        (summary.route_final_kind, final_kind),
        (summary.route_prerequisite_identity_masks, prerequisite_masks),
        (summary.route_candidate_card_ids, candidate_card_ids),
        (summary.route_candidate_counts, candidate_counts),
        (summary.route_candidate_indices, candidate_indices),
        (summary.route_prerequisite_kinds, prerequisite_kinds),
        (summary.route_prerequisite_owners, prerequisite_owners),
        (summary.route_prerequisite_count, prerequisite_count),
    )
    same = (summary.route_variant_bits != 0) & (summary.route_cursor == 0)
    for stored, incoming in fields:
        same &= _equal_field(stored, incoming)
    return same


def insert_route(
    summary: HSMState,
    *,
    valid: jnp.ndarray,
    variant_bits: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    identity_mask: jnp.ndarray,
    final_kind: jnp.ndarray,
    prerequisite_masks: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
    candidate_counts: jnp.ndarray,
    candidate_indices: jnp.ndarray,
    prerequisite_kinds: jnp.ndarray,
    prerequisite_owners: jnp.ndarray,
    prerequisite_count: jnp.ndarray,
) -> HSMState:
    """Merge a compatible identity lane or allocate one complete Route."""

    route_args = {
        "variant_bits": variant_bits,
        "focus_card_id": focus_card_id,
        "final_kind": final_kind,
        "prerequisite_masks": prerequisite_masks,
        "candidate_card_ids": candidate_card_ids,
        "candidate_counts": candidate_counts,
        "candidate_indices": candidate_indices,
        "prerequisite_kinds": prerequisite_kinds,
        "prerequisite_owners": prerequisite_owners,
        "prerequisite_count": prerequisite_count,
    }
    matching = _matching_route(summary, **route_args)
    has_match = jnp.any(matching, axis=1)
    merge_slot = jnp.argmax(matching.astype(jnp.int8), axis=1)
    batch = jnp.arange(summary.hand_card_ids.shape[0], dtype=jnp.int32)
    merged_identity = summary.route_identity_mask[batch, merge_slot] | identity_mask
    identity_masks = _write_slot(
        summary.route_identity_mask, merge_slot, valid & has_match, merged_identity
    )
    free = summary.route_variant_bits == 0
    has_free = jnp.any(free, axis=1)
    slot = jnp.argmax(free.astype(jnp.int8), axis=1)
    insert = valid & (variant_bits != 0) & ~has_match & has_free
    values = {
        "route_variant_bits": (variant_bits, summary.route_variant_bits),
        "route_focus_card_id": (focus_card_id, summary.route_focus_card_id),
        "route_identity_mask": (identity_mask, identity_masks),
        "route_final_kind": (final_kind, summary.route_final_kind),
        "route_prerequisite_identity_masks": (
            prerequisite_masks,
            summary.route_prerequisite_identity_masks,
        ),
        "route_candidate_card_ids": (
            candidate_card_ids,
            summary.route_candidate_card_ids,
        ),
        "route_candidate_counts": (
            candidate_counts,
            summary.route_candidate_counts,
        ),
        "route_candidate_indices": (
            candidate_indices,
            summary.route_candidate_indices,
        ),
        "route_prerequisite_kinds": (
            prerequisite_kinds,
            summary.route_prerequisite_kinds,
        ),
        "route_prerequisite_owners": (
            prerequisite_owners,
            summary.route_prerequisite_owners,
        ),
        "route_prerequisite_count": (
            prerequisite_count,
            summary.route_prerequisite_count,
        ),
        "route_cursor": (jnp.zeros_like(prerequisite_count), summary.route_cursor),
    }
    written = {
        name: _write_slot(stored, slot, insert, incoming)
        for name, (incoming, stored) in values.items()
    }
    failed = valid & (variant_bits != 0) & ~has_match & ~has_free
    return summary.replace(
        **written, capacity_overflow=summary.capacity_overflow | failed
    )


def clear_route_membership(summary: HSMState, clear_bits: jnp.ndarray) -> HSMState:
    """Clear selected variant memberships and reclaim empty Route rows."""

    bits = summary.route_variant_bits & ~clear_bits[:, None]
    keep = bits != 0
    return summary.replace(
        route_variant_bits=bits,
        route_focus_card_id=jnp.where(keep, summary.route_focus_card_id, -1),
        route_identity_mask=jnp.where(keep, summary.route_identity_mask, 0),
        route_final_kind=jnp.where(keep, summary.route_final_kind, 0),
        route_candidate_card_ids=jnp.where(
            keep[..., None, None], summary.route_candidate_card_ids, -1
        ),
        route_candidate_counts=jnp.where(
            keep[..., None], summary.route_candidate_counts, 0
        ),
        route_candidate_indices=jnp.where(
            keep[..., None], summary.route_candidate_indices, 0
        ),
        route_prerequisite_identity_masks=jnp.where(
            keep[..., None], summary.route_prerequisite_identity_masks, 0
        ),
        route_prerequisite_kinds=jnp.where(
            keep[..., None], summary.route_prerequisite_kinds, 0
        ),
        route_prerequisite_owners=jnp.where(
            keep[..., None], summary.route_prerequisite_owners, -1
        ),
        route_prerequisite_count=jnp.where(keep, summary.route_prerequisite_count, 0),
        route_cursor=jnp.where(keep, summary.route_cursor, 0),
    )
