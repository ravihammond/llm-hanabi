"""Canonical fixed-capacity storage for forward convention routes."""

from __future__ import annotations

import jax.numpy as jnp

from reward_types import (
    MAX_HAND_SIZE,
    MAX_PREREQUISITES,
    ROUTE_PRIORITY_TABLE,
    RewardSummary,
)


def empty_routes(batch_size: int, route_capacity: int) -> dict[str, jnp.ndarray]:
    """Create canonical empty fixed-capacity route arrays."""

    shape = (batch_size, route_capacity)
    return {
        "route_active": jnp.zeros(shape, dtype=jnp.bool_),
        "route_expired": jnp.zeros(shape, dtype=jnp.bool_),
        "route_resolved": jnp.zeros(shape, dtype=jnp.bool_),
        "route_invalid": jnp.zeros(shape, dtype=jnp.bool_),
        "route_kind": jnp.zeros(shape, dtype=jnp.uint8),
        "route_priority": jnp.zeros(shape, dtype=jnp.uint8),
        "route_owner": jnp.full(shape, -1, dtype=jnp.int8),
        "route_focus_card_id": jnp.full(shape, -1, dtype=jnp.int8),
        "route_candidate_card_id": jnp.full(shape, -1, dtype=jnp.int8),
        "route_candidate_card_ids": jnp.full(
            shape + (MAX_PREREQUISITES, MAX_HAND_SIZE), -1, dtype=jnp.int8
        ),
        "route_candidate_counts": jnp.zeros(
            shape + (MAX_PREREQUISITES,), dtype=jnp.int8
        ),
        "route_candidate_indices": jnp.zeros(
            shape + (MAX_PREREQUISITES,), dtype=jnp.int8
        ),
        "route_identity_mask": jnp.zeros(shape, dtype=jnp.uint32),
        "route_prerequisite_identity_masks": jnp.zeros(
            shape + (MAX_PREREQUISITES,), dtype=jnp.uint32
        ),
        "route_prerequisite_kinds": jnp.zeros(
            shape + (MAX_PREREQUISITES,), dtype=jnp.uint8
        ),
        "route_prerequisite_owners": jnp.full(
            shape + (MAX_PREREQUISITES,), -1, dtype=jnp.int8
        ),
        "route_prerequisite_count": jnp.zeros(shape, dtype=jnp.int8),
        "route_cursor": jnp.zeros(shape, dtype=jnp.int8),
        "route_source_id": jnp.full(shape, -1, dtype=jnp.int8),
        "route_provenance_id": jnp.full(shape, -1, dtype=jnp.int16),
    }


def _write_slot(
    array: jnp.ndarray,
    slot: jnp.ndarray,
    enabled: jnp.ndarray,
    value: jnp.ndarray,
) -> jnp.ndarray:
    """Conditionally write one route slot independently for every game."""

    batch = jnp.arange(array.shape[0], dtype=jnp.int32)
    current = array[batch, slot]
    mask = enabled.reshape((enabled.shape[0],) + (1,) * (current.ndim - 1))
    return array.at[batch, slot].set(jnp.where(mask, value, current))


def _equal_route_field(stored: jnp.ndarray, incoming: jnp.ndarray) -> jnp.ndarray:
    """Compare a stored route field with one incoming batched value."""

    equal = stored == incoming[:, None, ...]
    if equal.ndim > 2:
        equal = jnp.all(equal, axis=tuple(range(2, equal.ndim)))
    return equal


def _matching_route(
    summary: RewardSummary,
    *,
    kind: jnp.ndarray,
    owner: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    candidate_card_id: jnp.ndarray,
    source_id: jnp.ndarray,
    prerequisite_masks: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
    candidate_counts: jnp.ndarray,
    candidate_indices: jnp.ndarray,
    prerequisite_kinds: jnp.ndarray,
    prerequisite_owners: jnp.ndarray,
    prerequisite_count: jnp.ndarray,
) -> jnp.ndarray:
    """Match complete future behavior while deliberately excluding identity."""

    fields = (
        (summary.route_kind, kind),
        (summary.route_owner, owner),
        (summary.route_focus_card_id, focus_card_id),
        (summary.route_candidate_card_id, candidate_card_id),
        (summary.route_source_id, source_id),
        (summary.route_prerequisite_identity_masks, prerequisite_masks),
        (summary.route_candidate_card_ids, candidate_card_ids),
        (summary.route_candidate_counts, candidate_counts),
        (summary.route_candidate_indices, candidate_indices),
        (summary.route_prerequisite_kinds, prerequisite_kinds),
        (summary.route_prerequisite_owners, prerequisite_owners),
        (summary.route_prerequisite_count, prerequisite_count),
    )
    same = summary.route_active & (summary.route_cursor == 0)
    for stored, incoming in fields:
        same &= _equal_route_field(stored, incoming)
    return same


def insert_route(
    summary: RewardSummary,
    *,
    valid: jnp.ndarray,
    kind: jnp.ndarray,
    owner: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    candidate_card_id: jnp.ndarray,
    identity_mask: jnp.ndarray,
    source_id: jnp.ndarray,
    provenance_id: jnp.ndarray,
    prerequisite_masks: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
    candidate_counts: jnp.ndarray,
    candidate_indices: jnp.ndarray,
    prerequisite_kinds: jnp.ndarray,
    prerequisite_owners: jnp.ndarray,
    prerequisite_count: jnp.ndarray,
) -> RewardSummary:
    """Merge an identical route or reuse the first inactive route slot."""

    matching = _matching_route(
        summary,
        kind=kind,
        owner=owner,
        focus_card_id=focus_card_id,
        candidate_card_id=candidate_card_id,
        source_id=source_id,
        prerequisite_masks=prerequisite_masks,
        candidate_card_ids=candidate_card_ids,
        candidate_counts=candidate_counts,
        candidate_indices=candidate_indices,
        prerequisite_kinds=prerequisite_kinds,
        prerequisite_owners=prerequisite_owners,
        prerequisite_count=prerequisite_count,
    )
    has_match = jnp.any(matching, axis=1)
    merge_slot = jnp.argmax(matching.astype(jnp.int8), axis=1)
    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)
    merged_mask = summary.route_identity_mask[batch, merge_slot] | identity_mask
    identity_masks = _write_slot(
        summary.route_identity_mask, merge_slot, valid & has_match, merged_mask
    )

    free = ~summary.route_active
    has_free = jnp.any(free, axis=1)
    slot = jnp.argmax(free.astype(jnp.int8), axis=1)
    insert = valid & ~has_match & has_free
    false = jnp.zeros_like(insert)
    priority = ROUTE_PRIORITY_TABLE[kind.astype(jnp.int32)]
    values = {
        "route_active": (valid, summary.route_active),
        "route_expired": (false, summary.route_expired),
        "route_resolved": (false, summary.route_resolved),
        "route_invalid": (false, summary.route_invalid),
        "route_kind": (kind, summary.route_kind),
        "route_priority": (priority, summary.route_priority),
        "route_owner": (owner, summary.route_owner),
        "route_focus_card_id": (focus_card_id, summary.route_focus_card_id),
        "route_candidate_card_id": (candidate_card_id, summary.route_candidate_card_id),
        "route_candidate_card_ids": (
            candidate_card_ids,
            summary.route_candidate_card_ids,
        ),
        "route_candidate_counts": (candidate_counts, summary.route_candidate_counts),
        "route_candidate_indices": (candidate_indices, summary.route_candidate_indices),
        "route_identity_mask": (identity_mask, identity_masks),
        "route_prerequisite_identity_masks": (
            prerequisite_masks,
            summary.route_prerequisite_identity_masks,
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
        "route_source_id": (source_id, summary.route_source_id),
        "route_provenance_id": (provenance_id, summary.route_provenance_id),
    }
    written = {
        name: _write_slot(stored, slot, insert, incoming)
        for name, (incoming, stored) in values.items()
    }
    return summary.replace(
        **written,
        overflow=summary.overflow | (valid & ~has_match & ~has_free),
    )
