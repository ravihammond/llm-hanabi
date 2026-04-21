"""Identity-exclusion store allocation helpers for Milestone 2.

This module owns dense exclusion-store allocation and append-only row helpers.
It does not implement Good Touch or other semantic elimination logic yet.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import jax.numpy as jnp

from .types import (
    ExclusionReasonKind,
    ExclusionStore,
    HGroupConfig,
    HGroupFaultState,
    NULL_CARD_ID,
    NULL_RECORD_ID,
    SemanticStrength,
    record_capacity_fault,
)


def allocate_exclusion_store(config: HGroupConfig) -> ExclusionStore:
    """Allocate an empty fixed-capacity exclusion store."""

    shape = (config.num_players, config.exclusion_capacity)
    return ExclusionStore(
        active=jnp.zeros(shape, dtype=bool),
        exclusion_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        card_id=jnp.full(shape, NULL_CARD_ID, dtype=jnp.int32),
        identity_mask=jnp.zeros((config.num_players, config.exclusion_capacity, config.num_identities), dtype=bool),
        reason_kind=jnp.full(shape, int(ExclusionReasonKind.NONE), dtype=jnp.int32),
        source_bundle_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        support_token_ids=jnp.full(
            (config.num_players, config.exclusion_capacity, config.max_support_refs),
            NULL_RECORD_ID,
            dtype=jnp.int32,
        ),
        strength=jnp.full(shape, int(SemanticStrength.NONE), dtype=jnp.int32),
        next_exclusion_id=jnp.zeros((config.num_players,), dtype=jnp.int32),
    )


def append_exclusion_row(
    store: ExclusionStore,
    *,
    observer: int,
    fault: HGroupFaultState,
    turn_index: int,
    card_id: int,
    identity_mask: jnp.ndarray,
    reason_kind: int,
    source_bundle_id: int,
    support_token_ids: Sequence[int] = (),
    strength: int = int(SemanticStrength.NONE),
) -> tuple[ExclusionStore, HGroupFaultState, int]:
    """Append one exclusion row or record a sticky overflow fault.

    Args:
        store: The observer-batched exclusion store to append into.
        observer: Absolute observer seat whose row space is being written.
        fault: Current sticky capacity-fault record.
        turn_index: Turn number associated with this append attempt.
        card_id: Stable card id this exclusion applies to.
        identity_mask: Boolean identity mask with shape ``[num_identities]``.
        reason_kind: Integer ``ExclusionReasonKind`` value.
        source_bundle_id: Clue/action bundle id that created this exclusion.
        support_token_ids: Optional support-token ids backing the exclusion.
            The sequence is padded with ``NULL_RECORD_ID`` up to
            ``max_support_refs``.
        strength: Integer ``SemanticStrength`` value.

    Returns:
        A tuple ``(new_store, new_fault, row_id)``. ``row_id`` is the assigned
        exclusion id on success, or ``NULL_RECORD_ID`` if the append was
        skipped because a sticky fault was already set or capacity overflowed.

    Raises:
        ValueError: If ``observer`` is out of bounds, ``identity_mask`` has the
            wrong shape, or ``support_token_ids`` exceeds ``max_support_refs``.
    """

    if fault.has_capacity_fault:
        return store, fault, NULL_RECORD_ID
    if not 0 <= observer < int(store.next_exclusion_id.shape[0]):
        raise ValueError(f"Expected observer in range, got {observer}.")
    if identity_mask.shape != (int(store.identity_mask.shape[2]),):
        raise ValueError("identity_mask must match [num_identities].")
    if len(support_token_ids) > int(store.support_token_ids.shape[2]):
        raise ValueError("support_token_ids exceeds max_support_refs.")

    next_id = int(store.next_exclusion_id[observer])
    capacity = int(store.exclusion_id.shape[1])
    if next_id >= capacity:
        updated_fault = record_capacity_fault(
            fault,
            store_kind="exclusions",
            observer=observer,
            card_id=card_id,
            turn_index=turn_index,
            requested_count=next_id + 1,
        )
        return store, updated_fault, NULL_RECORD_ID

    padded_support_ids = jnp.full(store.support_token_ids.shape[2], NULL_RECORD_ID, dtype=jnp.int32)
    if support_token_ids:
        padded_support_ids = padded_support_ids.at[: len(support_token_ids)].set(jnp.asarray(support_token_ids))

    updated_store = replace(
        store,
        active=store.active.at[observer, next_id].set(True),
        exclusion_id=store.exclusion_id.at[observer, next_id].set(next_id),
        card_id=store.card_id.at[observer, next_id].set(card_id),
        identity_mask=store.identity_mask.at[observer, next_id].set(identity_mask.astype(bool)),
        reason_kind=store.reason_kind.at[observer, next_id].set(reason_kind),
        source_bundle_id=store.source_bundle_id.at[observer, next_id].set(source_bundle_id),
        support_token_ids=store.support_token_ids.at[observer, next_id].set(padded_support_ids),
        strength=store.strength.at[observer, next_id].set(strength),
        next_exclusion_id=store.next_exclusion_id.at[observer].set(next_id + 1),
    )
    return updated_store, fault, next_id
