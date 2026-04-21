"""Support-token store allocation helpers for Milestone 2.

This module owns dense support-store allocation and append-only row helpers.
It does not interpret clues or perform contradiction logic.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import jax.numpy as jnp

from .types import (
    HGroupConfig,
    HGroupFaultState,
    NULL_RECORD_ID,
    SupportKind,
    SupportState,
    SupportStore,
    record_capacity_fault,
)


def allocate_support_store(config: HGroupConfig) -> SupportStore:
    """Allocate an empty fixed-capacity support-token store."""

    shape = (config.num_players, config.max_support_tokens)
    return SupportStore(
        active=jnp.zeros(shape, dtype=bool),
        support_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        support_kind=jnp.full(shape, int(SupportKind.NONE), dtype=jnp.int32),
        source_bundle_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        parent_support_ids=jnp.full(
            (config.num_players, config.max_support_tokens, config.max_parent_support_refs),
            NULL_RECORD_ID,
            dtype=jnp.int32,
        ),
        state=jnp.full(shape, int(SupportState.INACTIVE), dtype=jnp.int32),
        break_reason=jnp.zeros(shape, dtype=jnp.int32),
        next_support_id=jnp.zeros((config.num_players,), dtype=jnp.int32),
    )


def append_support_row(
    store: SupportStore,
    *,
    observer: int,
    fault: HGroupFaultState,
    turn_index: int,
    support_kind: int,
    source_bundle_id: int,
    parent_support_ids: Sequence[int] = (),
) -> tuple[SupportStore, HGroupFaultState, int]:
    """Append one support row or record a sticky overflow fault.

    Args:
        store: The observer-batched support store to append into.
        observer: Absolute observer seat whose row space is being written.
        fault: Current sticky capacity-fault record.
        turn_index: Turn number associated with this append attempt.
        support_kind: Integer ``SupportKind`` value.
        source_bundle_id: Clue/action bundle id that created the support token.
        parent_support_ids: Optional parent-token ids. Missing entries are
            padded with ``NULL_RECORD_ID`` up to ``max_parent_support_refs``.

    Returns:
        A tuple ``(new_store, new_fault, row_id)``. ``row_id`` is the assigned
        support id on success, or ``NULL_RECORD_ID`` if the append was skipped
        because a sticky fault was already set or capacity overflowed.

    Raises:
        ValueError: If ``observer`` is out of bounds or
            ``parent_support_ids`` exceeds ``max_parent_support_refs``.
    """

    if fault.has_capacity_fault:
        return store, fault, NULL_RECORD_ID
    if not 0 <= observer < int(store.next_support_id.shape[0]):
        raise ValueError(f"Expected observer in range, got {observer}.")
    if len(parent_support_ids) > int(store.parent_support_ids.shape[2]):
        raise ValueError("parent_support_ids exceeds max_parent_support_refs.")

    next_id = int(store.next_support_id[observer])
    capacity = int(store.support_id.shape[1])
    if next_id >= capacity:
        updated_fault = record_capacity_fault(
            fault,
            store_kind="supports",
            observer=observer,
            card_id=-1,
            turn_index=turn_index,
            requested_count=next_id + 1,
        )
        return store, updated_fault, NULL_RECORD_ID

    padded_parent_ids = jnp.full(store.parent_support_ids.shape[2], NULL_RECORD_ID, dtype=jnp.int32)
    if parent_support_ids:
        padded_parent_ids = padded_parent_ids.at[: len(parent_support_ids)].set(jnp.asarray(parent_support_ids))

    updated_store = replace(
        store,
        active=store.active.at[observer, next_id].set(True),
        support_id=store.support_id.at[observer, next_id].set(next_id),
        support_kind=store.support_kind.at[observer, next_id].set(support_kind),
        source_bundle_id=store.source_bundle_id.at[observer, next_id].set(source_bundle_id),
        parent_support_ids=store.parent_support_ids.at[observer, next_id].set(padded_parent_ids),
        state=store.state.at[observer, next_id].set(int(SupportState.ACTIVE)),
        next_support_id=store.next_support_id.at[observer].set(next_id + 1),
    )
    return updated_store, fault, next_id
