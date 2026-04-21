"""Contradiction-store allocation helpers for Milestone 2.

This module owns dense contradiction-store allocation and append-only row
helpers. It does not detect contradictions semantically in this slice.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import jax.numpy as jnp

from .types import (
    ContradictionKind,
    ContradictionStore,
    HGroupConfig,
    HGroupFaultState,
    NULL_CARD_ID,
    NULL_RECORD_ID,
    ResolutionKind,
    record_capacity_fault,
)


def allocate_contradiction_store(config: HGroupConfig) -> ContradictionStore:
    """Allocate an empty fixed-capacity contradiction store."""

    shape = (config.num_players, config.max_contradictions)
    return ContradictionStore(
        active=jnp.zeros(shape, dtype=bool),
        contradiction_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        trigger_turn=jnp.zeros(shape, dtype=jnp.int32),
        contradiction_kind=jnp.full(shape, int(ContradictionKind.NONE), dtype=jnp.int32),
        trigger_bundle_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        affected_card_ids=jnp.full(
            (config.num_players, config.max_contradictions, config.max_affected_cards),
            NULL_CARD_ID,
            dtype=jnp.int32,
        ),
        affected_support_ids=jnp.full(
            (config.num_players, config.max_contradictions, config.max_support_refs),
            NULL_RECORD_ID,
            dtype=jnp.int32,
        ),
        affected_obligation_ids=jnp.full(
            (config.num_players, config.max_contradictions, config.max_support_refs),
            NULL_RECORD_ID,
            dtype=jnp.int32,
        ),
        resolution_kind=jnp.full(shape, int(ResolutionKind.NONE), dtype=jnp.int32),
        next_contradiction_id=jnp.zeros((config.num_players,), dtype=jnp.int32),
    )


def append_contradiction_row(
    store: ContradictionStore,
    *,
    observer: int,
    fault: HGroupFaultState,
    turn_index: int,
    trigger_turn: int,
    contradiction_kind: int,
    trigger_bundle_id: int,
    affected_card_ids: Sequence[int] = (),
    affected_support_ids: Sequence[int] = (),
    affected_obligation_ids: Sequence[int] = (),
    resolution_kind: int = int(ResolutionKind.NONE),
) -> tuple[ContradictionStore, HGroupFaultState, int]:
    """Append one contradiction row or record a sticky overflow fault.

    Args:
        store: The observer-batched contradiction store to append into.
        observer: Absolute observer seat whose row space is being written.
        fault: Current sticky capacity-fault record.
        turn_index: Turn number associated with this append attempt.
        trigger_turn: Turn index where the contradiction became observable.
        contradiction_kind: Integer ``ContradictionKind`` value.
        trigger_bundle_id: Bundle id of the action that triggered the
            contradiction.
        affected_card_ids: Stable card ids touched by the contradiction.
            Missing entries are padded with ``NULL_CARD_ID`` up to
            ``max_affected_cards``.
        affected_support_ids: Support-token ids involved in the contradiction.
            Missing entries are padded with ``NULL_RECORD_ID``.
        affected_obligation_ids: Obligation row ids involved in the
            contradiction. Missing entries are padded with
            ``NULL_RECORD_ID``.
        resolution_kind: Integer ``ResolutionKind`` value indicating the repair
            to apply later.

    Returns:
        A tuple ``(new_store, new_fault, row_id)``. ``row_id`` is the assigned
        contradiction id on success, or ``NULL_RECORD_ID`` if the append was
        skipped because a sticky fault was already set or capacity overflowed.

    Raises:
        ValueError: If ``observer`` is out of bounds or any variable-length
            sequence exceeds its configured maximum.
    """

    if fault.has_capacity_fault:
        return store, fault, NULL_RECORD_ID
    if not 0 <= observer < int(store.next_contradiction_id.shape[0]):
        raise ValueError(f"Expected observer in range, got {observer}.")
    if len(affected_card_ids) > int(store.affected_card_ids.shape[2]):
        raise ValueError("affected_card_ids exceeds max_affected_cards.")
    if len(affected_support_ids) > int(store.affected_support_ids.shape[2]):
        raise ValueError("affected_support_ids exceeds max_support_refs.")
    if len(affected_obligation_ids) > int(store.affected_obligation_ids.shape[2]):
        raise ValueError("affected_obligation_ids exceeds max_support_refs.")

    next_id = int(store.next_contradiction_id[observer])
    capacity = int(store.contradiction_id.shape[1])
    if next_id >= capacity:
        updated_fault = record_capacity_fault(
            fault,
            store_kind="contradictions",
            observer=observer,
            card_id=-1,
            turn_index=turn_index,
            requested_count=next_id + 1,
        )
        return store, updated_fault, NULL_RECORD_ID

    padded_card_ids = jnp.full(store.affected_card_ids.shape[2], NULL_CARD_ID, dtype=jnp.int32)
    if affected_card_ids:
        padded_card_ids = padded_card_ids.at[: len(affected_card_ids)].set(jnp.asarray(affected_card_ids))

    padded_support_ids = jnp.full(store.affected_support_ids.shape[2], NULL_RECORD_ID, dtype=jnp.int32)
    if affected_support_ids:
        padded_support_ids = padded_support_ids.at[: len(affected_support_ids)].set(jnp.asarray(affected_support_ids))

    padded_obligation_ids = jnp.full(store.affected_obligation_ids.shape[2], NULL_RECORD_ID, dtype=jnp.int32)
    if affected_obligation_ids:
        padded_obligation_ids = padded_obligation_ids.at[: len(affected_obligation_ids)].set(
            jnp.asarray(affected_obligation_ids)
        )

    updated_store = replace(
        store,
        active=store.active.at[observer, next_id].set(True),
        contradiction_id=store.contradiction_id.at[observer, next_id].set(next_id),
        trigger_turn=store.trigger_turn.at[observer, next_id].set(trigger_turn),
        contradiction_kind=store.contradiction_kind.at[observer, next_id].set(contradiction_kind),
        trigger_bundle_id=store.trigger_bundle_id.at[observer, next_id].set(trigger_bundle_id),
        affected_card_ids=store.affected_card_ids.at[observer, next_id].set(padded_card_ids),
        affected_support_ids=store.affected_support_ids.at[observer, next_id].set(padded_support_ids),
        affected_obligation_ids=store.affected_obligation_ids.at[observer, next_id].set(padded_obligation_ids),
        resolution_kind=store.resolution_kind.at[observer, next_id].set(resolution_kind),
        next_contradiction_id=store.next_contradiction_id.at[observer].set(next_id + 1),
    )
    return updated_store, fault, next_id
