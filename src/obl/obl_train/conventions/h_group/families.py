"""Semantic-family store allocation helpers for Milestone 2.

This module owns dense family-store allocation and append-only row helpers. It
does not derive family semantics from clues in this milestone.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import jax.numpy as jnp

from .types import (
    FamilyKind,
    FamilyStore,
    HGroupConfig,
    HGroupFaultState,
    NULL_CARD_ID,
    NULL_RECORD_ID,
    ResolvedState,
    SemanticStrength,
    VisibilityScope,
    record_capacity_fault,
)


def allocate_family_store(config: HGroupConfig) -> FamilyStore:
    """Allocate an empty fixed-capacity semantic-family store."""

    shape = (config.num_players, config.family_capacity)
    return FamilyStore(
        active=jnp.zeros(shape, dtype=bool),
        family_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        card_id=jnp.full(shape, NULL_CARD_ID, dtype=jnp.int32),
        family_kind=jnp.full(shape, int(FamilyKind.NONE), dtype=jnp.int32),
        identity_mask=jnp.zeros((config.num_players, config.family_capacity, config.num_identities), dtype=bool),
        source_bundle_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        support_token_ids=jnp.full(
            (config.num_players, config.family_capacity, config.max_support_refs),
            NULL_RECORD_ID,
            dtype=jnp.int32,
        ),
        obligation_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        strength=jnp.full(shape, int(SemanticStrength.NONE), dtype=jnp.int32),
        display_priority=jnp.zeros(shape, dtype=jnp.int32),
        resolved_state=jnp.full(shape, int(ResolvedState.INACTIVE), dtype=jnp.int32),
        visibility_scope=jnp.full(shape, int(VisibilityScope.OBSERVER_LOCAL), dtype=jnp.int32),
        next_family_id=jnp.zeros((config.num_players,), dtype=jnp.int32),
    )


def append_family_row(
    store: FamilyStore,
    *,
    observer: int,
    fault: HGroupFaultState,
    turn_index: int,
    card_id: int,
    family_kind: int,
    identity_mask: jnp.ndarray,
    source_bundle_id: int,
    support_token_ids: Sequence[int] = (),
    obligation_id: int = NULL_RECORD_ID,
    strength: int = int(SemanticStrength.NONE),
    display_priority: int = 0,
    resolved_state: int = int(ResolvedState.ACTIVE),
    visibility_scope: int = int(VisibilityScope.OBSERVER_LOCAL),
) -> tuple[FamilyStore, HGroupFaultState, int]:
    """Append one family row or record a sticky overflow fault.

    Args:
        store: The observer-batched family store to append into.
        observer: Absolute observer seat whose row space is being written.
        fault: Current sticky capacity-fault record.
        turn_index: Turn number associated with this append attempt.
        card_id: Stable card id this family applies to.
        family_kind: Integer ``FamilyKind`` value for the row.
        identity_mask: Boolean identity mask with shape ``[num_identities]``.
        source_bundle_id: Clue/action bundle id that created this family.
        support_token_ids: Optional support-token ids backing the family. The
            sequence is padded with ``NULL_RECORD_ID`` up to
            ``max_support_refs``.
        obligation_id: Linked obligation row id or ``NULL_RECORD_ID``.
        strength: Integer ``SemanticStrength`` value.
        display_priority: Stable display-order hint for later UI/debug views.
        resolved_state: Integer ``ResolvedState`` value.
        visibility_scope: Integer ``VisibilityScope`` value.

    Returns:
        A tuple ``(new_store, new_fault, row_id)``. ``row_id`` is the assigned
        family id on success, or ``NULL_RECORD_ID`` if the append was skipped
        because ``fault`` was already set or capacity was exceeded.

    Raises:
        ValueError: If ``observer`` is out of bounds, ``identity_mask`` has the
            wrong shape, or ``support_token_ids`` exceeds ``max_support_refs``.
    """

    if fault.has_capacity_fault:
        return store, fault, NULL_RECORD_ID
    if not 0 <= observer < int(store.next_family_id.shape[0]):
        raise ValueError(f"Expected observer in range, got {observer}.")
    if identity_mask.shape != (int(store.identity_mask.shape[2]),):
        raise ValueError("identity_mask must match [num_identities].")
    if len(support_token_ids) > int(store.support_token_ids.shape[2]):
        raise ValueError("support_token_ids exceeds max_support_refs.")

    next_id = int(store.next_family_id[observer])
    capacity = int(store.family_id.shape[1])
    if next_id >= capacity:
        updated_fault = record_capacity_fault(
            fault,
            store_kind="families",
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
        family_id=store.family_id.at[observer, next_id].set(next_id),
        card_id=store.card_id.at[observer, next_id].set(card_id),
        family_kind=store.family_kind.at[observer, next_id].set(family_kind),
        identity_mask=store.identity_mask.at[observer, next_id].set(identity_mask.astype(bool)),
        source_bundle_id=store.source_bundle_id.at[observer, next_id].set(source_bundle_id),
        support_token_ids=store.support_token_ids.at[observer, next_id].set(padded_support_ids),
        obligation_id=store.obligation_id.at[observer, next_id].set(obligation_id),
        strength=store.strength.at[observer, next_id].set(strength),
        display_priority=store.display_priority.at[observer, next_id].set(display_priority),
        resolved_state=store.resolved_state.at[observer, next_id].set(resolved_state),
        visibility_scope=store.visibility_scope.at[observer, next_id].set(visibility_scope),
        next_family_id=store.next_family_id.at[observer].set(next_id + 1),
    )
    return updated_store, fault, next_id
