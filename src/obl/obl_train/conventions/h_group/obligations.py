"""Obligation-store allocation helpers for Milestone 2.

This module owns dense obligation-store allocation and append-only row helpers.
It does not create prompt or finesse obligations semantically in this slice.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import jax.numpy as jnp

from .types import (
    HGroupConfig,
    HGroupFaultState,
    NULL_CARD_ID,
    NULL_RECORD_ID,
    ObligationKind,
    ObligationState,
    ObligationStore,
    PromptStatus,
    record_capacity_fault,
)


def allocate_obligation_store(config: HGroupConfig) -> ObligationStore:
    """Allocate an empty fixed-capacity obligation store."""

    shape = (config.num_players, config.max_obligations)
    return ObligationStore(
        active=jnp.zeros(shape, dtype=bool),
        obligation_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        obligation_kind=jnp.full(shape, int(ObligationKind.NONE), dtype=jnp.int32),
        source_bundle_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        focus_card_id=jnp.full(shape, NULL_CARD_ID, dtype=jnp.int32),
        focus_family_id=jnp.full(shape, NULL_RECORD_ID, dtype=jnp.int32),
        reacting_player=jnp.full(shape, -1, dtype=jnp.int32),
        chain_card_ids=jnp.full(
            (config.num_players, config.max_obligations, config.max_chain_len),
            NULL_CARD_ID,
            dtype=jnp.int32,
        ),
        chain_identity_masks=jnp.zeros(
            (config.num_players, config.max_obligations, config.max_chain_len, config.num_identities),
            dtype=bool,
        ),
        current_index=jnp.zeros(shape, dtype=jnp.int32),
        state=jnp.full(shape, int(ObligationState.INACTIVE), dtype=jnp.int32),
        support_token_ids=jnp.full(
            (config.num_players, config.max_obligations, config.max_support_refs),
            NULL_RECORD_ID,
            dtype=jnp.int32,
        ),
        prompt_status_projection=jnp.full(
            (config.num_players, config.max_obligations, config.max_chain_len),
            int(PromptStatus.NONE),
            dtype=jnp.int32,
        ),
        next_obligation_id=jnp.zeros((config.num_players,), dtype=jnp.int32),
    )


def append_obligation_row(
    store: ObligationStore,
    *,
    observer: int,
    fault: HGroupFaultState,
    turn_index: int,
    obligation_kind: int,
    source_bundle_id: int,
    focus_card_id: int,
    focus_family_id: int,
    reacting_player: int,
    chain_card_ids: Sequence[int] = (),
    chain_identity_masks: Sequence[jnp.ndarray] = (),
    current_index: int = 0,
    state: int = int(ObligationState.ACTIVE),
    support_token_ids: Sequence[int] = (),
    prompt_status_projection: Sequence[int] = (),
) -> tuple[ObligationStore, HGroupFaultState, int]:
    """Append one obligation row or record a sticky overflow fault.

    Args:
        store: The observer-batched obligation store to append into.
        observer: Absolute observer seat whose row space is being written.
        fault: Current sticky capacity-fault record.
        turn_index: Turn number associated with this append attempt.
        obligation_kind: Integer ``ObligationKind`` value.
        source_bundle_id: Clue/action bundle id that created the obligation.
        focus_card_id: Primary stable card id targeted by the obligation.
        focus_family_id: Linked family row id or ``NULL_RECORD_ID``.
        reacting_player: Seat expected to react to the obligation chain.
        chain_card_ids: Ordered chain of stable card ids. The sequence is
            padded with ``NULL_CARD_ID`` up to ``max_chain_len``.
        chain_identity_masks: Optional identity masks aligned with
            ``chain_card_ids``. Missing entries are padded with all-False rows.
        current_index: Current progress index within the obligation chain.
        state: Integer ``ObligationState`` lifecycle value.
        support_token_ids: Optional support-token ids backing the obligation.
            The sequence is padded with ``NULL_RECORD_ID`` up to
            ``max_support_refs``.
        prompt_status_projection: Optional per-chain-slot ``PromptStatus``
            values. Missing entries are padded with ``PromptStatus.NONE``.

    Returns:
        A tuple ``(new_store, new_fault, row_id)``. ``row_id`` is the assigned
        obligation id on success, or ``NULL_RECORD_ID`` if the append was
        skipped because a sticky fault was already set or capacity overflowed.

    Raises:
        ValueError: If ``observer`` is out of bounds, any variable-length
            sequence exceeds its configured maximum, or any
            ``chain_identity_masks`` row has the wrong shape.
    """

    if fault.has_capacity_fault:
        return store, fault, NULL_RECORD_ID
    if not 0 <= observer < int(store.next_obligation_id.shape[0]):
        raise ValueError(f"Expected observer in range, got {observer}.")
    if len(chain_card_ids) > int(store.chain_card_ids.shape[2]):
        raise ValueError("chain_card_ids exceeds max_chain_len.")
    if len(chain_identity_masks) > int(store.chain_card_ids.shape[2]):
        raise ValueError("chain_identity_masks exceeds max_chain_len.")
    if len(support_token_ids) > int(store.support_token_ids.shape[2]):
        raise ValueError("support_token_ids exceeds max_support_refs.")
    if len(prompt_status_projection) > int(store.prompt_status_projection.shape[2]):
        raise ValueError("prompt_status_projection exceeds max_chain_len.")

    next_id = int(store.next_obligation_id[observer])
    capacity = int(store.obligation_id.shape[1])
    if next_id >= capacity:
        updated_fault = record_capacity_fault(
            fault,
            store_kind="obligations",
            observer=observer,
            card_id=focus_card_id,
            turn_index=turn_index,
            requested_count=next_id + 1,
        )
        return store, updated_fault, NULL_RECORD_ID

    padded_chain_card_ids = jnp.full(store.chain_card_ids.shape[2], NULL_CARD_ID, dtype=jnp.int32)
    if chain_card_ids:
        padded_chain_card_ids = padded_chain_card_ids.at[: len(chain_card_ids)].set(jnp.asarray(chain_card_ids))

    padded_chain_identity_masks = jnp.zeros(store.chain_identity_masks.shape[2:], dtype=bool)
    for index, identity_mask in enumerate(chain_identity_masks):
        if identity_mask.shape != (int(store.chain_identity_masks.shape[3]),):
            raise ValueError("Each chain identity mask must match [num_identities].")
        padded_chain_identity_masks = padded_chain_identity_masks.at[index].set(identity_mask.astype(bool))

    padded_support_ids = jnp.full(store.support_token_ids.shape[2], NULL_RECORD_ID, dtype=jnp.int32)
    if support_token_ids:
        padded_support_ids = padded_support_ids.at[: len(support_token_ids)].set(jnp.asarray(support_token_ids))

    padded_prompt_status = jnp.full(store.prompt_status_projection.shape[2], int(PromptStatus.NONE), dtype=jnp.int32)
    if prompt_status_projection:
        padded_prompt_status = padded_prompt_status.at[: len(prompt_status_projection)].set(jnp.asarray(prompt_status_projection))

    updated_store = replace(
        store,
        active=store.active.at[observer, next_id].set(True),
        obligation_id=store.obligation_id.at[observer, next_id].set(next_id),
        obligation_kind=store.obligation_kind.at[observer, next_id].set(obligation_kind),
        source_bundle_id=store.source_bundle_id.at[observer, next_id].set(source_bundle_id),
        focus_card_id=store.focus_card_id.at[observer, next_id].set(focus_card_id),
        focus_family_id=store.focus_family_id.at[observer, next_id].set(focus_family_id),
        reacting_player=store.reacting_player.at[observer, next_id].set(reacting_player),
        chain_card_ids=store.chain_card_ids.at[observer, next_id].set(padded_chain_card_ids),
        chain_identity_masks=store.chain_identity_masks.at[observer, next_id].set(padded_chain_identity_masks),
        current_index=store.current_index.at[observer, next_id].set(current_index),
        state=store.state.at[observer, next_id].set(state),
        support_token_ids=store.support_token_ids.at[observer, next_id].set(padded_support_ids),
        prompt_status_projection=store.prompt_status_projection.at[observer, next_id].set(padded_prompt_status),
        next_obligation_id=store.next_obligation_id.at[observer].set(next_id + 1),
    )
    return updated_store, fault, next_id
