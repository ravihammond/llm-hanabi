# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Store Routes, share matching records, and free unused entries.

Create fixed-size Route arrays and insert complete records into them. Merge
focus identities when every other required field matches, report overflow when
no entry is free, and restore cleared entries to the same empty values used at
initialization.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import hsm_types


def empty_routes(
    batch_size: int, route_capacity: int, hand_size: int
) -> dict[str, jax.Array]:
    """Create empty logical arrays for every Route field.

    Size the arrays for the requested games, Route slots, required steps, and
    candidate cards. Fill missing card and owner IDs with -1 and initialize
    memberships, identity bits, counts, and cursors to zero.

    Args:
        batch_size: Number B of independent games.
        route_capacity: Number R of Route slots per game.
        hand_size: Number H of candidate slots per prerequisite.

    Returns:
        Logical field mapping with leading shape [B, R]. Prerequisite fields
        add axis K, and candidate card IDs add [K, H]. Memberships, counts,
        masks, kinds, and cursors are zero; card IDs and owners are -1. Pack
        candidate bounds through candidate_storage before writing HSM state.
    """
    shape = (batch_size, route_capacity)
    prerequisites = shape + (hsm_types.MAX_PREREQUISITES,)
    # Ordinary groups fit one byte; larger configured stores must not wrap IDs.
    group_dtype = jnp.int8 if route_capacity < 128 else jnp.int32
    return {
        "route_variant_bits": jnp.zeros(shape, dtype=jnp.uint32),
        "route_focus_card_id": jnp.full(shape, -1, dtype=jnp.int8),
        "route_group_id": jnp.full(shape, -1, dtype=group_dtype),
        "route_identity_mask": jnp.zeros(shape, dtype=jnp.uint32),
        "route_final_kind": jnp.zeros(shape, dtype=jnp.int8),
        "route_candidate_card_ids": jnp.full(
            prerequisites + (hand_size,), -1, dtype=jnp.int8
        ),
        "route_candidate_counts": jnp.zeros(prerequisites, dtype=jnp.int8),
        "route_candidate_indices": jnp.zeros(prerequisites, dtype=jnp.int8),
        "route_candidate_eligibility": jnp.full(shape, (1 << 20) - 1, jnp.uint32),
        "route_constraint_unavailable": jnp.zeros(shape, dtype=jnp.uint32),
        "route_constraint_starts": jnp.zeros(shape, dtype=jnp.uint16),
        "route_prerequisite_identity_masks": jnp.zeros(
            prerequisites, dtype=jnp.uint32
        ),
        "route_prerequisite_kinds": jnp.zeros(prerequisites, dtype=jnp.int8),
        "route_prerequisite_owners": jnp.full(
            prerequisites, -1, dtype=jnp.int8
        ),
        "route_prerequisite_count": jnp.zeros(shape, dtype=jnp.int8),
        "route_cursor": jnp.zeros(shape, dtype=jnp.int8),
    }


def _write_slot(
    array: jax.Array,
    slot: jax.Array,
    enabled: jax.Array,
    value: jax.Array,
) -> jax.Array:
    """Replace one selected array entry in each enabled game.

    Flatten game and Route coordinates to one index per write. Cast incoming
    values to the stored type and drop disabled writes beyond the array boundary.

    Args:
        array: Stored values shaped [B, R, ...].
        slot: Valid Route indices shaped [B].
        enabled: Boolean write flags shaped [B].
        value: Replacement values shaped [B, ...], cast to array.dtype.

    Returns:
        An array of the same shape with disabled lanes unchanged.
    """

    # Separate game banks make valid indices unique without reading old values.
    games, capacity = array.shape[:2]
    batch = jnp.arange(games, dtype=jnp.int32)
    rows = games * capacity
    indices = jnp.where(enabled, batch * capacity + slot, rows + batch)
    flattened = array.reshape((rows,) + array.shape[2:])

    # Distinct disabled sentinels preserve uniqueness and cannot modify any row.
    written = flattened.at[indices].set(
        value.astype(array.dtype), mode="drop", unique_indices=True
    )
    return written.reshape(array.shape)


def _equal_field(stored: jax.Array, incoming: jax.Array) -> jax.Array:
    """Compare an incoming Route field with every stored entry.

    Compare the incoming value for each game with the corresponding field in all
    its Route slots. When a field has several values, require all of them to
    match before marking the stored entry as equal.

    Args:
        stored: Field values shaped [B, R, ...].
        incoming: Values shaped [B, ...] with matching trailing axes.

    Returns:
        Boolean equality shaped [B, R], reduced over all trailing axes.
    """

    # Compare the incoming value for each game with the corresponding field in all its
    # Route slots.
    equal = stored == incoming[:, None, ...]
    if equal.ndim > 2:
        equal = jnp.all(equal, axis=tuple(range(2, equal.ndim)))
    return equal


def _route_fields(state: hsm_types.HSMState) -> dict[str, jax.Array]:
    """Collect logical Route arrays by field name for complete record operations.

    Read the Route membership, focus, identity, candidate, and required-step
    arrays from the state. Return them in one dictionary so insertion and
    clearing handle the same set of fields.

    Args:
        state: Batched HSMState containing the canonical Route fields.

    Returns:
        A new dictionary containing stored Route arrays and transient decoded
        candidate bounds. State writes repack those bounds through the shared
        candidate_storage boundary; no extra persistent arrays are retained.
    """

    # Read the Route membership, focus, identity, candidate, and required-step arrays from
    # the state.
    return {
        "route_variant_bits": state.route_variant_bits,
        "route_focus_card_id": state.route_focus_card_id,
        "route_group_id": state.route_group_id,
        "route_identity_mask": state.route_identity_mask,
        "route_final_kind": state.route_final_kind,
        "route_candidate_card_ids": state.route_candidate_card_ids,
        "route_candidate_counts": state.route_candidate_counts,
        "route_candidate_indices": state.route_candidate_indices,
        "route_candidate_eligibility": state.route_candidate_eligibility,
        "route_constraint_unavailable": state.route_constraint_unavailable,
        "route_constraint_starts": state.route_constraint_starts,
        "route_prerequisite_identity_masks": (
            state.route_prerequisite_identity_masks
        ),
        "route_prerequisite_kinds": state.route_prerequisite_kinds,
        "route_prerequisite_owners": state.route_prerequisite_owners,
        "route_prerequisite_count": state.route_prerequisite_count,
        "route_cursor": state.route_cursor,
    }


def insert_route(
    state: hsm_types.HSMState,
    *,
    valid: jax.Array,
    record: dict[str, jax.Array],
) -> hsm_types.HSMState:
    """Merge a matching Route or write a complete new record.

    Look for a Route with the same clue group, prescription, and progress.
    Combine identities when memberships match, or memberships when identities
    match. Otherwise use a free slot, reporting overflow when none remains.

    Args:
        state: Batched state with R fixed-capacity Route slots.
        valid: Boolean insertion requests shaped [B].
        record: Complete canonical route_prescriptions.route_record mapping,
            with one value per game and no stored Route axis.

    Returns:
        A new state. Routes with the same progress and other fields may merge
        only when their memberships or identities match exactly. This preserves
        the identity-to-observer relationship. A requested
        allocation without space leaves its Route data unchanged and sets
        sticky capacity_overflow; the caller owns whole-update rollback.
    """
    stored = _route_fields(state)
    matching = state.route_variant_bits != 0
    for name, value in record.items():
        if name not in {"route_variant_bits", "route_identity_mask"}:
            matching &= _equal_field(stored[name], value)
    # Merge only one differing axis; merging both would invent cross-products.
    matching &= (
        (state.route_variant_bits == record["route_variant_bits"][:, None])
        | (
            (record["route_group_id"][:, None] >= 0)
            & (state.route_identity_mask == record["route_identity_mask"][:, None])
        )
    )
    has_match = jnp.any(matching, axis=1)
    merge_slot = jnp.argmax(matching.astype(jnp.int8), axis=1)
    batch = jnp.arange(state.hand_card_ids.shape[0], dtype=jnp.int32)
    merged_identity = (
        state.route_identity_mask[batch, merge_slot]
        | record["route_identity_mask"]
    )
    stored["route_identity_mask"] = _write_slot(
        state.route_identity_mask,
        merge_slot,
        valid & has_match,
        merged_identity,
    )
    stored["route_variant_bits"] = _write_slot(
        state.route_variant_bits, merge_slot, valid & has_match,
        state.route_variant_bits[batch, merge_slot] | record["route_variant_bits"],
    )
    free = state.route_variant_bits == 0
    has_free = jnp.any(free, axis=1)
    slot = jnp.argmax(free.astype(jnp.int8), axis=1)
    requested = valid & (record["route_variant_bits"] != 0) & ~has_match
    written = {
        name: _write_slot(value, slot, requested & has_free, record[name])
        for name, value in stored.items()
    }
    return candidate_storage.update(state,
        **written,
        capacity_overflow=state.capacity_overflow | (requested & ~has_free),
    )


def available_group_id(state: hsm_types.HSMState) -> jax.Array:
    """Choose a reusable ID absent from every live Route.

    Args:
        state: Current bounded Route records for each game.

    Returns:
        One compact ID per game. With all IDs occupied, insertion necessarily runs
        out of Route rows and the ordinary atomic overflow path rejects it.
    """
    # A group needs a live Route, so the existing row bound also bounds IDs.
    candidates = jnp.arange(
        state.route_group_id.shape[1], dtype=state.route_group_id.dtype
    )
    used = jnp.any(
        (state.route_group_id[..., None] == candidates)
        & (state.route_variant_bits[..., None] != 0), axis=1,
    )
    return jnp.where(
        jnp.any(~used, axis=1), jnp.argmax(~used, axis=1), candidates.size
    ).astype(state.route_group_id.dtype)


def clear_route_rows(
    state: hsm_types.HSMState, clear: jax.Array
) -> hsm_types.HSMState:
    """Reset selected Route records to their empty values.

    Create the empty Route arrays for the current game and hand sizes. For every
    Route field, replace the selected records with those empty values and keep
    all other records unchanged.

    Args:
        state: Current batched convention state.
        clear: Boolean [B, R] mask selecting complete Route rows to reclaim.

    Returns:
        A new state with every selected Route field reset as in empty_routes.
        Other state fields, including capacity_overflow, are retained.
    """

    # Create the empty Route arrays for the current game and hand sizes.
    empty = empty_routes(
        state.hand_card_ids.shape[0],
        state.route_variant_bits.shape[1],
        state.hand_card_ids.shape[2],
    )
    cleared = {}
    for name, value in _route_fields(state).items():
        mask = clear.reshape(clear.shape + (1,) * (value.ndim - clear.ndim))
        cleared[name] = jnp.where(mask, empty[name], value)
    return candidate_storage.update(state, **cleared)


def clear_route_membership(
    state: hsm_types.HSMState, clear_bits: jax.Array
) -> hsm_types.HSMState:
    """Remove selected observer memberships from every Route.

    Clear the requested membership bits in each game's Route records. Reset any
    record that no longer belongs to an observer interpretation so its slot can
    be reused.

    Args:
        state: Current batched convention state.
        clear_bits: uint32 [B] bitsets of observer variants to remove from every
            Route in each game.

    Returns:
        A new state with the memberships removed and all zero-membership Route
        rows reset to canonical empty values. Other fields are retained.
    """

    # Clear the requested membership bits in each game's Route records.
    bits = state.route_variant_bits & ~clear_bits[:, None]
    return clear_route_rows(state.replace(route_variant_bits=bits), bits == 0)


def extend_routes(state, extra):
    """Reserve transient rows while a clue replaces shared current records.

    Args:
        state: Persistent route bank before accepted clue insertion.
        extra: Static number of temporary replacement rows.

    Returns:
        Working state with empty route rows appended, without new state fields.
    """
    # Observers release shared rows incrementally, so reserve one incoming group.
    empty = empty_routes(state.hand_card_ids.shape[0], extra, state.hand_card_ids.shape[2])
    return candidate_storage.update(state, **{
        name: jnp.concatenate((values, empty[name]), axis=1)
        for name, values in _route_fields(state).items()
    })


def fit_routes(state, capacity):
    """Return reconciled records to the persistent bank's original width.

    Args:
        state: Working state after replacement and group compaction.
        capacity: Original static persistent route limit.

    Returns:
        Original-width state, flagging overflow if its complete result cannot fit.
    """
    # Pack live records together without changing their relative ordering.
    live = state.route_variant_bits != 0
    order = jnp.argsort(~live, axis=1, stable=True)[:, :capacity]
    fields = {}
    for name, values in _route_fields(state).items():
        indices = order.reshape(order.shape + (1,) * (values.ndim - 2))
        # Sorting supplies valid original indices, so no missing-index fill is needed.
        fields[name] = jnp.take_along_axis(values, indices, axis=1, mode="clip")

    # The selected update restores the original state if any complete result overflows.
    return candidate_storage.update(state,
        **fields,
        capacity_overflow=state.capacity_overflow | (jnp.sum(live, axis=1) > capacity),
    )
