# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Store each original candidate count and current index in one lossless byte."""

import jax.numpy as jnp


def pack(counts, indices):
    """Pack independent three-bit candidate bounds without changing their shape.

    Args:
        counts: Original candidate counts, each from zero through five.
        indices: Current candidate indices, each from zero through five.

    Returns:
        Uint8 bounds retaining counts in bits zero to two and indices in three
        to five. No candidate or interpretation is removed.
    """
    # Both the five-card hand and its exhausted cursor fit exactly in three bits.
    return counts.astype(jnp.uint8) | (indices.astype(jnp.uint8) << jnp.uint8(3))


def counts(bounds):
    """Decode the original candidate counts from a compact stage bank.

    Args:
        bounds: Packed uint8 candidate bounds on arbitrary stage axes.

    Returns:
        Int8 counts with the same shape as the stored bounds.
    """
    # Reading a count never changes the independent current candidate index.
    return (bounds & jnp.uint8(7)).astype(jnp.int8)


def indices(bounds):
    """Decode current candidate indices from a compact stage bank.

    Args:
        bounds: Packed uint8 candidate bounds on arbitrary stage axes.

    Returns:
        Int8 indices with the same shape as the stored bounds.
    """
    # Original frozen starts remain separate; this field records live progress.
    return ((bounds >> jnp.uint8(3)) & jnp.uint8(7)).astype(jnp.int8)


def pack_fields(fields):
    """Convert complete logical candidate fields to their stored representation.

    Args:
        fields: Field mapping containing both logical candidate bound arrays.

    Returns:
        A copied mapping with one packed field replacing the two logical fields.
        Unrelated fields and the caller's original mapping remain unchanged.
    """
    # Temporary complete Route records can stay readable until state is written.
    result = dict(fields)
    result["route_candidate_bounds"] = pack(
        result.pop("route_candidate_counts"), result.pop("route_candidate_indices")
    )
    return result


def update(state, **changes):
    """Write logical candidate changes through the explicit storage boundary.

    Args:
        state: Original HSM state with compact candidate bounds.
        **changes: Ordinary replacement fields, optionally containing logical
            counts, indices, or both. Unspecified bounds retain their old value.

    Returns:
        A replaced state containing only the packed persistent representation.
    """
    # Partial updates preserve the other bound; complete Route writes pack once.
    if "route_candidate_counts" in changes or "route_candidate_indices" in changes:
        changes.setdefault("route_candidate_counts", state.route_candidate_counts)
        changes.setdefault("route_candidate_indices", state.route_candidate_indices)
        changes = pack_fields(changes)
    return state.replace(**changes)
