# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compile distinct identity or color counters into the shared occurrence frontier."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions

_COLOR_COUNT = 1 << 31
_COLOR_MASKS = tuple(31 << (5 * color) for color in range(5))


def color_mask(identity_mask):
    """Mark an identity mask as counting distinct colors instead of identities.

    Args:
        identity_mask: Packed identities whose occurrences contribute to the count.

    Returns:
        Uint32 descriptor mask with an explicit color-count marker in bit 31.
    """
    # Preserve unsupported input bits so normalization can reject malformed masks.
    return jnp.asarray(identity_mask, jnp.uint32) | jnp.uint32(_COLOR_COUNT)


def _count_values(identities, colors):
    """Count selected identities or their distinct colors on matching axes.

    Args:
        identities: Packed low-twenty-five identity bits.
        colors: Whether each coordinate counts colors instead of identities.

    Returns:
        Int32 cardinalities with the broadcast input shape.
    """
    # Color masks partition the identity set, including different ranks of one color.
    color_count = jnp.sum((identities[..., None] & jnp.asarray(_COLOR_MASKS, jnp.uint32)) != 0, -1)
    return jnp.where(colors, color_count, jax.lax.population_count(identities)).astype(jnp.int32)


class Counters(NamedTuple):
    """Describe four conjunctive distinct identity or color upper bounds.

    Attributes:
        positions: Packed observer-card subsets, with a final axis of four.
        identities: Counted identity masks, optionally marked with color_mask.
        budgets: Nonnegative limits; unused coordinates contain three zeros.
    """

    positions: jax.Array
    identities: jax.Array
    budgets: jax.Array


class Context(NamedTuple):
    """Keep bounded counter transitions in one shared byte buffer.

    Attributes:
        table: Flattened increments, successors, last-card cofactors, color resets,
            carriers, remaining counts, and flags.
    """

    table: jax.Array

    @property
    def supported(self):
        """Return whether the original descriptor satisfies the exact bounds."""
        # The validity byte follows every geometry-dependent table segment.
        return (self.table[-1] & jnp.uint8(1)) != 0

    @property
    def has_colors(self):
        """Return whether a retained factor requires resets between colors."""
        # Unsupported descriptors remain separate from the color-mode flag.
        return (self.table[-1] & jnp.uint8(2)) != 0


def _offsets(width):
    """Locate packed tables using the static observer-hand geometry.

    Args:
        width: Observer position count, including absent padding positions.

    Returns:
        Offsets for successors, cofactors, resets, carriers, and remaining counts.
    """
    # Only Python integers describe the layout; no sliced arrays enter loop carry.
    successors = 25 * (1 << width)
    last = successors + 16 * 16
    reset = last + 16 * width
    carrier = reset + 16
    return successors, last, reset, carrier, carrier + (1 << width)


def matching_allowed(counters, matching, valid):
    """Check the complete counter predicate on a proposed saved witness.

    Args:
        counters: Descriptor with broadcastable leading axes and four factors.
        matching: Identity indices with a final frame-card axis.
        valid: Occupied positions on the matching coordinates.

    Returns:
        Boolean predicate on the broadcast leading frame coordinates.
    """
    # Unioning identities counts repeated copies once without enumerating hands.
    bits = jnp.uint32(1) << jnp.arange(matching.shape[-1], dtype=jnp.uint32)
    inside = (counters.positions[..., :, None] & bits) != 0
    identities = jnp.uint32(1) << jnp.clip(matching, 0, 24).astype(jnp.uint32)
    found = mask_reductions.union(jnp.where(
        inside & valid[..., None, :] & (matching[..., None, :] >= 0),
        identities[..., None, :], jnp.uint32(0),
    ), -1)
    counts = _count_values(found & counters.identities, (counters.identities & jnp.uint32(_COLOR_COUNT)) != 0)
    return jnp.all(counts <= counters.budgets, -1) & jnp.all(
        ~valid | ((matching >= 0) & (matching < 25)), -1
    )


def normalize(counters, valid):
    """Separate unary prohibitions and remove redundant counter coordinates.

    Args:
        counters: Scalar descriptor whose three arrays each have shape [4].
        valid: Occupied observer-card flags, with at most five positions.

    Returns:
        Normalized descriptor, incident flags, unary forbidden subsets by identity,
        and whether every requested factor fits the supported representation.

    Raises:
        ValueError: Descriptor arrays do not have exactly four coordinates.
    """
    if any(value.shape != (4,) for value in counters):
        raise ValueError("Occurrence counters require three arrays of shape [4].")
    slots = jnp.uint32(1) << jnp.arange(valid.size, dtype=jnp.uint32)
    occupied = mask_reductions.union(jnp.where(valid, slots, jnp.uint32(0)))
    positions = counters.positions.astype(jnp.uint32) & occupied
    identities = counters.identities.astype(jnp.uint32)
    budgets = counters.budgets.astype(jnp.int32)
    supported = jnp.all(budgets >= 0)
    supported &= jnp.all((counters.positions & ~jnp.uint32((1 << valid.size) - 1)) == 0)
    supported &= jnp.all((identities & ~(hsm_types.FULL_IDENTITY_MASK | jnp.uint32(_COLOR_COUNT))) == 0)
    # A zero budget is identity-local, so it needs no mixed-radix coordinate.
    forbidden = mask_reductions.union(jnp.where(
        (budgets[None] == 0) & ((hsm_types.IDENTITY_BITS[:, None] & identities) != 0),
        positions[None], jnp.uint32(0),
    ), -1)
    colors = (identities & jnp.uint32(_COLOR_COUNT)) != 0
    maximum = jnp.minimum(jax.lax.population_count(positions).astype(jnp.int32), _count_values(
        identities & hsm_types.FULL_IDENTITY_MASK, colors,
    ))
    retained = (budgets > 0) & (budgets < maximum)
    normalized = Counters(*(jnp.where(retained, value, 0) for value in (positions, identities, budgets)))
    supported &= jnp.prod(normalized.budgets * jnp.where(colors, 2, 1) + 1) <= 16
    incident = (mask_reductions.union(normalized.positions) & slots) != 0
    return normalized, incident, forbidden, supported


def _next_counters(counters):
    """Build the complete bounded mixed-radix increment table.

    Args:
        counters: Four normalized identity or color counter coordinates.

    Returns:
        Uint8 successors by code and increment pattern, and resets by code.
    """
    # Reject before encoding so a carry cannot silently enter another digit.
    colors = (counters.identities & jnp.uint32(_COLOR_COUNT)) != 0
    radices = counters.budgets * jnp.where(colors, 2, 1) + 1
    strides = jnp.concatenate((jnp.ones((1,), jnp.int32), jnp.cumprod(radices)[:-1]))
    codes = jnp.arange(16, dtype=jnp.int32)
    digits = (codes[:, None] // strides) % radices
    patterns = (codes[:, None] & (1 << jnp.arange(4))) != 0
    # A color digit encodes 2*count-seen. A hit changes only an even digit;
    # clearing seen adds one to an odd digit without changing the count.
    increment = ~colors | ((digits & 1) == 0)
    updated = digits[:, None, :] + (patterns[None] & increment[:, None, :])
    encoded = jnp.sum(updated * strides, -1)
    fits = jnp.all(updated < radices, -1) & (codes[:, None] < jnp.prod(radices))
    reset = jnp.sum((digits + jnp.where(colors, digits & 1, 0)) * strides, -1)
    reset = jnp.where(codes < jnp.prod(radices), reset, 0).astype(jnp.uint8)
    return jnp.where(fits & (encoded < 16), encoded, 16).astype(jnp.uint8), reset


def prepare(counters, values, incident, supported):
    """Compile identity increments and exact one-card continuation cofactors.

    Args:
        counters: Four normalized counter factors.
        values: Existing local identity coordinates, shaped [H, 5].
        incident: Valid observer cards used by counters or NAND constraints.
        supported: Descriptor validity established during normalization.

    Returns:
        Small tables consumed by the shared forward and reverse transition.
    """
    width = incident.size
    subsets = jnp.arange(1 << width, dtype=jnp.uint32)
    slots = jnp.uint32(1) << jnp.arange(width, dtype=jnp.uint32)
    patterns = jnp.uint8(1) << jnp.arange(4, dtype=jnp.uint8)
    increments = mask_reductions.union(jnp.where(
        ((hsm_types.IDENTITY_BITS[:, None, None] & counters.identities) != 0)
        & ((subsets[None, :, None] & counters.positions) != 0), patterns, jnp.uint8(0),
    ), -1).astype(jnp.uint8)
    next_counter, reset = _next_counters(counters)
    # This table excludes missing coordinates; the transition separately removes
    # processed identities and intersects the existing NAND forbidden mask.
    indexes = jnp.minimum(jax.lax.population_count(values - jnp.uint32(1)), 24)
    additions = increments[indexes, slots[:, None]]
    accepted = next_counter[jnp.arange(16)[:, None, None], additions[None]] < 16
    last_allowed = mask_reductions.union(jnp.where(
        accepted & (values[None] != 0),
        jnp.uint8(1) << jnp.arange(5, dtype=jnp.uint8), jnp.uint8(0),
    ), -1).astype(jnp.uint8)
    used = (subsets[:, None] & slots) != 0
    carrier = ((5 * jnp.argmax(used, axis=-1)).astype(jnp.uint8)
               if width else jnp.zeros_like(subsets, jnp.uint8))
    remaining = jnp.sum(incident & ~used, axis=-1).astype(jnp.uint8)
    flags = jnp.asarray(supported, jnp.uint8)
    flags |= jnp.any((counters.identities & jnp.uint32(_COLOR_COUNT)) != 0).astype(jnp.uint8) << 1
    # Future-color cofactors reuse this table at the reset code, avoiding a copy.
    return Context(jnp.concatenate(tuple(value.reshape(-1) for value in (
        increments, next_counter, last_allowed, reset, carrier, remaining, flags,
    ))))


def advance(keys, used, selected, identity, context, width):
    """Advance active counters without reapplying an absorbed unary cofactor.

    Args:
        keys: Original packed frontier keys, with inactive sources already masked.
        used: Safe source observer subsets.
        selected: Added observer occurrences.
        identity: Current identity index.
        context: Prepared counter tables.
        width: Static observer position count.

    Returns:
        New counter codes, transition validity, and source counter-mode flags.
    """
    # An empty history has q=0; after unary conversion its old field is no counter.
    successors, _, reset, carrier, remaining = _offsets(width)
    used = used.astype(jnp.int32)
    active = context.table[remaining + used] > 1
    code = (keys >> context.table[carrier + used].astype(jnp.uint32)) & jnp.uint32(15)
    code = jnp.where(active & (used != 0), code, jnp.uint32(0))
    increment = context.table[identity * (1 << width) + selected.astype(jnp.int32)]
    updated = context.table[successors + 16 * code.astype(jnp.int32) + increment.astype(jnp.int32)]
    permitted = ~active | (updated < 16)
    # Empty rank-five edges still reset signatures and use ordinary deduplication.
    cleared = context.table[reset + jnp.minimum(updated, 15).astype(jnp.int32)]
    updated = jnp.where(identity % 5 == 4, cleared, updated)
    return jnp.where(active, updated, 0), permitted, active


def normalize_fields(fields, targets, remaining, after_color, codes, active, incident, context):
    """Absorb the last incident card's predicate or retain the counter signature.

    Args:
        fields: Updated NAND forbidden fields with assigned fields cleared.
        targets: Destination occupied observer subsets.
        remaining: Packed local values strictly after the current identity.
        after_color: Packed local values belonging to later colors.
        codes: Updated mixed-radix counter values, possibly dead sixteen.
        active: Whether each source still carried counters.
        incident: Valid observer cards constrained by either operator.
        context: Prepared counter context.

    Returns:
        Ordinary forbidden fields, with unary cofactors included but no metadata.
    """
    # Source mode controls absorption. Already-unary keys must not restart q=0.
    if not incident.size:
        return fields
    _, cofactor, reset, _, pending_count = _offsets(incident.size)
    slots = jnp.uint32(1) << jnp.arange(incident.size, dtype=jnp.uint32)
    pending = incident & ((targets[..., None] & slots) == 0)
    last = jnp.argmax(pending, axis=-1)
    codes = jnp.minimum(codes, 15).astype(jnp.int32)
    index = codes * incident.size + last
    # Clearing color presence before the hypothetical hit gives the exact future
    # cofactor, including unchanged identity-counter digits in mixed descriptors.
    cleared = context.table[reset + codes].astype(jnp.int32)
    future_index = cleared * incident.size + last
    same_color = ((remaining & ~after_color) >> (last.astype(jnp.uint32) * 5)) & jnp.uint32(31)
    allowed = ((context.table[cofactor + index].astype(jnp.uint32) & same_color)
               | (context.table[cofactor + future_index].astype(jnp.uint32) & ~same_color))
    excluded = (jnp.uint32(31) & ~allowed) << (last.astype(jnp.uint32) * 5)
    absorb = active & (context.table[pending_count + targets.astype(jnp.int32)] == 1)
    return fields | jnp.where(absorb, excluded & remaining, jnp.uint32(0))


def pack_fields(fields, targets, codes, context, width):
    """Store counter metadata only while multiple incident cards remain.

    Args:
        fields: Canonical NAND or unary-cofactor fields.
        targets: Destination observer subsets.
        codes: New counter codes, with invalid transitions discarded by the caller.
        context: Prepared counter tables.
        width: Static observer position count.

    Returns:
        Low twenty-five key bits including metadata in a vacated assigned field.
    """
    # Destination carriers may differ from source carriers when a lower slot joins.
    _, _, _, carrier, remaining = _offsets(width)
    targets = targets.astype(jnp.int32)
    retain = (context.table[remaining + targets] > 1) & (targets != 0)
    metadata = jnp.minimum(codes, 15).astype(jnp.uint32) << context.table[carrier + targets].astype(jnp.uint32)
    return fields | jnp.where(retain, metadata, jnp.uint32(0))
