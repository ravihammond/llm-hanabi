# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read packed original windows against a single shared physical board."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, provenance


class Windows(NamedTuple):
    """Keep four current positions and the response flags in one word per stage.

    Attributes:
        words: Four five-bit positions followed by all eight policy flags.
        wait_masks: Independent Prompt predecessors in original attempt order.
        wait_sources: The reader's eligible original outside supplier word.
    """

    words: jax.Array
    wait_masks: jax.Array | None
    wait_sources: jax.Array | None

    @property
    def positions(self):
        """Read only the current positions needed by this numerical reader."""
        # Twenty current cards fit in a five-bit physical position.
        shifts = jnp.arange(4, dtype=jnp.uint32) * 5
        return ((self.words[..., None] >> shifts) & 31).astype(jnp.int8)

    @property
    def flags(self):
        """Read present originals and responses without opening their positions."""
        # Position-independent readers need only these eight bits.
        return (self.words >> 20).astype(jnp.uint8)


def board(lookup, revealed):
    """Join public identity and position lookups by original card.

    Args:
        lookup: Current hand position plus one for every stable ID.
        revealed: Revealed identity index by original ID, or minus one.

    Returns:
        A five-bit position and five-bit identity, indexed by stable ID plus one.
    """
    # Missing candidates borrow card zero's position but never supply a fact.
    # The extra row keeps the original position even for such masked reads.
    current = lookup.astype(jnp.uint32)
    public = (revealed + 1).astype(jnp.uint32)
    entries = current | (public << 5)
    return jnp.concatenate((entries[:1], entries))


def _readers(low, high, named):
    """Reduce full readers and named suppliers without expanding a candidate axis."""
    # Disabled positions contribute nothing even when an original is retained.
    readers = jnp.stack((low, high), -1)
    suppliers = jnp.where(named[..., None], readers, 0)
    return provenance.union(readers, (0, 1)), provenance.union(suppliers, (0, 1))


def prepare(routes, focus, public):
    """Observe all enabled originals using the packed public position table.

    Args:
        routes: Original packed five-player lanes and immutable candidate words.
        focus: Stable focus ID of this original group, or minus one.
        public: Current position and revealed identity labels by stable ID.

    Returns:
        Encoded windows, full reader words, and named supplier words.
    """
    # A stable ID and each public answer share the same one-based numbering.
    # Preserve the fifth original in provenance, corrections and fallback even
    # when only four positions are usable in a standard five-player hand.
    if routes.frame is not None:
        return _packed(routes, focus)
    enabled = routes.candidate_enabled
    answer = (routes.stages >> 19) & 63
    required = routes.stages & 31
    original_focus = (focus + 1).astype(jnp.uint32)
    words = low = high = jnp.zeros_like(routes.stages)
    answered = fallback = matching = jnp.zeros_like(routes.done)
    for slot in range(hsm_types.MAX_CANDIDATES):
        card = (routes.originals >> (6 * slot)) & 63
        member = (card != 0) & ((enabled & (1 << slot)) != 0)
        entry = public[card]
        position = entry & 31
        revealed = ((entry >> 5) == required) & (required > 0)
        if slot < 4:
            words |= (jnp.maximum(position, 1) - 1) << (5 * slot)
            words |= (member & (position > 0)).astype(jnp.uint32) << (20 + slot)

        # A retired matching reveal can discharge a premise but cannot
        # manufacture an original answer. Keep both decisions until the end.
        answered |= member & (card == answer)
        fallback |= member & (card == original_focus)
        matching |= member & revealed
        bit = jnp.uint32(1) << ((card - 1) & 31)
        low |= jnp.where(member & (card <= 32), bit, 0)
        high |= jnp.where(member & (card > 32), bit, 0)

    withdrawn = routes.supplier_withdrawn & (answer != 0)
    released = answered | withdrawn | (routes.stage_retired & matching)
    fallback &= (routes.stage_roles == 3) & routes.conditional
    words |= (routes.done & answered).astype(jnp.uint32) << 25
    words |= (routes.done & released).astype(jnp.uint32) << 26
    words |= fallback.astype(jnp.uint32) << 27
    return words, *_readers(low, high, routes.stage_roles != 0)


# Six-bit original card fields leave one comparison bit in each position field.
_ONES = 0x1041041
_LOW = _ONES * 31


def occupied(words):
    """Retain bit zero of each six-bit field exactly when the field is nonzero."""
    # Adding 31 to the low part sets the sixth bit on every nonzero low part.
    # The sixth original bit also covers card labels 32 through 50.
    high = ((words & _LOW) + _LOW) | words
    return (high >> 5) & _ONES


def enabled_fields(enabled):
    """Place each candidate flag in the low bit of its six-bit position."""
    # Copy the five-bit mask into disjoint blocks, then take the diagonal.
    return (enabled * 0x108421) & _ONES


def matches(cards, label):
    """Mark the original fields equal to one six-bit card label."""
    # Copy a single one-based label across all five original positions.
    return ~occupied(cards ^ (label * _ONES)) & _ONES


def _packed(routes, focus):
    """Use independent six-bit arithmetic on all original candidates at once."""
    # Original slots stay in place when their membership is disabled.
    cards = routes.originals
    allowed = (routes.stages >> 7) & 31
    enabled = enabled_fields(allowed) & occupied(cards)
    answer = (routes.stages >> 19) & 63
    target = (focus + 1).astype(jnp.uint32)
    answered = (enabled & matches(cards, answer)) != 0
    fallback = (enabled & matches(cards, target)) != 0
    matching = (enabled & ~occupied(routes.frame ^ _LOW)) != 0

    # Mask absent slots and matching reveal markers before dropping the guard
    # bits. Preserve even disabled positions for the unfiltered original view.
    alive = occupied(routes.frame) & occupied(routes.frame ^ _LOW)
    positions = (routes.frame & (alive * 31)) - alive
    words = positions & 31
    words |= (positions >> 1) & (31 << 5)
    words |= (positions >> 2) & (31 << 10)
    words |= (positions >> 3) & (31 << 15)
    present = (((enabled & alive) * 0x8421) >> 15) & 15
    words |= present << 20

    # All five originals still contribute their immutable Stable Card IDs.
    low = high = jnp.zeros_like(cards)
    for shift in (0, 6, 12, 18, 24):
        card = ((cards >> shift) & 63) - 1
        bit = ((enabled >> shift) & 1) << (card & 31)
        low |= jnp.where(card < 32, bit, 0)
        high |= jnp.where(card < 32, 0, bit)

    withdrawn = routes.supplier_withdrawn & (answer != 0)
    released = answered | withdrawn | (routes.stage_retired & matching)
    fallback &= (routes.stage_roles == 3) & routes.conditional
    words |= (routes.done & answered).astype(jnp.uint32) << 25
    words |= (routes.done & released).astype(jnp.uint32) << 26
    words |= fallback.astype(jnp.uint32) << 27
    return words, *_readers(low, high, routes.stage_roles != 0)
