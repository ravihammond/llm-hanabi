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
    enabled = routes.candidate_enabled
    answer = (routes.stages >> 19) & 63
    required = routes.stages & 31
    original_focus = (focus + 1).astype(jnp.uint32)
    words = low = high = jnp.zeros_like(routes.stages)
    answered = fallback = matching = jnp.zeros_like(routes.done)
    for slot in range(hsm_types.MAX_CANDIDATES):
        card = (routes.originals >> (6 * slot)) & 63
        member = (card != 0) & ((enabled & (1 << slot)) != 0)
        if routes.frame is None:
            entry = public[card]
            position = entry & 31
            revealed = ((entry >> 5) == required) & (required > 0)
        else:
            # One immutable window supplies the original position and any
            # matching reveal without rebuilding a stable ID lookup table.
            stored = (routes.frame >> (6 * slot)) & 31
            revealed = stored == 31
            position = jnp.where(revealed, 0, stored)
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
