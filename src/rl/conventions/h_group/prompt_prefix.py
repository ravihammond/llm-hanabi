# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain exact successful prefix assignments without storing hidden worlds."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions


def _permutation(index, prefix, identities):
    """Decode one injective assignment of playable colours to prefix positions.

    Args:
        index: Mixed-radix ordinal among permutations of available colours.
        prefix: Original successful prefix positions.
        identities: One playable identity bit per colour, or zero.

    Returns:
        Singleton prefix restrictions and their combined completed identities.
    """
    # Each position chooses among the colours left by earlier prefix positions.
    def assign(position, carry):
        """Choose one unused colour only when this position belongs to the prefix.

        Args:
            position: Original candidate position.
            carry: Remaining ordinal, available colours, restrictions, and union.

        Returns:
            Updated permutation coordinates and assigned prefix identities.
        """
        # Skipped candidates leave both the ordinal and available colours intact.
        remaining, available, restrictions, completed = carry
        radix = jnp.maximum(jnp.sum(available, dtype=jnp.int32), 1)
        chosen = available & (jnp.cumsum(available) == remaining % radix + 1)
        identity = mask_reductions.union(jnp.where(chosen, identities, 0), -1)
        active = prefix[position]
        restrictions = restrictions.at[position].set(jnp.where(
            active, identity, hsm_types.FULL_IDENTITY_MASK
        ))
        return (
            jnp.where(active, remaining // radix, remaining),
            available & ~(chosen & active), restrictions,
            completed | jnp.where(active, identity, jnp.uint32(0)),
        )

    initial = (
        index, identities != 0,
        jnp.full(prefix.shape, hsm_types.FULL_IDENTITY_MASK), jnp.uint32(0),
    )
    _, _, restrictions, completed = jax.lax.fori_loop(
        0, prefix.shape[0], assign, initial
    )
    return restrictions, completed


def retained_prefix(prefix, domains, playable, ordinal):
    """Choose one exact successful prefix and count all compatible alternatives.

    Args:
        prefix: Original candidates that successfully preceded the connector.
        domains: Current retained identities for those original candidate cards.
        playable: Historical next-playable identities, excluding the connector.
        ordinal: Requested compatible prefix assignment in deterministic order.

    Returns:
        Singleton prefix restrictions, completed identities, and alternative count.
    """
    # At most five colours participate. Arithmetic ordinals avoid a world table.
    playable &= mask_reductions.union(jnp.where(prefix, domains, 0), -1)
    identities = playable & (jnp.uint32(31) << (jnp.arange(5, dtype=jnp.uint32) * 5))
    colour_count = jnp.sum(identities != 0, dtype=jnp.int32)
    prefix_count = jnp.sum(prefix, dtype=jnp.int32)
    positions = jnp.arange(5, dtype=jnp.int32)
    count = jnp.prod(jnp.where(
        positions < prefix_count, jnp.maximum(colour_count - positions, 0), 1
    ), dtype=jnp.int32)

    def inspect(index, carry):
        """Keep the requested compatible permutation while counting every choice.

        Args:
            index: Arithmetic permutation ordinal, bounded by 120.
            carry: Selected restrictions, completed identities, and accepted count.

        Returns:
            The selected assignment and updated complete alternative count.
        """
        # Domain-incompatible permutations never consume a public choice ordinal.
        saved, completed, accepted = carry
        restrictions, advanced = _permutation(index, prefix, identities)
        compatible = jnp.all(~prefix | ((domains & restrictions) != 0))
        selected = compatible & (accepted == ordinal)
        return (
            jnp.where(selected, restrictions, saved),
            jnp.where(selected, advanced, completed),
            accepted + compatible.astype(jnp.int32),
        )

    initial = (jnp.zeros(prefix.shape, jnp.uint32), jnp.uint32(0), jnp.int32(0))
    return jax.lax.fori_loop(0, count, inspect, initial)
