# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Represent possible card identities and the identities a clue touches.

Give each of the 25 color-and-rank combinations one bit in an integer. Use these
same positions to pack identity flags or to list every identity touched by a
color or rank clue.
"""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions


def playable_mask(fireworks: jax.Array) -> jax.Array:
    """Identify the next playable cards on each public stack.

    Args:
        fireworks: Completed ranks per color, shaped [..., 5].

    Returns:
        Packed playable identities for each leading array position.
    """
    # Each stack accepts exactly the rank above its completed cards.
    return pack_membership(playable_membership(fireworks))


def played_mask(fireworks: jax.Array) -> jax.Array:
    """Identify the cards already completed on the public stacks.

    Args:
        fireworks: Completed ranks per color, shaped [..., 5].

    Returns:
        Packed played identities for each leading array position.
    """
    # Every rank below a stack's next playable card has already been played.
    return pack_membership(played_membership(fireworks))


def playable_membership(fireworks: jax.Array) -> jax.Array:
    """Identify playable cards without packing Boolean consumers' results.

    Args:
        fireworks: Completed ranks per color, shaped [..., 5].

    Returns:
        Boolean membership with a final axis of 25 identities.
    """
    # Both packed and Boolean consumers use the same next-rank comparison.
    return fireworks[..., hsm_types.IDENTITY_COLORS] == hsm_types.IDENTITY_RANKS


def played_membership(fireworks: jax.Array) -> jax.Array:
    """Identify completed cards without packing Boolean consumers' results.

    Args:
        fireworks: Completed ranks per color, shaped [..., 5].

    Returns:
        Boolean membership with a final axis of 25 identities.
    """
    # Every rank below the next accepted rank is already on its stack.
    return fireworks[..., hsm_types.IDENTITY_COLORS] > hsm_types.IDENTITY_RANKS


def pack_membership(membership: jax.Array) -> jax.Array:
    """Put the 25 identity flags into one integer.

    Choose the bit for each identity whose flag is true and combine the chosen
    bits. Keep the earlier array dimensions so every input card or query gets
    its own integer.

    Args:
        membership: Boolean membership with arbitrary leading batch axes.

    Returns:
        Packed masks with the final identity axis removed.
    """
    # Pack each membership row through the shared associative union.
    return mask_reductions.union(
        jnp.where(membership, hsm_types.IDENTITY_BITS, jnp.uint32(0)), axis=-1
    )


def unpack_membership(masks: jax.Array) -> jax.Array:
    """Restore the 25 identity flags from packed masks.

    Args:
        masks: Packed identity sets with arbitrary leading dimensions.

    Returns:
        Boolean membership with one final identity dimension.
    """
    # Each bit recovers exactly the flag supplied to pack_membership.
    return (masks[..., None] & hsm_types.IDENTITY_BITS) != 0


def clue_membership(is_color: jax.Array, value: jax.Array) -> jax.Array:
    """Find the card identities touched by a color or rank clue.

    Compare every identity's color or rank with the clue value. Use the color
    comparison for a color clue and the rank comparison for a rank clue,
    returning one flag for each identity.

    Args:
        is_color: Boolean clue-kind array with arbitrary leading batch axes.
        value: Corresponding zero-based color or rank values.

    Returns:
        Boolean membership with one final axis of 25 identities.
    """

    # Compare every identity's color or rank with the clue value.
    return jnp.where(
        is_color[..., None],
        hsm_types.IDENTITY_COLORS == value[..., None],
        hsm_types.IDENTITY_RANKS == value[..., None],
    )
