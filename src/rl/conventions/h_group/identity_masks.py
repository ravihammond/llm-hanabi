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
