# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Choose one complete state for each game in a batch.

Use select_lanes to take each game from one of two matching state trees. The
same choice is applied to every array so a game keeps all of its cards, players,
and convention records together.
"""

from typing import TypeVar

import jax
import jax.numpy as jnp

_State = TypeVar("_State")


def select_lanes(
    choose: jax.Array, selected: _State, otherwise: _State
) -> _State:
    """Choose each game from one of two matching state trees.

    Visit the corresponding arrays in both trees. For each game, take all its
    values from selected when choose is true and from otherwise when it is
    false. Return the combined tree.

    Args:
        choose: Boolean vector with one entry per game.
        selected: State supplying lanes where choose is true.
        otherwise: State supplying remaining lanes with matching leaf shapes.

    Returns:
        A pytree whose leaves consistently select the same complete game lanes.
    """

    # Visit the corresponding arrays in both trees.

    def select(left: jax.Array, right: jax.Array) -> jax.Array:
        """Choose values from one array or the other for each game.

        Extend the game selection flags across the remaining array dimensions.
        Use those flags to take every value for a game from left or from right.

        Args:
            left: Array from the selected tree, shaped [games, ...].
            right: Array from the fallback tree with the same shape and dtype.

        Returns:
            An array of the same shape, choosing each complete game lane
            according to the enclosing choose mask.
        """

        # Extend the game selection flags across the remaining array dimensions.
        mask = choose.reshape((choose.shape[0],) + (1,) * (left.ndim - 1))
        return jnp.where(mask, left, right)

    return jax.tree.map(select, selected, otherwise)
