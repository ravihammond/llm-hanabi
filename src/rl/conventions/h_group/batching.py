# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Evaluate and select complete independent games in a batch.

Use select_lanes to take each game from one of two matching state trees. The
same choice is applied to every array so a game keeps all of its cards, players,
and convention records together.
"""

from collections.abc import Callable
from typing import TypeVar

import jax
import jax.numpy as jnp

_State = TypeVar("_State")
_GAME_AXIS = "h_group_games"


def map_games(operation: Callable[..., _State], *batched_args: object) -> _State:
    """Apply one game operation through the same parallel map at every size.

    Args:
        operation: Operation accepting and returning pytrees whose array leaves
            have a leading game axis. Static configuration belongs in its closure.
        *batched_args: Argument pytrees with the same leading game count on every
            array leaf; optional None fields and static pytree metadata are kept.

    Returns:
        The operation's result with every array on its original leading game axis.
    """
    def one_game(*args):
        """Restore the singleton axis expected by the shared game operation.

        Args:
            *args: Argument pytrees with the mapped game axis removed.

        Returns:
            One game's result with its temporary singleton axis removed.
        """
        # Each lane reuses the same inference with its complete local game state.
        inputs = jax.tree.map(lambda value: value[None], args)
        result = operation(*inputs)
        return jax.tree.map(lambda value: value[0], result)

    # One JAX map covers the full game axis, with no per-game host scheduling.
    return jax.vmap(one_game, axis_name=_GAME_AXIS)(*batched_args)


def any_game(condition: jax.Array) -> jax.Array:
    """Share a scheduling decision without sharing semantic game results.

    Args:
        condition: Scalar request for work in the current independent game.

    Returns:
        Whether any game in the enclosing map requests work. A numerical caller
        outside that map retains its own scalar condition.
    """
    # Reducing the named game axis leaves one branch condition for the parallel
    # calculation. An unmapped predicate remains a real conditional under vmap.
    try:
        return jax.lax.psum(jnp.asarray(condition, jnp.int32), _GAME_AXIS) > 0
    except NameError:
        # Public numerical operations also have genuine standalone callers.
        return condition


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


def local_loop_carry(carry: _State, enabled: jax.Array) -> _State:
    """Declare scratch as belonging to its game before tracing a dynamic loop.

    Args:
        carry: Initial loop values, including constant empty result arrays.
        enabled: This game's loop condition or enabled local question flags.

    Returns:
        Exactly the same values, with the condition's mapped game axis explicit.
    """
    # A dynamic per-game loop eventually maps all its carried values. Declaring
    # that up front avoids repeatedly transforming a large nested body as JAX
    # discovers new mapped fields. Equal select arms disappear during compilation;
    # unlike adding zero, this also preserves NaNs and every integer bit exactly.
    predicate = jnp.any(enabled)
    return jax.tree.map(lambda value: jax.lax.select(predicate, value, value), carry)
