# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Identify the observer and hand pairs that can contribute to a real action."""

import jax.numpy as jnp


def request(state, authority, actions):
    """Compile the backward slice through the one-way SELF import graph."""
    # SELF and every reader of the moving hand serve public response rules.
    # Only the acting observer can ask extra questions for a discard.
    actor = jnp.argmax(authority.cur_player_idx, -1)
    seats = jnp.arange(5, dtype=jnp.uint32)
    unit = jnp.uint32(1)
    diagonal = jnp.uint32(sum(1 << (6 * i) for i in range(5)))
    column = jnp.uint32(sum(1 << (5 * i) for i in range(5)))
    readers = diagonal | (column << actor.astype(jnp.uint32))
    alternative = (actions < 4) & state.early_game[jnp.arange(actions.size), actor]
    row = jnp.uint32(31) << (actor * 5).astype(jnp.uint32)
    readers |= jnp.where(alternative, row, jnp.uint32(0))
    # A real clue can write independent evidence for each observer and owner.
    readers = jnp.where(actions >= 8, jnp.uint32((1 << 25) - 1), readers)
    address = unit << (seats[:, None] * 5 + seats[None, :])
    return (readers[:, None, None] & address) != 0
