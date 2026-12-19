# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Match legal clue questions to free positions with one joint prefix sum."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import pallas_backend


def _rank(sizes, reserved, starts, limits, slots, filled):
    """Rank spare destinations and questions together in two 16-bit counters."""
    # The number of free rows and the total question allowance are each
    # at most 1,024. The lower counter cannot carry into the higher one.
    size = sizes.shape[0]
    games = jnp.arange(size)
    count = sizes[games]
    demand = jnp.sum((count > 0).astype(jnp.int32))
    count = jnp.minimum(count, size // jnp.maximum(demand, 1))
    free = ~reserved[games]
    packed = free.astype(jnp.int32) + (count << 16)
    ends = jax.lax.cumsum(packed, axis=0)
    total = jnp.sum(packed)
    rank = ends & 65535
    first = (ends >> 16) - count
    starts[games] = first
    limits[games] = jnp.minimum(first + count, total & 65535)

    # Unavailable slots go to the back in reverse order. This is a full
    # permutation, including an entirely full or entirely empty batch.
    key = jnp.where(free, rank - 1, size - 1 - games + rank)
    slots[key] = games
    filled[games] = free & (rank <= (total >> 16))


def _scatter(mask, starts, limits, slots, visited, assignment):
    """Write a question straight to its final unclaimed batch position."""
    # Consecutive questions from this game occupy consecutive spare ranks.
    game = pl.program_id(0)
    columns = jnp.arange(pl.next_power_of_2(mask.shape[1]))
    valid = columns < mask.shape[1]
    possible = pl.load(mask, (game, columns), mask=valid, other=False)
    rank = starts[game] + jax.lax.cumsum(possible.astype(jnp.int32), axis=0) - 1
    used = possible & (rank < limits[game])
    pl.store(visited, (game, columns), used, mask=valid)
    row = pl.load(slots, (rank,), mask=used, other=0)
    # Give every masked lane its own unreachable address in interpretation.
    index = jnp.where(used, row, slots.shape[0] + columns)
    pl.store(assignment, (index,), (game << 6) + columns, mask=used)


def schedule(pending, reserved):
    """Assign pending questions to spare positions in the current batch.

    Args:
        pending: Boolean mask of alternative clue questions per game.
        reserved: Rows already occupied by a real selected clue.

    Returns:
        The source games, question codes and occupied spare rows, paired
        with a mask of the questions answered in this wave.
    """
    # Only the selected destinations read assignment. All other positions
    # keep the original game, with an inactive placeholder question.
    size = pending.shape[0]
    row = jax.ShapeDtypeStruct((size,), jnp.int32)
    flags = jax.ShapeDtypeStruct((size,), jnp.bool_)
    mask = jax.ShapeDtypeStruct(pending.shape, jnp.bool_)
    allocate = pallas_backend.call(_rank, out_shape=(row, row, row, flags),
                                   grid=(1,), name="hsm_rank_both")
    scatter = pallas_backend.call(_scatter, out_shape=(mask, row), grid=(size,),
                                  name="hsm_pair_questions", compiler_params={
                                      "triton": {"num_warps": 1, "num_stages": 1}})
    starts, ends, slots, used = allocate(pending.sum(-1, dtype=jnp.int32), reserved)
    visited, packed = scatter(pending, starts, ends, slots)
    games = jnp.where(used, packed >> 6, jnp.arange(size))
    code = jnp.where(used, packed & 63, 0)
    return (games, code, used), visited
