# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Repair feasible matching rows in bounded batches without losing capacity."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

# Bound matcher scratch independently of the number of retained observer rows.
_REPAIR_BATCH_SIZE = 8


def _active_row_indices(feasible: jax.Array) -> jax.Array:
    """Pack feasible frame indices in original order with trailing sentinels.

    Args:
        feasible: One-dimensional Boolean flags for the original matching frames.

    Returns:
        Int32 indices with the input length; unused entries equal that length.
    """
    # Every live row receives a unique consecutive slot in its original order.
    frames = feasible.size
    positions = jnp.cumsum(feasible, dtype=jnp.int32) - 1
    slots = jnp.where(feasible, positions, frames)
    indices = jnp.full((frames,), frames, dtype=jnp.int32)

    # Inactive rows write only to the dropped sentinel, leaving padding intact.
    return indices.at[slots].set(jnp.arange(frames, dtype=jnp.int32), mode="drop")


def map_active_rows(calculate, active, baseline):
    """Replace only enabled rows while preserving every other baseline result.

    Args:
        calculate: Callable returning one result tree for an original row index.
        active: One-dimensional Boolean flags identifying rows needing work.
        baseline: Complete result tree with the original row axis on every leaf.

    Returns:
        The baseline with each active row replaced by its exact calculated result.
    """
    # Empty inputs have no row to trace; ordinary inputs keep their full baseline.
    if active.size == 0:
        return baseline
    indices = _active_row_indices(active)
    count = jnp.count_nonzero(active)

    def visit(index, result):
        """Calculate the next enabled original row and restore its result.

        Args:
            index: Position in the stable list of active rows.
            result: Baseline with earlier enabled rows already replaced.

        Returns:
            Result tree with this row updated and all other rows unchanged.
        """
        # Packing indices leaves the retained constraint bank shared and scalar.
        row = indices[index]
        return jax.tree.map(
            lambda current, value: current.at[row].set(value), result, calculate(row)
        )

    return jax.lax.fori_loop(0, count, visit, baseline)


def _repair_batch(
    batch, result, *, repair, problems, feasible, matching, indices, width
):
    """Gather one bounded group and return its results to their original rows.

    Args:
        batch: Current batch number in the feasible-row schedule.
        result: Full-shaped results accumulated from earlier batches.
        repair: Existing full-frame repair callable.
        problems: Matching constraints with a leading frame axis.
        feasible: Previous frame feasibility flags [F].
        matching: Previous card assignments [F, N].
        indices: Feasible row IDs followed by out-of-range padding IDs.
        width: Static maximum number of rows repaired together.

    Returns:
        Full-shaped results with this batch restored and padding discarded.
    """
    # Clip reads only; padded writes must never replace the last real row.
    frames = feasible.shape[0]
    offsets = batch * width + jnp.arange(width, dtype=jnp.int32)
    row_ids = jnp.take(indices, offsets, mode="fill", fill_value=frames)
    read_ids = jnp.minimum(row_ids, frames - 1)
    batch_problems, batch_feasible, batch_matching = jax.tree.map(
        lambda value: value[read_ids], (problems, feasible, matching)
    )
    repaired = repair(
        batch_problems, batch_feasible & (row_ids < frames), batch_matching
    )

    # Only original feasible rows can gain support; all other rows stay failed.
    return jax.tree.map(
        lambda current, value: current.at[row_ids].set(value, mode="drop"),
        result,
        repaired,
    )


def repair_frames(repair, problems, feasible, matching, failed):
    """Visit every possible row through one bounded matching workspace.

    Args:
        repair: Existing full-frame repair callable with its static options set.
        problems: Matching constraints with card domains shaped [F, N].
        feasible: Previous frame feasibility flags [F], which cannot recover.
        matching: Previous card assignments [F, N].
        failed: Full-shaped result containing the established failure sentinels.

    Returns:
        Exact full-shaped results without a separate full-width matcher branch.
        Empty-card and already bounded batches keep their direct repair path.
    """
    # Empty-card results have their own contract; small batches need no packing.
    frames, cards = problems.domains.shape
    if cards == 0 or frames <= _REPAIR_BATCH_SIZE:
        return repair(problems, feasible, matching)

    # Pack row IDs, not input banks, and visit every feasible row in stable order.
    indices = _active_row_indices(feasible)
    count = jnp.count_nonzero(feasible)
    batches = (count + _REPAIR_BATCH_SIZE - 1) // _REPAIR_BATCH_SIZE
    visit = functools.partial(
        _repair_batch,
        repair=repair,
        problems=problems,
        feasible=feasible,
        matching=matching,
        indices=indices,
        width=_REPAIR_BATCH_SIZE,
    )
    return jax.lax.fori_loop(0, batches, visit, failed)
