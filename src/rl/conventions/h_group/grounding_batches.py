# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Schedule active frame calculations within each parallel HSM game."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def run_if_needed(enabled, calculate, baseline):
    """Keep an expensive branch dormant when no mapped game needs it.

    Args:
        enabled: Scalar branch condition within each independently mapped game.
        calculate: Original branch callable, evaluated once when enabled.
        baseline: Same-shaped result retained when this branch is disabled.

    Returns:
        The calculated result for enabled games and the baseline otherwise.
    """
    # Vmap turns conditionals into selects, which can execute both branches.
    # A zero-trip loop keeps an unused solver dormant without serializing games.
    def visit(index, result):
        """Evaluate the original branch during its sole enabled iteration."""
        # The baseline supplies only the result shape; it adds no solver work.
        del index, result
        return calculate()

    return jax.lax.fori_loop(0, jnp.asarray(enabled, jnp.int32), visit, baseline)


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
