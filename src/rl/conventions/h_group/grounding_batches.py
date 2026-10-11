# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Schedule active frame calculations within each parallel HSM game."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from rl.conventions.h_group import batching


def run_if_needed(enabled, calculate, baseline):
    """Keep an expensive branch dormant when no mapped game needs it.

    Args:
        enabled: Scalar branch condition within each independently mapped game,
            or None when the caller has no consumer for this calculation.
        calculate: Original branch callable, evaluated once when enabled.
        baseline: Same-shaped result retained when this branch is disabled.

    Returns:
        The calculated result for enabled games and the baseline otherwise.
    """
    # An absent request has no consumer, so its branch never enters the compiler.
    if enabled is None:
        return baseline
    # A game-dependent conditional becomes a select under vmap, while a
    # zero-trip loop can let the compiler move invariant work before its guard.
    # One shared scheduling predicate keeps the expensive branch conditional.
    def solve():
        """Calculate parallel results while preserving each disabled game.

        Returns:
            New results only where that same game requested the calculation.
        """
        # Sharing the decision to start work never changes a neighbour's answer.
        return jax.tree.map(
            lambda updated, previous: jnp.where(enabled, updated, previous),
            calculate(),
            baseline,
        )

    return jax.lax.cond(batching.any_game(enabled), solve, lambda: baseline)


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


def fold_active_rows(calculate, active, initial):
    """Accumulate enabled original rows without changing their order.

    Args:
        calculate: Operation accepting an original row index and current result.
            Inactive mapped neighbours can receive active.size as a sentinel.
        active: One-dimensional Boolean flags identifying rows needing work.
        initial: Result tree carried through the enabled row calculations.

    Returns:
        The accumulated result after every enabled row in its original order.
    """
    # Empty inputs have no row to trace. Otherwise, keep only original indices;
    # the potentially large input banks stay shared through the calculation.
    if active.size == 0:
        return initial
    indices = _active_row_indices(active)
    count = jnp.count_nonzero(active)

    def visit(index, result):
        """Apply the next enabled original row to the accumulated result.

        Args:
            index: Position in the stable list of active rows.
            result: Result after earlier enabled rows have been consumed.

        Returns:
            Result including the next original row's calculation.
        """
        # Reordering or renumbering the underlying facts would change their meaning.
        return calculate(indices[index], result)

    start, initial = batching.local_loop_carry((jnp.int32(0), initial), count > 0)
    return jax.lax.fori_loop(start, count, visit, initial)


def map_active_rows(calculate, active, baseline):
    """Replace only enabled rows while preserving every other baseline result.

    Args:
        calculate: Callable returning one result tree for an original row index.
        active: One-dimensional Boolean flags identifying rows needing work.
        baseline: Complete result tree with the original row axis on every leaf.

    Returns:
        The baseline with each active row replaced by its exact calculated result.
    """
    def replace_row(row, result):
        """Put this row's independent answer back on its original coordinates.

        Args:
            row: Original row index selected by the shared scheduler.
            result: Baseline containing the previously completed rows.

        Returns:
            Result tree with only this row replaced.
        """
        # Independent row projection uses the same ordered traversal as folds.
        return jax.tree.map(
            lambda current, value: current.at[row].set(value), result, calculate(row)
        )

    return fold_active_rows(replace_row, active, baseline)


def fold_word_tiles(calculate, words, initial):
    """Consume packed possibility words without scheduling empty large tiles.

    Args:
        calculate: Operation accepting an original word index and current result.
            A zero word must contribute nothing to the initial result. Inactive
            mapped neighbours can receive words.size as a sentinel.
        words: Nonempty one-dimensional bank of packed possibility words.
        initial: Result accumulated from the words that can contribute.

    Returns:
        The accumulated result, retaining each word's original coordinates.
    """
    # A compact hand has one word, so calculating it directly avoids building an
    # index bank. Larger frames reuse the same ordered active-row scheduler.
    if words.size == 1:
        return calculate(jnp.int32(0), initial)
    return fold_active_rows(calculate, words != 0, initial)


def map_hand_families(calculate, active, self_frames, baseline, *, hand_size):
    """Schedule independent SELF and foreign questions with fixed solver widths.

    Args:
        calculate: Row operation accepting a static self_hand_size keyword.
        active: Enabled local question rows inside one parallel game.
        self_frames: Rows whose second semantic hand is empty.
        baseline: Existing answers on the same original row coordinates.
        hand_size: Static number of physical slots in one hand.

    Returns:
        Complete answers in original order, retaining every inactive baseline.
    """
    # Both stages stay inside the outer game map. Packing independent questions
    # avoids a per-game choice between two heavyweight numerical geometries.
    own = map_active_rows(
        functools.partial(calculate, self_hand_size=hand_size), active & self_frames, baseline,
    )
    return map_active_rows(
        functools.partial(calculate, self_hand_size=None), active & ~self_frames, own,
    )


def map_query_families(calculate, active, self_frames, baseline, *, hand_size):
    """Share complete query preparation across two fixed numerical hand phases.

    Args:
        calculate: Row operation accepting the static self_hand_size and a shared
            Boolean self_question. It selects numerical width inside the query.
        active: Enabled original question rows within each independently mapped game.
        self_frames: Rows whose second semantic hand is absent.
        baseline: Existing answers on the original row coordinates.
        hand_size: Static number of physical slots in one hand.

    Returns:
        Complete answers after SELF rows and then foreign rows, preserving each
        inactive baseline. The phase is shared; facts and answers remain per game.
    """
    # An empty question bank has no row to gather or query program to trace.
    if active.size == 0:
        return baseline

    def visit(phase, answers):
        """Finish one hand family using the common complete-query callsite.

        Args:
            phase: Fixed local phase, independent of every game's contents.
            answers: Results completed so far on their original coordinates.

        Returns:
            Results including the enabled rows belonging to this hand family.
        """
        # Keep the numerical branch shared across games, even when their active
        # rows disagree. Only the small answers survive into the next phase.
        self_question = phase == 0
        query = functools.partial(
            calculate, self_hand_size=hand_size, self_question=self_question,
        )
        return map_active_rows(query, active & (self_frames == self_question), answers)

    return jax.lax.fori_loop(0, 2, visit, baseline)
