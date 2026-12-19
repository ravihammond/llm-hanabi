# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Map independent games together on GPU and reuse bounded workspace on CPU."""

from contextlib import contextmanager
from contextvars import ContextVar
import os

import jax
import jax.numpy as jnp

from . import pallas_backend


_INTERPRETING = ContextVar("hgroup_interpreting", default=False)


@contextmanager
def interpret_game():
    """Trace a single standard game with the same Pallas programs as training."""
    # Keep unrelated CPU workloads and other threads on their own schedules.
    token = _INTERPRETING.set(True)
    try:
        yield
    finally:
        _INTERPRETING.reset(token)


def parallel_tiles():
    """Choose the device schedule while tracing the shared JAX operations.

    Returns:
        Whether to map independent jobs across the full training batch.
    """
    # The public five-player move selects interpretation while tracing.
    # Large CPU training workloads can opt in separately.
    device = jax.default_backend()
    return device == "gpu" or (
        device == "cpu" and (_INTERPRETING.get() or os.environ.get("HSM_PALLAS_INTERPRET") == "1")
    )


def _restore_games(active, current, previous):
    """Keep the completed tracker in place and restore only inactive rows.

    Args:
        active: One selection flag per game.
        current: Newly computed packed tracker or decision fields.
        previous: Prior fields in exactly the same physical order.

    Returns:
        The same record tree with inactive games copied from the previous turn.
    """
    from jax.experimental import pallas as pl

    # Reuse each new field as its own result. The previous tracker remains
    # immutable, so an inactive game can still restore its complete record.
    batch = active.size
    fields, tree = jax.tree.flatten(current)
    rows = tuple(x.reshape(batch, -1) for x in fields)
    saved = tuple(x.reshape(batch, -1) for x in tree.flatten_up_to(previous))
    outputs = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in rows)
    aliases = {i + 1: i for i in range(len(rows))}

    def kernel(flags, new, old, *targets):
        """Copy each inactive hand with a single independent program."""
        # The new rows already contain the selected result for every live game.
        del new
        game = pl.program_id(0)

        @pl.when(~flags[game])
        def restore():
            """Fill the old row only for a game that did not advance."""
            # Each field starts at this game's fixed row offset.
            for source, target in zip(old, targets, strict=True):
                width = source.shape[1]
                columns = jnp.arange(pl.next_power_of_2(width))
                keep = columns < width
                value = pl.load(source, (game, columns), mask=keep)
                pl.store(target, (game, columns), value, mask=keep)

    run = pallas_backend.call(
        kernel, out_shape=outputs, grid=(batch,), name="hsm_inactive_games",
        input_output_aliases=aliases,
        compiler_params={"triton": {"num_warps": 8, "num_stages": 1}})
    result = run(active, rows, saved)
    values = [x.reshape(y.shape) for x, y in zip(result, fields, strict=True)]
    return jax.tree.unflatten(tree, values)


def select_lanes(mask, selected, otherwise):
    """Select complete immutable game records using one shared lane mask.

    Args:
        mask: Boolean game selection [B].
        selected: Array tree used by selected games.
        otherwise: Matching array tree retained by all other games.

    Returns:
        The same record structure with every leaf selected consistently.
    """
    # A game decision applies to every field, regardless of its trailing axes.
    def choose(new, old):
        """Broadcast the game decision across one complete record field."""
        # Scalar authority fields already carry the same leading game axis.
        shape = mask.shape + (1,) * (new.ndim - mask.ndim)
        return jnp.where(mask.reshape(shape), new, old)

    if mask.ndim == 1 and mask.size > 128 and parallel_tiles():
        if hasattr(selected, "carry") and hasattr(selected, "env_state"):
            # Physical games use the same field selection as plain training.
            games = select_lanes(mask, selected.env_state, otherwise.env_state)
            updated = _restore_games(mask, selected.carry, otherwise.carry)
            return selected.replace(env_state=games, carry=updated)
        if getattr(selected, "hand_card_ids", None) is not None and selected.clues is None:
            return _restore_games(mask, selected, otherwise)
    return jax.tree.map(choose, selected, otherwise)


def batch_layout(batch, width):
    """Share the enclosing tile geometry with explicit work measurements.

    Args:
        batch: Positive number of real games.
        width: Bounded workspace size for CPU and small queues, from 1 to 128.

    Returns:
        Effective tile width, wave count, and repeated final rows.

    Raises:
        ValueError: The game count or tile width is invalid.
    """
    # Validate the caller's budget even when the GPU can use a wider operation.
    if not 1 <= width <= 128 or batch < 1:
        raise ValueError("batch tiles require games and a width from 1 through 128")
    # Each GPU operation can consume the entire axis in its original layout.
    # The profiler uses this same layout to count real and repeated rows.
    if batch > 128 and parallel_tiles():
        return batch, 1, 0
    width = min(batch, width)
    waves = (batch + width - 1) // width
    return width, waves, waves * width - batch


def map_batches(operation, *trees, width):
    """Map a batch of independent games and return only compact results.

    Args:
        operation: Pure batched operation whose result has the same game axis.
        *trees: Immutable array trees sharing a positive leading game dimension.
        width: Bounded workspace size for CPU and small queues, from 1 to 128.

    Returns:
        The operation's result tree in the original game order.

    Raises:
        ValueError: The worker width or game count is not positive and bounded.
    """
    # The common large GPU case keeps the original axis and has no padding.
    batch = jax.tree.leaves(trees[0])[0].shape[0]
    width, waves, _ = batch_layout(batch, width)
    if waves == 1:
        return operation(*trees)

    result = _scan_batches(operation, trees, batch, width, waves)

    def restore(array):
        """Return compact answers without the last tile's repeated padding."""
        # Each real game has exactly one result in its original position.
        return array.reshape((-1,) + array.shape[2:])[:batch]

    return jax.tree.map(restore, result)


def _scan_batches(operation, trees, batch, width, waves):
    """Reuse one bounded workspace for the CPU or a small queue.

    Args:
        operation: Calculation shared by the CPU and GPU schedules.
        trees: Game records with matching leading axes.
        batch: Number of original games.
        width: Number of game rows per operation.
        waves: Tile count including the final partial tile.

    Returns:
        Compact answers indexed by tile and game within that tile.
    """
    # Gather each input only when its workspace becomes available.
    offsets = jnp.arange(width)

    def run_tile(_, wave):
        """Gather one bounded bank and discard its workspace after projection."""
        # Final padding repeats a valid game independently; its result is
        # removed below and never writes into any original game's records.
        indices = jnp.minimum(wave * width + offsets, batch - 1)
        inputs = jax.tree.map(lambda array: array[indices], trees)
        return None, operation(*inputs)

    return jax.lax.scan(run_tile, None, jnp.arange(waves))[1]


def map_jobs(operation, *arguments):
    """Map independent jobs directly on GPU or in bounded CPU workspace.

    Args:
        operation: Pure single-job function returning an array pytree.
        *arguments: Arrays sharing their first, positive-sized job axis.

    Returns:
        The operation's result pytree with its original leading job axis.
    """
    # Flattening games with calculation indices happens at the caller boundary.
    jobs = arguments[0].shape[0]
    if jobs <= 128 or parallel_tiles():
        # Direct vectorization needs no numerical padding, even for a partial
        # queue. Every GPU worker evaluates a real input row.
        return jax.vmap(operation)(*arguments)
    width = min(128, jobs)
    padding = (-jobs) % width
    tiled = []
    for argument in arguments:
        pads = ((0, padding),) + ((0, 0),) * (argument.ndim - 1)
        padded = jnp.pad(argument, pads)
        tiled.append(padded.reshape((-1, width) + argument.shape[1:]))

    def run_tile(_, inputs):
        """Run independent jobs in parallel before reusing their workspace."""
        # Padding is discarded after the same fixed-shape operation completes.
        return None, jax.vmap(operation)(*inputs)

    def untile(value):
        """Restore the compact queue after removing worker padding."""
        # Only result arrays survive the scan; intermediate workspace is reused.
        return value.reshape((-1,) + value.shape[2:])[:jobs]

    _, result = jax.lax.scan(run_tile, None, tuple(tiled))
    return jax.tree.map(untile, result)
