# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Map independent games together on GPU and reuse bounded workspace on CPU."""

import jax
import jax.numpy as jnp


def parallel_tiles():
    """Choose the device schedule while tracing the shared JAX operations.

    Returns:
        Whether to map independent jobs across the full training batch.
    """
    # A training GPU can work on all the small independent tiles concurrently.
    # On CPU the same tiles reuse one scratch area to bound peak memory.
    return jax.default_backend() == "gpu"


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

    return jax.tree.map(choose, selected, otherwise)


def batch_layout(batch, width):
    """Share the enclosing tile geometry with explicit work measurements.

    Args:
        batch: Positive number of real games.
        width: Maximum games per tile, from one through 128.

    Returns:
        Effective tile width, wave count, and repeated final rows.

    Raises:
        ValueError: The game count or tile width is invalid.
    """
    # Small batches execute once without padding; larger ones reuse fixed tiles.
    if not 1 <= width <= 128 or batch < 1:
        raise ValueError("batch tiles require games and a width from 1 through 128")
    width = min(batch, width)
    waves = (batch + width - 1) // width
    return width, waves, waves * width - batch


def map_batches(operation, *trees, width):
    """Map a batch of independent games and return only compact results.

    Args:
        operation: Pure batched operation whose result has the same game axis.
        *trees: Immutable array trees sharing a positive leading game dimension.
        width: Maximum games per tile, from one through 128.

    Returns:
        The operation's result tree in the original game order.

    Raises:
        ValueError: The worker width or game count is not positive and bounded.
    """
    # Keep the logical tile layout identical across scheduling choices.
    batch = jax.tree.leaves(trees[0])[0].shape[0]
    width, waves, _ = batch_layout(batch, width)
    if waves == 1:
        return operation(*trees)

    if parallel_tiles():
        # Reshape views keep adjacent games together. Only the final partial
        # tile needs a copy of the last valid row, removed from every result.
        def group(array):
            """Expose independent tiles as a single leading vector axis."""
            # Complete tiles are already contiguous.
            if waves * width != batch:
                pads = ((0, waves * width - batch),) + ((0, 0),) * (array.ndim - 1)
                array = jnp.pad(array, pads, mode="edge")
            return array.reshape((waves, width) + array.shape[1:])

        result = jax.vmap(operation)(*jax.tree.map(group, trees))
    else:
        result = _scan_batches(operation, trees, batch, width, waves)

    def restore(array):
        """Return compact answers without the last tile's repeated padding."""
        # Each real game has exactly one result in its original position.
        return array.reshape((-1,) + array.shape[2:])[:batch]

    return jax.tree.map(restore, result)


def _scan_batches(operation, trees, batch, width, waves):
    """Reuse one bounded CPU workspace for all tiles.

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
