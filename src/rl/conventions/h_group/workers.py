# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Run homogeneous numerical jobs in bounded parallel workspace."""

import jax
import jax.numpy as jnp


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
    """Gather bounded game tiles and keep only their compact result arrays.

    Args:
        operation: Pure batched operation whose result has the same game axis.
        *trees: Immutable array trees sharing a positive leading game dimension.
        width: Maximum games per tile, from one through 128.

    Returns:
        The operation's result tree in the original game order.

    Raises:
        ValueError: The worker width or game count is not positive and bounded.
    """
    # Whole record banks remain shared inputs. Only the current tile gathers
    # their rows, before its temporary observer scopes are constructed.
    batch = jax.tree.leaves(trees[0])[0].shape[0]
    width, waves, _ = batch_layout(batch, width)
    if waves == 1:
        return operation(*trees)
    offsets = jnp.arange(width)

    def run_tile(_, wave):
        """Gather one bounded bank and discard its workspace after projection."""
        # Final padding repeats a valid game independently; its result is
        # removed below and never writes into any original game's records.
        indices = jnp.minimum(wave * width + offsets, batch - 1)
        inputs = jax.tree.map(lambda array: array[indices], trees)
        return None, operation(*inputs)

    def restore(array):
        """Return compact answers without the last tile's repeated padding."""
        # Only projected outputs accumulate across waves, never scope banks.
        return array.reshape((-1,) + array.shape[2:])[:batch]

    _, result = jax.lax.scan(run_tile, None, jnp.arange(waves))
    return jax.tree.map(restore, result)


def map_jobs(operation, *arguments):
    """Apply one operation to an existing queue in tiles of at most 128 jobs.

    Args:
        operation: Pure single-job function returning an array pytree.
        *arguments: Arrays sharing their first, positive-sized job axis.

    Returns:
        The operation's result pytree with its original leading job axis.
    """
    # Flattening games with calculation indices happens at the caller boundary.
    jobs = arguments[0].shape[0]
    if jobs <= 128:
        # One bounded tile needs no padding or workspace-refill loop. It applies
        # the same parallel operation directly and keeps the original job order.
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
