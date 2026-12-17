"""Count scheduled shared graphs without retaining any solver workspace.

Columns are literal matching, semantic matching, and collective suppliers.
These are scheduler counts, not backend instruction or elapsed-time estimates.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, workers


class GraphWork(NamedTuple):
    """Separate real game jobs from work on inactive and padded worker rows.

    Attributes:
        logical: Scheduled graph jobs for each real game [B, 3].
        inactive: Graph jobs on outer padding or finished candidate rows [3].
        worker_padding: Additional padding inside numerical worker queues [3].
    """

    logical: jax.Array
    inactive: jax.Array
    worker_padding: jax.Array


class ProfiledUpdate(NamedTuple):
    """Return the actual selected update beside its scheduler measurements."""

    update: hsm_types.HSMUpdate
    work: GraphWork


def empty(batch):
    """Create compact counter storage for an explicitly profiled invocation."""
    # Normal training never calls this constructor or carries numerical counters.
    return GraphWork(jnp.zeros((batch, 3), jnp.uint32),
                     jnp.zeros(3, jnp.uint32), jnp.zeros(3, jnp.uint32))


def stage_counts(stage, players):
    """Describe graph queues owned by one shared numerical stage.

    Args:
        stage: Boundary, selected clue, actor preparation, or actor candidate.
        players: Static standard-game player count.

    Returns:
        Literal, semantic, and cohort jobs per scheduled game row.
    """
    # The structural audit ties these vectors to the actual three graph owners.
    pairs = players * (players + 1) // 2
    stages = {"boundary": (pairs, players ** 2, players ** 2),
              "selected": (pairs + players, players ** 2 + 2 * players - 1,
                           players ** 2),
              "actor": (players, players, players), "candidate": (1, 1, 0)}
    return jnp.asarray(stages[stage], jnp.uint32)


def record(work, enabled, stage, players):
    """Charge a stage using the exact queue mask that enables its real jobs.

    Args:
        work: Existing profile counters, or None in the normal static branch.
        enabled: Real active rows in the already scheduled worker tile.
        stage: Shared numerical stage being executed by this tile.
        players: Static game geometry.

    Returns:
        Updated counters, or None without creating counter arrays.
    """
    # A disabled tile row still executes the homogeneous numerical operation.
    if work is None:
        return None
    counts = stage_counts(stage, players)
    return work._replace(logical=work.logical + enabled[:, None] * counts,
        inactive=work.inactive + jnp.sum(~enabled, dtype=jnp.uint32) * counts)


def preparation(actors, clues, players, projected=True):
    """Count one prospective batch with separate clue and discard consumers.

    Args:
        actors: Games asking for alternative clues after a discard.
        clues: Selected clue games sharing this batch, or None for actors alone.
        players: Standard number of players.
        projected: Whether the batch refreshed its collective copy permissions.

    Returns:
        Logical jobs by game and the unconsumed jobs in the executed batch.
    """
    # With no selected clues the actor-only producer still runs at its original
    # width. Otherwise the full producer also prepares the acting observer.
    work = record(empty(actors.size), actors, "actor", players)
    if clues is None:
        return work

    # The two action kinds are disjoint. Charge each its own consumed jobs
    # and count all remaining observers and candidate overlays as padding.
    counts = stage_counts("selected", players)
    logical = work.logical + clues[:, None] * counts
    unused = counts * actors.size - logical.sum(axis=0, dtype=jnp.uint32)
    inactive = jnp.where(jnp.any(clues), unused, work.inactive)
    # Reusing the committed projection avoids the whole cohort queue,
    # including the scheduled padding. Physical and semantic work remains.
    executed = jnp.asarray([True, True, projected], dtype=jnp.uint32)
    return work._replace(logical=logical * executed, inactive=inactive * executed)


def scatter(work, indices, tile):
    """Accumulate a completed tile while dropping its padded destinations."""
    # Scalar totals retain padded work even though those rows have no game ID.
    if work is None:
        return None
    return GraphWork(work.logical.at[indices].add(tile.logical, mode="drop"),
                     work.inactive + tile.inactive,
                     work.worker_padding + tile.worker_padding)


def combine(*parts):
    """Add stage measurements from the same actual selected invocation."""
    # Every part retains the original game ordering and the same graph columns.
    return jax.tree.map(lambda *values: sum(values), *parts)


def boundary(batch, players):
    """Count the next-boundary producer and its repeated final game rows."""
    # This uses the same layout as prepare_ready's enclosing worker scheduler.
    _, _, padding = workers.batch_layout(batch, 128 // (players ** 2))
    result = record(empty(batch), jnp.ones(batch, jnp.bool_), "boundary", players)
    return result._replace(inactive=result.inactive +
                           padding * stage_counts("boundary", players))
