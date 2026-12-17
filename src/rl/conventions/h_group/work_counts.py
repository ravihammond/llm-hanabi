"""Count scheduled shared graphs without retaining any solver workspace.

Columns are literal matching, semantic matching, and collective suppliers.
These are scheduler counts, not backend instruction or elapsed-time estimates.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, prospective, workers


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


def _shared_preview(logical, total, actors, clues, changed, seats, grounded):
    """Adjust shared graph counts for reused frames and observer projections.

    Args:
        logical: Full graph charges by game before reusing any answers.
        total: Full graph budget including idle rows.
        actors: Games requesting alternatives from their acting observer.
        clues: Games requiring a selected clue calculation.
        changed: Observers needing a fresh projection for each game.
        seats: Acting observer seat for each game.
        grounded: Whether every original literal frame was reusable.

    Returns:
        Consumed graph counts and the total scheduled across the whole batch.
    """
    # The original literal bank can be reused only as a whole. A selected
    # clue still solves its recipient's changed pairs for every observer.
    batch, players = changed.shape
    pairs = stage_counts("boundary", players)[0]
    saved = (clues * pairs + actors * jnp.uint32(players)) * grounded
    logical = logical.at[:, 0].set(logical[:, 0] - saved)
    total = total.at[0].set(total[0] - pairs * batch * grounded)

    # The projection packs whole games. Each changed observer needs one
    # cohort per owner, but discards consume only the acting observer's work.
    width = prospective.projection_width(batch)
    affected = jnp.sum(jnp.any(changed, -1))
    scheduled = jnp.where(affected == 0, 0, jnp.where(affected <= width, width, batch))
    acting = seats[:, None] == jnp.arange(players)
    requested = clues[:, None] | (actors[:, None] & acting)
    observers = jnp.sum(changed & requested, -1, dtype=jnp.uint32)
    logical = logical.at[:, 2].set(observers * players)
    total = total.at[2].set(scheduled.astype(jnp.uint32) * players ** 2)
    return logical, total


def preparation(actors, clues, players, projected=True, *, changed=None,
                seats=None, grounded=False):
    """Count one prospective batch with separate clue and discard consumers.

    Args:
        actors: Games asking for alternative clues after a discard.
        clues: Selected clue games sharing this batch, or None for actors alone.
        players: Standard number of players.
        projected: Whether the batch refreshed its collective copy permissions.
        changed: Observers refreshed by the shared preview, or None without reuse.
        seats: Acting seats for a preview with observer-specific changes.
        grounded: Whether the shared queue reused original literal matching.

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
    total = counts * actors.size
    if changed is not None:
        logical, total = _shared_preview(
            logical, total, actors, clues, changed, seats, grounded)
    unused = total - logical.sum(axis=0, dtype=jnp.uint32)

    # The same shared queue can fall back to the ordinary actor-only producer.
    # In that case neither reuse nor the compact projection was requested.
    shared = jnp.any(clues)
    logical = jnp.where(shared, logical, work.logical)
    inactive = jnp.where(shared, unused, work.inactive)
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
