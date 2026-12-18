"""Share one set of deduction stages across real and prospective readers."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, preview_history, workers


class Boundary(NamedTuple):
    """Save physical and passed hands and the exact response premises."""

    valid: jax.Array
    committed: preview_history.PreviewHistory
    passed: preview_history.PreviewHistory
    ready: hsm_types.ReadyFacts
    covered: jax.Array
    alive: jax.Array
    cursor: jax.Array


def empty(state):
    """Reserve space for the first committed set of donor readings.

    Args:
        state: Fully initialized public tracker.

    Returns:
        A cold boundary without any eligible passed hand.
    """
    # The first decision still takes the standard path for all owners.
    donors = preview_history.empty(*state.hand_card_ids.shape)
    routes = state.clues.play_routes
    return Boundary(donors.valid, donors, donors, state.ready, donors.valid,
                    routes.alive, routes.cursor)


def _split(values, indices, batch):
    """Restore both sets of readings to the original physical game order.

    Args:
        values: Committed facts followed by the silence readings.
        indices: Physical destination of each extra reading.
        batch: Width of the physical game axis.

    Returns:
        Committed result and possible passed result per physical game.
    """

    def restore(field):
        """Keep all unrequested games at their actual physical boundary."""
        # The largest index is a sentinel with no physical write.
        return field[:batch].at[indices].set(field[batch:], mode="drop")

    actual = jax.tree.map(lambda field: field[:batch], values)
    return actual, jax.tree.map(restore, values)


def split(combined, extra, *, active_size):
    """Separate committed results from hypothetical response evidence.

    Args:
        combined: Full batch of final permissions and original donor evidence.
        extra: Added row destinations with predicted route progress.
        active_size: Physical batch width, including inactive lanes.

    Returns:
        Committed result and the evidence for evaluating the next clue.
    """
    # Keep only successful predictions. The next response still checks every
    # changed field before it can use any of this evidence.
    indices, alive, cursor = extra
    result, donors = combined
    batch = active_size
    actual, alternative = _split(result, indices, batch)
    original, preview = _split(donors, indices, batch)
    covered = jnp.zeros(batch, bool).at[indices].set(True, mode="drop")
    covered &= ~actual.ready.simplified.any((1, 2))
    covered &= ~actual.unresolved & ~alternative.unresolved
    return actual, Boundary(original.valid, original, preview, alternative.ready,
                            covered, alive, cursor)


def resolve(previous, passed, changed, authority, original):
    """Use parallel results only when the actual pass was exactly predicted.

    Args:
        previous: Numerical results of the committed and silence readings.
        passed: True passed tracker after applying all original priorities.
        changed: Changed observer rows, including operational failures.
        authority: Actual physical boundary of this question.
        original: Pre-clue permissions.

    Returns:
        Chosen donor inputs, remaining refresh mask and passed permissions.
    """
    # The exact response may contain only a subset of the predicted changes.
    # Such a game takes the normal complete refresh with its true registry.
    routes = passed.clues.play_routes
    match = jnp.all(routes.alive == previous.alive, (1, 2, 3))
    match &= jnp.all(routes.cursor == previous.cursor, (1, 2, 3, 4))
    match &= previous.valid & previous.covered & ~passed.unresolved
    match &= previous.committed.giver == jnp.argmax(authority.cur_player_idx, -1)
    take = changed & match[:, None]
    ready = workers.select_lanes(take, previous.ready, original)
    donors = workers.select_lanes(
        take.any(-1), previous.passed, previous.committed)
    return donors._replace(valid=previous.valid), changed & ~take, ready
