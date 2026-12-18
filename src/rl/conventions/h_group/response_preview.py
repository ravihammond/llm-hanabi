"""Share one set of deduction stages across real and prospective readers."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, preview_history, record_geometry, workers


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
    uncovered = jnp.zeros(state.hand_card_ids.shape[:2], bool)
    committed = donors._replace(shared=record_geometry.empty_windows(state))
    return Boundary(donors.valid, committed, donors, state.ready, uncovered,
                    routes.alive, routes.cursor)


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
    batch = active_size
    # Every predicted game appears once. Padding maps outside the bank.
    # Invert these destinations once and gather every field in that order.
    addresses = batch + jnp.arange(indices.size)
    source = jnp.arange(batch).at[indices].set(addresses, mode="drop")
    actual, original = jax.tree.map(lambda field: field[:batch], combined)
    # Silence cannot alter the original positions or frozen certificates.
    # Store them only once, alongside the committed donor of each game.
    result, donors = combined
    alternative, preview = jax.tree.map(
        lambda field: field[source], (result, donors._replace(shared=None)))
    # Cohorts are independent by owner. A pass that already withdrew every
    # original simplification meets the same assumptions before publishing
    # observed sources and roles. A sibling observer cannot change this proof.
    restored = actual.ready.simplified & ~alternative.ready.simplified
    paired = (source >= batch) & ~actual.unresolved & ~alternative.unresolved
    covered = paired[:, None] & ~restored.any(-1)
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
    # A blocked response can change one observer independently of every
    # other seat. Require every alive bit and every cursor of this reader.
    routes = passed.clues.play_routes
    match = jnp.all(routes.alive == previous.alive, (2, 3))
    match &= jnp.all(routes.cursor == previous.cursor, (2, 3, 4))
    paired = previous.committed.giver == jnp.argmax(authority.cur_player_idx, -1)
    valid = previous.valid & ~passed.unresolved & paired
    take = changed & match & previous.covered & valid[:, None]
    ready = workers.select_lanes(take, previous.ready, original)

    # Giver and physical validity refer to the game. Every other donor field
    # has the same observer axis, including all four frozen SELF rounds.
    saved = previous.committed
    passed_rows = previous.passed._replace(valid=None, giver=None)
    original_rows = saved._replace(valid=None, giver=None, shared=None)
    selected = workers.select_lanes(take, passed_rows, original_rows)
    donors = selected._replace(valid=previous.valid, giver=saved.giver, shared=saved.shared)
    return donors, changed & ~take, ready
