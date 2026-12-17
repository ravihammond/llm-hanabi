"""Share one set of deduction stages across real and prospective readers."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, lifecycle, preview_history, storage, workers


class WaitRows(NamedTuple):
    """Map prospective readers to their unchanged original Prompt witnesses.

    Attributes:
        rows: Physical game index of each committed or hypothetical reader.
        original: Unmodified outside suppliers and their original proof words.
    """

    rows: jax.Array
    original: hsm_types.PromptWaits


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


def _response(state, physical, topology):
    """Find the complete set of responses that silence could release.

    Args:
        state: Publicly advanced game, before preparing the new facts.
        physical: Corresponding actual authority.
        topology: Hanabi dimensions.

    Returns:
        Passed registry and the games whose evidence could change.
    """
    # Expose every possible nonresponse. At the actual boundary an older
    # ready obligation may block all or some of these changes. Compare the
    # original resulting flags and cursors before using this projection.
    ready = state.ready.replace(
        simplified=jnp.zeros_like(state.ready.simplified),
        ready_masks=jnp.zeros_like(state.ready.ready_masks))
    all_rows = jnp.ones(physical.terminal.shape, bool)
    earlier = state.clues.play_routes
    change = lifecycle.pass_clue_response(
        state.replace(ready=ready), physical, all_rows, topology)
    later = change.clues.play_routes
    affected = jnp.any(earlier.alive != later.alive, (1, 2, 3))
    affected |= jnp.any(earlier.cursor != later.cursor, (1, 2, 3, 4))
    return state.replace(clues=change.clues), affected


def _expand(real, passed, indices):
    """Append only the projected response premises requested by this turn.

    Args:
        real: All physical reader premises.
        passed: Their corresponding silence premises.
        indices: Requested conditional readers.

    Returns:
        One numerical queue with a fixed amount of extra reader space.
    """
    # Only the knowledge calculation sees extra readers. No authority is
    # stepped and no action is sampled for any of these rows.
    return jax.tree.map(lambda x, y: jnp.concatenate((x, y[indices])), real, passed)


def _records(state, passed, source):
    """Share immutable outside suppliers across all prospective readers.

    Args:
        state: Committed public state immediately after the selected action.
        passed: Its prospective response with changed compatibility and cursors.
        source: Original game supplying each additional reader.

    Returns:
        Records in reader order with the original Prompt evidence shared.
    """
    # Small CPU tiles and external callers keep their ordinary complete bank.
    batch = state.hand_card_ids.shape[0]
    if batch <= 128 or not storage.packed(state.clues):
        return _expand(state, passed, source)

    # Passing a response cannot change any clue's original outside suppliers.
    # Keep stage and candidate arrays in reader order for SELF observations.
    rows = jnp.concatenate((jnp.arange(batch), source))
    waits = WaitRows(rows, state.clues.prompt_waits)
    real = state.replace(clues=state.clues.replace(prompt_waits=None))
    preview = passed.replace(clues=passed.clues.replace(prompt_waits=None))
    records = _expand(real, preview, source)
    return records.replace(clues=records.clues.replace(prompt_waits=waits))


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


def expand(state, physical, topology):
    """Schedule pending responses alongside all committed seats.

    Args:
        state: Actual tracker after the selected public event.
        physical: Freshly updated physical games.
        topology: Original Hanabi dimensions.

    Returns:
        Expanded numerical inputs and the original response coordinates.
    """
    # One parallel set of rounds, matching, projection and verification.
    passed, affected = _response(state, physical, topology)
    batch = affected.size
    # Limit the extra workspace. The next turn refreshes any other game
    # directly if its pending response actually changed.
    width = min(96, batch)
    indices = jnp.nonzero(affected, size=width, fill_value=batch)[0]
    source = jnp.minimum(indices, batch - 1)
    records = _records(state, passed, source)
    deals = _expand(physical, physical, source)
    routes = passed.clues.play_routes
    return records, deals, (indices, routes.alive, routes.cursor)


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
