"""Share one set of deduction stages across real and prospective readers."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, lifecycle, preview_history, storage, workers


class OriginalRows(NamedTuple):
    """Map each reader to its original stages and outside Prompt witnesses.

    Attributes:
        rows: Physical game index of each committed or hypothetical reader.
        original: Unmodified outside suppliers and their original proof words.
    """

    rows: jax.Array
    original: hsm_types.PromptWaits


class Boundary(NamedTuple):
    """Keep one donor per game and the premises needed to trust its response."""

    valid: jax.Array
    donors: preview_history.PreviewHistory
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
    return Boundary(donors.valid, donors, state.ready, donors.valid,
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
    """Share original Play stages and outside suppliers across prospective readers.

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

    # Silence may close a reading or advance its cursor. The original
    # attempts, requirements and recorded answers all keep their physical row.
    frozen = ("stage_identity_masks", "candidate_ids")
    if state.clues.play_routes.stage_roles is not None:
        frozen += ("stage_roles", "candidate_enabled", "done", "conditional",
                   "stage_retired", "fulfilled_by")

    def reader_fields(current):
        """Expand only fields that use the numerical reader axis."""
        # Reattach all physical fields after the new readers are appended.
        routes = current.clues.play_routes.replace(**dict.fromkeys(frozen))
        return current.replace(clues=current.clues.replace(
            play_routes=routes, prompt_waits=None))

    records = _expand(reader_fields(state), reader_fields(passed), source)
    original = state.clues.play_routes
    routes = records.clues.play_routes.replace(**{key: getattr(original, key) for key in frozen})
    rows = jnp.concatenate((jnp.arange(batch), source))
    waits = OriginalRows(rows, state.clues.prompt_waits)
    return records.replace(clues=records.clues.replace(play_routes=routes, prompt_waits=waits))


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
    # The next response checks every changed field before it can use this hand.
    indices, alive, cursor = extra
    result, donors = combined
    batch = active_size
    # Convert the unique sparse destinations to an address for each game.
    # A missing game has no prospective row and keeps its actual hand.
    games = jnp.arange(batch)
    address = jnp.full_like(games, -1).at[indices].set(
        jnp.arange(indices.size), mode="drop")
    proposed = batch + jnp.maximum(address, 0)
    actual = jax.tree.map(lambda field: field[:batch], result)
    covered = (address >= 0) & ~actual.ready.simplified.any((1, 2))
    covered &= ~actual.unresolved & ~result.unresolved[proposed]

    # The next clue or discard always asks about the same player. Keep
    # only that player's proposed hand and revalidate before any use.
    chosen = jnp.where(covered, proposed, games)
    evidence = jax.tree.map(lambda field: field[chosen], donors)
    permissions = jax.tree.map(lambda field: field[proposed], result.ready)
    return actual, Boundary(donors.valid[:batch], evidence, permissions, covered, alive, cursor)


def resolve(previous, passed, changed, authority, original):
    """Use parallel results only when the actual pass was exactly predicted.

    Args:
        previous: Chosen donor and the predicted silence response for each game.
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
    match &= previous.donors.giver == jnp.argmax(authority.cur_player_idx, -1)
    take = changed & match[:, None]
    ready = workers.select_lanes(take, previous.ready, original)

    # On a wrong forecast, no reader can borrow the proposed hand. Clear
    # those stale certificates before the exact refresh reconstructs them.
    stale = previous.covered & ~take.any(-1)
    donors = workers.select_lanes(
        stale, jax.tree.map(jnp.zeros_like, previous.donors), previous.donors)
    valid = previous.valid & ~stale
    return donors._replace(valid=valid), changed & ~take, ready
