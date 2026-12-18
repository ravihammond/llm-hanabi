"""Share one set of deduction stages across real and prospective readers."""

import jax
import jax.numpy as jnp

from . import knowledge, lifecycle, provenance, response_preview


def _response(state, physical, topology):
    """Find the complete set of responses that silence could release.

    Args:
        state: Publicly advanced game, before preparing the new facts.
        physical: Corresponding actual authority.
        topology: Hanabi dimensions.

    Returns:
        Passed registry, potentially affected games and readiness blockers.
    """
    # Expose every possible nonresponse. At the actual boundary an older
    # ready obligation may block all or some of these changes. Compare the
    # original resulting flags and cursors before using this projection.
    ready = state.ready.replace(
        simplified=jnp.zeros_like(state.ready.simplified),
        ready_masks=jnp.zeros_like(state.ready.ready_masks))
    all_rows = jnp.ones(physical.terminal.shape, bool)
    earlier = state.clues.play_routes
    change, blockers = lifecycle.pass_clue_response(
        state.replace(ready=ready), physical, all_rows, topology, capture=True)
    later = change.clues.play_routes
    affected = jnp.any(earlier.alive != later.alive, (1, 2, 3))
    affected |= jnp.any(earlier.cursor != later.cursor, (1, 2, 3, 4))
    return state.replace(clues=change.clues), affected, blockers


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


def _settle(state, predicted, blockers, ready, actors):
    """Apply actual readiness to the previously computed silence response.

    Args:
        state: Original tracker before any prospective silence.
        predicted: Response computed with no ready obligation.
        blockers: One byte per original Play naming the relevant hand slots.
        ready: Exact readiness and withdrawals at the committed boundary.
        actors: Physical players about to act.

    Returns:
        Corrected alive flags, cursors and observers matching the entire prediction.
    """
    # A newly ready obligation can only suppress an already predicted change.
    # Use each observer's actual view of this actor's Finesse priority.
    batch, players, hand = state.hand_card_ids.shape
    games = jnp.arange(batch)
    seats = games[:, None], jnp.arange(players)[None], actors[:, None]
    positions = jnp.uint8(1) << jnp.arange(hand, dtype=jnp.uint8)
    priority = ready.ready_masks[seats][..., 2] != 0
    occupied = provenance.union(jnp.where(priority, positions, 0), -1)
    withdrawn = ready.simplified[seats] | ready.simplified[games, actors, actors][:, None]
    blocked = ((blockers & occupied[..., None, None]) != 0) | withdrawn[..., None, None]

    # A blocked conditional can have advanced a cursor and closed its lane.
    # Restore both original fields together before the next actor reads them.
    original = state.clues.play_routes
    changed = predicted.clues.play_routes
    alive = jnp.where(blocked, original.alive, changed.alive)
    cursor = jnp.where(blocked[..., None], original.cursor, changed.cursor)
    return alive, cursor, ~blocked.any((2, 3))


def passed_response(previous, state, authority, active, topology):
    """Read the validated response or take the ordinary path on a cold batch.

    Args:
        previous: Private training history from the last committed boundary.
        state: Original retained facts before considering this clue.
        authority: Current physical game state.
        active: Which games are asking a clue or shared actor question.
        topology: Original player and hand layout.

    Returns:
        Exactly the hypothetical response with all other records unchanged.
    """
    # The first question and any unpaired actor still run the complete rule.
    # A trusted response was already checked against this boundary's readiness.
    requested = active & ~authority.terminal
    paired = previous.committed.giver == jnp.argmax(authority.cur_player_idx, -1)
    missing = requested & ~(previous.valid & paired)
    routes = state.clues.play_routes

    def calculate():
        """Read both progress fields from the original hypothetical response."""
        # This is one whole batch even if only one active history was invalid.
        passed = lifecycle.pass_clue_response(state, authority, active, topology)
        return passed.clues.play_routes.alive, passed.clues.play_routes.cursor

    def reuse():
        """Apply paired fields only in games with a real prospective question."""
        # Inactive and terminal games retain their exact original registry.
        alive = jnp.where(requested[:, None, None, None], previous.alive, routes.alive)
        cursor = jnp.where(requested[:, None, None, None, None], previous.cursor, routes.cursor)
        return alive, cursor

    alive, cursor = jax.lax.cond(missing.any(), calculate, reuse)
    progress = routes.replace(alive=alive, cursor=cursor)
    return state.replace(clues=state.clues.replace(play_routes=progress))


def prepare(state, physical, topology):
    """Resolve all seats and any pending response in the same dependency chain.

    Args:
        state: Actual tracker after the selected public event.
        physical: Freshly updated physical games.
        topology: Original Hanabi dimensions.

    Returns:
        Correct unmodified public result plus private preview premises.
    """
    # One parallel set of rounds, matching, projection and verification.
    passed, affected, blockers = _response(state, physical, topology)
    batch = affected.size
    width = min(96, batch)
    indices = jnp.nonzero(affected, size=width, fill_value=batch)[0]
    source = jnp.minimum(indices, batch - 1)
    records = _expand(state, passed, source)
    deals = _expand(physical, physical, source)
    result, donors = knowledge.prepare_ready(records, deals, topology, capture=True)
    routes = passed.clues.play_routes
    extra = indices, routes.alive, routes.cursor
    actual, boundary = response_preview.split((result, donors), extra, active_size=batch)
    alive, cursor, exact = _settle(
        state, passed, blockers, actual.ready, boundary.committed.giver)
    return actual, boundary._replace(
        covered=boundary.covered & exact, alive=alive, cursor=cursor)
