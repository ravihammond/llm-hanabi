"""Keep independent observers with any possible answer, refusal or explanation."""

import jax
import jax.numpy as jnp

from . import response_width, stage_words, window_words, workers


def _present(originals, card):
    """Check a public response against all five original stable card addresses.

    Args:
        originals: Packed stage candidate IDs, with one added to each.
        card: Stable played card ID for each physical game.

    Returns:
        Membership in each original stage regardless of progress or retirement.
    """
    # A disabled slot can still be part of a late explanation. Read all five
    # originals and reject padding, including the absent public response.
    current = (card + 1).astype(jnp.uint32)[:, None, None, None, None]
    return (window_words.matches(originals, current) != 0) & (current != 0)


def _affected(routes, event):
    """Find every observer with a public answer or possible private change.

    Args:
        routes: All original roles of each selected group and observer.
        event: Frozen selected action before updating any response.

    Returns:
        Observer jobs that could change any stored Play or Save field.
    """
    # All explanations and demonstrated deferrals need this matching rank.
    # Untrusted public completions, passed Finesses and rejected clues do too.
    identity = jnp.maximum(event.identity, 0).astype(jnp.uint32) + 1
    answered = (routes.stages & 31) == identity[:, None, None, None, None]
    answered &= event.successful[:, None, None, None, None]
    prompt = routes.stage_roles == 2
    finesse = routes.stage_roles == 3
    selected = (prompt | finesse) & event.is_play[:, None, None, None, None]
    selected &= _present(routes.originals, event.card_id)

    # A silent card can affect only its original authority's pending
    # conditional or Finesse. Keep every potential refusal and late answer.
    silence = routes.evidence_allowed[..., None] & (routes.conditional | finesse)
    needed = answered | selected | silence
    pending = routes.alive[..., None] & response_width.pending(routes)
    return jnp.any(needed & pending, (-3, -2, -1))


def schedule(bank, event, advance):
    """Run each affected observer's complete explanation and progress together.

    Args:
        bank: Original accepted and rejected records indexed in physical order.
        event: Actual public response before any new knowledge enters the bank.
        advance: The unmodified complete observer response function.

    Returns:
        Original-order response progress fields and all Save survival flags.
    """
    # Multiple observers for a game remain independent after the actor
    # certificate. No omitted observer can change a visible or private field.
    games, seats = jnp.indices(bank.accepted.shape[:2])
    play = bank.play_routes
    def full():
        """Advance every observer if the approximate filter is too broad."""
        # This is also the complete path for unpacked records.
        return workers.map_jobs(advance, games.ravel(), seats.ravel())

    if not isinstance(play, stage_words.Routes):
        return full()
    mask = _affected(play, event).ravel()
    width = (mask.size + 3) // 4
    off = jnp.cumsum(mask) - 1

    def compact():
        """Restore the original progress on every inactive observer."""
        # A padded entry never overwrites a real address, including row zero.
        index = jnp.arange(mask.size)
        slot = jnp.where(mask, off, width + index)
        rows = jnp.zeros(width, jnp.int32).at[slot].set(index, mode="drop", unique_indices=True)
        current = workers.map_jobs(advance, rows // seats.shape[1], rows % seats.shape[1])
        fields = dict(alive=play.alive, cursor=play.cursor, done=play.done,
                      fulfilled_by=play.fulfilled_by, candidate_enabled=play.candidate_enabled)
        values = jax.tree.map(lambda x: x[jnp.maximum(off, 0)], current)
        prior = jax.tree.map(lambda x: x.reshape((mask.size,) + x.shape[2:]),
                             (fields, bank.save_routes.alive))
        return workers.select_lanes(mask, values, prior)

    return jax.lax.cond(off[-1] < width, compact, full)
