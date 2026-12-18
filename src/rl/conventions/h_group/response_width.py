# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Limit response work to original groups that can change or explain a play."""

import jax
import jax.numpy as jnp

from . import stage_words, workers


def pending(routes):
    """Identify original stages that can still receive a public response."""
    # A retired stage can retain identity evidence without awaiting an answer.
    return (routes.stage_roles != 0) & ~routes.done & ~routes.stage_retired


def _eligible(bank, lookup, event, trusted, hypothetical):
    """Collect every group needed by any seat, including rejected readings.

    Args:
        bank: Full original Play and Save records.
        lookup: Current owner of each original physical card.
        event: Public responses before revealing or removing the played card.
        trusted: Frozen Follow verdict for actual responses.
        hypothetical: Whether this is a prospective pass.

    Returns:
        One selection mask per game, shared by actor and observer jobs.
    """
    # Pending alternatives can still change even if the clue was rejected.
    routes = bank.play_routes
    live = routes.alive & pending(routes).any(-1)
    selected = live.any((1, 3))
    if hypothetical:
        return selected

    # A demonstrated response can also narrow an older visible Play or Save
    # without a pending stage. Keep such a group even after role retirement.
    games, seats, _ = bank.accepted.shape
    focus = bank.focus_card_ids
    owner = lookup.owners[jnp.arange(games)[:, None, None], jnp.maximum(focus, 0)]
    visible = bank.accepted & (focus >= 0) & (owner >= 0)
    visible &= (owner != event.actor[:, None, None]) & (owner != jnp.arange(seats)[None, :, None])
    concrete = (live & bank.accepted[..., None] & routes.evidence_allowed).any((2, 3))
    permitted = concrete & (trusted & event.successful)[:, None]
    return selected | (visible & permitted[..., None]).any(1)


def _indices(selected, counts, seats, width):
    """Map the first selected group to zero and preserve every relative order."""
    # A prefix gives each selected group a unique destination. Padding points
    # just beyond the original bank so no scattered update can change a card.
    games, groups = selected.shape
    rows = jnp.arange(games)[:, None]
    slots = jnp.where(selected, counts - 1, width)
    original = jnp.full((games, width), groups, jnp.int32)
    original = original.at[rows, slots].set(jnp.arange(groups), mode="drop")
    return rows[..., None], jnp.arange(seats)[None, :, None], original[:, None, :]


def _compact(bank, indices, update, capture):
    """Read a shared response view and scatter only the fields it may change."""
    # A borrowed row can be read by a padded worker but cannot vote or write.
    # Ordinary play explanations were already checked against all touches.
    play = bank.play_routes
    saves = bank.save_routes
    accepted = bank.accepted[indices] & (indices[-1] < bank.accepted.shape[-1])
    subset = bank.replace(
        accepted=accepted,
        focus_card_ids=bank.focus_card_ids[indices],
        play_routes=jax.tree.map(lambda value: value[indices], play),
        save_routes=jax.tree.map(lambda value: value[indices], saves))
    routes, alive, blockers = update(subset)

    # Original IDs, labels and every unrelated field stay in their old rows.
    lanes = play.lane_words.at[indices].set(routes.lane_words, mode="drop")
    stages = play.stages.at[indices].set(routes.stages, mode="drop")
    if alive is not None:
        alive = saves.alive.at[indices].set(alive, mode="drop")
    if capture:
        empty = jnp.zeros(play.lane_words.shape, blockers.dtype)
        blockers = empty.at[indices].set(blockers, mode="drop")
    return lanes, stages, alive, blockers


def visit(bank, lookup, event, trusted, update, hypothetical, capture):
    """Keep the complete original response calculation as the overflow path.

    Args:
        bank: Unmodified observer records in physical clue order.
        lookup: Current physical membership before any card leaves the hand.
        event: Public action or hypothetical silence.
        trusted: Actual Follow flags for each game.
        update: Ordinary response calculation for one ordered bank.
        hypothetical: Whether the event is a prospective clue pass.
        capture: Whether the pass also records readiness blockers.

    Returns:
        Updated full Play routes, optional Save survival and optional blockers.
    """
    # Compact only the private five-player format. All other layouts keep
    # their own workspace and complete chronological calculation.
    play = bank.play_routes
    if not workers.parallel_tiles() or not isinstance(play, stage_words.Routes):
        return update(bank)
    selected = _eligible(bank, lookup, event, trusted, hypothetical)
    counts = jax.lax.cumsum(selected.astype(jnp.int32), axis=1)
    width = 8 if hypothetical else 12

    def compact():
        """Use one ordered selection for every seat of a game."""
        # Actor certificates keep their ordinal in every observer's view.
        indices = _indices(selected, counts, bank.accepted.shape[1], width)
        return _compact(bank, indices, update, capture)

    def full():
        """Run all original groups when any game exceeds the temporary width."""
        # Both branches carry only mutable fields through the conditional.
        routes, alive, blockers = update(bank)
        return routes.lane_words, routes.stages, alive, blockers

    lanes, stages, alive, blockers = jax.lax.cond((counts[:, -1] <= width).all(), compact, full)
    return play._replace(lane_words=lanes, stages=stages), alive, blockers
