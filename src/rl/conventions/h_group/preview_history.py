# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep the parts of a committed boundary that the next clue can borrow."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import clue_sources, record_geometry


class _Hand(NamedTuple):
    """Keep one concealed hand's words, proofs and independent certificates."""

    support: jax.Array
    dependencies: jax.Array
    sources: clue_sources.SourceProofs


class PreviewHistory(NamedTuple):
    """Carry only the consumed slices, with games first in every field.

    Attributes:
        giver: Physical seat expected to act next in each game.
        valid: Whether a complete physical preparation supplied this row.
        support: Final ordinary owner hands before the last cohort decision.
        dependencies: The proof behind each of those owner cards.
        concealed: Each observer's own hand in the expected giver's frame.
        stages: Each observer's own hand after each of the four SELF rounds.
        feasible: Original semantic feasibility by observer and owner.
        simplified: Original withdrawals before final cohort simplification.
        base: Original chronological facts after the exact response.
        counts: Ordinary SELF certificates before the first deduction round.
        shared: Original window facts for the next complete training preview.
    """

    giver: jax.Array
    valid: jax.Array
    support: jax.Array
    dependencies: jax.Array
    concealed: _Hand
    stages: _Hand
    feasible: jax.Array
    simplified: jax.Array
    base: object
    counts: clue_sources.SourceProofs
    shared: object | None = None


def _empty_hand(shape):
    """Allocate empty hand words and their corresponding proof fields.

    Args:
        shape: Game, observer and slot dimensions with any intervening rounds.

    Returns:
        An empty hand with the same leaf types as a later capture.
    """
    # Every identity and both sets of original-card dependencies start empty.
    words = jnp.zeros(shape, jnp.uint32)
    proof = jnp.zeros(shape + (2,), jnp.uint32)
    sources = clue_sources.SourceProofs(words, proof, proof, jnp.zeros(shape, bool))
    return _Hand(words, proof, sources)


def empty(batch, players, hand):
    """Start a training batch without borrowing results from another game.

    Args:
        batch: Number of parallel games.
        players: Number of physical seats per game.
        hand: Number of positions in each player's hand.

    Returns:
        An invalid history for each game until its first complete preparation.
    """
    # The first preview takes the existing ordinary path. Later captures have
    # identical shapes, so the training carry needs no change of structure.
    from . import knowledge

    scopes = (batch, players, players)
    words = jnp.zeros((batch, players, players * hand), jnp.uint32)
    evidence = jnp.zeros(words.shape + (2,), jnp.uint32)
    base = knowledge.BaseFacts(words, words, words, words != 0, evidence,
                               jnp.zeros((batch, players), bool))
    return PreviewHistory(
        jnp.full(batch, -1, jnp.int32), jnp.zeros(batch, bool),
        jnp.zeros(scopes + (hand,), jnp.uint32),
        jnp.zeros(scopes + (hand, 2), jnp.uint32),
        _empty_hand((batch, players, hand)), _empty_hand((batch, players, 4, hand)),
        jnp.zeros(scopes, bool), jnp.zeros(scopes, bool), base,
        knowledge.empty_sources(words.shape))


def _indices(observers, giver, players, hand):
    """Locate every original hand used by a later preview.

    Args:
        observers: Physical observer seats for each game and local column.
        giver: Expected actor of each game, in physical seat order.
        players: Number of modeled owners.
        hand: Number of slots per hand.

    Returns:
        Index tuples for the owner hands, concealed observer and SELF history.
    """
    # Permission evidence belongs to each modeled owner. Only the observer's
    # own cards can also need the giver's concealed identity and its proof.
    slots = jnp.arange(hand)
    owners = jnp.arange(players)[:, None]
    owned = (slice(None), slice(None), owners, owners * hand + slots)
    games, columns = jnp.indices(observers.shape)
    rows = games[..., None], columns[..., None]
    cards = observers[..., None] * hand + slots
    concealed = (*rows, giver.reshape((-1, 1, 1)), cards)
    # An original SELF round can only be imported on these same outer cards.
    return owned, concealed, (slice(None), *rows, cards)


def capture(context, giver):
    """Extract the next clue's donor inputs from an ordinary full preparation.

    Args:
        context: Validated full-observer context before the cohort projection.
        giver: Physical seats acting on the prepared boundary, one per game.

    Returns:
        Game-first donor slices and immutable original window facts.
    """
    # The final owner support includes the last match. Its proof can differ
    # from every intermediate stage even when the displayed words coincide.
    batch, players = context.observer_ids.shape
    hand = context.support.shape[-1] // players
    giver = jnp.asarray(giver, jnp.int32).reshape((batch,))
    owned, concealed, stages = _indices(context.observer_ids, giver, players, hand)

    def read_giver(field):
        """Select the observer's concealed cards in the next giver's frame."""
        # Keep the identity, its dependencies and the independent reader set.
        return field[concealed]

    def read_stage(field):
        """Move the four SELF rounds behind the game and observer axes."""
        # The caller can now permute or reset a whole game in one operation.
        return jnp.moveaxis(field[stages], 0, 2)

    final = _Hand(context.support, context.dependencies, context.sources)
    history = _Hand(context.self_support, context.self_dependencies, context.self_sources)
    return PreviewHistory(
        giver, jnp.all(context.physical.feasible, -1),
        context.support[owned], context.dependencies[owned],
        jax.tree.map(read_giver, final), jax.tree.map(read_stage, history),
        context.feasible, context.simplified, context.base, context.self_count_sources,
        record_geometry.share_windows(context.geometry))


def _restore(snapshot, data, giver):
    """Restore only the original inputs consumed by unchanged clue previews.

    Args:
        snapshot: Previous full preparation aligned with the games and giver.
        data: Records, physical frames, unary facts, inputs, geometry and seats.
        giver: Same next physical seats used during capture.

    Returns:
        Candidate input context for the full observer set.
        Replace changed readers and apply committed simplification before use.
    """
    from . import knowledge

    # Only a full shared queue can borrow from this game-first training carry.
    # The caller replaces every affected row before any reader consumes it.
    _, physical, base, inputs, geometry, observers = data
    players = observers.shape[-1]
    hand = snapshot.support.shape[-1]

    # Put hand positions on their own axis so each consumer can select
    # its original slots directly without a full clearing and scatter pass.
    seats = jnp.arange(players)
    owned = seats[:, None] == seats
    outside = observers[..., None] == seats
    acting = (giver.reshape((-1, 1)) == seats)[:, None, :, None]
    concealed = acting & outside[:, :, None]

    def place(mask, field, original=None):
        """Broadcast an original hand into eligible owner positions."""
        # Each trailing word or proof pair belongs to the same physical slot.
        seat_axis = mask.ndim - 1
        tail = field.shape[seat_axis:]
        shape = mask.shape[:-1] + (players * hand,) + tail[1:]
        eligible = mask.reshape(mask.shape + (1,) * len(tail))
        hand_rows = jnp.expand_dims(field, seat_axis)
        prior = jnp.zeros((), field.dtype) if original is None else original.reshape(
            mask.shape + tail)
        return jnp.where(eligible, hand_rows, prior).reshape(shape)

    def restore_source(field):
        """Restore each observer's concealed cards in the giver's frame."""
        # A hand belongs to the giver before the owner dimension is broadcast.
        return place(concealed, field[:, :, None])

    def restore_stage(field):
        """Keep the four immutable rounds in their original order."""
        # One observer hand is present per frozen stage.
        slots = jnp.broadcast_to(outside, (field.shape[2],) + outside.shape)
        return place(slots, jnp.moveaxis(field, 2, 0))

    def restore_owner(ground, table, hidden):
        """Apply the owned hand then the giver even when the two coincide."""
        # The concealed words take precedence for overlapping cards.
        all_owners = jnp.broadcast_to(owned, concealed.shape)
        values = place(all_owners, table, ground)
        return place(concealed, hidden[:, :, None], values)

    hidden = snapshot.concealed
    words = restore_owner(inputs.ground, snapshot.support, hidden.support)
    proof = restore_owner(inputs.original_dependencies, snapshot.dependencies,
                          hidden.dependencies)
    history = jax.tree.map(restore_stage, snapshot.stages)
    # Use the ordinary certificates computed before this exact response's
    # deduction rounds. The refresh below replaces every stale row in full.
    counts = snapshot.counts
    return knowledge.PreparedContext(
        physical, base, inputs, words, proof,
        jax.tree.map(restore_source, hidden.sources), *history, counts,
        snapshot.feasible, observers, snapshot.simplified, geometry)


def _merge(current, indices, updated):
    """Replace freshly derived evidence without scattering unchanged geometry.

    Args:
        current: Donor context containing placeholders for the selected games.
        indices: Selected games, with padding one past the final game.
        updated: Complete deductions for the selected games.

    Returns:
        Fresh results at every selected row in the original game order.
    """
    def replace(old, new):
        """Update a game-first result, dropping writes for unused positions."""
        # Each real game occurs exactly once in this compact selection.
        return old.at[indices].set(new, mode="drop")

    def replace_stage(old, new):
        """Update all four rounds of a selected game's SELF evidence."""
        # These fields place rounds before games in the temporary context.
        return old.at[:, indices].set(new, mode="drop")

    # Physical frames, raw premises and geometry are already current. Only
    # derived evidence needs to be restored at the selected game positions.
    return current._replace(
        support=replace(current.support, updated.support),
        dependencies=replace(current.dependencies, updated.dependencies),
        sources=jax.tree.map(replace, current.sources, updated.sources),
        self_support=replace_stage(current.self_support, updated.self_support),
        self_dependencies=replace_stage(
            current.self_dependencies, updated.self_dependencies),
        self_sources=jax.tree.map(
            replace_stage, current.self_sources, updated.self_sources),
        self_count_sources=jax.tree.map(
            replace, current.self_count_sources, updated.self_count_sources),
        feasible=replace(current.feasible, updated.feasible),
        simplified=replace(current.simplified, updated.simplified))


def refresh(snapshot, acting, changes, data, derive):
    """Reuse committed donors only while every premise of a game still holds.

    Args:
        snapshot: Inputs saved beside the preceding real training transition.
        acting: One-hot acting seats on the physical boundary.
        changes: Observers changed by passing and games requesting a preview.
        data: Current game-first inputs for the ordinary deduction.
        derive: Shared deduction over a whole set of game rows.

    Returns:
        The donor inputs needed by the selected clues and discard questions.
    """
    from . import knowledge, prospective

    # Passing a clue can move a cursor or end an interpretation. Recompute
    # the whole game if any observer changed, the expected giver differs, or
    # a physical failure or uninitialized snapshot prevents safe reuse.
    changed, requested = changes
    giver = jnp.argmax(acting, -1)
    affected = jnp.any(changed, -1) | ~snapshot.valid | (snapshot.giver != giver)
    affected |= ~jnp.all(data[1].feasible, -1)
    affected &= requested
    width = prospective.projection_width(affected.size)

    def sparse():
        """Refresh all affected games together at the sparse projection width."""
        # An unchanged preview needs only the saved slices and current counts.
        current = _restore(snapshot, data, giver)

        def replace_affected():
            """Derive the affected games once before merging their full results."""
            # Padding can read a real row, but its write destination is absent.
            games = jnp.nonzero(affected, size=width, fill_value=affected.size)[0]
            inputs = knowledge.select_inputs(data, jnp.minimum(games, affected.size - 1))
            return _merge(current, games, derive(*inputs))

        return jax.lax.cond(jnp.any(affected), replace_affected, lambda: current)

    # A busier turn takes one full-width pass, with no partial second wave.
    return jax.lax.cond(affected.sum() <= width, sparse, lambda: derive(*data))


def premises(snapshot, acting, changes, calculate):
    """Reuse original facts only when every requested preview is current.

    Args:
        snapshot: Saved facts for these exact committed or passed histories.
        acting: Players asking about this boundary.
        changes: Remaining affected observers and active games.
        calculate: Ordinary chronological calculation for a cold or stale turn.

    Returns:
        The facts preceding owner-specific physical and semantic deductions.
    """
    # Reuse needs the same actor and the full response. A missed cursor or
    # newly withdrawn meaning can change even the earliest surviving touch.
    changed, requested = changes
    paired = snapshot.giver == jnp.argmax(acting, -1)
    stale = ~snapshot.valid | ~paired | changed.any(-1)
    return jax.lax.cond((stale & requested).any(), calculate, lambda: snapshot.base)
