# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Apply the public five-seat turn to original card addresses in one program."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import hsm_types, pallas_backend, records


class _Board(NamedTuple):
    """Only the physical fields that can justify a public transition."""

    actor: jax.Array
    terminal: jax.Array
    cards: jax.Array
    fireworks: jax.Array
    before: jax.Array
    after: jax.Array


class Projection(NamedTuple):
    """Retain the selected reveal before applying the updated public facts."""

    event: hsm_types.PublicCardEvent
    active: jax.Array
    clue: jax.Array
    registry: hsm_types.InitialRecords


def _first_maximum(values, real):
    """Preserve the authority's first-index tie break on a padded row."""
    # Compare only the original positions, including all-zero rows.
    positions = jnp.arange(values.size)
    score = jnp.where(positions < real, values.astype(jnp.float32), -jnp.inf)
    return jnp.min(jnp.where(score == jnp.max(score), positions, values.size))


def _event(board, hand, action, legal, game):
    """Identify the single departing card, if any, before shifting its hand."""
    # Read only the selected card. No concealed face is published by a clue.
    seats = jnp.arange(8)
    actor = _first_maximum(board.actor[game, jnp.minimum(seats, 4)], 5)
    slot = action % 4
    card = hand[game, actor, slot]
    active = legal & ~board.terminal[game] & (action >= 0) & (action < 48)
    present = active & (action < 8) & (card >= 0)
    faces = jnp.minimum(jnp.arange(32), 24)
    identity = _first_maximum(board.cards[game, actor, slot, faces], 25)
    row = board.fireworks[game, identity // 5, jnp.minimum(seats, 4)]
    height = jnp.sum(jnp.where(seats < 5, row, 0).astype(jnp.int32))
    success = present & (action >= 4) & (height == identity % 5)
    drawn = present & (board.after[game] > board.before[game])
    event = hsm_types.PublicCardEvent(
        actor, slot, jnp.where(present, card, -1), jnp.where(present, identity, -1),
        jnp.where(drawn, board.before[game].astype(jnp.int32), -1), present, success)
    return event, active, active & (action >= 8)


def _move(hand, event, game):
    """Close the departing slot and append a draw to the surviving cards."""
    # The same stable addresses still own every permission and clue.
    positions = jnp.arange(4)
    source = jnp.minimum(positions + (positions >= event.slot), 3)
    moved = jnp.where(positions < 3, hand[game, event.actor, source], -1)
    last = jnp.minimum(jnp.sum((moved >= 0).astype(jnp.int32)), 3)
    moved = jnp.where((positions == last) & (event.drawn_card_id >= 0),
                      event.drawn_card_id, moved)
    seats = jnp.arange(8)[:, None]
    original = hand[game, jnp.minimum(seats, 4), positions[None, :]]
    return jnp.where(event.active & (seats == event.actor), moved[None, :], original)


def _touches(board, hand, action, actor, game):
    """Identify positive and negative literal information from the physical clue."""
    # Each legal clue names one other seat and one color or rank.
    code = jnp.clip(action - 8, 0, 39)
    target = (actor + 1 + (code % 20) // 5) % 5
    face = jnp.arange(32)
    member = jnp.where(code < 20, face // 5, face % 5) == code % 5
    mask = jnp.sum(jnp.where((face < 25) & member, jnp.uint32(1) << face.astype(jnp.uint32),
                             jnp.uint32(0)), dtype=jnp.uint32)
    slots = jnp.arange(4)
    raw = board.cards[game, target, slots[:, None], jnp.minimum(face[None, :], 24)]
    touched = (raw != 0) & member[None, :] & (face[None, :] < 25)
    return hand[game, target, slots], jnp.max(touched.astype(jnp.int32), 1) != 0, mask


def _apply(before, board, game, action, event, clue):
    """Preserve prior literal restrictions and record this turn's public facts."""
    # A legal clue restricts every original recipient, including untouched cards.
    hand = before.hand_card_ids
    dealt = _move(hand, event, game)
    card = jnp.arange(64)
    safe = jnp.minimum(card, 49)
    shown = before.revealed_identities[game, safe]
    shown = jnp.where(card == event.card_id, event.identity, shown)
    literal = before.literal_masks[game, safe]
    literal = jnp.where(card == event.drawn_card_id, jnp.uint32(hsm_types.FULL_IDENTITY_MASK), literal)
    positive = before.literal_positive[game, safe]
    recipient, touched, mask = _touches(board, hand, action, event.actor, game)
    named = clue & (card[:, None] == recipient[None, :])
    hit = jnp.max((named & touched[None, :]).astype(jnp.int32), 1) != 0
    keep = jnp.where(hit, mask, ~mask)
    literal = jnp.where(jnp.max(named.astype(jnp.int32), 1) != 0, literal & keep, literal)
    return dealt, literal, positive | hit, shown


def _new_deal(fresh, game):
    """Initialize the new game from only the public clue indicators."""
    # Colors and ranks have the same five-column geometry in standard play.
    knowledge, colors, ranks = fresh
    card = jnp.arange(64)
    values = jnp.arange(32)
    table = knowledge[game, jnp.minimum(card[:, None], 19), jnp.minimum(values[None, :], 24)]
    present = (values[None, :] < 25) & (table != 0)
    bits = jnp.uint32(1) << values.astype(jnp.uint32)
    masks = jnp.sum(jnp.where(present, bits[None, :], jnp.uint32(0)), axis=1, dtype=jnp.uint32)
    masks = jnp.where(card < 20, masks, jnp.uint32(hsm_types.FULL_IDENTITY_MASK))
    axis = game, jnp.minimum(card[:, None], 19), jnp.minimum(jnp.arange(8)[None, :], 4)
    clued = (colors[axis] != 0) | (ranks[axis] != 0)
    positive = (jnp.max(clued.astype(jnp.int32), 1) != 0) & (card < 20)
    return jnp.arange(32).reshape(8, 4), masks, positive, jnp.full((64,), -1, jnp.int32)


def _advance(before, board, actions, legal, resets, fresh, output):
    """Move a game once while retaining the previous verdict's public reveal."""
    # A terminal move still has a verdict even when a new deal replaces it.
    game = pl.program_id(0)
    action = actions[game].astype(jnp.int32)
    event, active, clue = _event(board, before.hand_card_ids, action, legal[game], game)
    for target, value in zip(jax.tree.leaves(output.event), jax.tree.leaves(event), strict=True):
        target[game] = value
    output.active[game] = active
    output.clue[game] = clue
    hand, masks, positive, shown = jax.lax.cond(
        resets[game], lambda: _new_deal(fresh, game),
        lambda: _apply(before, board, game, action, event, clue))
    seats, slots = jnp.arange(8)[:, None], jnp.arange(4)[None, :]
    pl.store(output.registry.hand_card_ids, (game, seats, slots), hand, mask=jnp.broadcast_to(seats < 5, hand.shape))
    cards = jnp.arange(64)
    registry = output.registry
    for target, field in ((registry.literal_masks, masks), (registry.literal_positive, positive),
                          (registry.revealed_identities, shown)):
        pl.store(target, (game, cards), field, mask=cards < 50)


def project(state, before, after, actions, legal, resets):
    """Read a genuine public event and publish its stable-card result.

    Args:
        state: Current immutable private tracker.
        before: Authority before the selected action.
        after: Resulting board including any fresh deals.
        actions: Canonical selected actions.
        legal: Frozen physical legality.
        resets: Lanes receiving a new deal.

    Returns:
        Public action, legality, clue and updated registry in game order.
    """
    # The physical system exposes only the current seats' public knowledge.
    batch = actions.size
    registry = hsm_types.InitialRecords(state.hand_card_ids, state.literal_masks,
                                        state.literal_positive, state.revealed_identities)
    board = _Board(before.cur_player_idx, before.terminal,
                   before.player_hands.reshape(batch, 5, 4, 25), before.fireworks,
                   before.num_cards_dealt, after.num_cards_dealt)
    fresh = (after.card_knowledge.reshape(batch, 20, 25),
             after.colors_revealed.reshape(batch, 20, 5), after.ranks_revealed.reshape(batch, 20, 5))
    word = jax.ShapeDtypeStruct((batch,), jnp.int32)
    bit = jax.ShapeDtypeStruct((batch,), jnp.bool_)
    event = hsm_types.PublicCardEvent(word, word, word, word, word, bit, bit)
    shapes = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), registry)
    output = Projection(event, bit, bit, shapes)
    run = pallas_backend.call(_advance, out_shape=(output,), grid=(batch,), name="hsm_public_turn",
                              compiler_params={"triton": {"num_warps": 2, "num_stages": 1}})
    return run(registry, board, actions, legal, resets, fresh)[0]


def publish(state, projection, reset, topology):
    """Pair the updated card registry with the final clue history."""
    # A new deal also clears the prior game's operational flags.
    data = projection.registry
    return state.replace(hand_card_ids=data.hand_card_ids, literal_masks=data.literal_masks,
                         literal_positive=data.literal_positive,
                         revealed_identities=data.revealed_identities,
                         clues=records.reset(state.clues, reset, topology),
                         early_game=state.early_game | reset[:, None],
                         capacity_overflow=state.capacity_overflow & ~reset,
                         unresolved=state.unresolved & ~reset)
