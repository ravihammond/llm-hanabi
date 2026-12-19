# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Use one physical hand reading for all three original Save classes."""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
import jax.numpy as jnp

from . import pallas_backend
from . import clue_rules, duplicates, records, save_rules
from .matching_kernel import union


def _blockers(rows, source):
    """Read protected copies and established first-rank promises."""
    # Only a card outside Chop can independently block a second copy.
    other, outside, visible, away, ready, owned, required, gotten, play = rows
    exact = other & duplicates.singleton(source)
    copies = union(jnp.where(exact & away, source, 0), 0)
    witnessed = outside & ((source & visible & play) != 0)
    before = exact & gotten & (ready | witnessed)
    ones = jnp.uint32(sum(1 << (5 * color) for color in range(5)))
    predecessor = union(jnp.where(before, source, 0), 0)
    playable = union(jnp.where(owned & ready, source, 0), 0)
    waiting = union(jnp.where(owned & ~ready, source, 0), 0)
    predecessor |= required & playable & ~waiting
    return copies | ((predecessor & ones) << jnp.uint32(1))


def _protected(facts, original, chops, receiving, key):
    """Read each physical card once for the giver and receiver."""
    # A concealed source contributes only through the listener's own facts.
    game, column = key
    positions = jnp.arange(32)
    cards = jnp.minimum(positions, 19)
    index = game, column, cards
    owner = cards // 4
    hand = game, column, owner, cards % 4
    actor = facts.giver[key]
    recipient = facts.target[key]
    other = (positions < 20) & (facts.cards[index] >= 0) & (positions != facts.focus[key])
    outside = (owner != actor) & (owner != recipient)
    shown = facts.visible[index] & facts.sources[index]
    away = positions % 4 != chops[game, owner]
    support = original.support_masks[hand]
    good = original.good_touch_masks[hand]
    playable = facts.playable[key]
    ready = clue_rules._contained(support, playable) | clue_rules._contained(good, playable)
    focus = original.focus_plays
    role = original.role_masks[(*hand, 0)]
    ordinary = ((support & ~role) == 0) & (focus.waiting_masks[hand] == 0)
    play = jnp.where(ordinary, focus.ready_masks[hand] & ~focus.blocked_masks[hand], 0)
    gotten = facts.gotten[index]
    owned = other & gotten & (owner == actor)
    required = original.required_masks[game, column, actor]
    rows = other, outside, shown, away, ready, owned, required, gotten, play
    source = jnp.where(owner == actor, facts.support[index],
                       jnp.where(owner == recipient, facts.conditioned[index],
                                 facts.conditioned_sources[index]))
    blocked = _blockers(rows, source)
    visible = jnp.uint32(0) if receiving is None else _blockers(rows, receiving[index])
    return blocked, visible

def _kernel(facts, original, chops, receiving, details, masks, receivers, names, kinds):
    """Pack the original five Save identities in their public order."""
    # All three classes share the same live, useful focus on Chop.
    column, game = pl.program_id(0), pl.program_id(1)
    key = game, column
    focus, eligible, remaining, values = details
    blocked, visible = _protected(facts, original, chops, receiving, key)
    receivers[key] = visible
    on_chop = focus[key] == chops[game, facts.target[key]]
    slot = jnp.maximum(focus[key], 0)
    useful = eligible[game, column, slot]
    future = facts.domain[key] & ~facts.playable[key]
    candidates = jnp.where(on_chop, future & useful, 0)
    lane = jnp.arange(32)
    identity = jnp.minimum(lane, 24)
    rank = identity % 5
    count = remaining[game, identity]
    height = facts.heights[game, column, identity // 5]
    clue = facts.kind[key] == 1
    five = clue & (values[game] == 4) & (rank == 4)
    two = clue & (values[game] == 1) & (rank == 1) & (count == 2) & (height == 0)
    bits = jnp.uint32(1) << identity.astype(jnp.uint32)
    two &= (blocked & bits) == 0
    valid = (lane < 25) & ((candidates & bits) != 0)
    valid &= five | two | ((rank != 4) & (count == 1))
    mask = union(jnp.where(valid, bits, 0), 0)
    masks[key] = mask
    # The identity's position is the number of smaller admitted identities.
    offset = jax.lax.population_count((mask & (bits - jnp.uint32(1))).astype(jnp.int32))
    slots = jnp.arange(8)
    match = valid[:, None] & (offset[:, None] == slots[None, :])
    role = jnp.where(five, 3, jnp.where(two, 4, 5))
    result = jnp.max(jnp.where(match, identity[:, None], -1), 0)
    labels = jnp.max(jnp.where(match, role[:, None], 0), 0)
    pl.store(names, (*key, slots), result, mask=slots < 5)
    pl.store(kinds, (*key, slots), labels, mask=slots < 5)


def settle(state, context, facts, useful):
    """Classify the protected recipient without expanding evidence by identity.

    Args:
        state: Original tracker with one private record bank per game.
        context: Shared recipient facts from before resolving new meanings.
        facts: Original supplier and ownership inputs.
        useful: Useful touch masks after the independent side waiver.

    Returns:
        Named Save records with their separate receiver exclusions.
    """
    # Preserve the actor-only form when an alternative never reaches a receiver.
    shape = facts.domain.shape
    hand = jax.ShapeDtypeStruct(shape + (5,), jnp.int32)
    word = jax.ShapeDtypeStruct(shape, jnp.uint32)
    receiver = clue_rules._receiver_save_sources(context)
    details = context.focus_slots, useful, context.remaining, context.clue.value
    run = pallas_backend.call(
        _kernel, out_shape=(word, word, hand, hand), grid=shape[::-1], name="hsm_named_saves",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    masks, excluded, identities, roles = run(
        facts, context.original_ready, clue_rules._all_chop_slots(state), receiver, details)
    routes = records.make_save_routes(identities, roles, identities >= 0)
    return save_rules.SaveResult(routes, masks, jnp.zeros_like(masks),
                                 None if receiver is None else excluded)
