# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Index each original hand once for all five public response observers."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import pallas_backend


def _playable(stack, game):
    """Give each unfinished color its one currently playable rank."""
    # Keep the spare rows out of the sum, even for an empty board.
    axis = jnp.arange(8)
    levels = jnp.minimum(axis, 4)
    values = stack[game, levels[:, None], levels[None, :]]
    heights = jnp.sum(jnp.where(axis[None, :] < 5, values, 0), 1).astype(jnp.int32)
    first = axis * 5 + jnp.minimum(heights, 4)
    words = jnp.uint32(1) << jnp.minimum(first, 24).astype(jnp.uint32)
    return jnp.sum(jnp.where((axis < 5) & (heights < 5), words, jnp.uint32(0)),
                   dtype=jnp.uint32)


def _stock(pile, stack, game):
    """Count remaining public copies and mark ranks blocked by exhaustion."""
    # Block successors within the same suit, using shifts of one, two and four.
    face = jnp.arange(32)
    safe = jnp.minimum(face, 24)
    index = jnp.arange(64)[:, None]
    data = pile[game, jnp.minimum(index, 49), safe[None, :]]
    discarded = jnp.sum(jnp.where(index < 50, data, 0), axis=0).astype(jnp.int32)
    rank = safe % 5
    played = stack[game, safe // 5, rank].astype(jnp.int32)
    total = 2 + (rank == 0).astype(jnp.int32) - (rank == 4).astype(jnp.int32)
    left = total - discarded - played
    bits = jnp.uint32(1) << face.astype(jnp.uint32)

    def word(member):
        """Retain only the 25 physical identities in the packed answer."""
        return jnp.sum(jnp.where(member & (face < 25), bits, jnp.uint32(0)),
                       dtype=jnp.uint32)

    blocked = word((played == 0) & (left <= 0))
    starts = 1 + 32 + 1024 + 32768 + 1048576
    for step in (1, 2, 4):
        mask = jnp.uint32(starts * ((1 << (5 - step)) - 1))
        blocked |= (blocked & mask) << jnp.uint32(step)
    return word(played != 0) | blocked, left


def _physical(game, hands, actor, left, capacity):
    """Remove only visibly occupied copies from the observer's paired supply."""
    # Count each seat once. Actor and observer remain concealed even on a play.
    face = jnp.arange(32)
    seats = jnp.arange(8)
    slot = jnp.arange(4)
    raw = hands[game, jnp.minimum(seats[:, None, None], 4), slot[None, :, None],
                jnp.minimum(face[None, None, :], 24)]
    held = jnp.sum(raw.astype(jnp.int32), axis=1)
    visible = (seats[None, :] < 5) & (seats[None, :] != actor)
    visible &= seats[None, :] != seats[:, None]
    counts = left[None, :] - jnp.sum(jnp.where(visible[:, :, None], held[None, :, :], 0), axis=1)
    pl.store(capacity, (game, seats[:, None], face[None, :]), counts,
             mask=(seats[:, None] < 5) & (face[None, :] < 25))
    bits = jnp.uint32(1) << face.astype(jnp.uint32)
    present = (raw != 0) & (face[None, None, :] < 25)
    return jnp.sum(jnp.where(present, bits[None, None, :], jnp.uint32(0)), axis=2,
                   dtype=jnp.uint32)


def _clear(game, outputs, actor, physical):
    """Initialize absent stable IDs before mapping the twenty present slots."""
    # The old visible tensor used seat zero, slot zero as the safe fallback for
    # missing IDs. It is masked by public membership before use in attribution.
    card = jnp.arange(64)
    observer = jnp.arange(8)
    owners, slots, literal, ready, _, _, *evidence = outputs
    for target, empty in ((owners, -1), (slots, -1), (literal, 0)):
        pl.store(target, (game, card), jnp.full((64,), empty, target.dtype), mask=card < 50)
    index = game, observer[:, None], card[None, :]
    enable = (observer[:, None] < 5) & (card[None, :] < 50)
    zeros = jnp.zeros((8, 64), jnp.uint32)
    pl.store(ready, index, zeros, mask=enable)
    if evidence:
        fallback = jnp.sum(jnp.where((observer[:, None] == 0) & (jnp.arange(4)[None, :] == 0),
                                     physical, jnp.uint32(0)), dtype=jnp.uint32)
        shown = jnp.where((actor != 0) & (observer[:, None] != 0), fallback, zeros)
        pl.store(evidence[0], index, shown, mask=enable)
        pl.store(evidence[1], index, zeros, mask=enable)
    pallas_backend.barrier()


def _publish(game, source, ready, actors, outputs, physical, support):
    """Write each occupied original address once with its reader permissions."""
    # Masked destinations are unique and past the last card even on the CPU
    # interpreter. No empty slot can overwrite another card's membership.
    hand, literal = source
    actor = actors[game]
    _clear(game, outputs, actor, physical)
    position = jnp.arange(32)
    observer = jnp.arange(8)[:, None]
    seat, slot = position // 4, position % 4
    card = hand[game, jnp.minimum(seat, 4), slot]
    valid = (position < 20) & (card >= 0)
    target = jnp.where(valid, card, 50 + position)
    owners, slots, words, stored, priority, _, *evidence = outputs
    pl.store(owners, (game, target), seat.astype(jnp.int8), mask=valid)
    pl.store(slots, (game, target), slot.astype(jnp.int8), mask=valid)
    pl.store(words, (game, target), literal[game, jnp.maximum(card, 0)], mask=valid)
    order = game, jnp.minimum(observer, 4), jnp.minimum(seat[None, :], 4), slot[None, :]
    lookup = game, observer, target[None, :]
    keep = (observer < 5) & valid[None, :]
    allowed = ready[order + (2,)]
    pl.store(stored, lookup, allowed, mask=keep)
    eligible = (allowed != 0) & (seat[None, :] == actor)
    frozen = jnp.max(jnp.where(eligible, slot[None, :], -1), axis=1)
    pl.store(priority, (game, jnp.arange(8)), frozen, mask=jnp.arange(8) < 5)
    if evidence:
        shown = physical.reshape(1, 32)
        hidden = (observer == seat[None, :]) | (actor == seat[None, :])
        visible = jnp.where(hidden, jnp.uint32(0), shown)
        reader = jnp.where(observer == seat[None, :], support[order], shown)
        pl.store(evidence[0], lookup, visible, mask=keep)
        pl.store(evidence[1], lookup, reader, mask=keep)


def _index(source, ready, actors, stack, extra, *outputs):
    """Build the shared lookup and the real action's optional supply evidence."""
    # A hypothetical clue only needs frozen priorities and current membership.
    game = pl.program_id(0)
    outputs[5][game] = _playable(stack, game)
    physical = support = None
    if extra:
        hands, support, discard, end_stack, end_discard, active = extra
        unused, left = _stock(discard, stack, game)
        dead, _ = _stock(end_discard, end_stack, game)
        outputs[8][game] = unused
        outputs[9][game] = jnp.where(active[game], dead, jnp.uint32(0))
        physical = _physical(game, hands, actors[game], left, outputs[10])
    _publish(game, source, ready, actors, outputs, physical, support)


def shared(state, before, actors, after, active, physical):
    """Reuse the hand, capacity and original-index columns of this decision.

    Args:
        state: Frozen evidence and readiness before the selected move.
        before: Original public board and hands.
        actors: One actual actor per game.
        after: Result of applying the action to the physical game.
        active: Games with a real legal event.
        physical: Original pair inventory from the pre-action grounding.

    Returns:
        Original response lookup fields with owner-indexed evidence.
    """
    # Earlier online callers may have no temporary physical frame to lend.
    if physical is None:
        return prepare(state, before, actors, selected=(after, active))

    from . import card_rules, record_geometry
    n = actors.size
    address = jax.vmap(record_geometry.current_positions)(state.hand_card_ids.reshape(n, 20)) - 1
    owners = jnp.right_shift(address, 2).astype(jnp.int8)
    slots = jnp.where(address >= 0, address & 3, -1).astype(jnp.int8)
    literal = jnp.where(address >= 0, state.literal_masks, jnp.uint32(0))

    # Keep readiness in its original observer and owner coordinates. Only
    # an active reply needs an ID lookup into this four-card reduction.
    ready = state.ready.ready_masks
    rows = ready[jnp.arange(n), :, actors, :, 2]
    priority = jnp.max(jnp.where(rows != 0, jnp.arange(4), -1), axis=-1)
    common = owners, slots, literal, ready, priority, card_rules.playable_mask(before)

    # Visibility is enforced in the reader, including the actor's hidden
    # seat. The physical budget already excluded every visible copy.
    cards = before.player_hands.reshape(n, 5, 4, 25)
    faces = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    shown = jnp.sum(jnp.where(cards != 0, faces, 0), axis=-1, dtype=jnp.uint32)
    retired = jnp.where(active, card_rules.dead_mask(after), jnp.uint32(0))
    return (*common, shown, None, card_rules.dead_mask(before), retired, physical.capacities)


def prepare(state, before, actors, *, selected=None):
    """Build original-card response tables and optional attribution data.

    Args:
        state: Current tracker with frozen actor and reader judgements.
        before: Public board and hands at the same boundary.
        actors: Canonical actor seats by game.
        selected: Resulting authority and actual legal-action mask, when known.

    Returns:
        Response lookup arrays and optional physical evidence for a real move.
    """
    # A single program per game shares physical facts across all five observers.
    n = actors.size
    shape = jax.ShapeDtypeStruct
    position = shape((n, 50), jnp.int8)
    masks = shape((n, 5, 50), jnp.uint32)
    word = shape((n,), jnp.uint32)
    fields = (position, position, shape((n, 50), jnp.uint32), masks, shape((n, 5), jnp.int32), word)
    extra = ()
    if selected is not None:
        after, active = selected
        extra = (before.player_hands.reshape(n, 5, 4, 25), state.ready.support_masks,
                 before.discard_pile.reshape(n, 50, 25), after.fireworks,
                 after.discard_pile.reshape(n, 50, 25), active)
        fields += (masks, masks, word, word, shape((n, 5, 25), jnp.int32))
    name = "hsm_response_tables" if selected is not None else "hsm_pass_tables"
    run = pallas_backend.call(_index, out_shape=fields, grid=(n,), name=name,
                              compiler_params={"triton": {"num_warps": 4, "num_stages": 1}})
    return run((state.hand_card_ids, state.literal_masks), state.ready.ready_masks,
               actors, before.fireworks, extra)
