# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Apply original clues to every card of one observer in a single JAX kernel."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import pallas_backend, uncontested
from . import hsm_types, record_geometry, supplier_kernel
from .matching_kernel import union


def _read_touches(records, shared, key, allowed, active, focus):
    """Read all four original recipients before publishing a touch.

    Args:
        records: Four retained touch fields, the proof and original card IDs.
        shared: Original physical game and clue position.
        key: Observer-specific coordinate of that clue.
        allowed: Literal domain after the focus restriction.
        active: Current card IDs with absent and inactive positions excluded.
        focus: Stable ID of the original focused card.

    Returns:
        The identity, strength, modeled belief and provenance per card.
    """
    # A touch belongs to its original stable ID even after the hand shifts.
    touched, masks, strengths, beliefs, evidence = records
    zero = jnp.zeros_like(allowed)
    word = belief = lo = hi = strength = zero
    for slot in range(4):
        match = active == touched[(*shared, slot)]
        value = masks[(*key, slot)]
        belief |= jnp.where(match, beliefs[(*key, slot)], 0)
        match &= (allowed & value) != 0
        word |= jnp.where(match, value, 0)
        rank = strengths[(*key, slot)].astype(jnp.uint32)
        strength = jnp.maximum(strength, jnp.where(match, rank, 0))
        if len(evidence.shape) == 5:
            lo |= jnp.where(match, evidence[(*key, slot, 0)], 0)
            hi |= jnp.where(match, evidence[(*key, slot, 1)], 0)
    if len(evidence.shape) == 4:
        # The caller already includes each matched card's own stable ID.
        extra = (word != 0) & (active == focus)
        lo = jnp.where(extra, evidence[(*key, 0)], 0)
        hi = jnp.where(extra, evidence[(*key, 1)], 0)
    return word, strength, belief, lo, hi


def _accepted(accepted, game, observer, count):
    """Gather the observer's admitted clues in their original positions."""
    # An ignored clue cannot restrict a word or supply any retained evidence.
    slots = jnp.arange(64)
    width = accepted.shape[-1]
    keep = (slots < count) & accepted[game, observer, jnp.minimum(slots, width - 1)]
    bits = jnp.uint32(1) << (slots & 31).astype(jnp.uint32)
    groups = (union(jnp.where(keep & (slots < 32), bits, 0), 0),
              union(jnp.where(keep & (slots >= 32), bits, 0), 0))
    return groups, jnp.sum(keep.astype(jnp.int32))


def _kernel(inputs, rows, dependencies, retained, risk):
    """Keep all continuing card words in the same GPU program across clues.

    Args:
        inputs: Original actors, card positions, literals and accepted clues.
        rows: Final identity masks, promises, beliefs and useful-card flags.
        dependencies: Two original-card membership words per current position.
        retained: Whether any group still contributes an original card fact.
        risk: Shared observer restrictions for ordinary and clue readers.
    """
    # Each program owns the twenty stable card positions of one observer.
    raw, cards, bits, count, seats, accepted, focus, masks, positives, touches, table, position, ground = inputs
    game, column = pl.program_id(0), pl.program_id(1)
    observer = seats[game, column]
    slot = jnp.arange(32)
    here = slot < 20
    ids = pl.load(cards, (game, slot), mask=here, other=-1)
    lo = pl.load(bits, (game, slot, 0), mask=here, other=0)
    hi = pl.load(bits, (game, slot, 1), mask=here, other=0)
    words = pl.load(raw, (game, column, slot), mask=here, other=0)
    zero = jnp.zeros_like(words)

    def apply(group, state):
        """Respect the exact order of narrowing, touches, then strong evidence."""
        # An absent card can never match a stored padding position.
        allowed, useful, belief, strong, first, second, alive = state
        key = game, observer, group
        valid = ids >= 0
        if table is None:
            meaning, useful_mask = masks[key], positives[key]
        else:
            # The index already holds both reading masks. Its last word
            # also remembers whether any original supplier survives.
            packed = table[game, column, group, 0]
            meaning = record_geometry._permission(packed, 0)
            status = table[game, column, group, 7]
            useful_mask = status & jnp.uint32((1 << 25) - 1)
            alive |= (status >> jnp.uint32(31)) != 0
        applies = valid & (ids == focus[key]) & (meaning != 0)
        positive = jnp.where(applies, useful_mask, 0)
        allowed &= jnp.where(applies, meaning, hsm_types.FULL_IDENTITY_MASK)
        active = jnp.where(valid, ids, -2)
        def collect():
            """Read only records with a possible positive touch or belief."""
            # The corresponding stable card must still be held by this game.
            return _read_touches(touches, (game, group), key, allowed, active, focus[key])

        if table is None:
            match, strength, marked, a, b = collect()
        else:
            touched = (packed >> jnp.uint32(31)) != 0
            match, strength, marked, a, b = jax.lax.cond(
                touched, collect, lambda: (zero,) * 5)
        allowed &= jnp.where(match != 0, match, hsm_types.FULL_IDENTITY_MASK)
        useful |= positive | jnp.where(strength != 0, match, 0)
        known = (strength == 2) | ((allowed != 0) & ((allowed & ~positive) == 0))
        live = applies | (match != 0)
        first |= a | jnp.where(live, lo, 0)
        second |= b | jnp.where(live, hi, 0)
        return allowed, useful, belief | marked, strong | known, first, second, alive | live

    initial = words, zero, zero, zero != 0, zero, zero, zero != 0
    groups, length = _accepted(accepted, game, observer, count[game].astype(jnp.int32))
    result = supplier_kernel.chronological(groups, length, apply, initial)
    _write(result, rows, dependencies, retained, game, column, slot, here)
    if risk is not None:
        pallas_backend.barrier()
        uncontested.publish(rows[0], accepted, table, position, ground, game, column, observer, risk)


def _write(result, rows, dependencies, retained, game, column, slot, here):
    """Publish every final unary decision before classifying the history."""
    # Later offer bounds require the final order-sensitive unary domain.
    for index in range(4):
        pl.store(rows[index], (game, column, slot), result[index], mask=here)
    for index in range(2):
        pl.store(dependencies, (game, column, slot, index), result[4 + index], mask=here)
    retained[game, column] = jnp.max(result[-1].astype(jnp.int32)) != 0


def apply(base, cards, bits, seats, clues, table=None, position=None, ground=None):
    """Run one chronological pass across all original observer hands.

    Args:
        base: Initial public literals and retained supplier relations.
        cards: Stable card IDs for all twenty current slots per game.
        bits: Original-card membership for those same positions.
        seats: Actual physical observer seats in the requested profile.
        clues: Packed training ledger in the original game and seat order.
        table: Shared immutable focus and supplier status for each group.
        position: Physical location of this focus or minus one after departure.
        ground: Full original physical frames for the observer certificate.

    Returns:
        The combined unary facts and all surviving supplier relations.
    """
    # Keep the established support and dependency layout for subsequent rules.
    fields = clues.touched_card_ids, clues.touch_masks, clues.touch_strength
    touches = fields + (clues.touch_belief_masks, clues.touch_dependencies)
    count = jnp.minimum(clues.count, clues.accepted.shape[-1])
    masks = (clues.focus_masks, clues.active_focus_masks) if table is None else (None, None)
    inputs = (base.raw, cards, bits, count, seats, clues.accepted, clues.focus_card_ids,
              *masks, touches, table, position, ground)
    shape = jax.tree.map(lambda value: jax.ShapeDtypeStruct(value.shape, value.dtype),
                         (base[:4], base.dependencies, base.retained))
    risk = jax.ShapeDtypeStruct((*seats.shape, 2), jnp.uint32) if ground is not None else None
    run = pallas_backend.call(_kernel, out_shape=(*shape, risk), grid=seats.shape,
                         compiler_params={"triton": {"num_warps": 1, "num_stages": 1}},
                         name="hsm_original_clues")
    values, evidence, live, risk = run(inputs)
    return type(base)(*values, evidence, live | base.retained, risk)
