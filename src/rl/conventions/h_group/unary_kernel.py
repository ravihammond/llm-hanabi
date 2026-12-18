# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Apply original clues to every card of one observer in a single JAX kernel."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from . import hsm_types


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


def _kernel(inputs, rows, dependencies, retained):
    """Keep all continuing card words in the same GPU program across clues.

    Args:
        inputs: Original actors, card positions, literals and accepted clues.
        rows: Final identity masks, promises, beliefs and useful-card flags.
        dependencies: Two original-card membership words per current position.
        retained: Whether any group still contributes an original card fact.
    """
    # Each program owns the twenty stable card positions of one observer.
    raw, cards, bits, count, seats, accepted, focus, masks, positives, touches = inputs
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
        valid = accepted[key] & (ids >= 0)
        meaning = masks[key]
        applies = valid & (ids == focus[key]) & (meaning != 0)
        positive = jnp.where(applies, positives[key], 0)
        allowed &= jnp.where(applies, meaning, hsm_types.FULL_IDENTITY_MASK)
        active = jnp.where(valid, ids, -2)
        match, strength, marked, a, b = _read_touches(
            touches, (game, group), key, allowed, active, focus[key])
        allowed &= jnp.where(match != 0, match, hsm_types.FULL_IDENTITY_MASK)
        useful |= positive | jnp.where(strength != 0, match, 0)
        known = (strength == 2) | ((allowed != 0) & ((allowed & ~positive) == 0))
        live = applies | (match != 0)
        first |= a | jnp.where(live, lo, 0)
        second |= b | jnp.where(live, hi, 0)
        return allowed, useful, belief | marked, strong | known, first, second, alive | live

    initial = words, zero, zero, zero != 0, zero, zero, zero != 0
    result = jax.lax.fori_loop(0, count[()], apply, initial)
    for index in range(4):
        pl.store(rows[index], (game, column, slot), result[index], mask=here)
    for index in range(2):
        pl.store(dependencies, (game, column, slot, index), result[4 + index], mask=here)
    retained[game, column] = jnp.max(result[-1].astype(jnp.int32)) != 0


def apply(base, cards, bits, seats, clues):
    """Run one chronological pass across all original observer hands.

    Args:
        base: Initial public literals and retained supplier relations.
        cards: Stable card IDs for all twenty current slots per game.
        bits: Original-card membership for those same positions.
        seats: Actual physical observer seats in the requested profile.
        clues: Packed training ledger in the original game and seat order.

    Returns:
        The combined unary facts and all surviving supplier relations.
    """
    # Keep the established support and dependency layout for subsequent rules.
    fields = clues.touched_card_ids, clues.touch_masks, clues.touch_strength
    touches = fields + (clues.touch_belief_masks, clues.touch_dependencies)
    count = jnp.minimum(jnp.max(clues.count), clues.accepted.shape[-1])
    inputs = (base.raw, cards, bits, count, seats, clues.accepted, clues.focus_card_ids,
              clues.focus_masks, clues.active_focus_masks, touches)
    shape = jax.tree.map(lambda value: jax.ShapeDtypeStruct(value.shape, value.dtype),
                         (base[:4], base.dependencies, base.retained))
    run = pl.pallas_call(_kernel, out_shape=shape, grid=seats.shape,
                         compiler_params={"triton": {"num_warps": 1, "num_stages": 1}},
                         name="hsm_original_clues")
    values, evidence, live = run(inputs)
    return type(base)(*values, evidence, live | base.retained)
