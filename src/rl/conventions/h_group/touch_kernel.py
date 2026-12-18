# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read the recipient and the giver together for all touch and focus tests."""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
import jax.numpy as jnp

from . import clue_rules, duplicates
from .matching_kernel import union


def _any(flags):
    """Report a single positive vote across a hand."""
    # Each lane represents one physical position.
    return jnp.max(flags.astype(jnp.int32)) != 0


def _promises(ready, gotten, remaining, key):
    """Find protected identities the giver could be holding."""
    # An uncertain promise only affects identities with more than one copy.
    game = key[0]
    lanes = jnp.arange(32)
    live = (lanes < 25) & (remaining[game, jnp.minimum(lanes, 24)] > 1)
    multiple = union(jnp.where(live, jnp.uint32(1) << lanes.astype(jnp.uint32), 0), 0)
    support = ready.support_masks[key]
    excluded = jnp.where(duplicates.singleton(support), support, support & multiple)
    return union(jnp.where(gotten[key], excluded, 0), 0)


def _premises(ready, evidence, clues, pending, *outputs):
    """Prepare every original touch premise and the focus in one hand."""
    # One observer owns all four original recipient slots.
    column, game = pl.program_id(0), pl.program_id(1)
    key = game, column
    giver, target, identity, touched = clues
    gotten, hidden, sources, focused, words, dead, stock, outside = evidence
    slots = jnp.arange(4)
    hand = game, column, target[game], slots
    focus = jnp.maximum(focused[key], 0)
    center = slots == focus
    known = hidden[game, column, slots]
    new = touched[game, slots] & ~gotten[hand]
    promised = _promises(ready, gotten, stock, (*key, giver[game], slots))
    duplicates_here = ready.duplicated_masks[hand]
    live = words[hand] & identity[game] & ~dead[game]
    useful = live & ~duplicates_here & ~promised
    reserved = union(jnp.where(center & ~known & ~pending[key], useful, 0), 0)
    side = touched[game, slots] & ~center
    source = union(jnp.where(center, sources[hand], 0), 0)
    covered = clue_rules._contained(words[hand], dead[game] | reserved | duplicates_here)
    redundant = duplicates.singleton(reserved) & ((source & reserved) != 0)
    redundant &= _any(side) & ~_any(side & ~covered)
    eligible = (ready.support_masks[hand] & reserved) != 0
    prior = ~_any(side & new & ~known & ~eligible)
    remaining = identity[game] & ~dead[game] & ~outside[key]
    valid = ~_any(touched[game, slots] & (sources[hand] == 0))
    excluded = jnp.where(gotten[hand], 0, duplicates_here | outside[key])
    domain = union(jnp.where(center, live & ~excluded, 0), 0)
    hands = (new, useful, side)
    answers = (reserved, redundant & prior, redundant & (remaining == reserved), valid, domain)
    for destination, value in zip(outputs[:3], hands):
        destination[game, column, slots] = value.astype(jnp.uint32)
    for destination, value in zip(outputs[3:], answers):
        destination[key] = value.astype(jnp.uint32)

def prepare(state, context):
    """Bundle duplicate, side, protected-copy and focus checks.

    Args:
        state: The acting and receiving views after the ordinary response.
        context: Original and conditioned evidence for the same candidate.

    Returns:
        Touch inputs and the recipient's allowed focus identities.
    """
    # Keep the original response history lookup for multi-card clues.
    clue = context.clue
    fresh = clue.touched[:, None, :] & ~clue_rules._target(context.gotten, clue)
    multiple = fresh.sum(-1) >= 2
    pending = clue_rules._focus_has_pending_finesse(state, context, multiple)
    clues = clue.giver, clue.target, clue.identity_mask, clue.touched
    evidence = (context.gotten, context.recipient_trash, context.sources,
                context.focus_slots, context.conditioned.support_masks,
                context.dead, context.remaining, context.outside_guarantees)
    shape = context.observer_ids.shape
    hand = jax.ShapeDtypeStruct(shape + (4,), jnp.uint32)
    scalar = jax.ShapeDtypeStruct(shape, jnp.uint32)
    kernel = pl.pallas_call(
        _premises, out_shape=(hand,) * 3 + (scalar,) * 5, grid=shape[::-1],
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1),
        name="hsm_original_touch")
    new, useful, side, reserved, redundant, last, valid, domain = kernel(
        state.ready, evidence, clues, pending)
    prepared = clue_rules.TouchInputs(
        context.recipient_trash, new != 0, useful, reserved, side != 0,
        redundant != 0, last != 0, valid != 0)
    return prepared, domain
