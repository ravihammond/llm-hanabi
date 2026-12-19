# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read the recipient and the giver together for all touch and focus tests."""

from jax.experimental import pallas as pl
import jax.numpy as jnp

from . import clue_rules, duplicates, pending_kernel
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
    return union(jnp.where(gotten, excluded, 0), 0)


def _restriction(ready, key, clues, source, touch, stock, dead, output):
    """Apply the receiver's last-copy exception while both hands are live.

    Args:
        ready: Original permission fields with withdrawals already applied.
        key: Game and observer coordinates.
        clues: Acting seat, recipient, identity and positive tags.
        source: Observer seat, supported and protected cards and physical faces.
        touch: Reserved identity, entire focus domain and fresh-focus vote.
        stock: Public remaining physical copies for each identity.
        dead: Retired identities.
        output: Resulting literal or useful-copy limit at each position.
    """
    # A last copy can be reserved only in the receiving player's own view.
    game, column = key
    giver, target, identity, touched = clues
    observer, prior, gotten, physical = source
    reserved, domain, fresh = touch
    actor = giver[game]
    recipient = target[game]
    lanes = jnp.arange(32)
    last = (lanes < 25) & (stock[game, jnp.minimum(lanes, 24)] == 1)
    copies = union(jnp.where(last, jnp.uint32(1) << lanes.astype(jnp.uint32), 0), 0)
    certain = fresh & (observer == recipient) & ~ready.simplified[game, column, actor]
    certain &= duplicates.singleton(reserved) & (domain == reserved) & ((reserved & copies) != 0)

    # Preserve the historically distinct physical face and supplier word.
    # Only a protected giver holding another compatible live card can yield.
    owner, slot = jnp.minimum(lanes // 4, 4), lanes % 4
    visible = physical[game, owner, slot]
    compatible = gotten & (owner == actor) & ((prior & ~reserved & ~dead & visible) != 0)
    tag = identity[game]
    local = jnp.where(touched[game, slot], tag, ~tag)
    allowed = jnp.where(owner == recipient, local, jnp.uint32((1 << 25) - 1))
    limit = allowed & ~jnp.where(certain & compatible, reserved, 0)
    # Keep masked writes past the fifth hand. The interpreter restores the
    # previous value at every masked address, including duplicate addresses.
    pl.store(output, (game, column, lanes // 4, slot), limit, mask=lanes < 20)


def publish(ready, evidence, clues, pending, source, outputs):
    """Resolve the current touch directly from the original recipient hand.

    Args:
        ready: Current observer evidence with failed scopes withdrawn.
        evidence: Recipient and giver protection, focus, support and stock.
        clues: Original actor, target, identity and touched slots.
        pending: Existing historical Finesse checks in physical coordinates.
        source: Original observer and source facts including visible identities.
        outputs: Touch inputs and the original focus domain.
    """
    # The recipient and giver share physical coordinates with the caller.
    column, game = pl.program_id(0), pl.program_id(1)
    key = game, column
    giver, target, identity, touched = clues
    taken, protected, known, sources, focused, words, dead, stock, outside = evidence
    slots = jnp.arange(4)
    hand = game, column, target[game], slots
    focus = jnp.maximum(focused, 0)
    center = slots == focus
    new = touched[game, slots] & ~taken
    promised = _promises(ready, protected, stock, (*key, giver[game], slots))
    duplicates_here = ready.duplicated_masks[hand]
    live = words[hand] & identity[game] & ~dead[game]
    useful = live & ~duplicates_here & ~promised
    reserved = union(jnp.where(center & ~known, useful, 0), 0)
    # Only one certain original identity can excuse a side or narrow a giver.
    relevant = new & duplicates.singleton(reserved)
    changing = pending_kernel.inspect(pending, ready, key, target[game], focus, relevant)
    reserved = jnp.where(changing, 0, reserved)
    side = touched[game, slots] & ~center
    original = union(jnp.where(center, sources, 0), 0)
    covered = clue_rules._contained(words[hand], dead[game] | reserved | duplicates_here)
    redundant = duplicates.singleton(reserved) & ((original & reserved) != 0)
    redundant &= _any(side) & ~_any(side & ~covered)
    eligible = (ready.support_masks[hand] & reserved) != 0
    prior = ~_any(side & new & ~known & ~eligible)
    remaining = identity[game] & ~dead[game] & ~outside
    valid = ~_any(touched[game, slots] & (sources == 0))
    excluded = jnp.where(taken, 0, duplicates_here | outside)
    domain = union(jnp.where(center, live & ~excluded, 0), 0)
    touch = reserved, domain, _any(new & center)
    _restriction(ready, key, clues, source, touch, stock, dead[game], outputs[8])
    hands = (new, useful, side)
    answers = (reserved, redundant & prior, redundant & (remaining == reserved), valid, domain)
    for destination, value in zip(outputs[:3], hands):
        destination[game, column, slots] = value.astype(jnp.uint32)
    for destination, value in zip(outputs[3:], answers):
        destination[key] = value.astype(jnp.uint32)


def prepare(known, outputs):
    """Name the touch premises already produced by the hand program.

    Args:
        known: Original receiver Trash flags.
        outputs: Touch facts from the same observer program.

    Returns:
        Provisional touch inputs and the original allowed focus identities.
    """
    # Integer stores preserve identity words and membership in the same call.
    new, useful, side, reserved, redundant, last, valid, domain, limit = outputs
    prepared = clue_rules.TouchInputs(
        known != 0, new != 0, useful, reserved, side != 0,
        redundant != 0, last != 0, valid != 0)
    return prepared, domain, limit
