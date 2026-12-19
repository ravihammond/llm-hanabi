# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Publish the nine matched clue hands directly into the existing observer views."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu

from . import pallas_backend
from .matching_kernel import union


class _Answers(NamedTuple):
    """Keep matched hands and their two distinct recovery decisions together."""

    words: jax.Array
    feasible: jax.Array
    simplified: jax.Array


class _Claims(NamedTuple):
    """Carry only the original supplier facts that can narrow a hand."""

    masks: jax.Array
    readers: jax.Array
    established: jax.Array


class _CardView(NamedTuple):
    """Address physical grounds and supplier evidence by their nine original rows."""

    raw: jax.Array
    ground: jax.Array
    hidden: jax.Array
    bits: jax.Array
    words: jax.Array
    claims: _Claims


def _selected(flags, owners, seat):
    """Read one seat from the five parallel decisions."""
    # The three padding lanes always follow an existing owner.
    return jnp.max((flags & (owners == seat)).astype(jnp.int32)) != 0


def _decisions(current, previous, pair, target, retained, valid):
    """Update affected feasibility and close withdrawals over each SELF.

    Args:
        current: Nine newly matched hands after checking every occupied slot.
        previous: Original validated owner hands.
        pair: Game index and current observer seat.
        target: Clue recipient seat.
        retained: Whether this observer holds any original meaning.
        valid: Whether the physical hands admit an assignment.

    Returns:
        Queue row addresses, affected owners and final recovery flags.
    """
    # Four readers of the recipient keep their own other hands. The
    # recipient replaces all five and supplies SELF evidence to the others.
    game, observer = pair
    owners = jnp.minimum(jnp.arange(8), 4)
    changed = (observer == target) | (owners == target)
    distance = (observer + 5 - target) % 5
    rows = jnp.where(observer == target, (owners + 5 - target) % 5, 4 + distance)
    old = (*pair, owners)
    new = game, rows
    feasible = jnp.where(changed, current.feasible[new], previous.feasible[old])
    withdrawn = jnp.where(changed, current.simplified[new], previous.simplified[old])

    # The matcher already tested visible contradictions and every concealed
    # edge. A literal-only view has no semantic failure to propagate.
    feasible |= ~retained
    withdrawn |= ~feasible
    withdrawn = valid & (withdrawn | _selected(withdrawn, owners, observer))
    return owners, rows, changed, (feasible | withdrawn) & valid, withdrawn


def _support(view, row, pair, slots, retained):
    """Use the public clue together with the original admitted unary facts."""
    # Without a retained meaning the solver's narrowed answer is discarded.
    game, observer, owner = pair
    physical = view.raw[game, observer, slots] & view.ground[(*pair, slots)]
    return jnp.where(retained, view.words[(*row, slots)], physical)


def _restricted(claims, key, words, allowed, bits, game, owner):
    """Restrict only independent outer cards with their original certificate."""
    # A claim loses its authority if it used the hand being concealed.
    positions = owner * 4 + jnp.arange(4)
    low = union(bits[game, 0, positions, 0], 0)
    high = union(bits[game, 0, positions, 1], 0)
    used = (claims.readers[(*key, 0)] & low) | (claims.readers[(*key, 1)] & high)
    safe = allowed & claims.established[key] & (used == 0)
    return jnp.where(safe, words & claims.masks[key], words)


def _reader(view, address, slots, retained, withdrawn, invalid):
    """Read one updated giver or recipient hand without making other views."""
    # Only a concealed outer position may take an independent restriction.
    game, row, observer, owner = address
    key = game, row, slots
    pair = game, observer, owner
    words = _support(view, (game, row), pair, slots, retained)
    allowed = view.hidden[(*pair, slots)] & (slots // 4 != owner)
    claims = _restricted(view.claims, key, words, allowed, view.bits, game, owner)
    literal = jnp.where(retained, view.ground[(*pair, slots)], words)
    return jnp.where(invalid, 0, jnp.where(withdrawn, literal, claims))


def _suppliers(view, concealed, pair, target, giver, flags, after, prior, recipient):
    """Publish both giver views and exactly one recipient view per observer.

    Args:
        view: Changed supports, physical premises and source certificates.
        concealed: Original giver hand and certificates per observer.
        pair: Game and observer coordinates.
        target: Clue recipient.
        giver: Physical giver.
        flags: Retention, physical failure and the two owner withdrawals.
        after: Resulting giver domains.
        prior: Unconditioned original giver domains.
        recipient: Changed supplier domains for the recipient's full frame.
    """
    # Only the recipient sees a change when looking at the giver.
    game, observer = pair
    retained, invalid, reset_giver, reset_target = flags
    slots = jnp.arange(4)
    key = (*pair, slots)
    original = _restricted(concealed[1], key, concealed[0][key], observer != giver,
                           view.bits, game, giver)
    position = (giver + 5 - target) % 5
    updated = _reader(view, (game, position, target, giver), target * 4 + slots,
                      retained, reset_giver, invalid)
    prior[key] = original
    after[key] = jnp.where(invalid, 0, jnp.where(observer == target, updated, original))

    # Each observer reads the changed recipient from its own queue row.
    positions = jnp.arange(32)
    cards = jnp.minimum(positions, 19)
    row = jnp.where(observer == target, 0, 4 + (observer + 5 - target) % 5)
    result = _reader(view, (game, row, observer, target), cards, retained, reset_target, invalid)
    # Masked stores must never share a destination with a live slot.
    pl.store(recipient, (*pair, positions // 4, positions % 4), result, mask=positions < 20)


def _kernel(current, previous, facts, view, concealed, *outputs):
    """Finish one entire observer with independent hands in physical order.

    Args:
        current: Changed semantic support and flags.
        previous: Original compact owner support and flags.
        facts: Public action, admission flags, physical feasibility and grounds.
        view: Matched support and reader evidence in queue order.
        concealed: Pre-clue supplier evidence for the giver.
        *outputs: Published supports, required masks, flags and reader hands.
    """
    # Keep every owner of this observer side by side through the final SELF
    # check, including the four unchanged owners of each reverse question.
    observer, game = pl.program_id(0), pl.program_id(1)
    pair = game, observer
    target, giver = facts[0][game], facts[1][game]
    retained, valid = facts[2][pair], facts[3][game]
    invalid = retained & ~valid
    owners, rows, changed, feasible, reset = _decisions(
        current, previous, pair, target, retained, valid)
    support, after, prior, required, possible, simplified, recipient = outputs
    # The input aliases seat four in its padding. Give outputs unique
    # indices so masked writes leave the final physical seat intact.
    lanes = jnp.arange(8)
    active = lanes < 5
    key = (*pair, lanes)
    demands = facts[4][(*pair, owners)]
    pl.store(required, key, jnp.where(reset, 0, demands), mask=active)
    pl.store(possible, key, feasible, mask=active)
    pl.store(simplified, key, reset, mask=active)

    # Literal replacement never inherits a proof from a withdrawn meaning.
    slots = jnp.arange(4)[None, :]
    cards = owners[:, None] * 4 + slots
    fresh = _support(view, (game, rows[:, None]), (*pair, owners[:, None]), cards, retained)
    key = (*pair, owners[:, None], slots)
    words = jnp.where(changed[:, None], fresh, previous.words[key])
    words = jnp.where(reset[:, None], facts[5][key], words)
    destination = (*pair, lanes[:, None], slots)
    pl.store(support, destination, jnp.where(invalid, 0, words), mask=active[:, None])
    flags = retained, invalid, _selected(reset, owners, giver), _selected(reset, owners, target)
    _suppliers(view, concealed, pair, target, giver, flags, after, prior, recipient)


def publish(state, clue, original, physical, queue, words, sources, feasible, simplified):
    """Publish all conditioned reader permissions in the same matched pass.

    Args:
        state: Unmodified original tracker.
        clue: Current recipient and giver seats.
        original: Validated compact preview hands.
        physical: Literal frames updated for the selected clue.
        queue: Nine changed reader jobs in original order.
        words: Changed semantic support.
        sources: Independent certificates prepared during deduction.
        feasible: Matched feasibility per changed hand.
        simplified: Matched withdrawals per changed hand.

    Returns:
        Owner support, giver hands, required masks, flags and recipient readers.
    """
    # The giver's four original cards are the only untouched supplier slice.
    previous = _Answers(original.support, original.feasible, original.simplified)
    current = _Answers(words, feasible, simplified)
    facts = (clue.target, clue.giver, original.base.retained, jnp.all(physical.feasible, -1),
             state.ready.required_masks, physical.grounded_masks)
    scope = queue.inputs
    view = _CardView(scope.raw[:, :, 0], scope.ground, scope.hidden, scope.bits[:, :1, 0], words,
                     _Claims(sources.masks, sources.readers, sources.established))
    hidden = original.concealed
    prior = hidden.sources
    concealed = hidden.support, _Claims(prior.masks, prior.readers, prior.established)
    shape = previous.feasible.shape
    mask = jax.ShapeDtypeStruct(shape, jnp.uint32)
    flag = jax.ShapeDtypeStruct(shape, jnp.bool_)
    hand = jax.ShapeDtypeStruct(shape[:2] + (4,), jnp.uint32)
    table = jax.ShapeDtypeStruct(shape + (4,), jnp.uint32)
    run = pallas_backend.call(
        _kernel, out_shape=(table, hand, hand, mask, flag, flag, table),
        name="hsm_changed_readers", grid=(5, shape[0]),
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    return run(current, previous, facts, view, concealed)
