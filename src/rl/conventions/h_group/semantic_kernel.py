"""Match a complete observer column with one pass per kind of hand."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu

from . import matching
from .matching_kernel import union


class _Data(NamedTuple):
    """Hold the prepared domains and assumptions in table order."""

    words: jax.Array
    proof: jax.Array
    ground: jax.Array
    cards: jax.Array
    hidden: jax.Array
    capacity: jax.Array
    observers: jax.Array
    simplified: jax.Array
    physical: jax.Array
    frozen: tuple | None = None


class _Answer(NamedTuple):
    """Return support and dependencies with their two independent flags."""

    words: jax.Array
    proof: jax.Array
    feasible: jax.Array
    simplified: jax.Array


def _failed(words, occupied):
    """Detect any occupied position whose mask was emptied by the rules."""
    # An unused position can safely have an empty word.
    return jnp.max(((words == 0) & occupied).astype(jnp.int32)) != 0


def _import(words, low, high, imports, own, column, row, slots, frozen, observer):
    """Narrow only eligible hidden cards with the final SELF view."""
    # A SELF claim cannot use itself as its independent witness.
    donors = imports.donors
    first = own.proof[column, slots, 0]
    second = own.proof[column, slots, 1]
    source = own.words[column, slots]
    if frozen is not None:
        # Frozen previews can keep just the donor's four local slots.
        key = column, observer, observer, slots % frozen[0].shape[-1]
        reuse = row % 8 >= 4
        first = jnp.where(reuse, frozen[1][(*key, 0)], first)
        second = jnp.where(reuse, frozen[1][(*key, 1)], second)
        source = jnp.where(reuse, frozen[0][key], source)
    overlap = (first & donors[row, 0]) | (second & donors[row, 1])
    if imports.outer.shape[-1] == 4:
        # In the compact frame only the observer's concealed slots can import.
        eligible = imports.outer[row, slots % 4] & (slots // 4 == observer)
        identities = imports.identities[row, slots % 4]
    else:
        eligible, identities = imports.outer[row, slots], imports.identities[row, slots]
    allowed = source | jnp.where(overlap != 0, identities, 0)
    narrowed = jnp.where(eligible, words & allowed, words)
    changed = words != narrowed
    return narrowed, low | jnp.where(changed, first, 0), high | jnp.where(changed, second, 0)


def _solve(words, low, high, valid, capacity):
    """Match the concealed cards and carry every contributing proof.

    Args:
        words: One candidate identity word per concealed position.
        low: First half of the incoming proof per position.
        high: Second half of the incoming proof per position.
        valid: Occupied concealed positions.
        capacity: Remaining physical copies by identity.

    Returns:
        Matched words, both proof halves and a shared feasibility flag.
    """
    # A position may lose an identity because another hidden card needs it.
    # In that case its proof inherits every contributor to the same match.
    match = matching.support(words, valid, capacity, inline=True)
    changed = valid & (words != match.masks)
    first = union(jnp.where(valid, low, 0), 0)
    second = union(jnp.where(valid, high, 0), 0)
    return (match.masks, low | jnp.where(changed, first, 0),
            high | jnp.where(changed, second, 0), match.feasible)


def _write(output, row, slots, mask, words, low, high):
    """Store one disjoint subset of the hand and its corresponding evidence."""
    # Visible and hidden positions have separate masks and never share writes.
    pl.store(output.words, (row, slots), words, mask=mask)
    pl.store(output.proof, (row, slots, 0), low, mask=mask)
    pl.store(output.proof, (row, slots, 1), high, mask=mask)


def _reader(data, row, diagonal):
    """Address either the full table or the nine recipients of a new clue."""
    # A clue changes its target as observer and as the hand being modeled.
    if data.frozen is not None:
        column = row if diagonal else row // 8
        focus = data.observers[column]
        partner = focus if diagonal else (focus + row % 4 + 1) % 5
        swapped = row % 8 >= 4 if not diagonal else False
        owner = jnp.where(swapped, focus, partner)
        observer = jnp.where(swapped, partner, focus)
        self_index = column * 9
        place = self_index if diagonal else self_index + row % 8 + 1
        return column, observer, owner, place, self_index
    column = row if diagonal else row // 4
    observer = data.observers[column]
    owner = observer if diagonal else (observer + row % 4 + 1) % 5
    return column, observer, owner, column * 5 + owner, column * 5 + observer


def _match(data, imports, own, row, column, observer, owner, place):
    """Settle the concealed positions and the scope's recovery status.

    Args:
        data: Physical and convention facts in full hand order.
        imports: Eligible donor identities and dependency words.
        own: Already matched SELF answers or None during the SELF pass.
        row: Reader program index.
        column: Original observer index.
        observer: Observer's seat in the game.
        owner: Modeled owner's seat.
        place: Index of this hand in the output table.

    Returns:
        Hidden positions and proofs, feasibility and any recovery decision.
    """
    # Matching can empty a visible card only if it was already empty.
    # A hidden position empties exactly when its matching fails.
    lanes = jnp.arange(32)
    slots = jnp.minimum(lanes, 19)
    occupied = (data.cards[place, slots] >= 0) & (lanes < 20)
    failed = _failed(data.words[place, slots], occupied)
    physical = data.physical[column // 5 if data.frozen is None else column]
    withdrawn = data.simplified[place]
    if own is None:
        indices = owner * 4 + jnp.arange(4)
    else:
        seat = jnp.where(jnp.arange(8) < 4, owner, observer)
        indices = 4 * seat + jnp.arange(8) % 4
    words = data.words[place, indices]
    low, high = data.proof[place, indices, 0], data.proof[place, indices, 1]
    valid = data.hidden[place, indices]
    if own is not None:
        # A withdrawn local observer supplies Grounded to its entire column.
        own_failed = own.simplified[column] != 0
        if data.frozen is not None:
            own_failed &= row % 8 < 4
        withdrawn = (withdrawn | own_failed | failed) & physical
        words = jnp.where(withdrawn, data.ground[place, indices], words)
        low, high = jnp.where(withdrawn, 0, low), jnp.where(withdrawn, 0, high)
        words, low, high = _import(
            words, low, high, imports, own, column, row, indices, data.frozen, observer)
    copies = jnp.where(lanes < 25, data.capacity[place, jnp.minimum(lanes, 24)], 0)
    words, low, high, feasible = _solve(words, low, high, valid, copies)
    withdrawn = (withdrawn | ~feasible | failed) & physical
    return indices, valid, words, low, high, feasible, withdrawn


def _kernel(data, imports, own, *references):
    """Match a reader after its required SELF evidence has been published.

    Args:
        data: Input hand table and physical capacity.
        imports: Donor eligibility in the original clockwise order.
        own: Matched SELF results, absent for the first pass.
        *references: Final words, proof pairs and recovery flags.
    """
    # Gather only the actual concealed hand before the graph calculation.
    output = _Answer(*references)
    row = pl.program_id(0)
    column, observer, owner, place, self_index = _reader(data, row, own is None)
    indices, valid, words, low, high, feasible, reset = _match(
        data, imports, own, row, column, observer, owner, place)
    destination = column if own is None else place
    matched = jnp.where(reset, data.ground[place, indices], words)
    _write(output, destination, indices, valid, matched,
           jnp.where(reset, 0, low), jnp.where(reset, 0, high))

    # Every visible card and empty slot carries through in physical order.
    lanes = jnp.arange(32)
    slots = jnp.minimum(lanes, 19)
    visible = (lanes < 20) & ~data.hidden[place, slots]
    outer = jnp.where(reset, data.ground[place, slots], data.words[place, slots])
    first = jnp.where(reset, 0, data.proof[place, slots, 0])
    second = jnp.where(reset, 0, data.proof[place, slots, 1])
    _write(output, destination, slots, visible, outer, first, second)
    output.feasible[destination] = feasible.astype(jnp.uint32)
    output.simplified[destination] = reset.astype(jnp.uint32)
    if own is not None:
        @pl.when(row % (4 if data.frozen is None else 8) == 0)
        def publish_self():
            """Fill the diagonal from the same immutable matched column."""
            # All clockwise readers already use this same donor.
            _write(output, self_index, slots, lanes < 20, own.words[column, slots],
                   own.proof[column, slots, 0], own.proof[column, slots, 1])
            output.feasible[self_index] = own.feasible[column]
            output.simplified[self_index] = own.simplified[column]


def _run(data, imports=None, own=None):
    """Execute SELF once, then all four other readers in parallel."""
    # Only the second pass publishes the fully interleaved result.
    columns = data.observers.size
    fanout = 4 if data.frozen is None else 8
    count = columns if own is None else (fanout + 1) * columns
    flag = jax.ShapeDtypeStruct((count,), jnp.uint32)
    output = _Answer(jax.ShapeDtypeStruct((count, 20), jnp.uint32),
                     jax.ShapeDtypeStruct((count, 20, 2), jnp.uint32), flag, flag)
    run = pl.pallas_call(
        _kernel, out_shape=tuple(output), grid=(columns if own is None else columns * fanout,),
        name="hsm_match_self" if own is None else "hsm_match_foreign",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    return _Answer(*run(data, imports, own))


def apply(support, proof, inputs, observer_ids, simplified, physical, imports):
    """Match every ordinary five-player scope in its original reader order."""
    # Reshape only the leading dimensions. All card rows remain contiguous.
    state = (support, proof, inputs.ground, inputs.cards, inputs.hidden, inputs.capacity)
    data = _Data(*(x.reshape((-1,) + x.shape[3:]) for x in state),
                 observer_ids.ravel(), simplified.ravel(), physical)
    claims = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[3:]), imports)
    result = _run(data, claims, _run(data))
    shape = simplified.shape
    return (result.words.reshape(support.shape), result.proof.reshape(proof.shape),
            result.feasible.reshape(shape) != 0, result.simplified.reshape(shape) != 0)


def condition(original, queue, support, proof, simplified, imports):
    """Apply the same reader program to only the changed observer and hands."""
    # Unchanged SELF readers retain the pre-clue result for their own hand.
    inputs = queue.inputs
    state = support, proof, inputs.ground, inputs.cards, inputs.hidden, inputs.capacity
    physical = jnp.all(original.physical.feasible, -1)
    data = _Data(*(x.reshape((-1,) + x.shape[2:]) for x in state),
                 queue.observers[:, 0], simplified.ravel(), physical,
                 (original.support, original.dependencies))
    claims = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), imports)
    result = _run(data, claims, _run(data))
    shape = simplified.shape
    return (result.words.reshape(support.shape), result.proof.reshape(proof.shape),
            result.feasible.reshape(shape) != 0, result.simplified.reshape(shape) != 0)
