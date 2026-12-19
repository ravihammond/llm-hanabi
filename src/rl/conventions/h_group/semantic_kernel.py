"""Match a complete observer column with one pass per kind of hand."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu

from . import pallas_backend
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
    # A full register block reads the last card into every padding lane.
    # Keep those inactive writes outside the hand on both backends.
    if slots.size == 32:
        slots = jnp.arange(32)
    pl.store(output.words, (row, slots), words, mask=mask)
    if output.proof is None:
        return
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


class _Registers:
    """Read a settled hand from warp registers in physical or hidden order."""

    def __init__(self, owner, observer, *fields):
        """Keep the physical seats next to this worker's final result."""
        # Words use one field and their original support evidence uses two.
        self.owner = owner
        self.observer = observer
        self.fields = fields

    def __getitem__(self, key):
        """Gather one or both concealed hands without another scratch write."""
        # A full read keeps all physical positions, including visible cards.
        value = self.fields[0 if len(key) == 2 else key[2]]
        width = key[1].size
        if width == 32:
            return value
        if width == 4:
            selected = jnp.arange(8)[:, None] == self.owner
            return jnp.sum(jnp.where(selected, value.reshape((8, 4)), 0), axis=0)

        # A single contributing lane supplies each output word. Selecting
        # both seats together preserves owner-first order even across seat zero.
        seats = jnp.where(jnp.arange(2) == 0, self.owner, self.observer)
        selected = jnp.arange(8)[:, None, None] == seats[None, :, None]
        source = jnp.where(selected, value.reshape((8, 1, 4)), 0)
        return jnp.sum(source, axis=0).reshape((8,))


def _match(data, imports, own, row, column, observer, owner, place, address):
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
        address: Unchanged physical coordinates for this directed pair.

    Returns:
        Hidden positions and proofs, feasibility and any recovery decision.
    """
    # Matching can empty a visible card only if it was already empty.
    # A hidden position empties exactly when its matching fails.
    lanes = jnp.arange(32)
    slots = jnp.minimum(lanes, 19)
    columns = 5 if data.observers is None else data.observers.shape[0] // data.physical.shape[0]
    game = column // columns if data.frozen is None else column
    occupied = (data.cards[game, slots] >= 0) & (lanes < 20)
    failed = _failed(data.words[place, slots], occupied)
    physical = data.physical[game]
    withdrawn = data.simplified[place]
    if own is None:
        indices = owner * 4 + jnp.arange(4)
    else:
        seat = jnp.where(jnp.arange(8) < 4, owner, observer)
        indices = 4 * seat + jnp.arange(8) % 4
    words = data.words[place, indices]
    low, high = data.proof[place, indices, 0], data.proof[place, indices, 1]
    valid = data.hidden[address, indices]
    if own is not None:
        # A withdrawn local observer supplies Grounded to its entire column.
        own_failed = own.simplified[column] != 0
        if data.frozen is not None:
            own_failed &= row % 8 < 4
        withdrawn = (withdrawn | own_failed | failed) & physical
        words = jnp.where(withdrawn, data.ground[address, indices], words)
        low, high = jnp.where(withdrawn, 0, low), jnp.where(withdrawn, 0, high)
        words, low, high = _import(
            words, low, high, imports, own, column, row, indices, data.frozen, observer)
    copies = jnp.where(lanes < 25, data.capacity[address, jnp.minimum(lanes, 24)], 0)
    # Grounded already contains every supported physical edge. The same
    # hand and capacity need no second match if all occupied words survived
    # both deduction and final SELF import. Empty domains still fail normally.
    different = valid & ((words != data.ground[address, indices]) | (words == 0))
    exact = physical & (jnp.max(different.astype(jnp.int32)) == 0) & (jnp.min(copies) >= 0)
    words, low, high, feasible = jax.lax.cond(
        exact, lambda: (words, low, high, exact),
        lambda: _solve(words, low, high, valid, copies))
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
    address = place
    if data.frozen is not None and data.ground.shape[0] != data.words.shape[0]:
        address = (column * 5 + observer) * 5 + owner
    destination = column if own is None else place
    publish(data, imports, own, row, column, observer, owner, place, address,
            destination, self_index, output)


def publish(data, imports, own, row, column, observer, owner, place, address,
            destination, self_index, output):
    """Settle one physical hand and restore the column's SELF in owner order.

    Args:
        data: Original physical and settled semantic words.
        imports: Ordered exclusions for the four observer cards.
        own: Already matched SELF donor, absent for the diagonal itself.
        row: Current worker in this wave.
        column: Parent observer or pending recipient.
        observer: Seat reading this hand.
        owner: Modeled seat.
        place: Source row before matching.
        address: Physical pair supplying the original capacities.
        destination: Output row in the final table.
        self_index: Destination of this column's diagonal.
        output: Hand masks, optional dependencies and recovery flags.
    """
    # Identical checks apply whether the hand arrived from memory or registers.
    indices, valid, words, low, high, feasible, reset = _match(
        data, imports, own, row, column, observer, owner, place, address)
    matched = jnp.where(reset, data.ground[address, indices], words)
    _write(output, destination, indices, valid, matched,
           jnp.where(reset, 0, low), jnp.where(reset, 0, high))

    # Every visible card and empty slot carries through in physical order.
    lanes = jnp.arange(32)
    slots = jnp.minimum(lanes, 19)
    visible = (lanes < 20) & ~data.hidden[address, slots]
    outer = jnp.where(reset, data.ground[address, slots], data.words[place, slots])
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
    run = pallas_backend.call(
        _kernel, out_shape=tuple(output), grid=(columns if own is None else columns * fanout,),
        name="hsm_match_self" if own is None else "hsm_match_foreign",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    return _Answer(*run(data, imports, own))


def _inputs(support, proof, inputs, observer_ids, simplified, physical, imports):
    """Address each ordinary hand in original game and seat order."""
    # Both checked and partial preparations share the same hand coordinates.
    state = (support, proof, inputs.ground, inputs.cards, inputs.hidden, inputs.capacity)
    data = _Data(*(x.reshape((-1,) + x.shape[3:]) for x in state),
                 observer_ids.ravel(), simplified.ravel(), physical)
    data = data._replace(cards=inputs.cards[:, 0, 0])
    claims = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[3:]), imports)
    return data, claims


def apply(support, proof, inputs, observer_ids, simplified, physical, imports):
    """Match every ordinary five-player scope in its original reader order."""
    # Partial callers must keep both kinds of feasibility until later repair.
    data, claims = _inputs(support, proof, inputs, observer_ids, simplified, physical, imports)
    result = _run(data, claims, _run(data))
    shape = simplified.shape
    return (result.words.reshape(support.shape), result.proof.reshape(proof.shape),
            result.feasible.reshape(shape) != 0, result.simplified.reshape(shape) != 0)


class _Settled(NamedTuple):
    """Final published scopes before collective useful-copy checks."""

    words: jax.Array
    proof: jax.Array
    sources: object
    feasible: jax.Array
    simplified: jax.Array


def _release(output, data, premises, column, place, reset, invalid):
    """Restore a changed row and clear every dependent source on withdrawal."""
    # A previous accepted premise survives only in a physically consistent row.
    lanes = jnp.arange(32)
    slots = jnp.minimum(lanes, 19)
    raw, evidence, _ = premises
    ground = data.ground[place, slots]
    withheld = reset | invalid
    words = jnp.where(reset, ground, raw[column, slots] & ground)
    words = jnp.where(invalid, 0, words)
    low = jnp.where(withheld, 0, evidence[column, slots, 0])
    high = jnp.where(withheld, 0, evidence[column, slots, 1])
    _write(output, place, slots, lanes < 20, words, low, high)

    @pl.when(withheld)
    def clear():
        """Remove identities and the whole evidence packet as a single unit."""
        # The other rows retain their deposited source through aliased storage.
        key = place, lanes
        packet = output.sources
        mask = lanes < 20
        blank = jnp.zeros(32, jnp.uint32)
        pl.store(packet.masks, key, blank, mask=mask)
        pl.store(packet.established, key, jnp.zeros(32, jnp.bool_), mask=mask)
        for half in range(2):
            pl.store(packet.dependencies, (*key, half), blank, mask=mask)
            pl.store(packet.readers, (*key, half), blank, mask=mask)


def _settled(data, premises, claims, own, previous, output):
    """Finish an owner in place using only changed concealed slots when possible."""
    # One warp owns each foreign destination. The first warp also copies SELF.
    del previous
    row = pl.program_id(0)
    column, observer, owner, place, diagonal = _reader(data, row, False)
    physical = data.physical[column // (data.observers.shape[0] // data.physical.shape[0])]
    retained = premises[2][column]
    invalid = ~physical & retained
    failed = (own.simplified[column] != 0) | data.simplified[place]

    @pl.when(~physical | failed)
    def restore():
        """An existing withdrawal or impossible hand needs no further match."""
        # No new semantic witness can revive an already withdrawn hand.
        reset = physical & failed
        _release(output, data, premises, column, place, reset, invalid)
        output.simplified[place] = reset

    @pl.when(physical & ~failed)
    def solve():
        """Read the matched donor and update only hidden physical evidence."""
        # Visible positions stay unchanged unless the recovery barrier fires.
        result = _match(data, claims, own, row, column, observer, owner, place, place)
        slots, valid, words, low, high, _, reset = result
        output.simplified[place] = reset
        @pl.when(reset | ~retained)
        def restore():
            """Preserve raw evidence for a hand without retained relations."""
            _release(output, data, premises, column, place, reset, invalid)
        @pl.when(~reset & retained)
        def update():
            """Publish the at most eight changed concealed cards."""
            _write(output, place, slots, valid, words, low, high)

    @pl.when(row % 4 == 0)
    def copy_self():
        """Give the diagonal its own original position in the settled table."""
        # This donor already completed matching and all withdrawal checks.
        reset = own.simplified[column] != 0
        output.simplified[diagonal] = reset
        @pl.when(reset | ~retained | invalid)
        def restore():
            """Use the same recovery rule for donor and recipients."""
            _release(output, data, premises, column, diagonal, reset, invalid)
        @pl.when(~reset & retained & physical)
        def deliver():
            """Only occupied concealed positions differ from their prior slots."""
            slots = observer * 4 + jnp.arange(4)
            _write(output, diagonal, slots, data.hidden[diagonal, slots], own.words[column, slots],
                   own.proof[column, slots, 0], own.proof[column, slots, 1])


def settle(final, inputs, observers, physical, imports, retained):
    """Match, invalidate and publish all committed evidence at the final barrier.

    Args:
        final: Four-round outputs in original seat order.
        inputs: The immutable count premises for each owner.
        observers: Seats of the observers in this batch.
        physical: Whether all physical pair frames were possible.
        imports: Eligible evidence for each foreign hand.
        retained: Whether an observer has any live original relation.

    Returns:
        One complete table ready to consume without copying the evidence again.
    """
    # Both hands have to meet during the last match. Every unmodified word,
    # proof and source can then remain in the original destination buffer.
    support, proof, sources, simplified = final
    data, claims = _inputs(support, proof, inputs, observers, simplified, physical, imports)
    shape = simplified.shape
    rows = simplified.size
    raw = inputs.raw[:, :, 0].reshape(-1, 20)
    evidence = inputs.original_dependencies[:, :, 0].reshape(-1, 20, 2)
    premises = raw, evidence, retained.ravel()
    prior = jax.tree.map(lambda x: x.reshape((rows,) + x.shape[3:]), sources)
    flags = jax.ShapeDtypeStruct((rows,), jnp.bool_)
    spec = _Settled(data.words, data.proof, prior, None, flags)
    spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), spec)
    own = _run(data)
    prefix = len(jax.tree.leaves((data, premises, claims, own)))
    aliases = {0: 0, 1: 1, **{prefix + i: 2 + i for i in range(len(jax.tree.leaves(prior)))}}
    run = pallas_backend.call(
        _settled, out_shape=(spec,), grid=(observers.size * 4,),
        input_output_aliases=aliases, name="hsm_settle_foreign",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    result, = run(data, premises, claims, own, prior)
    result = jax.tree.map(lambda x: x.reshape(shape + x.shape[1:]), result)
    return result._replace(feasible=jnp.broadcast_to(physical[:, None, None], shape))


def condition(original, queue, support, proof, simplified, imports):
    """Apply the same reader program to only the changed observer and hands."""
    # Unchanged SELF readers retain the pre-clue result for their own hand.
    inputs = queue.inputs
    physical = jnp.all(original.physical.feasible, -1)
    # A compact clue queue keeps all physical positions in the original
    # pair order. The fallback supplies the corresponding nine rows.
    axes = 3 if queue.indices is None else 2
    frames = inputs.ground, inputs.hidden, inputs.capacity
    ground, hidden, stock = (x.reshape((-1,) + x.shape[axes:]) for x in frames)
    cards = inputs.cards[:, 0, 0] if queue.indices is None else inputs.cards[:, 0]
    data = _Data(support.reshape((-1, 20)), proof.reshape((-1, 20, 2)), ground, cards,
                 hidden, stock, queue.observers[:, 0], simplified.ravel(), physical,
                 (original.support, original.dependencies))
    claims = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), imports)
    result = _run(data, claims, _run(data))
    shape = simplified.shape
    return (result.words.reshape(support.shape), result.proof.reshape(proof.shape),
            result.feasible.reshape(shape) != 0, result.simplified.reshape(shape) != 0)
