# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read defensive Finesse duties and visible suppliers in one SELF warp."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu

from . import pallas_backend
from . import clue_sources, duplicates, record_geometry, storage
from .matching_kernel import union


class _Inputs(NamedTuple):
    """Keep the original cards, routes and all SELF evidence immutable."""

    support: jax.Array
    proof: jax.Array
    ground: jax.Array
    hidden: jax.Array
    bits: jax.Array
    observers: jax.Array
    count: jax.Array
    accepted: jax.Array
    saves: object
    fifth: jax.Array
    lookup: jax.Array
    geometry: object


class _Window(NamedTuple):
    """Keep all attempted hidden responders and the last visible responder."""

    hidden: jax.Array
    trailing: jax.Array
    visible: jax.Array
    count: jax.Array
    dependencies: tuple
    readers: tuple


def _bit(position):
    """Represent a current position with its own membership bit."""
    # Every physical card fits in the twenty low bits of a single word.
    return jnp.uint32(1) << position.astype(jnp.uint32)


def _candidate(data, key, lane, stage, window, flags, slot):
    """Recover one enabled original attempt and its physical location.

    Args:
        data: Complete frozen observer premises.
        key: Game, observer column and original clue.
        lane: Play alternatives being evaluated.
        stage: Original stage indices.
        window: Packed enable flags and response cursors.
        flags: Prepared membership of the four ordinary response positions.
        slot: One of the five original attempts.

    Returns:
        Current positions and their eligibility after the original cursor.
    """
    # The first four positions have already been indexed for every lane.
    # The optional fifth original also counts, even in a four-card hand.
    after = (window >> jnp.uint32(8)) <= slot
    if slot < 4:
        positions = data.geometry.routes.positions[(*key, lane, stage, slot)]
        return positions.astype(jnp.int32), after & ((flags & (1 << slot)) != 0)
    game, column, group = key
    observer = data.observers[game, column]
    original = data.fifth[game, observer, group, lane, stage]
    if data.fifth.dtype == jnp.uint32:
        original = storage._candidate(original, 4)
    card = original.astype(jnp.int32)
    place = data.lookup[game, jnp.maximum(card, 0)]
    held = ((window & 16) != 0) & (card >= 0) & (place > 0)
    return jnp.maximum(place - 1, 0), after & held


def _window(data, key, lane, stage, *, certify):
    """Read the same hidden deferrals and physical witnesses in either pass.

    Args:
        data: Original observer inputs.
        key: Physical game, observer column and clue group.
        lane: Requested Play alternatives.
        stage: Original stages for each alternative.
        certify: Whether the caller also needs supplier provenance.

    Returns:
        Hidden position masks, visible counts and the original reader pairs.
    """
    # A later visible response releases earlier hidden responders from a
    # conditional duty. Track those after the most recent visible separately.
    row = key[:2]
    index = (*key, lane, stage)
    program = data.geometry.program
    mask = program.stage_identity_masks[index]
    flags = data.geometry.routes.flags[index].astype(jnp.uint32)
    window = program.window_words[index].astype(jnp.uint32)
    hidden = trailing = jnp.zeros_like(mask)
    visible = count = jnp.zeros_like(mask, dtype=jnp.int32)
    dependencies = [hidden, hidden]
    readers = [hidden, hidden]
    for slot in range(5):
        position, held = _candidate(data, key, lane, stage, window, flags, slot)
        here = (*row, position)
        private = data.hidden[here]
        domain = jnp.where(private, data.support[here], data.ground[here])
        matches = held & ((domain & mask) != 0)
        known = matches & ~private
        concealed = jnp.where(matches & private, _bit(position), 0)
        hidden |= concealed
        trailing = jnp.where(known, 0, trailing | concealed)
        visible = jnp.where(known, position, visible)
        count += known.astype(jnp.int32)
        if certify:
            # Even a failed visible responder is a physical reader. A hidden
            # deferral identifies its own card, not every card it consulted.
            for half in range(2):
                bits = data.bits[(*here, half)]
                proof = data.proof[(*here, half)]
                dependencies[half] |= jnp.where(held & ~matches, proof, 0)
                dependencies[half] |= jnp.where(matches & private, bits, 0)
                readers[half] |= jnp.where(held & ~private, bits, 0)
    return _Window(hidden, trailing, visible, count, tuple(dependencies), tuple(readers))


def _plays(data, key, domain):
    """Admit every alive original Play compatible with the current focus.

    Args:
        data: Shared Play geometry.
        key: Group in the original numerical observer coordinates.
        domain: Focus word permitted by this pass.

    Returns:
        Physical lane indices, compatibility and independent permissions.
    """
    # Missing evidence bars a positive claim but does not remove a veto.
    slots = jnp.arange(8)
    lane = jnp.minimum(slots, 4)
    code = data.geometry.program.lane_words[(*key, lane)].astype(jnp.uint32)
    identity = code & jnp.uint32(255)
    bit = jnp.uint32(1) << jnp.minimum(identity, jnp.uint32(25))
    compatible = (slots < 5) & ((code & 256) != 0) & (identity < 25) & ((domain & bit) != 0)
    return lane, compatible, (code & 1024) != 0


def _blockers(data, key, earlier):
    """Find the hidden duties that no conditional observation may defer.

    Args:
        data: Shared original cards and Finesse windows.
        key: Game, observer column and clue group.
        earlier: Hidden duty position bits established by earlier groups.

    Returns:
        All duties through this original clue.
    """
    # This first pass reads the focus's SELF support even for a visible card.
    position = data.geometry.focus_position[key].astype(jnp.int32)
    domain = data.support[(*key[:2], position)]
    lane, active, allowed = _plays(data, key, domain)
    stages = jnp.arange(4)[None, :]
    code = data.geometry.program.stage_words[(*key, lane[:, None], stages)].astype(jnp.uint32)
    pending = (code & 1791) == 3
    rows = _window(data, key, lane[:, None], stages, certify=False)
    held = jnp.where((code & 256) != 0, rows.trailing, rows.hidden)
    held = jnp.where(pending & (active & allowed)[:, None], held, 0)
    return earlier | (union(union(held, 1), 0) & ~_bit(position))


def _offers(data, key, lane, focus, duties):
    """Test each Play's first pending conditional Finesse.

    Args:
        data: Observer's shared response ledger.
        key: Current original group.
        lane: Original indices in the Play bank.
        focus: Current physical focus position.
        duties: Frozen independent hidden blockers.

    Returns:
        Proposed identities, visible supplier locations and their witnesses.
    """
    # A hidden deferral must precede the unique visible supplier and must
    # belong to the current stage. Without it, later Finesses remain usable.
    stages = jnp.arange(4)[None, :]
    program = data.geometry.program
    code = program.stage_words[(*key, lane[:, None], stages)].astype(jnp.uint32)
    pending = ((code & 255) != 0) & ((code & 1536) == 0)
    current = jnp.min(jnp.where(pending, stages, 4), axis=1)
    first = jnp.min(jnp.where(code == 259, stages, 4), axis=1)
    stage = jnp.minimum(first, 3)
    window = _window(data, key, lane, stage, certify=True)
    mask = program.stage_identity_masks[(*key, lane, stage)]
    valid = (first < 4) & duplicates.singleton(mask) & (window.count == 1)
    valid &= (window.visible != focus) & ((window.hidden & duties) == 0)
    valid &= (window.trailing == 0) & ((window.hidden == 0) | (stage == current))
    return jnp.where(valid, mask, 0), window


def _vote(data, key, duties, previous):
    """Keep the newest unanimous visible source without crossing reader scopes.

    Args:
        data: Complete original observer row.
        key: Original clue coordinates.
        duties: Independent blockers computed before any visible certificate.
        previous: Earlier per-card masks, dependencies and reader words.

    Returns:
        Updated packet, unchanged unless every compatible original agrees.
    """
    # A visible focus uses its physical identity in this second pass. Public
    # reveals from an already departed focus cannot enter either pass.
    game, column, group = key
    observer = data.observers[game, column]
    focus = data.geometry.focus_position[key].astype(jnp.int32)
    here = game, column, focus
    hidden = data.hidden[here]
    domain = jnp.where(hidden, data.support[here], data.ground[here])
    lane, compatible, allowed = _plays(data, key, domain)
    masks, window = _offers(data, key, lane, focus, duties)
    saved = game, observer, group, lane
    identity = data.saves.identities[saved].astype(jnp.int32)
    candidate = _bit(jnp.minimum(jnp.maximum(identity, 0), 25))
    save = (identity >= 0) & (identity < 25) & data.saves.alive[saved] & ((candidate & domain) != 0)

    # Each lane contributes at most one supplier with one identity. Two
    # singleton unions and a veto test therefore enforce exact agreement.
    identity = union(jnp.where(compatible, masks, 0), 0)
    supplier = union(jnp.where(compatible, _bit(window.visible), 0), 0)
    veto = save | (compatible & (~allowed | (masks == 0)))
    agreed = duplicates.singleton(identity) & duplicates.singleton(supplier)
    agreed &= union(veto.astype(jnp.uint32), 0) == 0
    select = agreed & ((_bit(jnp.arange(32)) & supplier) != 0)
    proofs, readers = [], []
    for half in range(2):
        bits = data.bits[(*here, half)]
        proof = union(jnp.where(compatible, window.dependencies[half], 0), 0)
        read = union(jnp.where(compatible, window.readers[half], 0), 0)
        proofs.append(proof | bits)
        readers.append(read | jnp.where(hidden, 0, bits))
    candidate = identity, *proofs, *readers
    return tuple(jnp.where(select, new, old) for new, old in zip(candidate, previous))


def _walk(schedule, update, initial):
    """Visit only the eligible original clues, in increasing slot order.

    Args:
        schedule: Two consecutive 32-bit chronological membership masks.
        update: Same-group rule applied to an eligible original record.
        initial: Accumulator before the first eligible group.

    Returns:
        Final duty or source accumulator.
    """
    # A pair of words covers all retained originals without sorting.
    def visit(_, state):
        """Read and clear the next retained position before advancing."""
        # Keep the high word unchanged until all earlier groups have voted.
        low, high, value = state
        upper = low == 0
        remaining = jnp.where(upper, high, low)
        bit = remaining & (jnp.uint32(0) - remaining)
        slot = jax.lax.population_count((bit - jnp.uint32(1)).astype(jnp.int32))
        value = update(slot | (upper.astype(jnp.int32) << 5), value)
        return jnp.where(upper, low, low ^ bit), jnp.where(upper, high ^ bit, high), value

    count = sum(jax.lax.population_count(word.astype(jnp.int32)) for word in schedule)
    return jax.lax.fori_loop(0, count, visit, (*schedule, initial))[2]


def _observe(data, game, column):
    """Recover the strict visible SELF packet for one observer."""
    # The geometry pass already identified potentially useful original groups.
    observer = data.observers[game, column]
    slots = jnp.arange(64)
    group = jnp.minimum(slots, storage.GROUPS - 1)
    key = game, column, group
    plan = data.geometry.stage_plan[key]
    accepted = data.accepted[game, observer, group]
    active = accepted & (slots < storage.GROUPS) & (slots < data.count[game])
    active &= data.geometry.focus_position[key] >= 0
    bits = jnp.uint32(1) << (slots & 31).astype(jnp.uint32)

    def order(gate):
        """Keep the original identities of all eligible group records."""
        # The high part carries the physical offset, even for a sparse row.
        kept = jnp.where(active & gate, bits, 0)
        return union(jnp.where(slots < 32, kept, 0), 0), union(jnp.where(slots >= 32, kept, 0), 0)

    observations = order((plan & jnp.uint32(record_geometry.VISIBLE_FINESSE)) != 0)
    needed = (observations[0] | observations[1]) != 0
    blockers = order(needed & ((plan & jnp.uint32(record_geometry.FINESSE_BLOCKER)) != 0))
    duties = _walk(blockers, lambda i, old: _blockers(data, (game, column, i), old), jnp.uint32(0))
    empty = (jnp.zeros((32,), jnp.uint32),) * 5
    return _walk(observations, lambda i, old: _vote(data, (game, column, i), duties, old), empty)


def _kernel(data, masks, dependencies, readers):
    """Publish the strict visible SELF packet for one observer."""
    # Only the public SELF inspection path needs a separate observation.
    game, column = pl.program_id(0), pl.program_id(1)
    result = _observe(data, game, column)

    # Each warp owns a disjoint output slice. Register padding never reaches
    # either the physical packet or the next observer's first card.
    cards = jnp.arange(32)
    row = game, column, cards
    pl.store(masks, row, result[0], mask=cards < 20)
    for half in range(2):
        pl.store(dependencies, (*row, half), result[half + 1], mask=cards < 20)
        pl.store(readers, (*row, half), result[half + 3], mask=cards < 20)


def collect(support, proof, scope, bank, observers, geometry):
    """Read blocker and supplier windows directly in the indexed observer bank.

    Args:
        support: Final SELF support in physical hand order.
        proof: Dependencies of the final SELF words.
        scope: Immutable SELF owner premises.
        bank: Same original accepted clues used by ordinary projection.
        observers: Physical observer seats for the current columns.
        geometry: Shared original group and stage positions.

    Returns:
        Observed certificates with no additional establishment permission.
    """
    # The fifth attempt is part of the original evidence even though the
    # four ordinary stage positions already cover the standard hand.
    lookup = jax.vmap(record_geometry.current_positions)(scope.cards[:, 0])
    fifth = _fifth(bank.play_routes)
    data = _Inputs(support, proof, scope.ground, scope.hidden, scope.bits,
                   observers.astype(jnp.int32), bank.count, bank.accepted, bank.save_routes,
                   fifth, lookup, geometry)
    word = jax.ShapeDtypeStruct(support.shape, jnp.uint32)
    pair = jax.ShapeDtypeStruct((*support.shape, 2), jnp.uint32)
    run = pallas_backend.call(
        _kernel, out_shape=(word, pair, pair), grid=observers.shape,
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1),
        name="hsm_visible_finesse")
    masks, dependencies, readers = run(data)
    return clue_sources.SourceProofs(masks, dependencies, readers, jnp.zeros_like(masks, jnp.bool_))


def _fifth(play):
    """Keep packed stage words until an actual fifth attempt is read."""
    # Unpacked stage ledgers retain their explicit candidate axis.
    return play.candidate_ids if play.stage_roles is None else play.candidate_ids[..., 4]


class _Self:
    """Bind the actual observer hand before reading a stage or card."""

    def __init__(self, field, observer):
        """Select one observer in the original unchanged array."""
        # The observer index also gives its SELF row in the owner table.
        self.field = field
        self.observer = observer

    def __getitem__(self, key):
        """Read that physical SELF row at the requested positions."""
        # No full gather of all twenty support and proof slots is necessary.
        if self.field.shape[1:3] == (1, 1):
            return self.field[(key[0], 0, 0, *key[2:])]
        return self.field[(*key[:2], self.observer, *key[2:])]


def _release(bits, row, result, prior, muted, output):
    """Apply the existing proof cost and independent reader rule to every hand."""
    # A supplier observed through the hand being modeled is never independent.
    # The original certificate wins ties. The winning proof and both reader
    # words must always travel together, even when they belong to an old claim.
    game, column, observer = row
    active = ~muted[game, column, observer]
    slots = jnp.arange(32)
    valid = slots < 20
    mask, low, high, first, second = result

    def size(word):
        """Count stable card dependencies in this half of the evidence."""
        # Use the native signed population count with a full unsigned payload.
        return jax.lax.population_count(word.astype(jnp.int32))

    cost = size(low) + size(high)

    def publish(owner, _):
        """Select and publish all twenty positions of this owner at once."""
        # Every held card lies within its owner's four physical positions.
        hand = owner * 4 + jnp.arange(4)
        held = tuple(union(bits[game, column, hand, side], 0) for side in range(2))
        conflict = (held[0] & first) | (held[1] & second)
        candidate = active & (mask != 0) & (conflict == 0)
        key = game, column, owner, jnp.minimum(slots, 19)
        dest = game, column, owner, slots
        old = prior.masks[key]
        a, b = prior.dependencies[(*key, 0)], prior.dependencies[(*key, 1)]
        take = candidate & ((old == 0) | (cost < size(a) + size(b)))
        live = ~muted[game, column, owner]
        chosen = jnp.where(live, jnp.where(take, mask, old), 0)
        confirmed = live & ~take & prior.established[key]
        pl.store(output.masks, dest, chosen, mask=valid)
        pl.store(output.established, dest, confirmed, mask=valid)
        for i, (value, readers, before) in enumerate(((low, first, a), (high, second, b))):
            deps = jnp.where(live, jnp.where(take, value, before), 0)
            evidence = jnp.where(live, jnp.where(take, readers, prior.readers[(*key, i)]), 0)
            pl.store(output.dependencies, (*dest, i), deps, mask=valid)
            pl.store(output.readers, (*dest, i), evidence, mask=valid)
        return ()

    jax.lax.fori_loop(0, 5, publish, ())


def _project(data, prior, muted, output):
    """Pass strict observations straight to all five masked owner packets."""
    # Each independent observer first evaluates the same chronological walk.
    game, column = pl.program_id(0), pl.program_id(1)
    observer = data.observers[game, column]
    sources = tuple(_Self(value, observer) for value in data[:5])
    local = _Inputs(*sources, *data[5:])
    result = _observe(local, game, column)
    _release(local.bits, (game, column, observer), result, prior, muted, output)


def project(context, bank, muted):
    """Observe once in SELF and publish only fully qualified owner evidence."""
    # The caller keeps all original owner permissions for ordinary role laws.
    scope = context.inputs
    lookup = jax.vmap(record_geometry.current_positions)(scope.cards[:, 0, 0])
    observers = context.observer_ids.astype(jnp.int32)
    data = _Inputs(context.support, context.dependencies, scope.ground, scope.hidden,
                   scope.bits, observers, bank.count, bank.accepted, bank.save_routes,
                   _fifth(bank.play_routes), lookup, context.geometry)
    shape = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), context.sources)
    run = pallas_backend.call(
        _project, out_shape=(shape,), grid=observers.shape, name="hsm_visible_owners",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    return run(data, context.sources, muted)[0]
