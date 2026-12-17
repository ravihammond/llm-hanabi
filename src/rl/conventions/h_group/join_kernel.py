"""Keep an owner's entire chronological clue history within one JAX program."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp

from . import lane_kernel, lane_stages, prompt_waits, scope_records
from .matching_kernel import union


class State(NamedTuple):
    """Eight adjustable hand words with their original provenance."""

    words: tuple
    low: tuple
    high: tuple


class _GroupField:
    """Attach the current bank key to each access of the shared rule."""

    def __init__(self, reference, key):
        """Hold the current game, observer and clue coordinates."""
        # The lane kernel usually sees a queue of independent clue rows.
        self.reference = reference
        self.key = key

    def __getitem__(self, index):
        """Replace the compact row index with its original coordinates."""
        # Every suffix still indexes the same lane, stage and attempt.
        return self.reference[(*self.key, *index[1:])]


class _Value:
    """Provide one common operand to all lanes of the owner program."""

    def __init__(self, value):
        """Retain a value computed from the most recent hand."""
        # Freeze the word before the next clue changes the hand.
        self.value = value

    def __getitem__(self, index):
        """Broadcast one current word across alternative meanings."""
        # These lanes share the same proof.
        del index
        return self.value + jnp.zeros(16, jnp.uint32)


def _read(frame, row, slots, positions, state):
    """Overlay the current hand on immutable visible cards."""
    # All consumers of this clue see the words produced by the preceding one.
    local = slots[row, positions]
    words = frame.support[row, positions]
    low = frame.proof[row, positions, 0]
    high = frame.proof[row, positions, 1]
    for i in range(8):
        words = jnp.where(local == i, state.words[i], words)
        low = jnp.where(local == i, state.low[i], low)
        high = jnp.where(local == i, state.high[i], high)
    return words, low, high


def _outside(frame, row, slots, state, group, key, focus):
    """Recheck every outside helper against the current owner evidence."""
    # A helper that now depends on the focus cannot supply an earlier rank.
    indices = jnp.arange(32)
    source = (*key, jnp.minimum(indices, 19))
    waits = group.waits
    position = waits.positions[source].astype(jnp.int32)
    words, lo, hi = _read(frame, row, slots, position, state)
    masks = waits.source_masks[source]
    lo = (lo | waits.source_proof[(*source, 0)]) & focus[0]
    hi = (hi | waits.source_proof[(*source, 1)]) & focus[1]
    valid = (indices < 20) & waits.present[source] & ((lo | hi) == 0)
    words = jnp.where(valid & ((words & masks) != 0), masks, 0)
    played = prompt_waits.played_mask(frame.scope.playable[row])
    available = union(words, 0) | played
    lower = prompt_waits.completed_prefix(words) & ~words
    return union(jnp.where((lower & ~available) == 0, words & ~played, 0), 0)


def _dependencies(frame, row, slots, state, group, key, focus):
    """Preserve the union of every original reader when a card narrows."""
    # A withdrawn or departed supplier can still own the original evidence.
    cards = jnp.minimum(jnp.arange(32), 19)
    _, low, high = _read(frame, row, slots, cards, state)
    used = frame.scope.bits[row, cards, 0] & group.reader_bits[(*key, 0)]
    used |= frame.scope.bits[row, cards, 1] & group.reader_bits[(*key, 1)]
    return (focus[0] | union(jnp.where(used != 0, low, 0), 0),
            focus[1] | union(jnp.where(used != 0, high, 0), 0))


def _operands(frame, row, closure, slots, group, key, sources):
    """Reuse the same four-stage Play and Save closure for this original clue."""
    # Stage codes, memberships and waits live once per original observer.
    def bank(operand):
        """Use the group's coordinates for every indexed read."""
        # All attempts read the same historical clue.
        return _GroupField(operand, key)

    return SimpleNamespace(
        sources=_Value(sources), playable=_Value(frame.scope.playable[row]),
        support=frame.support, slots=slots, stages=bank(group.program.stage_words),
        masks=bank(group.program.stage_identity_masks), flags=bank(group.routes.flags),
        positions=bank(group.routes.positions), waits=bank(group.routes.wait_masks),
        windows=bank(group.program.window_words), hidden=closure.hidden,
        strong=closure.strong, occupied=closure.valid, capacity=closure.capacity_words,
        once=closure.external_once, twice=closure.external_twice, dead=closure.dead)


def _stage_count(group, key, lanes, eligible):
    """Find the last stage that can affect any compatible Play.

    Args:
        group: Prepared physical stage and response geometry.
        key: Original observer and chronological clue coordinates.
        lanes: Original Play lane for each register.
        eligible: Live Play alternatives consistent with the current focus.

    Returns:
        Number of ordered stages to retain, including every earlier response.
    """
    # A completed stage can still consume a supplier needed by a later rank.
    # Never skip it in the middle. An unused trailing stage changes no domain,
    # and a discharged one can affect only the unused consumption history.
    index = (*key, lanes[:, None], jnp.arange(4)[None, :])
    code = group.program.stage_words[index].astype(jnp.uint32)
    role = code & jnp.uint32(255)
    prompt = (role == 2) & ((code & (512 | 1024)) == 0)
    open_stage = (group.routes.flags[index] & 64) == 0
    required = eligible[:, None] & (role != 0) & (open_stage | prompt)
    return jnp.max(jnp.where(required, jnp.arange(4) + 1, 0))


def readings(frame, row, closure, slots, group, key, saves, state, data):
    """Close each alternative and retain the exact evidence it may export.

    Args:
        frame: Immutable owner position and reader frame.
        row: Current owner.
        closure: Current concealed positions and copy capacities.
        slots: Inverse concealed position map.
        group: Shared group geometry and original stage operands.
        key: Original game, observer and group.
        saves: Stage-free Save alternatives.
        state: Concealed domains and original evidence.
        data: Original stage and wait policy for this group.

    Returns:
        Eight adjustable domains per alternative and compatibility flags.
    """
    # The first five lanes are Plays and the next five are stage-free Saves.
    lanes = jnp.arange(16)
    play = lanes < 5
    lane = jnp.minimum(jnp.where(play, lanes, lanes - 5), 4)
    code = group.program.lane_words[(*key, lane)].astype(jnp.uint32)
    source = key
    if group.focus_position.shape[1] == 1:
        source = key[0], frame.observer[row], key[2]
    identity = jnp.where(play, code & 255, saves.identities[(*source, lane)].astype(jnp.uint32))
    alive = jnp.where(play, (code & 256) != 0, saves.alive[(*source, lane)])
    bit = jnp.uint32(1) << jnp.minimum(identity, jnp.uint32(25))
    position = group.focus_position[key].astype(jnp.int32)
    domain = _read(frame, row, slots, jnp.maximum(position, 0), state)[0]
    domain = jnp.where(position < 0, group.focus_public[key], domain)
    valid = (lanes < 10) & alive & (identity < 25) & ((domain & bit) != 0)
    word = tuple(jnp.where(closure.indices[row, i] == position, x & bit, x)
                 for i, x in enumerate(state.words))
    limit = _stage_count(group, key, lane, valid & play)
    changed, possible, _ = lane_kernel._restrict(data, row, lane, word, valid, limit=limit)
    word = tuple(jnp.where(play, after, before) for before, after in zip(word, changed))
    after, possible = lane_kernel._close(data, row, word, jnp.where(play, possible, valid))
    # Unqualified assumptions can confirm their own focus and nothing else.
    qualified = ~play | ((code & 1024) != 0)
    result = []
    for i, x in enumerate(after):
        visible = qualified | (closure.indices[row, i] == position)
        admitted = jnp.where(visible, x, state.words[i])
        result.append(admitted)
    return tuple(result), possible


def _update(state, candidate, dependency):
    """Retain only nonempty restrictions, including their exact readers."""
    # No surviving candidate leaves the original owner domain intact.
    words, lo, hi = [], [], []
    for i, word in enumerate(state.words):
        narrowed = word & candidate[i]
        changed = (narrowed != 0) & (narrowed != word)
        words.append(jnp.where(changed, narrowed, word))
        lo.append(state.low[i] | jnp.where(changed, dependency[0], 0))
        hi.append(state.high[i] | jnp.where(changed, dependency[1], 0))
    return State(tuple(words), tuple(lo), tuple(hi))


def _kernel(frame, group, focus_ids, saves, operands, words, proof):
    """Execute all remaining originals without writing an intermediate hand."""
    # Each active owner's program consumes its own chronological membership.
    row = pl.program_id(0)
    game, seat = frame.game[row], frame.observer[row]
    closure, slots, remaining, count = operands
    initial = _initial(frame, closure, row)

    def step(_, carry):
        """Read the lowest unprocessed bit, then publish the exact meet."""
        # Every update is visible to subsequent focus, wait and proof tests.
        state, low, high = carry
        first = low != 0
        word = jnp.where(first, low, high)
        shifts = jnp.arange(32)
        bits = jnp.uint32(1) << shifts.astype(jnp.uint32)
        index = jnp.min(jnp.where((word & bits) != 0, shifts, 32))
        key = game, seat, index | ((low == 0).astype(jnp.int32) << 5)
        card = focus_ids[key]
        # An actor-only preview stores its geometry in column zero. Keep
        # actual bank coordinates for the original focus and Save readings.
        if group.focus_position.shape[1] == 1:
            key = game, 0, key[2]
        bit = jnp.uint32(1) << (card.astype(jnp.uint32) & 31)
        provenance = (jnp.where((card >= 0) & (card < 32), bit, 0),
                      jnp.where(card >= 32, bit, 0))
        sources = _outside(frame, row, slots, state, group, key, provenance)
        dependency = _dependencies(frame, row, slots, state, group, key, provenance)
        data = _operands(frame, row, closure, slots, group, key, sources)
        local, possible = readings(frame, row, closure, slots, group, key, saves, state, data)
        domains = tuple(union(jnp.where(possible, word, 0), 0) for word in local)
        after = _update(state, domains, dependency)
        left = word & (word - jnp.uint32(1))
        return after, jnp.where(first, left, low), jnp.where(first, high, left)

    start = initial, remaining[row, 0], remaining[row, 1]
    final, _, _ = jax.lax.fori_loop(0, count[row], step, start)
    positions = jnp.arange(32)
    values = _read(frame, row, slots, jnp.minimum(positions, 19), final)
    pl.store(words, (row, positions), values[0], mask=positions < 20)
    pl.store(proof, (row, positions, 0), values[1], mask=positions < 20)
    pl.store(proof, (row, positions, 1), values[2], mask=positions < 20)


def _initial(frame, closure, row):
    """Load each concealed card once, leaving padding at zero."""
    # Visible cards stay in their immutable original locations.
    words, low, high = [], [], []
    for i in range(8):
        slot = jnp.minimum(closure.indices[row, i], 19)
        valid = closure.valid[row, i]
        words.append(jnp.where(valid, frame.support[row, slot], 0))
        low.append(frame.proof[row, slot, 0])
        high.append(frame.proof[row, slot, 1])
    return State(tuple(words), tuple(low), tuple(high))


def _plan(reader, order):
    """Retain all groups from the first unresolved original onwards."""
    # Complete simple prefixes leave a settled numerical hand unchanged.
    closure = scope_records._closure_geometry(reader.support, reader.scope, reader.indices)
    stages = lane_stages.prepare(reader.indices, reader.scope.cards)
    settled = scope_records._settled(reader.support, closure)
    lo, hi = order.usable[0], order.usable[1]
    left = lo & order.uncertain[0]
    right = hi & order.uncertain[1]
    lo = jnp.where(settled, lo & (left | -left), lo)
    hi = jnp.where(settled & (left == 0), hi & (right | -right), hi)
    remaining = jnp.stack((lo, hi))
    count = jax.lax.population_count(remaining).sum(dtype=jnp.int32)
    return closure, stages.slots, remaining, count


def join(bank, geometry, readers, orders):
    """Visit all incoming owners in a single JAX kernel."""
    # The existing complete path remains available at other hand sizes.
    operands = jax.vmap(_plan)(readers, orders)
    shape = tuple(jax.ShapeDtypeStruct(value.shape, value.dtype)
                  for value in readers[:2])
    run = pl.pallas_call(
        _kernel, out_shape=shape, grid=(readers.support.shape[0],),
        compiler_params={"triton": {"num_warps": 1, "num_stages": 1}},
        name="hsm_ordered_join")
    words, evidence = run(readers, geometry, bank.focus_card_ids, bank.save_routes, operands)
    return readers._replace(support=words, proof=evidence)
