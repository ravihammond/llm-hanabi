"""Read one original Play and its outside witnesses in a single JAX program."""

from typing import NamedTuple

import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp

from . import matching_kernel, prompt_waits, record_geometry, record_program
from . import response_preview, storage


class Ledger(NamedTuple):
    """Keep a single reference to each original premise."""

    seats: jax.Array
    lengths: jax.Array
    lookup: jax.Array
    public: jax.Array
    focus: jax.Array
    plays: object
    saves: object
    waits: object
    original_rows: jax.Array | None


def _bits(card, half):
    """Map a stable card ID to the corresponding half of a provenance pair."""
    # Split the stable ID before shifting so the two words never overlap.
    bit = jnp.uint32(1) << (card & 31).astype(jnp.uint32)
    return jnp.where((card >> 5) == half, bit, jnp.uint32(0))


def _candidates(data, row, stage, focus, program, positions, destination):
    """Read all original suppliers and assemble flags and both reader words."""
    # Each thread follows one stage. Even the fifth original, normally absent
    # from the four-card hand, can contribute to the original certificate.
    routes = data.plays
    game = row[0]
    index = (*row, stage // 4, stage % 4)
    enabled = program.candidate_enabled.astype(jnp.uint32)
    answer = routes.fulfilled_by[index].astype(jnp.int32)
    flags = jnp.zeros_like(enabled)
    low = high = flags
    for slot in range(5):
        card = routes.candidate_ids[(*index, slot)].astype(jnp.int32)
        member = ((enabled & (1 << slot)) != 0) & (card >= 0)
        safe = jnp.maximum(card, 0)
        place = data.lookup[game, safe].astype(jnp.int32)
        held = member & (place > 0)
        if slot < 4:
            flags |= held.astype(jnp.uint32) << jnp.uint32(slot)
            target = (*destination, jnp.arange(32) // 4, stage % 4, slot)
            pl.store(positions, target, jnp.maximum(place - 1, 0).astype(jnp.int8),
                     mask=jnp.arange(32) < 20)

        low |= jnp.where(member, _bits(card, 0), 0)
        high |= jnp.where(member, _bits(card, 1), 0)
        public = data.public[game, safe].astype(jnp.int32)
        word = jnp.uint32(1) << jnp.maximum(public, 0).astype(jnp.uint32)
        matches = member & (public >= 0) & ((program.stage_identity_masks & word) != 0)
        answered = member & (card == answer)
        fallback = member & (card == focus) & (program.stage_roles == 3) & program.conditional
        released = answered | (matches & program.stage_retired)
        flags |= (answered & program.done).astype(jnp.uint32) << jnp.uint32(5)
        flags |= (released & program.done).astype(jnp.uint32) << jnp.uint32(6)
        flags |= fallback.astype(jnp.uint32) << jnp.uint32(7)
    withdrawn = program.supplier_withdrawn & program.done & (answer >= 0)
    flags |= withdrawn.astype(jnp.uint32) << jnp.uint32(6)
    # Membership of the fifth slot contributes only to retention.
    return flags.astype(jnp.uint8), (low, high), held


def _witnesses(data, row, target, focus, readers, required, result):
    """Index original outside suppliers without dropping historical readers.

    Args:
        data: Stable hands and original supplier ledger.
        row: Game, actual observer and original group index.
        target: Corresponding slot in the numerical reader queue.
        focus: Stable ID of the original focus.
        readers: Both halves of the stage membership evidence.
        required: Whether each original stage names a duty.
        result: Writable supplier and reader fields of the shared geometry.
    """
    # Each wait belongs to the same historical row as its stages. Keep the
    # source's own identity out of the aggregate of original requirements.
    offsets = jnp.arange(32)
    slot = jnp.minimum(offsets, 19)
    live = offsets < 20
    # The same physical hand supplies both card locations and witnesses.
    game, observer, group = row
    source = game, observer, group, slot
    # The compact bank carries the original labels above the 50 reader
    # bits. Remove both labels before merging any provenance into the group.
    low = data.waits.source_proof[(*source, 0)]
    high = data.waits.source_proof[(*source, 1)]
    if isinstance(data.waits, storage.WaitLedger):
        card, masks, high = storage.read_source(high)
    else:
        card = data.waits.card_ids[source].astype(jnp.int32)
        masks = data.waits.source_masks[source]
    position = data.lookup[game, jnp.maximum(card, 0)].astype(jnp.int32)
    dependent = jnp.zeros_like(card, jnp.bool_)
    for half, names in enumerate(readers):
        proof = (low, high)[half]
        dependent |= (proof & _bits(focus, half)) != 0
        suppliers = matching_kernel.union(jnp.where(required & live, names, 0), 0)
        all_cards = matching_kernel.union(jnp.where(live, names | proof, 0), 0)
        result.reader_bits[(*target, half)] = all_cards | _bits(focus, half)
        result.supplier_bits[(*target, half)] = suppliers | _bits(focus, half)

    # Keep every historical reader above, even if its own original source
    # cannot supply this focus. Only the numerical helper needs this filter.
    packed = prompt_waits.pack_source(card, position, focus, dependent, masks)
    pl.store(result.waits, (*target, offsets), packed, mask=live)


def _program(routes, row, original, stage):
    """Read only the original fields needed to classify each code word."""
    # Silence only changes compatibility and the cursor. The immutable
    # prerequisites and original suppliers keep their physical game index.
    lane = (*row, stage // 4)
    current = (*lane, stage % 4)
    index = (*original, stage // 4, stage % 4)
    return record_program.prepare(routes.replace(
        identities=routes.identities[lane], alive=routes.alive[lane],
        retired=routes.retired[lane], evidence_allowed=routes.evidence_allowed[lane],
        stage_roles=routes.stage_roles[index], conditional=routes.conditional[index],
        done=routes.done[index], stage_retired=routes.stage_retired[index],
        candidate_enabled=routes.candidate_enabled[index], cursor=routes.cursor[current],
        stage_identity_masks=routes.stage_identity_masks[index]))


def _stage_any(flags, axis):
    """Reduce an ordered stage dimension using the GPU integer vote."""
    # The pinned Pallas backend supplies min and max on register arrays.
    return jnp.max(flags.astype(jnp.int32), axis=axis) != 0


def _combine(words, axis):
    """Union the possible original identities across the final dimension."""
    # The Pallas primitive takes a nonnegative axis.
    return matching_kernel.union(words, axis % words.ndim)


def _stage_plan(program, flags):
    """Share both ordered prefix lengths and the open Prompts across readers.

    Args:
        program: Physical Plays with one register for each of their stages.
        flags: Current discharge status from the same physical candidates.

    Returns:
        Five six-bit schedules and two group-level Finesse eligibility flags.
    """
    # Consumed cards still matter before a later rank, but cannot change
    # a hand when only discharged stages follow. Historical evidence keeps
    # every occupied stage, even if its most recent duty was discharged.
    role = program.stage_roles
    prompt = (role == 2) & ~program.done & ~program.stage_retired
    open_stage = (flags & 64) == 0
    required = (role != 0) & (open_stage | prompt)
    occupied = (role != 0) | (program.stage_identity_masks != 0)
    numbers = jnp.arange(4)[None, :] + 1
    historical = jnp.max(jnp.where(occupied.reshape((8, 4)), numbers, 0), 1)
    current = jnp.max(jnp.where(required.reshape((8, 4)), numbers, 0), 1)
    outside = _stage_any(prompt.reshape((8, 4)), 1)
    code = historical * 5 + current + outside.astype(jnp.int32) * 32
    lanes = jnp.arange(8)
    shifts = (jnp.minimum(lanes, 4) * 6).astype(jnp.uint32)
    # The fields share no bits, so their sum cannot carry into another lane.
    plan = jnp.sum(jnp.where(lanes < 5, code, 0).astype(jnp.uint32) << shifts)

    # Only a pending Finesse with evidence permission can block deferral.
    # A conditional one can additionally supply the observed visible card.
    valid = (jnp.arange(32) < 20) & program.alive & program.evidence_allowed
    eligible = valid & (role == 3) & ~program.done & ~program.stage_retired
    blocker = _stage_any(eligible, 0)
    visible = _stage_any(eligible & program.conditional, 0)
    plan |= jnp.where(blocker, jnp.uint32(record_geometry.FINESSE_BLOCKER), 0)
    return plan | jnp.where(visible, jnp.uint32(record_geometry.VISIBLE_FINESSE), 0)


def _readings(data, row, target, flags, fifth, program, result):
    """Publish shared group permissions from the stages already in registers.

    Args:
        data: Physical Play and Save records.
        row: Actual game, observer and clue index.
        target: Destination observer column and original group.
        flags: Current membership and original answer flags.
        fifth: Current membership of the fifth original, if present.
        program: Original Play operands for each stage.
        result: Prepared group geometry shared by the subsequent owners.
    """
    # One register represents one stage. The first twenty are real, and
    # the remaining twelve may never name a source or surviving alternative.
    live = jnp.arange(32) < 20
    pending = ((flags & jnp.uint8(15)) != 0) | fifth
    pending &= (flags & jnp.uint8(32)) == 0
    retained = live & pending & program.alive & (program.stage_roles != 0)
    result.retained[target] = _stage_any(retained, 0)
    result.stage_plan[target] = _stage_plan(program, flags)

    # Every stage of a lane has the same original identity and permissions.
    # Keep one copy, then apply the same eligibility rules as ordinary JAX.
    lanes = jnp.where(live, program.lane_words, 0).astype(jnp.int32).reshape((8, 4))
    routes = record_program.PlayProgram(
        jnp.max(lanes, axis=1).astype(jnp.uint16), None,
        program.stage_words.reshape((8, 4)), program.window_words.reshape((8, 4)))
    geometry = record_geometry.RouteGeometry(None, flags.reshape((8, 4)))
    groups = record_geometry.GroupGeometry(geometry, None, None, None, None, routes)
    slot = jnp.arange(8)
    index = (*row, jnp.minimum(slot, 4))
    saved = data.saves.identities[index].astype(jnp.int32)
    active = (slot < 5) & (saved >= 0) & data.saves.alive[index]
    bit = jnp.uint32(1) << jnp.maximum(saved, 0).astype(jnp.uint32)
    mask = _combine(jnp.where(active, bit, 0), 0)
    readings = record_geometry.reading_masks(
        groups, mask, stage_any=_stage_any, combine=_combine)
    active_save = _combine(jnp.where(active & ~data.saves.retired[index], bit, 0), 0)
    masks = record_geometry.projection_masks(
        groups, mask, active_save, stage_any=_stage_any, combine=_combine)
    for output, value in zip(result.readings + result.projections, readings + masks, strict=True):
        output[target] = value


def _unused(result, target):
    """Leave a canonical inert program when no original clue occupies this row."""
    # No lookup is needed for an absent focus, wait, or candidate.
    result.retained[target] = jnp.bool_(False)
    result.stage_plan[target] = jnp.uint32(0)
    for mask in result.readings + result.projections:
        mask[target] = jnp.uint32(0)
    result.focus_position[target] = jnp.int8(-1)
    result.focus_public[target] = jnp.uint32(1 << 25)
    halves = (*target, jnp.arange(2))
    result.reader_bits[halves] = jnp.zeros(2, jnp.uint32)
    result.supplier_bits[halves] = jnp.zeros(2, jnp.uint32)
    lanes = jnp.arange(8)
    pl.store(result.program.lane_words, (*target, lanes),
             jnp.full((8,), 255, jnp.uint16), mask=lanes < 5)
    slots = jnp.arange(32)
    stages = (*target, slots // 4, slots % 4)
    pl.store(result.program.stage_words, stages, jnp.zeros(32, jnp.uint16), mask=slots < 20)
    pl.store(result.program.window_words, stages, jnp.zeros(32, jnp.uint16), mask=slots < 20)
    pl.store(result.routes.flags, stages, jnp.zeros(32, jnp.uint8), mask=slots < 20)
    cards = jnp.arange(128)
    positions = (*target, cards // 16, (cards // 4) % 4, cards % 4)
    pl.store(result.routes.positions, positions, jnp.zeros(128, jnp.int8), mask=cards < 80)
    pl.store(result.waits, (*target, slots), jnp.zeros(32, jnp.uint32), mask=slots < 20)


def _kernel(data, result):
    """Dispatch each warp according to its original clue ordinal."""
    # Only the prefix with real records needs interpretation.
    group, column, game = pl.program_id(0), pl.program_id(1), pl.program_id(2)
    jax.lax.cond(group < data.lengths[game],
                 lambda: _live(data, result),
                 lambda: _unused(result, (game, column, group)))


def _live(data, result):
    """Read one observer's original group and map every stable card once."""
    # Dispatch the complete observer and original clue axes in parallel.
    group, column, game = pl.program_id(0), pl.program_id(1), pl.program_id(2)
    row = game, data.seats[game, column], group
    target = game, column, group
    focus = data.focus[row].astype(jnp.int32)
    safe = jnp.maximum(focus, 0)
    place = data.lookup[game, safe].astype(jnp.int32)
    result.focus_position[target] = jnp.where(focus >= 0, place - 1, -1).astype(jnp.int8)
    identity = data.public[game, safe].astype(jnp.int32)
    identity = jnp.where(identity >= 0, identity, 25)
    result.focus_public[target] = jnp.uint32(1) << identity.astype(jnp.uint32)

    offsets = jnp.arange(32)
    stage = jnp.minimum(offsets, 19)
    # Extra readers refer to the exact same public cards as their source.
    physical = game if data.original_rows is None else data.original_rows[game]
    original = physical, row[1], group
    data = data._replace(plays=storage.read_routes(data.plays))
    program = _program(data.plays, row, original, stage)
    flags, readers, fifth = _candidates(
        data, original, stage, focus, program, result.routes.positions, target)
    _readings(data, row, target, flags, fifth, program, result)
    index = (*target, offsets // 4, offsets % 4)
    pl.store(result.routes.flags, index, flags, mask=offsets < 20)
    pl.store(result.program.stage_words, index, program.stage_words, mask=offsets < 20)
    pl.store(result.program.window_words, index, program.window_words, mask=offsets < 20)
    pl.store(result.program.lane_words, (*target, offsets // 4), program.lane_words,
             mask=(offsets < 20) & (offsets % 4 == 0))
    _witnesses(data, original, target, focus, readers, program.stage_roles != 0, result)


def prepare(state, seats, cards):
    """Index immutable helper eligibility beside the original clue groups.

    Args:
        state: Retained records aligned with this numerical reader queue.
        seats: Physical observer for every requested column.
        cards: Current stable IDs for each reader's hands.

    Returns:
        Indexed observer geometry with all outside witness fields aligned.
    """
    # Each reader can use a different hypothetical response while sharing
    # the original physical ledger with the committed observation.
    bank = state.clues
    plays = bank.play_routes
    waits = bank.prompt_waits
    rows = None
    if isinstance(waits, response_preview.OriginalRows):
        rows, waits = waits
    shape = (*seats.shape, bank.accepted.shape[-1])

    def entry(tail, dtype):
        """Give each original group the same per-card and per-stage layout."""
        # Allocation only reflects the logical shape, never the padded registers.
        return jax.ShapeDtypeStruct(shape + tail, dtype)

    pairs = entry((2,), jnp.uint32)
    short = entry((5, 4), jnp.uint16)
    program = record_program.PlayProgram(entry((5,), jnp.uint16), None, short, short)
    outside = entry((20,), jnp.uint32)
    routes = record_geometry.RouteGeometry(entry((5, 4, 4), jnp.int8), entry((5, 4), jnp.uint8))
    readings = record_geometry.ReadingMasks(*(entry((), jnp.uint32),) * 6)
    projections = record_geometry.ProjectionMasks(*(entry((), jnp.uint32),) * 4)
    output = record_geometry.GroupGeometry(
        routes, entry((), jnp.int8), entry((), jnp.uint32), pairs, pairs,
        program, outside, readings, entry((), jnp.bool_), entry((), jnp.uint32), projections)
    lookup = jax.vmap(record_geometry.current_positions)(cards)
    ledger = Ledger(seats.astype(jnp.int32), bank.count, lookup, state.revealed_identities,
                    bank.focus_card_ids, plays, bank.save_routes, waits, rows)
    call = pl.pallas_call(_kernel, out_shape=(output,), grid=shape[::-1],
                          compiler_params={"triton": {"num_warps": 1, "num_stages": 1}},
                          name="hsm_index_originals")
    groups, = call(ledger)
    index = jnp.arange(shape[0])[:, None], seats
    original = index if rows is None else (rows[:, None], seats)
    stages = storage.read_routes(plays).stage_identity_masks[original]
    requirements = waits.required_masks[original][..., :4]
    # Candidates decode a single original attempt only when needed.
    slots = jnp.zeros_like(groups.program.lane_words, dtype=jnp.uint32)
    groups = groups._replace(
        program=groups.program._replace(stage_identity_masks=stages),
        routes=groups.routes._replace(wait_masks=requirements, wait_sources=slots))
    return groups
