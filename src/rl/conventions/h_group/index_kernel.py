"""Read one original Play and its outside witnesses in a single JAX program."""

from functools import partial
from typing import NamedTuple

import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp

from . import pallas_backend
from . import matching_kernel, prompt_waits, record_geometry, record_program
from . import provenance, storage


class Ledger(NamedTuple):
    """Keep a single reference to each original premise."""

    seats: jax.Array
    kinds: jax.Array
    values: jax.Array
    lengths: jax.Array
    lookup: jax.Array
    public: jax.Array
    focus: jax.Array
    plays: object
    saves: object
    waits: object
    touches: jax.Array
    beliefs: jax.Array
    reserved: jax.Array


def _bits(card, half):
    """Map a stable card ID to the corresponding half of a provenance pair."""
    # Split the stable ID before shifting so the two words never overlap.
    bit = jnp.uint32(1) << (card & 31).astype(jnp.uint32)
    return jnp.where((card >> 5) == half, bit, jnp.uint32(0))


def _candidates(data, row, stage, focus, program):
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
            position = jnp.maximum(place - 1, 0).astype(jnp.uint32)
            flags |= position << jnp.uint32(8 + 5 * slot)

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
    return flags, (low, high), held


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
    readers_out, suppliers_out = [], []
    for half, names in enumerate(readers):
        proof = (low, high)[half]
        dependent |= (proof & _bits(focus, half)) != 0
        suppliers = matching_kernel.union(jnp.where(required & live, names, 0), 0)
        all_cards = matching_kernel.union(jnp.where(live, names | proof, 0), 0)
        readers_out.append(all_cards | _bits(focus, half))
        suppliers_out.append(suppliers | _bits(focus, half))

    # Keep every historical reader above, even if its own original source
    # cannot supply this focus. Only the numerical helper needs this filter.
    packed = prompt_waits.pack_source(card, position, focus, dependent, masks)
    if result.waits is not None:
        pl.store(result.waits, (*target, offsets), packed, mask=live)
    return tuple(readers_out + suppliers_out)


def _program(routes, row, stage):
    """Read only the original fields needed to classify each code word."""
    # Every stage reads its original lane and its latest response cursor.
    lane = (*row, stage // 4)
    index = (*lane, stage % 4)
    return record_program.prepare(routes.replace(
        identities=routes.identities[lane], alive=routes.alive[lane],
        retired=routes.retired[lane], evidence_allowed=routes.evidence_allowed[lane],
        stage_roles=routes.stage_roles[index], conditional=routes.conditional[index],
        done=routes.done[index], stage_retired=routes.stage_retired[index],
        candidate_enabled=routes.candidate_enabled[index], cursor=routes.cursor[index],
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
    retained = _stage_any(retained, 0)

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
    # Five spare bits retain exactly the pending stage positions and
    # whether any role ever justified the original prefix reservation.
    named = routes.stage_roles != 0
    active_roles = (named | routes.conditional) & ~routes.done & ~routes.stage_retired
    bits = jnp.uint32(1) << jnp.arange(4, dtype=jnp.uint32)
    agenda = _combine(jnp.where(active_roles, bits, 0), 1)
    agenda |= _stage_any(named, 1).astype(jnp.uint32) << jnp.uint32(4)
    lane_words = routes.lane_words | (agenda << jnp.uint32(11)).astype(jnp.uint16)
    pl.store(result.program.lane_words, (*target, slot), lane_words, mask=slot < 5)
    saved = data.saves.identities[index].astype(jnp.int32)
    active = (slot < 5) & (saved >= 0) & data.saves.alive[index]
    bit = jnp.uint32(1) << jnp.maximum(saved, 0).astype(jnp.uint32)
    mask = _combine(jnp.where(active, bit, 0), 0)
    readings = record_geometry.reading_masks(
        groups, mask, stage_any=_stage_any, combine=_combine)
    active_save = _combine(jnp.where(active & ~data.saves.retired[index], bit, 0), 0)
    masks = record_geometry.projection_masks(
        groups, mask, active_save, stage_any=_stage_any, combine=_combine)
    packed = _permissions(data, row, readings + masks)
    alive = routes.alive | ((slot < 5) & data.saves.alive[index])
    packed = _side_flags(data, row, packed, _stage_any(alive, 0))
    # Unary evidence keeps live Play identities before a missing stage can
    # veto their eventual role. Combine them with every unretired Save.
    ready = routes.alive & ~routes.retired
    positive = active_save | _combine(jnp.where(ready, routes.identity_masks, 0), 0)
    return packed, _stage_plan(program, flags), retained, positive


def _side_flags(data, row, packed, alive):
    """Mark records that can add a side interpretation or reserve a card."""
    # Neither of the two permission words uses bit 31. A touch can add a
    # belief even after its focus has gone. A reservation needs a live lane.
    slot = (*row, jnp.arange(4))
    touched = _stage_any((data.touches[slot] | data.beliefs[slot]) != 0, 0)
    reserved = alive & _stage_any(data.reserved[slot] != 0, 0)
    first = packed[0] | (touched.astype(jnp.uint32) << jnp.uint32(31))
    second = packed[1] | (reserved.astype(jnp.uint32) << jnp.uint32(31))
    return first, second


def _permissions(data, row, masks):
    """Overlay every focus mask on the five identities its clue could name.

    Args:
        data: Original shared clue colours and ranks.
        row: Physical game, observer and original group.
        masks: Six chronological and four projection permissions.

    Returns:
        Two words with five independent identity masks each.
    """
    # The original clue names either a row or a column of the five-by-five
    # identity grid. Every permitted Play and Save is a subset of this line.
    game, _, slot = row
    colour = data.kinds[game, slot] == 0
    value = data.values[game, slot].astype(jnp.uint32)
    origin = jnp.where(colour, value * jnp.uint32(5), value)
    step = jnp.where(colour, jnp.uint32(5), jnp.uint32(1))

    # Move each of the five permission sets onto a different parallel line.
    # The unused upper bits remember which line to restore on a later read.
    label = (origin << jnp.uint32(25)) | (colour.astype(jnp.uint32) << jnp.uint32(30))
    first = second = label
    for i in range(5):
        offset = jnp.uint32(i) * step
        first |= (masks[i] >> origin) << offset
        second |= (masks[i + 5] >> origin) << offset
    return first, second


def _publish(result, target, words):
    """Write the eight group words together in one contiguous transaction."""
    # Values from the stage and supply reductions are common to the warp.
    # Place each in its own lane before writing the whole observer record.
    slots = jnp.arange(8)
    packed = jnp.zeros_like(slots, dtype=jnp.uint32)
    for column, word in enumerate(words):
        packed |= jnp.where(slots == column, word, 0)
    result.table[(*target, slots)] = packed


def _unused(result, target):
    """Leave a canonical inert program when no original clue occupies this row."""
    # No lookup is needed for an absent focus, wait, or candidate.
    result.focus_position[target] = jnp.int8(-1)
    columns = jnp.arange(8)
    result.table[(*target, columns)] = jnp.where(columns == 7, jnp.uint32(25 << 25), 0)
    lanes = jnp.arange(8)
    pl.store(result.program.lane_words, (*target, lanes),
             jnp.full((8,), 255, jnp.uint16), mask=lanes < 5)
    slots = jnp.arange(32)
    stages = (*target, slots // 4, slots % 4)
    if result.program.words is not None:
        pl.store(result.program.words, stages, jnp.zeros(32, jnp.uint32), mask=slots < 20)
    pl.store(result.routes.words, stages, jnp.zeros(32, result.routes.words.dtype), mask=slots < 20)
    if result.waits is not None:
        pl.store(result.waits, (*target, slots), jnp.zeros(32, jnp.uint32), mask=slots < 20)


def _kernel(data, result, position=None):
    """Dispatch each warp according to its original clue ordinal."""
    # Only the prefix with real records needs interpretation.
    if position is None:
        position = pl.program_id(2), pl.program_id(1), pl.program_id(0)
    game, _, group = position
    jax.lax.cond(group < data.lengths[game],
                 lambda: _live(data, result, position),
                 lambda: _unused(result, position))


def _live(data, result, target):
    """Read one observer's original group and map every stable card once."""
    # Dispatch the complete observer and original clue axes in parallel.
    game, column, group = target
    row = game, data.seats[game, column], group
    focus = data.focus[row].astype(jnp.int32)
    safe = jnp.maximum(focus, 0)
    place = data.lookup[game, safe].astype(jnp.int32)
    result.focus_position[target] = jnp.where(focus >= 0, place - 1, -1).astype(jnp.int8)
    identity = data.public[game, safe].astype(jnp.int32)
    identity = jnp.where(identity >= 0, identity, 25)
    public = identity.astype(jnp.uint32) << jnp.uint32(25)

    offsets = jnp.arange(32)
    stage = jnp.minimum(offsets, 19)
    # A generated stage names one original identity, or zero for padding.
    original = data.plays.stage_identity_masks[(*row, stage // 4, stage % 4)]
    if data.plays.stage_roles is not None:
        original = (32 - jax.lax.clz(original.astype(jnp.int32))).astype(jnp.uint32)
    data = data._replace(plays=storage.read_routes(data.plays))
    program = _program(data.plays, row, stage)
    flags, readers, fifth = _candidates(data, row, stage, focus, program)
    masks, schedule, retained, positive = _readings(
        data, row, target, flags.astype(jnp.uint8), fifth, program, result)
    index = (*target, offsets // 4, offsets % 4)
    code = original & jnp.uint32(31)
    code |= program.stage_words.astype(jnp.uint32) << jnp.uint32(5)
    code |= program.window_words.astype(jnp.uint32) << jnp.uint32(16)
    pl.store(result.routes.words, index, flags.astype(result.routes.words.dtype), mask=offsets < 20)
    if result.program.words is not None:
        pl.store(result.program.words, index, code, mask=offsets < 20)
    proofs = _witnesses(data, row, target, focus, readers, program.stage_roles != 0, result)
    public |= positive | (retained.astype(jnp.uint32) << jnp.uint32(31))
    _publish(result, target, masks + proofs + (schedule, public))


def snapshot(groups):
    """Keep computed stage words but borrow original waits in place next turn."""
    # Wait requirements are already present in the immutable clue ledger.
    routes = record_geometry.PackedRoutes(groups.routes.flags)
    program = groups.program._replace(words=None)
    return groups._replace(routes=routes, program=program, waits=None)


class Preview(NamedTuple):
    """Keep the exact original rows already indexed for the proposed silence."""

    indexed: object
    valid: jax.Array
    progress: tuple


def preview(actor, valid):
    """Offer the hypothetical index as the starting point for the real turn."""
    # The real verdict still reads every original public response field.
    # Only the change detector compares against this proposed result.
    play = actor.state.clues.play_routes
    indexed = snapshot(actor.prepared.geometry)
    return Preview(indexed, valid, (play.alive, play.cursor))


class Transition(NamedTuple):
    """Keep the old mutable stage fields until their replacements are known."""

    indexed: object
    valid: jax.Array
    lengths: jax.Array
    changed: jax.Array
    progress: jax.Array


def transition(history, before, response):
    """Track physical membership changes from the same committed card event.

    Args:
        history: Previous indexed response, before choosing the real action.
        before: Original tracker before learning this turn's new evidence.
        response: Per-lane changes and the two stable IDs in the public event.

    Returns:
        Updated evidence rows and changed stable cards, or None without a bank.
    """
    # Invalid donors still have the correct public history. The only changes
    # to it come from the gated public event or an explicit game reset.
    if history is None or history.indexed is None:
        return None
    progress, departed, drawn = response
    changed = provenance.card_bits(departed) | provenance.card_bits(drawn)
    return Transition(history.indexed, history.valid, before.clues.count, changed, progress)


def _changes(history, ledger):
    """Select the exact response changes and superseded or affected clues.

    Args:
        history: Last committed index with this move's updated lane flags.
        ledger: Current original focus IDs and lengths after insertion.

    Returns:
        One refresh flag per chronological group of every observer.
    """
    # Every enabled original, even a passed supplier, has a stable reader bit.
    proof = history.indexed.table[..., 2:4]
    touched = jnp.any((proof & history.changed[:, None, None, :]) != 0, -1)
    dirty = touched | jnp.any(history.progress, axis=-1)

    # A fresh accepted clue can retire older meanings for its own focus.
    # Keep all same-focus records here, even when a new meaning is rejected.
    width = ledger.focus.shape[-1]
    incoming = jnp.minimum(history.lengths, width - 1)
    current = jnp.take_along_axis(ledger.focus, incoming[:, None, None], axis=2)
    inserted = ledger.lengths > history.lengths
    dirty |= inserted[:, None, None] & (current == ledger.focus)
    old = jnp.arange(width) < history.lengths[:, None, None]
    new = jnp.arange(width) < ledger.lengths[:, None, None]
    # Rebuild the complete prefix and padding after an invalid saved row.
    return (dirty & new) | (old != new) | ~history.valid[:, None, None]


def _moved(ledger, result):
    """Locate all current focuses after a shift or a replacement draw."""
    # A card can move within a hand without losing its original identity.
    # Other positions already use the same lookup only when a rule needs them.
    games = jnp.arange(ledger.focus.shape[0])[:, None, None]
    focus = ledger.focus.astype(jnp.int32)
    place = ledger.lookup[games, jnp.maximum(focus, 0)].astype(jnp.int32)
    live = jnp.arange(focus.shape[-1]) < ledger.lengths[:, None, None]
    current = jnp.where(live & (focus >= 0), place - 1, -1)
    return result._replace(focus_position=current.astype(jnp.int8))


def _preview(previous, ledger, result, target):
    """Update only permission masks changed by the proposed silence.

    Args:
        previous: Original public geometry, valid even when a donor failed.
        ledger: Clue history after the hypothetical cursor or survival change.
        result: Aliased record index receiving the updated group.
        target: Game, observer and affected clue positions.
    """
    # No original moved during a hypothetical pass. The candidate flags,
    # historical proofs, public identity and focus all stay unchanged.
    stage = jnp.minimum(jnp.arange(32), 19)
    index = (*target, stage // 4, stage % 4)
    flags = previous.routes.words[index]
    play = storage.read_routes(ledger.plays)
    program = _program(play, target, stage)
    fifth = play.candidate_ids[(*index, 4)].astype(jnp.int32)
    present = ledger.lookup[target[0], jnp.maximum(fifth, 0)] > 0
    present &= (fifth >= 0) & ((program.candidate_enabled & 16) != 0)
    masks, schedule, retained, positive = _readings(ledger, target, target, flags, present,
                                           program, result)

    # Leave unchanged reader pairs at their original addresses. A removed
    # alternative can change retention but cannot change the focus identity.
    public = previous.table[(*target, 7)] & jnp.uint32(0x7E000000)
    public |= positive | (retained.astype(jnp.uint32) << jnp.uint32(31))
    proofs = tuple(previous.table[(*target, number)] for number in range(2, 6))
    _publish(result, target, masks + proofs + (schedule, public))


def _refresh(previous, ledger, changed, result, *, preview):
    """Replace only the original groups that received new information.

    Args:
        previous: Committed index aliased by the updated result.
        ledger: Current original observations for all games.
        changed: Changed observer or original group membership.
        result: Updated group index at the same physical coordinates.
        preview: Whether the only changes are survival and cursor updates.
    """
    # Every game and observer runs at once. One worker holds half the
    # chronological bank, and an empty mask performs no group work.
    width = storage.GROUPS // 2
    start = pl.program_id(0) * width
    game, observer = pl.program_id(2), pl.program_id(1)
    lanes = jnp.arange(32)
    bits = jnp.uint32(1) << lanes.astype(jnp.uint32)
    active = changed[game, observer, start + jnp.minimum(lanes, width - 1)]
    pending = matching_kernel.union(jnp.where((lanes < width) & active, bits, 0), 0)

    def patch(_, remaining):
        """Refresh the lowest pending ordinal exactly once."""
        # Writes to untouched records are unnecessary because their original
        # cards and progress could not have acquired a different meaning.
        bit = remaining & (jnp.uint32(0) - remaining)
        slot = jax.lax.population_count((bit - jnp.uint32(1)).astype(jnp.int32))
        target = game, observer, start + slot
        if preview:
            _preview(previous, ledger, result, target)
        else:
            _kernel(ledger, result, target)
        return remaining ^ bit

    count = jax.lax.population_count(pending.astype(jnp.int32))
    jax.lax.fori_loop(0, count, patch, pending)


def _index(ledger, shape, output, history, changes):
    """Build all current records once or refresh their changed observer rows.

    Args:
        ledger: Current reader columns and their original evidence.
        shape: Unpadded game, observer and original clue counts.
        output: Compact group geometry allocated by the caller.
        history: Indexed previous boundary, if the caller owns one.
        changes: Actual observers changed by passing an earlier response.

    Returns:
        Group geometry corresponding to the current physical ledger.
    """
    # A real turn must compare all original progress. A preview can only
    # change the observers identified by the prospective response test.
    options = {"triton": {"num_warps": 1, "num_stages": 1}}
    if history is None or history.indexed is None:
        run = pallas_backend.call(_kernel, out_shape=(output,), grid=shape[::-1],
                             compiler_params=options, name="hsm_index_originals")
        return run(ledger)[0]

    changed = _changes(history, ledger) if changes is None else changes[2]
    aliases = {i: i for i in range(len(jax.tree.leaves(output)))}
    grid = 2, shape[1], shape[0]
    refresh = partial(_refresh, preview=changes is not None)
    run = pallas_backend.call(refresh, out_shape=(output,), grid=grid,
                         compiler_params=options, input_output_aliases=aliases,
                         name="hsm_index_changed")
    result = run(history.indexed, ledger, changed)[0]
    return _moved(ledger, result) if changes is None else result


def prepare(state, seats, cards, history=None, changes=None):
    """Index immutable helper eligibility beside the original clue groups.

    Args:
        state: Retained records aligned with this numerical reader queue.
        seats: Physical observer for every requested column.
        cards: Current stable IDs for each reader's hands.
        history: Optional previous committed index for this training queue.
        changes: Shared reader response changes, or None for actual actions.

    Returns:
        Indexed observer geometry with all outside witness fields aligned.
    """
    # Responses and their original witnesses use the same physical game row.
    bank = state.clues
    plays = bank.play_routes
    waits = bank.prompt_waits
    shape = (*seats.shape, bank.accepted.shape[-1])

    def entry(tail, dtype):
        """Give each original group the same per-card and per-stage layout."""
        # Allocation only reflects the logical shape, never the padded registers.
        return jax.ShapeDtypeStruct(shape + tail, dtype)

    words = entry((5, 4), jnp.uint32)
    program = record_geometry.PackedProgram(entry((5,), jnp.uint16), words)
    outside = entry((20,), jnp.uint32)
    routes = record_geometry.PackedRoutes(words)
    output = record_geometry.PackedGroups(
        routes, entry((), jnp.int8), entry((8,), jnp.uint32), program, outside)
    lookup = jax.vmap(record_geometry.current_positions)(cards)
    ledger = Ledger(seats.astype(jnp.int32), bank.kind, bank.value, bank.count,
                    lookup, state.revealed_identities,
                    bank.focus_card_ids, plays, bank.save_routes, waits,
                    bank.touch_masks, bank.touch_belief_masks, bank.side_reserved_masks)
    borrow = (seats.shape[1] == 5 and plays.stage_roles is None
              and isinstance(waits, storage.WaitLedger))
    if borrow:
        flags = record_geometry.PackedRoutes(entry((5, 4), jnp.uint8))
        output = output._replace(routes=flags, program=program._replace(words=None), waits=None)
    groups = _index(ledger, shape, output, history, changes)
    if borrow:
        codes = record_geometry.OriginalProgram(plays.stage_identity_masks, plays.cursor)
        outside = record_geometry.OriginalSuppliers(waits.source_proof, lookup, ledger.focus)
        positions = record_geometry.OriginalPositions(plays.candidate_ids, lookup)
        routes = record_geometry.RouteGeometry(positions, groups.routes.words)
        groups = groups._replace(routes=routes, program=groups.program._replace(words=codes),
                                 waits=outside)
    # Whole columns share original waits. A single actor keeps that seat's
    # unchanged source labels even when another seat has advanced its cursor.
    requirements = waits.required_masks
    if seats.shape[1] == 1:
        requirements = requirements[jnp.arange(shape[0])[:, None], seats]
    slots = jnp.zeros_like(groups.program.lane_words, dtype=jnp.uint32)
    routes = groups.routes._replace(wait_masks=requirements, wait_sources=slots)
    return groups._replace(routes=routes)
