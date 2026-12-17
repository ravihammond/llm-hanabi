"""Read one original Play and its outside witnesses in a single JAX program."""

from typing import NamedTuple

import jax
from jax.experimental import pallas as pl
import jax.numpy as jnp

from . import matching_kernel, prompt_waits, record_geometry, record_program, storage


class Ledger(NamedTuple):
    """Keep a single reference to each original premise."""

    seats: jax.Array
    lookup: jax.Array
    public: jax.Array
    focus: jax.Array
    plays: object
    waits: object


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
        if slot < 4:
            place = data.lookup[game, safe].astype(jnp.int32)
            held = member & (place > 0)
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
    return flags.astype(jnp.uint8), (low, high)


def _witnesses(data, row, target, focus, readers, required, result):
    """Publish every outside source and reduce the independent reader words."""
    # Each wait belongs to the same historical row as its stages. Keep the
    # source's own identity out of the aggregate of original requirements.
    offsets = jnp.arange(32)
    slot = jnp.minimum(offsets, 19)
    live = offsets < 20
    card = data.waits.card_ids[(*row, slot)].astype(jnp.int32)
    position = data.lookup[row[0], jnp.maximum(card, 0)].astype(jnp.int32)
    waits = result.waits
    pl.store(waits.positions, (*target, offsets), jnp.maximum(position - 1, 0), mask=live)
    pl.store(waits.present, (*target, offsets), (card >= 0) & (position > 0), mask=live)
    for half, names in enumerate(readers):
        proof = data.waits.source_proof[(*row, slot, half)]
        pl.store(waits.source_proof, (*target, offsets, half),
                 proof | _bits(card, half), mask=live)
        suppliers = matching_kernel.union(jnp.where(required & live, names, 0), 0)
        all_cards = matching_kernel.union(jnp.where(live, names | proof, 0), 0)
        result.reader_bits[(*target, half)] = all_cards | _bits(focus, half)
        result.supplier_bits[(*target, half)] = suppliers | _bits(focus, half)


def _program(routes, row, stage):
    """Read only the original fields needed to classify each code word."""
    # Pack each representation using the same definition as regular JAX.
    lane = (*row, stage // 4)
    index = (*lane, stage % 4)
    return record_program.prepare(routes.replace(
        identities=routes.identities[lane], alive=routes.alive[lane],
        retired=routes.retired[lane], evidence_allowed=routes.evidence_allowed[lane],
        stage_roles=routes.stage_roles[index], conditional=routes.conditional[index],
        done=routes.done[index], stage_retired=routes.stage_retired[index],
        candidate_enabled=routes.candidate_enabled[index], cursor=routes.cursor[index],
        stage_identity_masks=routes.stage_identity_masks[index]))


def _kernel(data, result):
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
    program = _program(data.plays, row, stage)
    flags, readers = _candidates(data, row, stage, focus, program,
                                 result.routes.positions, target)
    index = (*target, offsets // 4, offsets % 4)
    pl.store(result.routes.flags, index, flags, mask=offsets < 20)
    pl.store(result.program.stage_words, index, program.stage_words, mask=offsets < 20)
    pl.store(result.program.window_words, index, program.window_words, mask=offsets < 20)
    pl.store(result.program.lane_words, (*target, offsets // 4), program.lane_words,
             mask=(offsets < 20) & (offsets % 4 == 0))
    _witnesses(data, row, target, focus, readers, program.stage_roles != 0, result)


def prepare(state, seats, cards):
    """Reattach immutable source masks to the freshly indexed original groups."""
    # Stable identity masks and immutable wait labels stay in their old layout.
    bank = state.clues
    plays = bank.play_routes
    waits = bank.prompt_waits
    shape = (*seats.shape, bank.accepted.shape[-1])
    def entry(tail, dtype):
        """Give each original group the same per-card and per-stage layout."""
        # Allocation only reflects the logical shape, never the padded registers.
        return jax.ShapeDtypeStruct(shape + tail, dtype)

    pairs = entry((2,), jnp.uint32)
    short = entry((5, 4), jnp.uint16)
    program = record_program.PlayProgram(entry((5,), jnp.uint16), None, short, short)
    outside = prompt_waits.WaitGeometry(entry((20,), jnp.int32), entry((20,), jnp.bool_),
                                        None, entry((20, 2), jnp.uint32))
    routes = record_geometry.RouteGeometry(entry((5, 4, 4), jnp.int8), entry((5, 4), jnp.uint8))
    output = record_geometry.GroupGeometry(
        routes, entry((), jnp.int8), entry((), jnp.uint32), pairs, pairs, program, outside)
    lookup = jax.vmap(record_geometry.current_positions)(cards)
    ledger = Ledger(seats.astype(jnp.int32), lookup, state.revealed_identities,
                    bank.focus_card_ids, plays, waits)
    call = pl.pallas_call(_kernel, out_shape=(output,), grid=shape[::-1],
                          compiler_params={"triton": {"num_warps": 1, "num_stages": 1}},
                          name="hsm_index_originals")
    groups, = call(ledger)
    index = jnp.arange(shape[0])[:, None], seats
    stages = plays.stage_identity_masks[index]
    requirements = waits.required_masks[index][..., :4]
    if requirements.dtype == jnp.uint16:
        requirements = storage.decode(stages, requirements)
    slots = jnp.zeros_like(groups.program.lane_words, dtype=jnp.uint32)
    groups = groups._replace(
        program=groups.program._replace(stage_identity_masks=stages),
        waits=groups.waits._replace(source_masks=waits.source_masks[index]),
        routes=groups.routes._replace(wait_masks=requirements, wait_sources=slots))
    return groups._replace(readings=record_geometry.reading_masks(groups, bank.save_routes.masks[index]))
