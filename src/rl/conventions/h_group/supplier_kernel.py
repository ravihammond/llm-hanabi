# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read both supplier barriers inside one warp per numerical owner."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu

from . import pallas_backend
from . import clue_sources, duplicates, prompt_waits, record_geometry, support_lanes
from .matching_kernel import union


class _Frame(NamedTuple):
    """Keep the owner's original evidence beside its working words."""

    words: jax.Array
    proof: jax.Array
    raw: jax.Array
    ground: jax.Array
    original: jax.Array
    bits: jax.Array
    hidden: jax.Array
    owned: jax.Array
    strong: jax.Array
    dead: jax.Array
    playable: jax.Array


class _Agenda(NamedTuple):
    """Address shared observer groups directly from original owner positions."""

    games: jax.Array
    observers: jax.Array
    starts: jax.Array
    counts: jax.Array
    groups: jax.Array
    focus: jax.Array
    geometry: object


class _Packet(NamedTuple):
    """Keep both complete dependency words with each source mask."""

    mask: jax.Array
    low: jax.Array
    high: jax.Array
    visible_low: jax.Array
    visible_high: jax.Array
    established: jax.Array


class _Focus(NamedTuple):
    """Name the current original focus under one owner's visibility."""

    possible: jax.Array
    low: jax.Array
    high: jax.Array
    visible_low: jax.Array
    visible_high: jax.Array


class _Prefix(NamedTuple):
    """Carry the original ordered attempts between stages of one Play."""

    used: jax.Array
    playable: jax.Array
    low: jax.Array
    high: jax.Array


class _Attempt(NamedTuple):
    """Share each original attempt between ordinary votes and Prompt replies."""

    position: jax.Array
    present: jax.Array
    literal: jax.Array
    low: jax.Array
    high: jax.Array
    visible: jax.Array


def _empty(shape):
    """Reserve an empty packet before reading the first original."""
    # No card can supply a source without an admitted identity.
    word = jnp.zeros(shape, jnp.uint32)
    return _Packet(word, word, word, word, word, word)


def _cost(packet):
    """Count both original dependency words for a tie decision."""
    # The pinned Triton population-count instruction takes signed operands.
    return (jax.lax.population_count(packet.low.astype(jnp.int32))
            + jax.lax.population_count(packet.high.astype(jnp.int32)))


def _choose(previous, candidate, same):
    """Prefer the earlier certificate unless the next one needs less evidence.

    Args:
        previous: Earlier certificate for each position.
        candidate: New certificate competing for that position.
        same: Whether an earlier identity must be retained.

    Returns:
        One whole certificate per card.
    """
    # Different identities can compete within one Play but never across
    # original groups. A strict comparison preserves the earlier tie.
    better = _cost(candidate) < _cost(previous)
    if same:
        better &= previous.mask == candidate.mask
    take = (candidate.mask != 0) & ((previous.mask == 0) | better)
    return jax.tree.map(lambda new, old: jnp.where(take, new, old), candidate, previous)


def _publish(previous, current, selected):
    """Give each card the latest stage that identified its original position.

    Args:
        previous: Earlier packets for every Play and physical card.
        current: New packet for each original Play.
        selected: Its supplier's current position, or minus one.

    Returns:
        All positions with qualifying stage writes applied.
    """
    # A stage publishes at one position. A later matching write supersedes it.
    write = selected == jnp.arange(32)
    return jax.tree.map(lambda new, old: jnp.where(write, new, old), current, previous)


def _reader(frame, row, position):
    """Apply the original two-hand visibility rule at a physical position."""
    # The modeled owner reads current support. Its observer keeps unary facts.
    slot = row, position
    hidden = jnp.where(frame.owned[slot], frame.words[slot], frame.raw[slot])
    return jnp.where(frame.hidden[slot], hidden, frame.ground[slot])


def _focus(frame, agenda, row, key, donors):
    """Test the same original focus permissions at either supplier barrier.

    Args:
        frame: Present numerical scope at the requested barrier.
        agenda: Shared original records and chronological queue positions.
        row: This warp's unique numerical owner.
        key: Original game, observer and clue index.
        donors: Eligible useful donors or None for historical evidence.

    Returns:
        Eligibility, focus domain and the focus's proof and reader words.
    """
    # A departed card still has a stable original identity and a public word.
    group = agenda.geometry
    card = agenda.focus[key].astype(jnp.int32)
    bit = jnp.uint32(1) << (card & 31).astype(jnp.uint32)
    low = jnp.where((card >= 0) & (card < 32), bit, 0)
    high = jnp.where(card >= 32, bit, 0)
    index = group.focus_position[key].astype(jnp.int32)
    position = jnp.maximum(index, 0)
    visible = (index >= 0) & ~frame.hidden[row, position]
    domain = jnp.where(index >= 0, _reader(frame, row, position), group.focus_public[key])
    choices = domain & group.readings.possible[key]
    eligible = choices != 0
    if donors is None:
        eligible &= (choices & ~group.readings.sources[key]) == 0
    else:
        # Active duties read the transitive evidence that identified the focus.
        eligible &= (choices & ~group.readings.duties[key]) == 0
        eligible &= index >= 0
        shared = group.supplier_bits[(*key, 0)] & donors[0]
        shared |= group.supplier_bits[(*key, 1)] & donors[1]
        eligible &= shared != 0
        low |= jnp.where((index >= 0) & ~visible, frame.proof[row, position, 0], 0)
        high |= jnp.where((index >= 0) & ~visible, frame.proof[row, position, 1], 0)
    return eligible, _Focus(domain, jnp.where(visible, 0, low), jnp.where(visible, 0, high),
                            jnp.where(visible, low, 0), jnp.where(visible, high, 0))


def _outside(frame, group, row, key, focus):
    """Validate original outside helpers against current support and provenance.

    Args:
        frame: Owner domains before any ordinary proof is applied.
        group: Immutable prepared geometry.
        row: Original owner position in the numerical queue.
        key: Original game, observer and clue index.
        focus: Original focus dependencies and visibility.

    Returns:
        Currently permitted outside helper identities.
    """
    # A lost original helper cannot be replaced by a later draw.
    slots = jnp.arange(32)
    source = (*key, jnp.minimum(slots, 19))
    # Only historical suppliers use this pass. Both visibility cases name
    # the same stable focus and carry no additional active-duty dependencies.
    origin = focus.low | focus.visible_low, focus.high | focus.visible_high
    position, masks = prompt_waits.original_sources(group.waits, source, origin)
    dependent = frame.proof[row, position, 0] & origin[0]
    dependent |= frame.proof[row, position, 1] & origin[1]
    valid = (slots < 20) & (dependent == 0)
    valid &= (frame.words[row, position] & masks) != 0
    words = jnp.where(valid, masks, 0)

    # Every lower rank must be backed by the same independent ledger.
    played = prompt_waits.played_mask(frame.playable[row])
    available = union(words, 0) | played
    lower = prompt_waits.completed_prefix(words) & ~words
    return union(jnp.where((lower & ~available) == 0, words & ~played, 0), 0)


def _votes(frame, group, row, key, mask, focus):
    """Vote for one surviving original before any ordered Prompt consumption.

    Args:
        frame: Owner domains at this exact evidence barrier.
        group: Original position and role geometry.
        row: This program's owner row.
        key: Physical group, Play and stage coordinates.
        mask: Required identity per Play.
        focus: Origin of this group's evidence.

    Returns:
        Unique position, dependencies, visible readers and original attempts.
    """
    # Retain lower Finesse fallbacks even when the normal cursor has passed.
    flags = group.routes.flags[key].astype(jnp.uint32)
    window = group.program.window_words[key].astype(jnp.uint32)
    cursor = jnp.where((flags & 128) != 0, 0, window >> jnp.uint32(8))
    attempts = []
    count = jnp.zeros_like(flags)
    selected = jnp.zeros_like(flags, jnp.int32)
    low, high = focus.low, focus.high
    seen_low, seen_high = focus.visible_low, focus.visible_high
    for index in range(4):
        position = group.routes.positions[(*key, index)].astype(jnp.int32)
        present = (cursor <= index) & ((flags & (1 << index)) != 0)
        visible = ~frame.hidden[row, position]
        bits_low = frame.bits[row, position, 0]
        bits_high = frame.bits[row, position, 1]
        literal = frame.raw[row, position] & frame.ground[row, position]
        attempts.append(_Attempt(position, present, literal, bits_low, bits_high, visible))

        # Every rejected original contributes evidence, including hidden cards.
        match = present & ((_reader(frame, row, position) & mask) != 0)
        count += match.astype(jnp.uint32)
        selected = jnp.where(match, position, selected)
        low |= jnp.where(present & ~match, frame.proof[row, position, 0], 0)
        high |= jnp.where(present & ~match, frame.proof[row, position, 1], 0)
        seen_low |= jnp.where(present & visible, bits_low, 0)
        seen_high |= jnp.where(present & visible, bits_high, 0)
    return jnp.where(count == 1, selected, -1), (low, high, seen_low, seen_high), attempts


def _ordinary(group, key, lane, code, mask, votes, history, duties):
    """Issue a unique original claim under the ordinary or active permissions.

    Args:
        group: Original stage and response geometry.
        key: Group, Play and stage coordinates.
        lane: Packed Play identity and lifetime flags.
        code: Original role and response bits.
        mask: Identity required by each stage.
        votes: Unique supplier positions and the evidence behind them.
        history: Original earlier announcements in this Play.
        duties: Whether the current useful obligation must remain open.

    Returns:
        Updated per-Play supplier ledger.
    """
    # A retired role can still establish identity, while a deferrable
    # unresolved duty must have exactly one remaining original candidate.
    selected, evidence, _ = votes
    role = code & 255
    flags = group.routes.flags[key].astype(jnp.uint32)
    window = group.program.window_words[key].astype(jnp.uint32)
    cursor = jnp.minimum(window >> jnp.uint32(8), jnp.uint32(5))
    remaining = (window & 31) >> cursor
    unique = (role != 0) & ((flags & 32) == 0)
    unique &= ((code & 1280) != 1280) | duplicates.singleton(remaining)
    if duties:
        unique &= ((code & 1536) == 0) & ((lane & 512) == 0)
    established = ((role == 1) | (role == 2)).astype(jnp.uint32)
    packet = _Packet(mask, *evidence, established)
    return _publish(history, packet, jnp.where(unique, selected, -1))


def _attempts(frame, row, group, key, mask, prefix, focus, outside, attempts, prompt):
    """Visit the original Prompt attempts in their recorded order.

    Args:
        frame: Original unary facts and physical hands.
        row: Owner of this read.
        group: Shared wait and candidate positions.
        key: Original group, Play and stage coordinates.
        mask: Required identity words.
        prefix: Prior consumption, ranks and evidence.
        focus: Original visible reader and hidden evidence.
        outside: Independently available wait sources.
        attempts: Four original candidates in order.
        prompt: Open Prompt lanes.

    Returns:
        Selected positions, packets and updated prefixes.
    """
    # Freeze the surviving originals before a reply can consume any of them.
    valid, last = [], jnp.full_like(mask, -1, jnp.int32)
    for index, candidate in enumerate(attempts):
        bit = jnp.uint32(1) << candidate.position.astype(jnp.uint32)
        present = candidate.present & ((prefix.used & bit) == 0)
        valid.append(present)
        last = jnp.where(present & ((candidate.literal & mask) != 0), index, last)

    pending, playable = prompt, prefix.playable
    low, high = prefix.low, prefix.high
    visible_low, visible_high = focus.visible_low, focus.visible_high
    selected = jnp.full_like(last, -1)
    packet_low, packet_high = low, high
    for index, candidate in enumerate(attempts):
        # Keep each failed candidate's evidence until a safe reply is found.
        trying = pending & valid[index]
        visible_low |= jnp.where(trying & candidate.visible, candidate.low, 0)
        visible_high |= jnp.where(trying & candidate.visible, candidate.high, 0)
        waits = group.routes.wait_masks[(*key, index)]
        safe, future, allowed = prompt_waits.attempt(
            candidate.literal, mask, playable, waits, outside)
        safe = jnp.where(allowed, safe, 0)
        found = (safe & mask) != 0
        certain = trying & found & duplicates.singleton(safe) & (safe == mask)
        selected = jnp.where(certain, candidate.position, selected)
        proof_low = low | candidate.low | frame.original[row, candidate.position, 0]
        proof_high = high | candidate.high | frame.original[row, candidate.position, 1]
        packet_low = jnp.where(certain, proof_low, packet_low)
        packet_high = jnp.where(certain, proof_high, packet_high)
        advance = trying & (safe != 0) & ~found
        low, high = jnp.where(advance, proof_low, low), jnp.where(advance, proof_high, high)
        future = support_lanes.advance_prefix_ranks(future, safe)
        playable = jnp.where(trying & (~found | (last > index)), future, playable)
        pending &= ~(trying & ((safe == 0) | found))

    # Keep the pre-consumption window for the next stage's prerequisites.
    for candidate, present in zip(attempts, valid):
        low |= jnp.where(present, candidate.low, 0)
        high |= jnp.where(present, candidate.high, 0)
    packet = _Packet(mask, packet_low, packet_high, visible_low, visible_high, jnp.ones_like(mask))
    return selected, packet, playable, low, high


def _step_prefix(frame, row, group, key, code, mask, focus, outside, votes, state):
    """Transfer a stage's successful Prompt evidence to later prerequisites.

    Args:
        frame: Original owner facts.
        row: Current owner.
        group: Original clue geometry.
        key: Clue, Play and stage coordinates.
        code: Original role and response bits.
        mask: Required identity.
        focus: Original dependency and visibility evidence.
        outside: Admitted outside wait identities.
        votes: Original attempts and their ordinary claims.
        state: Current prefix and historical Prompt packets.

    Returns:
        Updated rank progress, consumed positions and Prompt evidence.
    """
    # A non-Prompt prerequisite still contributes its surviving original
    # positions and advances the provisional stack before a later Prompt.
    prefix, history = state
    role = code & 255
    active = (role != 0) & ((code & 1536) == 0)
    selected, packet, ranks, low, high = _attempts(
        frame, row, group, key, mask, prefix, focus, outside, votes[2],
        active & (role == 2))
    used = jnp.uint32(1) << jnp.maximum(selected, 0).astype(jnp.uint32)
    used = prefix.used | jnp.where(selected >= 0, used, 0)
    advanced = (ranks & ~mask) | ((mask & jnp.uint32(prompt_waits.NOT_FIVES)) << jnp.uint32(1))
    next_prefix = _Prefix(used, jnp.where(active, advanced, ranks),
                          jnp.where(active, low, prefix.low), jnp.where(active, high, prefix.high))
    return next_prefix, _publish(history, packet, selected)


def _lane(frame, row, group, key, focus, duties, lane, number, outside):
    """Walk one original reading with one register per receiving card."""
    # The stage operands are uniform. Only the destination and accumulated
    # evidence vary across the twenty actual hand positions.
    lane_key = (*key, number)
    limit, _, prompt = record_geometry.lane_schedule(group, key, number)
    original = _empty((32,))
    prefix = _Prefix(jnp.zeros_like(lane), jnp.full_like(lane, frame.playable[row]),
                     jnp.full_like(lane, focus.low), jnp.full_like(lane, focus.high))


    def visit(stage, state):
        """Keep the latest ordinary and Prompt certificate independently."""
        # Only Prompt attempts share consumption and earlier stage progress.
        current, prefix, prompts = state
        coordinate = (*lane_key, stage)
        mask = group.program.stage_identity_masks[coordinate]
        code = group.program.stage_words[coordinate].astype(jnp.uint32)
        votes = _votes(frame, group, row, coordinate, mask, focus)
        current = _ordinary(group, coordinate, lane, code, mask, votes, current, duties)
        if not duties:
            # With no remaining Prompt, the historical positions and stacks
            # stay private. Ordinary suppliers still vote at every stage.
            prefix, prompts = jax.lax.cond(
                prompt,
                lambda: _step_prefix(frame, row, group, coordinate, code, mask,
                                     focus, outside, votes, (prefix, prompts)),
                lambda: (prefix, prompts))
        return current, prefix, prompts

    ordinary, _, prompts = jax.lax.fori_loop(0, limit, visit, (original, prefix, original))
    packets = ordinary if duties else _choose(ordinary, prompts, False)
    return packets._replace(mask=jnp.where((lane & 1024) != 0, packets.mask, 0))


def _combine(accepted, packet):
    """Keep unanimous identities and the union of their independent evidence."""
    # A disagreement sets the identity to zero permanently. A later position
    # cannot reverse it even if that position agrees with the first reading.
    mask = jnp.where(accepted.mask == packet.mask, accepted.mask, 0)
    evidence = tuple(left | right for left, right in zip(accepted[1:5], packet[1:5]))
    return _Packet(mask, *evidence, accepted.established & packet.established)


def _group(frame, row, group, key, focus, duties):
    """Fold surviving alternatives into a single certificate per physical card."""
    # A live focus has at most five original permissions. A disallowed
    # sibling still participates so that it can veto the other suppliers.
    lanes = jnp.arange(8)
    programs = group.program.lane_words[(*key, jnp.minimum(lanes, 4))].astype(jnp.uint32)
    identity = programs & 255
    bit = jnp.uint32(1) << (identity & 31)
    compatible = ((programs & 256) != 0) & (lanes < 5) & (identity < 32)
    compatible &= (focus.possible & bit) != 0
    membership = union(compatible.astype(jnp.uint32) << lanes.astype(jnp.uint32), 0)
    outside = None
    if not duties:
        # No accepted lane can consume outside evidence without a Prompt.
        outside = jax.lax.cond(
            record_geometry.has_prompt(group, key),
            lambda: _outside(frame, group, row, key, focus),
            lambda: record_geometry.stage_schedule(group, key) & jnp.uint32(0))

    def visit(step, current):
        """Read the next set position without enumerating unused lanes."""
        # A set bit is consumed once, in original stable order.
        left, result = current
        first = left & (jnp.uint32(0) - left)
        number = jax.lax.population_count((first - jnp.uint32(1)).astype(jnp.int32))
        lane = group.program.lane_words[(*key, number)].astype(jnp.uint32)
        packet = _lane(frame, row, group, key, focus, duties, lane, number, outside)
        common = _combine(result, packet)
        result = jax.tree.map(lambda new, old: jnp.where(step == 0, new, old), packet, common)
        return left ^ first, result

    count = jax.lax.population_count(membership.astype(jnp.int32))
    return jax.lax.fori_loop(0, count, visit, (membership, _empty((32,))))[1]


def chronological(groups, count, visit, initial):
    """Visit eligible clues from a compact pair of membership words.

    Args:
        groups: Lower and upper halves of an original observer chronology.
        count: Number of selected groups.
        visit: Per-group update taking the original ordinal and previous facts.
        initial: Facts before the first clue.

    Returns:
        Facts after the final eligible original clue.
    """
    # A warp consumes its own two words in ascending order. Each iteration
    # removes exactly one accepted group including at the word boundary.
    def next_group(_, state):
        """Read the first remaining supplier in its original position."""
        # Count the bits below the lowest set bit without any look-up.
        previous, low, high = state
        first = low != 0
        word = jnp.where(first, low, high)
        lowest = word & (jnp.uint32(0) - word)
        offset = jax.lax.population_count((lowest - jnp.uint32(1)).astype(jnp.int32))
        index = offset | ((low == 0).astype(jnp.int32) << 5)
        remaining = word ^ lowest
        return (visit(index, previous), jnp.where(first, remaining, low),
                jnp.where(first, high, remaining))
    state = initial, *groups
    return jax.lax.fori_loop(0, count, next_group, state)[0]


def _collect(frame, agenda, row, donors):
    """Choose the original supplier evidence in chronological order.

    Args:
        frame: Owner state at the start of this pass.
        agenda: Ordered original group positions.
        row: Unique numerical owner row.
        donors: Useful donor bits or None for historical evidence.

    Returns:
        Original source packet for every current card.
    """
    # Each original group reads the same frozen owner words. Only the
    # cross-group comparison needs the previous group's winning evidence.
    game, observer = agenda.games[row], agenda.observers[row]

    def visit(index, previous):
        """Keep an earlier claim when no sibling can supply an update."""
        # Eligibility must be checked again after applying ordinary evidence.
        key = game, observer, index
        eligible, focus = _focus(frame, agenda, row, key, donors)

        def certify(_):
            """Reduce this group's complete independent supplier packet."""
            # Retired or unqualified alternatives remain ordinary vetoes.
            packet = _group(frame, row, agenda.geometry, key, focus, donors is not None)
            return _choose(previous, packet, True)

        return jax.lax.cond(eligible, certify, lambda _: previous, None)

    initial = _empty((32,))
    if agenda.starts is None:
        return chronological(agenda.groups, agenda.counts, visit, initial)

    def listed(offset, previous):
        """Read the prepacked original for a standalone supplier program."""
        # Both schedules call the same supplier and duty rules.
        return visit(agenda.groups[agenda.starts[row] + offset], previous)

    return jax.lax.fori_loop(0, agenda.counts[row], listed, initial)


def _donors(frame, row, words, cards, valid):
    """Name exact useful donors that could refine a strong card.

    Args:
        frame: Original strong promises and card membership bits.
        row: Current numerical owner.
        words: Actual support after all ordinary supplier claims.
        cards: Safe physical positions for this warp.
        valid: Occupied register positions within the twenty-card frame.

    Returns:
        Membership of potential donors for this active proof barrier.
    """
    # An exact copy can help only where a different live option survives.
    live = words & ~frame.dead[row]
    strong = valid & frame.strong[row, cards]
    choices = strong & (live != 0) & ~duplicates.singleton(live)
    useful = union(jnp.where(choices, live, 0), 0)
    supply = valid & duplicates.singleton(words) & ((words & useful) != 0)
    return tuple(union(jnp.where(supply, frame.bits[row, cards, i], 0), 0)
                 for i in range(2))


def _exclude(frame, row, duties, result, cards, valid):
    """Refine strong cards using only independent useful-copy evidence.

    Args:
        frame: Owner's original immutable promises and card IDs.
        row: Current numerical owner.
        duties: Chosen active duties after ordinary application.
        result: Support and evidence after ordinary application.
        cards: Physical card positions, with register padding clamped.
        valid: In-range register positions.

    Returns:
        Final refined domains and both dependency words.
    """
    # Mixed promises reserve their one live identity even if the physical
    # card could still be Trash. They use their own independent evidence.
    words, low, high = result
    strong = frame.strong[row, cards]
    dead = frame.dead[row]
    live = words & ~dead
    mixed = strong & duplicates.singleton(live) & ((words & dead) != 0)
    certain = duplicates.singleton(duties.mask) & (words == duties.mask)
    donors = jnp.where(valid & (mixed | certain), live, 0)
    bits_low, bits_high = (frame.bits[row, cards, i] for i in range(2))
    foot_low = low | bits_low | jnp.where(mixed, 0, duties.low | duties.visible_low)
    foot_high = high | bits_high | jnp.where(mixed, 0, duties.high | duties.visible_high)
    dependent = (bits_low[:, None] & foot_low[None, :]) | (bits_high[:, None] & foot_high[None, :])
    removed = words[:, None] & donors[None, :]
    contributes = strong[:, None] & (dependent == 0) & (removed != 0)
    excluded = union(jnp.where(contributes, removed, 0), 1)

    # Consider all exclusions before changing any card. Its last live
    # alternative cannot be lost to a simultaneous set of promises.
    refine = (live & ~excluded) != 0
    contributes &= refine[:, None]
    low |= union(jnp.where(contributes, foot_low[None, :], 0), 1)
    high |= union(jnp.where(contributes, foot_high[None, :], 0), 1)
    return words & ~jnp.where(refine, excluded, 0), low, high


def _write(words, proof, row, result):
    """Write one owner's support and both evidence halves together."""
    # The extra twelve register positions have no physical destination.
    cards = jnp.arange(32)
    valid = cards < 20
    pl.store(words, (row, cards), result[0], mask=valid)
    pl.store(proof, (row, cards, 0), result[1], mask=valid)
    pl.store(proof, (row, cards, 1), result[2], mask=valid)


def _kernel(frame, agenda, words, proof, masks, dependencies, readers, established):
    """Read historical evidence and resulting duties in a single owner warp.

    Args:
        frame: Original numerical rows entering this barrier.
        agenda: Original game and observer clue positions.
        words: Output support words in initial owner order.
        proof: Output provenance behind every narrowed domain.
        masks: Historical claim identity per current card.
        dependencies: Original-card evidence behind each historical claim.
        readers: Visibility dependencies of those claims.
        established: Flags qualifying a historical claim for later readers.
    """
    # Every program owns exactly one output row. No other owner can read it.
    row = pl.program_id(0)
    slots = jnp.arange(32)
    valid = slots < 20
    cards = jnp.minimum(slots, 19)
    ordinary = _collect(frame, agenda, row, None)
    pl.store(masks, (row, slots), ordinary.mask, mask=valid)
    pl.store(dependencies, (row, slots, 0), ordinary.low, mask=valid)
    pl.store(dependencies, (row, slots, 1), ordinary.high, mask=valid)
    pl.store(readers, (row, slots, 0), ordinary.visible_low, mask=valid)
    pl.store(readers, (row, slots, 1), ordinary.visible_high, mask=valid)
    pl.store(established, (row, slots), ordinary.established, mask=valid)

    # Publish all ordinary restrictions before any duty consults a candidate.
    before = frame.words[row, cards]
    narrowed = before & ordinary.mask
    change = (narrowed != 0) & (narrowed != before)
    updated = jnp.where(change, narrowed, before)
    low = frame.proof[row, cards, 0] | jnp.where(change, ordinary.low, 0)
    high = frame.proof[row, cards, 1] | jnp.where(change, ordinary.high, 0)
    result = updated, low, high
    _write(words, proof, row, result)
    pallas_backend.barrier()

    # Current obligations read the newly published identities. The final
    # simultaneous exclusion happens only after every obligation has voted.
    donors = _donors(frame, row, updated, cards, valid)
    current = frame._replace(words=words, proof=proof)
    duties = _collect(current, agenda, row, donors)
    result = _exclude(frame, row, duties, result, cards, valid)
    pallas_backend.barrier()
    _write(words, proof, row, result)


def certify(bank, geometry, owners, groups, begins, counts):
    """Execute both original evidence passes for a packed owner queue.

    Args:
        bank: Retained original groups in physical game order.
        geometry: Canonical public positions and immutable Play operands.
        owners: Participating numerical readers after chronological joins.
        groups: Packed group positions from the shared owner schedule.
        begins: Start of each owner's original groups.
        counts: Number of candidates in each owner's schedule.

    Returns:
        Final support, evidence and the complete historical source packets.
    """
    # A prepared full batch addresses its actual seat in the geometry and
    # original records together. No retained bank gains an owner axis.
    scope = owners.scope
    frame = _Frame(owners.support, owners.proof, scope.raw, scope.ground,
                   scope.original_dependencies, scope.bits, scope.hidden,
                   scope.owned, scope.strong, scope.dead, scope.playable)
    agenda = _Agenda(owners.game, owners.observer, begins, counts, groups,
                     bank.focus_card_ids, geometry)
    words = jax.ShapeDtypeStruct(owners.support.shape, jnp.uint32)
    pair = jax.ShapeDtypeStruct(owners.proof.shape, jnp.uint32)
    kernel = pallas_backend.call(
        _kernel, out_shape=(words, pair, words, pair, pair, words),
        grid=(counts.size,), name="hsm_owner_suppliers",
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1))
    support, proof, masks, evidence, visible, qualified = kernel(frame, agenda)
    sources = clue_sources.SourceProofs(masks, evidence, visible, qualified != 0)
    return support, proof, sources
