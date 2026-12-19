# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Close prepared five-player clue alternatives in one batched GPU kernel."""

from typing import NamedTuple

import jax
from jax import custom_batching
from jax.experimental import pallas as pl
import jax.numpy as jnp

from . import pallas_backend
from . import duplicates, prompt_waits, support_lanes, support_rules

_BLOCK = 32
_CARDS = 8
_ATTEMPTS = 4
_PLAYS = 5


class Inputs(NamedTuple):
    """Keep prepared group operands separate from mutable card domains."""

    words: jax.Array
    possible: jax.Array
    support: jax.Array
    slots: jax.Array
    playable: jax.Array
    masks: jax.Array
    stages: jax.Array
    windows: jax.Array
    positions: jax.Array
    flags: jax.Array
    waits: jax.Array
    sources: jax.Array
    hidden: jax.Array
    strong: jax.Array
    occupied: jax.Array
    capacity: jax.Array
    once: jax.Array
    twice: jax.Array
    dead: jax.Array


class Window(NamedTuple):
    """Carry the original ordered attempts for one prerequisite."""

    positions: tuple
    slots: tuple
    domains: tuple
    valid: tuple
    suppliers: jax.Array


def _read_window(data, rows, lane, stage, words, mask, flags, consumed):
    """Read one stage in original order, excluding already used cards.

    Args:
        data: Input references for all scopes in this launch.
        rows: Independent scope indices in this warp.
        lane: Original Play alternative.
        stage: Current prerequisite number.
        words: Mutable concealed card domains.
        mask: Identities required by this stage.
        flags: Prepared membership, discharge and fallback flags.
        consumed: Packed current positions spent by earlier stages.

    Returns:
        Ordered candidates with one supplier bit for each original position.
    """
    # A lower focus fallback keeps earlier suppliers eligible despite the cursor.
    window = data.windows[rows, lane, stage].astype(jnp.uint32)
    cursor = jnp.where((flags & 128) != 0, 0, window >> jnp.uint32(8))
    positions, slots, domains, valid = [], [], [], []
    suppliers = jnp.zeros_like(mask)

    for index in range(_ATTEMPTS):
        # Visible domains stay fixed. An adjustable position reads its latest
        # restricted word from the short tuple held by this thread.
        key = (rows, lane, stage, index)
        position = data.positions[key].astype(jnp.int32)
        slot = data.slots[rows, position]
        domain = data.support[rows, position]
        for card, word in enumerate(words):
            domain = jnp.where(slot == card, word, domain)

        bit = jnp.uint32(1 << index)
        available = (consumed & (jnp.uint32(1) << position.astype(jnp.uint32))) == 0
        enabled = available & (cursor <= index) & ((flags & bit) != 0)
        suppliers |= jnp.where(enabled & ((domain & mask) != 0), bit, 0)
        positions.append(position)
        slots.append(slot)
        domains.append(domain)
        valid.append(enabled)

    return Window(tuple(positions), tuple(slots), tuple(domains), tuple(valid), suppliers)


def _prompt(window, mask, playable, enabled, sources, waits):
    """Apply the original safe Prompt replies and all of their aliases.

    Args:
        window: Ordered candidates read before the first attempt.
        mask: Required stage identities, always retained by safe replies.
        playable: Initial playable word for this stage.
        enabled: Whether the stage requires the ordered Prompt.
        sources: Independently allowed original wait sources.
        waits: Original predecessor words for the four attempts.

    Returns:
        Candidate domains, updated playable word and prefix compatibility.
    """
    # Each safe attempt preserves the required bits. The first supplier is
    # therefore fixed before any incidental rank advances.
    candidates = window.domains
    possible = jnp.ones_like(enabled)
    for index, position in enumerate(window.positions):
        bit = jnp.uint32(1 << index)
        prefix = (window.suppliers & jnp.uint32((1 << index) - 1)) == 0
        attempt = enabled & window.valid[index] & prefix
        safe, future, valid = prompt_waits.attempt(
            candidates[index], mask, playable, waits[index], sources)
        candidates = tuple(
            jnp.where(attempt & (other == position), safe, domain)
            for other, domain in zip(window.positions, candidates))
        possible &= ~attempt | valid

        # A reply advances the frontier unless it was the sole supplier.
        advanced = support_lanes.advance_prefix_ranks(future, safe)
        advances = attempt & (window.suppliers != bit)
        playable = jnp.where(advances, advanced, playable)

    return candidates, playable, possible


def _publish(words, window, candidates, mask, active, narrow):
    """Publish concealed changes and identify any consumed response.

    Args:
        words: Mutable concealed card domains before this stage.
        window: Current positions and original domains.
        candidates: Domains after all ordered replies.
        mask: Required identities of the stage.
        active: Whether this original stage has a role.
        narrow: Whether the only remaining supplier must match the stage.

    Returns:
        Concealed words and the position bit consumed by this response.
    """
    # Every alias saw the same safe reply. Only the first eligible supplier
    # can be consumed, and visible cards keep their original domain.
    first = window.suppliers & (jnp.uint32(0) - window.suppliers)
    used = jnp.zeros_like(mask)
    for index, domain in enumerate(candidates):
        slot = window.slots[index]
        selected = first == jnp.uint32(1 << index)
        domain = jnp.where(selected & narrow, domain & mask, domain)
        words = tuple(jnp.where(slot == card, word & domain, word)
                      for card, word in enumerate(words))
        final = jnp.where(slot < _CARDS, domain, window.domains[index])
        consumed = selected & active & ((final & ~mask) == 0)
        position = window.positions[index].astype(jnp.uint32)
        used |= jnp.where(consumed, jnp.uint32(1) << position, 0)
    return words, used


def _plain(words, window, mask, active, narrow):
    """Visit only the first matching original when there is no open Prompt.

    Args:
        words: Concealed domains before the current stage.
        window: Matches before any duty changes the hand.
        mask: Required identities for this stage.
        active: Stages with an original duty.
        narrow: Stages whose sole supplier must match this duty.

    Returns:
        Concealed domains and any consumed response position.
    """
    # Only a Prompt can change an incidental reply. For any other stage
    # every domain stays as read, except a sole forced concealed supplier.
    first = window.suppliers & (jnp.uint32(0) - window.suppliers)
    selected = jnp.full_like(window.slots[0], _CARDS)
    used = jnp.zeros_like(mask)
    for index, domain in enumerate(window.domains):
        chosen = first == jnp.uint32(1 << index)
        slot = window.slots[index]
        force = chosen & narrow & (slot < _CARDS)
        selected = jnp.where(force, slot, selected)

        # A visible card is never narrowed. Consume it only on a full match.
        supplied = active & chosen & (force | ((domain & ~mask) == 0))
        position = window.positions[index].astype(jnp.uint32)
        used |= jnp.where(supplied, jnp.uint32(1) << position, 0)

    after = tuple(jnp.where(selected == card, word & mask, word)
                  for card, word in enumerate(words))
    return after, used


def _restrict(data, rows, lane, words, possible, *, limit=4):
    """Visit the four original Play stages in their unchanged order.

    Args:
        data: Prepared input references.
        rows: Independent scope indices.
        lane: Original Play alternative.
        words: Focus-conditioned concealed domains.
        possible: Original focus compatibility.
        limit: End of the ordered prefix that can still restrict any valid lane.

    Returns:
        Restricted domains, compatibility and local certification.
    """
    # The same original source ledger is shared by all of this lane's stages.
    sources = data.sources[rows, lane]
    initial = (words, possible, jnp.ones_like(possible),
               jnp.zeros_like(sources), data.playable[rows])

    def apply(stage, state):
        """Advance one prerequisite while keeping hidden words in registers."""
        # Read the original packed role byte and the independent progress flags.
        domains, valid, certified, consumed, playable = state
        key = (rows, lane, stage)
        code = data.stages[key].astype(jnp.uint32)
        flags = data.flags[key].astype(jnp.uint32)
        mask = data.masks[key]
        active = (code & 255) != 0
        prompt = ((code & 255) == 2) & ((code & (512 | 1024)) == 0)
        discharged = (flags & 64) != 0
        window = _read_window(
            data, rows, lane, stage, domains, mask, flags, consumed)
        certain = duplicates.singleton(window.suppliers) & ((code & 256) == 0)
        narrow = active & ~discharged & certain

        def respond():
            """Apply all original waits when a live Prompt can use them."""
            # No other stage can advance hypothetical ranks before its duty.
            waits = tuple(data.waits[(*key, i)] for i in range(_ATTEMPTS))
            candidates, future, safe = _prompt(
                window, mask, playable, prompt, sources, waits)
            changed, used = _publish(domains, window, candidates, mask, active, narrow)
            return changed, used, future, safe

        def ordinary():
            """Leave the frontier as it was until the current duty resolves."""
            # Every stage without a Prompt has an empty prefix of replies.
            changed, used = _plain(domains, window, mask, active, narrow)
            return changed, used, playable, jnp.ones_like(prompt)

        has_prompt = jnp.max(prompt.astype(jnp.int32)) != 0
        domains, used, playable, safe = jax.lax.cond(has_prompt, respond, ordinary)
        valid &= ~active | (safe & (discharged | (window.suppliers != 0)))
        certified &= ~active | discharged | certain
        playable = ((playable & ~mask)
                    | ((mask & jnp.uint32(prompt_waits.NOT_FIVES)) << jnp.uint32(1)))
        return domains, valid, certified, consumed | used, playable

    return jax.lax.fori_loop(0, limit, apply, initial)[:3]


def _combine(donors, width, merge):
    """Reduce eight independent donors with the shared packed count rule.

    Args:
        donors: One identity word per adjustable card.
        width: Number of binary counter words.
        merge: Existing physical count or useful-copy merge operation.

    Returns:
        Packed counters for the complete concealed frame.
    """
    # Joining adjacent pairs needs seven additions and three dependent levels.
    empty = (jnp.uint32(0),) * (width - 1)
    level = [(word, *empty) for word in donors]
    while len(level) > 1:
        level = [merge(a, b) for a, b in zip(level[::2], level[1::2])]
    return level[0]


def _close(data, rows, words, possible):
    """Run four physical and useful-copy passes in the same thread.

    Args:
        data: Prepared input references.
        rows: Independent scope indices.
        words: Eight adjustable card domains after the original restrictions.
        possible: Compatibility before copy limits.

    Returns:
        Closed words and compatibility including occupied card checks.
    """
    # All alternatives share capacities and fixed visible promises.
    hidden = tuple(data.hidden[rows, i] for i in range(_CARDS))
    strong = tuple(data.strong[rows, i] for i in range(_CARDS))
    zero, first, second, third = (data.capacity[rows, i] for i in range(4))
    once, twice, dead = data.once[rows], data.twice[rows], data.dead[rows]

    def propagate(current):
        """Exhaust physical copies before ruling out repeated useful promises."""
        # Ordinary exhaustion never removes the last identity from a card.
        domains, valid = current
        donors = tuple(jnp.where(flag & duplicates.singleton(word), word, 0)
                       for flag, word in zip(hidden, domains))
        low, pairs, full = _combine(donors, 3, support_rules._add_counts)
        ordinary = (zero | (first & (low | pairs | full))
                    | (second & (pairs | full)) | (third & (full | (low & pairs))))
        domains = tuple(
            jnp.where(flag & ((word & ~ordinary) != 0), word & ~ordinary, word)
            for flag, word in zip(hidden, domains))

        # Useful-copy conflicts can refute a lane, including a visible promise.
        donors = tuple(jnp.where(flag & duplicates.singleton(word), word & ~dead, 0)
                       for flag, word in zip(strong, domains))
        local, repeats = _combine(donors, 2, support_rules._merge_donors)
        repeated = repeats | twice | (local & once)
        domains = tuple(
            jnp.where(flag, word & ~(((once | local) & ~donor) | repeated), word)
            for word, flag, donor in zip(domains, strong, donors))
        return domains, valid & ((repeated & once) == 0)

    # The count pass has no loop index, so expose all four rounds to Triton.
    # Every pass only removes bits. Once words stop changing, repeating
    # the exact same count tests cannot introduce another failure.
    def running(state):
        """Stop at a fixed hand or the original fourth pass."""
        # A single row covers all simultaneous alternative readings.
        step, _, _, changed = state
        return (step < 4) & changed

    def advance(state):
        """Report whether any surviving reading still lost a card possibility."""
        # Compare the complete eight-word inputs before reconsidering a donor.
        step, before, possible, _ = state
        after, live = propagate((before, possible))
        changed = jnp.zeros_like(live)
        for old, new in zip(before, after):
            changed |= old != new
        return step + 1, after, live, jnp.max((changed & live).astype(jnp.int32)) != 0

    initial = jnp.int32(0), words, possible, jnp.bool_(True)
    _, words, possible, _ = jax.lax.while_loop(running, advance, initial)
    for index, word in enumerate(words):
        possible &= ~data.occupied[rows, index] | (word != 0)
    return words, possible


def _kernel(data, domains, verdicts):
    """Process one Play or Save alternative for a warp of independent scopes.

    Args:
        data: Prepared input references, with scope first on every leaf.
        domains: Output domains indexed by scope, alternative and card.
        verdicts: Output compatibility and certification bits.
    """
    # The last warp can repeat a real row for reads. Mask its extra writes.
    offset = pl.program_id(0) * _BLOCK + jnp.arange(_BLOCK)
    lane = pl.program_id(1)
    rows = jnp.minimum(offset, data.words.shape[0] - 1)
    words = tuple(data.words[rows, lane, i] for i in range(_CARDS))
    possible = data.possible[rows, lane]

    def play(_):
        """Check the four prerequisites for a Play alternative."""
        # Only the five Play programs have a stage ledger.
        return _restrict(data, rows, lane, words, possible)

    def save(_):
        """Keep a stage-free Save's original focus interpretation."""
        # A Save still participates in all four copy deductions below.
        return words, possible, jnp.ones_like(possible)

    words, possible, certified = jax.lax.cond(lane < _PLAYS, play, save, None)
    words, possible = _close(data, rows, words, possible)
    valid = offset < data.words.shape[0]
    # Give padding its own masked addresses so it cannot shadow the final row.
    for index, word in enumerate(words):
        pl.store(domains, (offset, lane, index), word, mask=valid)
    verdict = possible.astype(jnp.uint32)
    verdict |= (certified & possible).astype(jnp.uint32) << jnp.uint32(1)
    pl.store(verdicts, (offset, lane), verdict, mask=valid)


def _launch(data):
    """Launch all prepared scopes together and return the standard lane view.

    Args:
        data: Input arrays with a leading scope axis.

    Returns:
        The ten alternatives per scope in the original Play-then-Save order.
    """
    # Each program uses one warp, with one thread per independent scope.
    batch, lanes, _ = data.words.shape
    shape = (jax.ShapeDtypeStruct(data.words.shape, jnp.uint32),
             jax.ShapeDtypeStruct((batch, lanes), jnp.uint32))
    launch = pallas_backend.call(
        _kernel, out_shape=shape, grid=(pl.cdiv(batch, _BLOCK), lanes),
        compiler_params={"triton": {"num_warps": 1, "num_stages": 1}},
        name="hsm_close_lanes")
    domains, flags = launch(data)
    return support_lanes.LaneView(domains, (flags & 1) != 0, (flags & 2) != 0)


@custom_batching.custom_vmap
def close(data):
    """Apply the prepared GPU operation to one unbatched scope.

    Args:
        data: Focus-conditioned lanes and original static geometry.

    Returns:
        The ten compact lane views for this scope.
    """
    # Component callers use the same program with one real row.
    batch = jax.tree.map(lambda value: value[None], data)
    return jax.tree.map(lambda value: value[0], _launch(batch))


@close.def_vmap
def _batch(size, batched, data):
    """Map one compiled lane operation over the caller's independent scopes.

    Args:
        size: Number of scopes in this vectorized calculation.
        batched: Per-input flags marking fields already indexed by scope.
        data: Original operands with any mapped axes moved to the front.

    Returns:
        Batched lane results and their leading-axis indicators.
    """
    # Shared operands are expanded once, outside the kernel's stage loops.
    def expand(value, mapped):
        """Give a shared operand the same leading axis as the other inputs."""
        # Every subsequent load uses the same row index for this scope.
        return value if mapped else jnp.broadcast_to(value, (size,) + value.shape)

    result = _launch(jax.tree.map(expand, data, batched[0]))
    return result, support_lanes.LaneView(True, True, True)
