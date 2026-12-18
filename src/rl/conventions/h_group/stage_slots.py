# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read ordered original responses from fixed concealed card slots."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import duplicates, prompt_waits, record_geometry, support_lanes, workers


class Attempt(NamedTuple):
    """Identify one original physical card in an ordered response window."""

    address: jax.Array
    domain: jax.Array
    valid: jax.Array


def _prepare(route, support, geometry, candidates):
    """Encode all current candidate addresses in one shared lookup.

    Args:
        route: Original Play reading and response cursors.
        support: Shared current words at physical positions.
        geometry: Inverse lookup for the two concealed hands.
        candidates: Current original positions, wait witnesses and flags.

    Returns:
        Identity, address and enabled fields packed per original candidate.
    """
    # The first addresses are mutable concealed slots. Every visible card
    # keeps its own address after them so repeated attempts still see aliases.
    slots = geometry.slots.astype(jnp.uint32)
    width = geometry.indices.size
    fixed = width + jnp.arange(support.size, dtype=jnp.uint32)
    addresses = jnp.where(slots < width, slots, fixed)
    # Identity occupies bits 0–24. Bits 25–29 select an address, and
    # bit 30 admits this original after applying its response cursor.
    board = (addresses << 25) | jnp.where(slots < width, 0, support)
    packed = board[candidates.positions.astype(jnp.int32)]

    # A lower focus fallback alone admits originals before the cursor.
    flags = candidates.flags
    retry = (flags & record_geometry.FOCUS_FALLBACK_FLAG) != 0
    cursor = jnp.where(retry, 0, route.cursor)
    order = jnp.arange(packed.shape[-1])
    present = ((flags[:, None] >> order) & 1) != 0
    valid = record_geometry.response_membership(present, cursor)
    return packed | (valid.astype(jnp.uint32) << 30)


def _read(record, words, spent):
    """Select one current candidate from visible or concealed identities.

    Args:
        record: Current address, enabled bit and visible identity.
        words: Concealed words after earlier stages.
        spent: Addresses consumed by earlier stages.

    Returns:
        Physical membership, current identities and response eligibility.
    """
    # Each concealed word has exactly one writer. Visible addresses match no
    # concealed slot and therefore read their original unmodified word.
    address = jnp.uint32(1) << ((record >> 25) & 31)
    domain = record & jnp.uint32((1 << 25) - 1)
    for index, word in enumerate(words):
        domain |= jnp.where(address == (1 << index), word, 0)
    valid = ((record >> 30) != 0) & ((spent & address) == 0)
    return Attempt(address, domain, valid)


def _respond(attempts, mask, prompt, playable, granted, blocked):
    """Check each original Prompt up to and including the first supplier.

    Args:
        attempts: Ordered original addresses and their current words.
        mask: Identity required at this stage.
        prompt: Whether ordered safe answers are required.
        playable: Playable identities after earlier stages.
        granted: Future replies justified by a retained outside source.
        blocked: Recorded replies that have lost their independent source.

    Returns:
        Final restrictions in response order, suppliers, frontier and safety.
    """
    # Safe replies preserve every required identity even for repeated slots.
    # Count attempts separately even when they name the same card.
    suppliers = jnp.uint32(0)
    for index, item in enumerate(attempts):
        supplies = item.valid & ((item.domain & mask) != 0)
        suppliers |= supplies.astype(jnp.uint32) << index

    # An alias reads its predecessor's safe word. Only later attempts can
    # still use this change, and intersection will publish all earlier ones.
    words = [item.domain for item in attempts]
    compatible = jnp.bool_(True)
    for index, item in enumerate(attempts):
        label = jnp.uint32(1 << index)
        prefix = (suppliers & (label - jnp.uint32(1))) == 0
        visit = prompt & item.valid & prefix
        safe, future, valid = prompt_waits.respond(
            words[index], mask, playable, granted[index], blocked[index])
        advanced = support_lanes.advance_prefix_ranks(future, safe)
        playable = jnp.where(visit & (suppliers != label), advanced, playable)
        compatible &= ~visit | valid
        for later in range(index, len(words)):
            same = attempts[later].address == item.address
            words[later] = jnp.where(visit & same, safe, words[later])
    return words, suppliers, playable, compatible


def _publish(words, attempts, replies, suppliers, mask, force):
    """Intersect all restrictions and consume only a certain first answer.

    Args:
        words: Concealed words before this stage.
        attempts: Original candidate addresses in response order.
        replies: Narrowed words from safe replies.
        suppliers: One bit per matching original attempt.
        mask: Required identities for the original stage.
        force: Whether the sole supplier must provide this identity.

    Returns:
        Updated concealed words and at most one consumed physical address.
    """
    # The first supplier cannot receive later safe restrictions because
    # attempts stop at it. A visible card always keeps its original word.
    first = suppliers & (jnp.uint32(0) - suppliers)
    consumed = jnp.uint32(0)
    for index, item in enumerate(attempts):
        selected = first == jnp.uint32(1 << index)
        reply = replies[index]
        restricted = jnp.where(selected & force, reply & mask, reply)
        words = tuple(word & jnp.where(item.address == (1 << slot), restricted,
                                     jnp.uint32(0xffffffff))
                      for slot, word in enumerate(words))
        visible = item.address >= (1 << len(words))
        final = jnp.where(visible, item.domain, restricted)
        consumed |= jnp.where(selected & ((final & ~mask) == 0), item.address, 0)
    return words, consumed


def run(route, support, geometry, candidates, initial):
    """Pass only fixed concealed words and four scalar fields between stages.

    Args:
        route: One original Play alternative.
        support: Shared support before conditioning the focus.
        geometry: Inverse lookup for concealed slots.
        candidates: Immutable positions and response flags for this reading.
        initial: Focus-conditioned words, validity, certainty, use and frontier.

    Returns:
        Final words and compatibility and certainty flags.
    """
    # All physical lookups precede the dependent stages. Static slot reads
    # and writes leave no candidate reduction inside their chronological loop.
    windows = _prepare(route, support, geometry, candidates)
    recorded = candidates.wait_masks
    if recorded is None:
        recorded, sources = jnp.zeros_like(windows), jnp.uint32(0)
    else:
        sources = candidates.wait_sources
    granted, blocked = prompt_waits.permissions(
        route.stage_identity_masks[:, None], recorded, sources)
    slots = range(geometry.indices.size)
    state = (tuple(initial[0][slot] for slot in slots), *initial[1:])

    def visit(stage, state):
        """Preserve the original boundary before each new response."""
        # One active duty can narrow identities, consume a card or both.
        words, possible, certified, spent, playable = state
        mask = route.stage_identity_masks[stage]
        active = route.stage_roles[stage] != 0
        prompt = (route.stage_roles[stage] == 2) & ~route.done[stage] & ~route.stage_retired[stage]
        window = windows[stage]
        attempts = tuple(_read(window[i], words, spent) for i in range(window.size))
        replies, suppliers, playable, valid = _respond(
            attempts, mask, prompt, playable, granted[stage], blocked[stage])
        discharged = (candidates.flags[stage] & 64) != 0
        certain = duplicates.singleton(suppliers) & ~route.conditional[stage]
        words, used = _publish(words, attempts, replies, suppliers, mask,
                               active & ~discharged & certain)
        possible &= ~active | (valid & (discharged | (suppliers != 0)))
        certified &= ~active | discharged | certain
        spent |= jnp.where(active, used, 0)
        playable = (playable & ~mask) | ((mask & ~jnp.uint32(prompt_waits.FIVES)) << 1)
        return words, possible, certified, spent, playable

    words, possible, certified, _, _ = jax.lax.fori_loop(0, 4, visit, state, unroll=workers.parallel_tiles())
    return support_lanes.LaneView(jnp.stack(words), possible, certified)
