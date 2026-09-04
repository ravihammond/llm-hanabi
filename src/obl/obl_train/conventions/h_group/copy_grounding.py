"""Exact bit-packed grounding for Candidate Identity Masks."""

from __future__ import annotations

import math
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from .types import (
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_COPY_COUNTS,
    IDENTITY_RANKS,
    NUM_IDENTITIES,
)


class GroundedDomains(NamedTuple):
    """Exact support and one transient feasible matching."""

    identity_masks: jax.Array
    feasible: jax.Array
    matching: jax.Array


def public_copy_capacities(
    fireworks: jax.Array,
    discards: jax.Array,
) -> jax.Array:
    """Return copies not publicly played or discarded."""

    played = fireworks[..., IDENTITY_COLORS] > IDENTITY_RANKS
    remaining = IDENTITY_COPY_COUNTS - discards - played.astype(jnp.int8)
    return jnp.maximum(remaining, 0)


def _replacement_allowed(
    identities: jax.Array,
    incoming_promised: jax.Array,
    displaced_promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    promise_loads: jax.Array,
) -> jax.Array:
    """Return whether typed replacements preserve promise capacity."""

    safe = jnp.clip(identities.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    load = (
        promise_loads[safe]
        - displaced_promised.astype(jnp.int8)
        + incoming_promised.astype(jnp.int8)
    )
    return (promise_minimums[safe] <= load) & (load <= promise_capacities[safe])


def _terminal_identities(
    domain: jax.Array,
    is_promised: jax.Array,
    capacities: jax.Array,
    loads: jax.Array,
    promise_capacities: jax.Array,
    promise_loads: jax.Array,
) -> jax.Array:
    """Return domain identities that can accept one unmatched card."""

    available = (loads < capacities) & (
        promise_loads + is_promised.astype(jnp.int8) <= promise_capacities
    )
    available_mask = jnp.bitwise_or.reduce(
        jnp.where(available, IDENTITY_BITS, jnp.uint32(0))
    )
    return domain & available_mask


def _find_augmenting_path(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    root: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Find one deterministic promise-aware augmenting path."""
    card_count = domains.shape[0]
    card_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32)
    )
    root_bit = jnp.left_shift(jnp.uint32(1), root.astype(jnp.uint32))
    layers = jnp.zeros((card_count,), dtype=jnp.uint32)
    initial = (
        jnp.where(active, root_bit, jnp.uint32(0)),
        jnp.where(active, root_bit, jnp.uint32(0)),
        jnp.int32(0),
        jnp.int32(0),
        layers,
        jnp.asarray(False),
    )

    def expand(depth, state):
        frontier, seen_cards, endpoint, end_depth, path, found = state
        exploring = active & ~found & (frontier != 0)
        path = path.at[depth].set(jnp.where(exploring, frontier, 0))
        in_frontier = (frontier & card_bits) != 0
        adjacent_unpromised = jnp.bitwise_or.reduce(
            jnp.where(in_frontier & ~promised, domains, jnp.uint32(0))
        )
        adjacent_promised = jnp.bitwise_or.reduce(
            jnp.where(in_frontier & promised, domains, jnp.uint32(0))
        )
        free = _terminal_identities(
            adjacent_unpromised,
            jnp.asarray(False),
            capacities,
            loads,
            promise_capacities,
            promise_loads,
        ) | _terminal_identities(
            adjacent_promised,
            jnp.asarray(True),
            capacities,
            loads,
            promise_capacities,
            promise_loads,
        )
        found_now = exploring & (free != 0)
        free_index = jnp.argmax((free & IDENTITY_BITS) != 0).astype(jnp.int32)
        safe_matching = jnp.clip(matching.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
        matched_bits = jnp.left_shift(jnp.uint32(1), safe_matching.astype(jnp.uint32))
        replace_unpromised = _replacement_allowed(
            safe_matching,
            jnp.asarray(False),
            promised,
            promise_capacities,
            promise_minimums,
            promise_loads,
        )
        replace_promised = _replacement_allowed(
            safe_matching,
            jnp.asarray(True),
            promised,
            promise_capacities,
            promise_minimums,
            promise_loads,
        )
        discovered = (
            card_valid
            & (matching >= 0)
            & ((seen_cards & card_bits) == 0)
            & (
                (replace_unpromised & ((matched_bits & adjacent_unpromised) != 0))
                | (replace_promised & ((matched_bits & adjacent_promised) != 0))
            )
        )
        next_cards = jnp.bitwise_or.reduce(
            jnp.where(discovered, card_bits, jnp.uint32(0))
        )
        return (
            jnp.where(exploring & ~found_now, next_cards, jnp.uint32(0)),
            seen_cards | jnp.where(exploring, next_cards, jnp.uint32(0)),
            jnp.where(found_now, free_index, endpoint),
            jnp.where(found_now, depth, end_depth),
            path,
            found | found_now,
        )

    _, _, endpoint, end_depth, layers, found = lax.fori_loop(
        0, card_count, expand, initial
    )
    return endpoint, end_depth, layers, found


def _apply_augmenting_path(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    path: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Flip a discovered path while respecting its typed edges."""

    endpoint, end_depth, layers, found = path
    card_count = domains.shape[0]
    card_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32)
    )

    def flip(step, state):
        current_matching, identity, displaced_promised, physical, promise = state
        use_step = found & (step <= end_depth)
        depth = jnp.maximum(end_depth - step, 0)
        safe_identity = jnp.clip(identity, 0, NUM_IDENTITIES - 1)
        identity_bit = jnp.left_shift(jnp.uint32(1), safe_identity.astype(jnp.uint32))
        terminal = (
            (loads[safe_identity] < capacities[safe_identity])
            & (
                promise_loads[safe_identity] + promised.astype(jnp.int8)
                <= promise_capacities[safe_identity]
            )
        )
        replacement = _replacement_allowed(
            safe_identity,
            promised,
            displaced_promised,
            promise_capacities,
            promise_minimums,
            promise_loads,
        )
        typed = jnp.where(step == 0, terminal, replacement)
        candidates = layers[depth] & jnp.bitwise_or.reduce(
            jnp.where(
                card_valid & typed & ((domains & identity_bit) != 0),
                card_bits,
                jnp.uint32(0),
            )
        )
        card = jnp.argmax((candidates & card_bits) != 0).astype(jnp.int32)
        previous = current_matching[card].astype(jnp.int32)
        safe_previous = jnp.clip(previous, 0, NUM_IDENTITIES - 1)
        changed = current_matching.at[card].set(identity.astype(jnp.int8))
        add = use_step.astype(jnp.int8)
        remove = (use_step & (previous >= 0)).astype(jnp.int8)
        physical = physical.at[safe_identity].add(add)
        physical = physical.at[safe_previous].add(-remove)
        promised_add = add * promised[card].astype(jnp.int8)
        promised_remove = remove * promised[card].astype(jnp.int8)
        promise = promise.at[safe_identity].add(promised_add)
        promise = promise.at[safe_previous].add(-promised_remove)
        return (
            jnp.where(use_step, changed, current_matching),
            jnp.where(use_step, previous, identity),
            jnp.where(use_step, promised[card], displaced_promised),
            physical,
            promise,
        )

    matching, _, _, loads, promise_loads = lax.fori_loop(
        0,
        card_count,
        flip,
        (matching, endpoint, jnp.asarray(False), loads, promise_loads),
    )
    return matching, loads, promise_loads


def _augment_matching(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    root: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Apply one deterministic grouped-capacity augmenting path."""

    path = _find_augmenting_path(
        domains,
        card_valid,
        capacities,
        promised,
        promise_capacities,
        promise_minimums,
        matching,
        loads,
        promise_loads,
        root,
        active,
    )
    matching, loads, promise_loads = _apply_augmenting_path(
        domains,
        card_valid,
        capacities,
        promised,
        promise_capacities,
        promise_minimums,
        matching,
        loads,
        promise_loads,
        path,
    )
    return matching, loads, promise_loads, path[-1]


def _terminating_card_bits(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    card_bits: jax.Array,
) -> jax.Array:
    """Pack cards that can terminate an alternating path."""

    all_identities = jnp.bitwise_or.reduce(IDENTITY_BITS)
    unpromised_free = _terminal_identities(
        all_identities,
        jnp.asarray(False),
        capacities,
        loads,
        promise_capacities,
        promise_loads,
    )
    promised_free = _terminal_identities(
        all_identities,
        jnp.asarray(True),
        capacities,
        loads,
        promise_capacities,
        promise_loads,
    )
    can_terminate = jnp.where(promised, promised_free, unpromised_free)
    return jnp.bitwise_or.reduce(
        jnp.where(
            card_valid & ((domains & can_terminate) != 0),
            card_bits,
            jnp.uint32(0),
        )
    )


def _alternating_reach(
    domains: jax.Array,
    card_valid: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    matching: jax.Array,
    promise_loads: jax.Array,
    card_bits: jax.Array,
) -> jax.Array:
    """Return the bit-packed typed alternating-card closure."""

    card_count = domains.shape[0]
    safe_matching = jnp.clip(matching.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    matched_bits = jnp.left_shift(jnp.uint32(1), safe_matching.astype(jnp.uint32))
    reach = jnp.where(card_valid, card_bits, jnp.uint32(0))

    def add_edge(owner, current):
        can_displace = (
            card_valid
            & (matching[owner] >= 0)
            & ((domains & matched_bits[owner]) != 0)
            & _replacement_allowed(
                safe_matching[owner],
                promised,
                promised[owner],
                promise_capacities,
                promise_minimums,
                promise_loads,
            )
        )
        return current | jnp.where(can_displace, card_bits[owner], jnp.uint32(0))

    reach = lax.fori_loop(0, card_count, add_edge, reach)

    def close(pivot, current):
        through_pivot = (current & card_bits[pivot]) != 0
        return jnp.where(through_pivot, current | current[pivot], current)

    return lax.fori_loop(0, card_count, close, reach)


def _supported_identity_masks(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    feasible: jax.Array,
) -> jax.Array:
    """Return every edge belonging to a complete capacitated matching."""
    card_count = domains.shape[0]
    if card_count == 0:
        return domains
    card_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32)
    )
    safe_matching = jnp.clip(matching.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    matched_bits = jnp.left_shift(jnp.uint32(1), safe_matching.astype(jnp.uint32))
    above_minimum = promise_loads[safe_matching] > promise_minimums[safe_matching]
    releasable = card_valid & (matching >= 0) & (
        ~promised | above_minimum
    )
    reach = _alternating_reach(
        domains,
        card_valid,
        promised,
        promise_capacities,
        promise_minimums,
        matching,
        promise_loads,
        card_bits,
    )
    free_cards = _terminating_card_bits(
        domains,
        card_valid,
        capacities,
        promised,
        promise_capacities,
        loads,
        promise_loads,
        card_bits,
    )
    reaches_free = jnp.bitwise_or.reduce(
        jnp.where(
            card_valid & ((reach & free_cards) != 0), card_bits, jnp.uint32(0)
        )
    )

    def support(card, masks):
        has_release_source = jnp.any(
            releasable & ((reach & card_bits[card]) != 0)
        )
        displaceable = (
            card_valid
            & (matching >= 0)
            & (
                ((reach & card_bits[card]) != 0)
                | (has_release_source & ((reaches_free & card_bits) != 0))
            )
            & _replacement_allowed(
                safe_matching,
                promised[card],
                promised,
                promise_capacities,
                promise_minimums,
                promise_loads,
            )
        )
        replaceable = jnp.bitwise_or.reduce(
            jnp.where(displaceable, matched_bits, jnp.uint32(0))
        )
        terminal = _terminal_identities(
            domains[card],
            promised[card],
            capacities,
            loads,
            promise_capacities,
            promise_loads,
        )
        terminal = jnp.where(has_release_source, terminal, jnp.uint32(0))
        supported = domains[card] & (terminal | replaceable | matched_bits[card])
        publish = feasible & card_valid[card]
        return masks.at[card].set(jnp.where(publish, supported, jnp.uint32(0)))

    return lax.fori_loop(
        0, card_count, support, jnp.zeros((card_count,), dtype=jnp.uint32)
    )


def _complete_matching(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    initial: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
) -> GroundedDomains:
    """Complete and project a matching from a lower-feasible seed."""

    card_count = domains.shape[0]
    if card_count == 0:
        return GroundedDomains(domains, initial[-1], jnp.zeros((0,), jnp.int8))
    positive = jnp.bitwise_or.reduce(
        jnp.where(capacities > 0, IDENTITY_BITS, jnp.uint32(0))
    )
    domains = jnp.where(card_valid, domains & positive, jnp.uint32(0))

    def assign(card, state):
        current, current_loads, current_promise_loads, feasible = state
        needs_assignment = card_valid[card] & (current[card] < 0)
        active = feasible & needs_assignment
        current, current_loads, current_promise_loads, found = _augment_matching(
            domains,
            card_valid,
            capacities,
            promised,
            promise_capacities,
            promise_minimums,
            current,
            current_loads,
            current_promise_loads,
            card,
            active,
        )
        return (
            current,
            current_loads,
            current_promise_loads,
            feasible & (~needs_assignment | found),
        )

    matching, loads, promise_loads, feasible = lax.fori_loop(
        0, card_count, assign, initial
    )
    feasible &= jnp.all(promise_loads >= promise_minimums)
    supported = _supported_identity_masks(
        domains,
        card_valid,
        capacities,
        promised,
        promise_capacities,
        promise_minimums,
        matching,
        loads,
        promise_loads,
        feasible,
    )
    matching = jnp.where(feasible & card_valid, matching, jnp.int8(-1))
    return GroundedDomains(supported, feasible, matching)


def _minimum_seed(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Match required promise slots to distinct promised cards."""

    card_count = domains.shape[0]
    slots = jnp.arange(card_count, dtype=jnp.int8)
    cumulative = jnp.cumsum(promise_minimums, dtype=jnp.int8)

    def advance(identity, current):
        return current + (slots >= cumulative[identity]).astype(jnp.int8)

    slot_identities = lax.fori_loop(
        0, NUM_IDENTITIES, advance, jnp.zeros((card_count,), dtype=jnp.int8)
    )
    slot_valid = slots < jnp.sum(promise_minimums)
    card_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32)
    )

    def build_slot(slot, current):
        identity = jnp.clip(slot_identities[slot], 0, NUM_IDENTITIES - 1)
        identity_bit = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
        eligible = card_valid & promised & ((domains & identity_bit) != 0)
        mask = jnp.bitwise_or.reduce(
            jnp.where(eligible, card_bits, jnp.uint32(0))
        )
        return current.at[slot].set(jnp.where(slot_valid[slot], mask, 0))

    slot_domains = lax.fori_loop(
        0, card_count, build_slot, jnp.zeros((card_count,), dtype=jnp.uint32)
    )
    reverse_capacities = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)
    reverse_capacities = reverse_capacities.at[:card_count].set(1)
    empty_matching = jnp.full((card_count,), -1, dtype=jnp.int8)
    zero_loads = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)
    demand = _complete_matching(
        slot_domains,
        slot_valid,
        reverse_capacities,
        jnp.zeros((card_count,), dtype=jnp.bool_),
        jnp.ones((NUM_IDENTITIES,), dtype=jnp.int8),
        jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8),
        (empty_matching, zero_loads, zero_loads, jnp.asarray(True)),
    )
    initial = (empty_matching, zero_loads, zero_loads)

    def place(slot, current):
        matching, loads, promise_loads = current
        card = jnp.clip(demand.matching[slot].astype(jnp.int32), 0, card_count - 1)
        identity = jnp.clip(
            slot_identities[slot].astype(jnp.int32), 0, NUM_IDENTITIES - 1
        )
        use = demand.feasible & slot_valid[slot]
        matching = matching.at[card].set(
            jnp.where(use, identity.astype(jnp.int8), matching[card])
        )
        loads = loads.at[identity].add(use.astype(jnp.int8))
        promise_loads = promise_loads.at[identity].add(use.astype(jnp.int8))
        return matching, loads, promise_loads

    matching, loads, promise_loads = lax.fori_loop(
        0, card_count, place, initial
    )
    valid_bounds = (promise_minimums <= promise_capacities) & (
        promise_minimums <= capacities
    )
    return matching, loads, promise_loads, demand.feasible & jnp.all(valid_bounds)


def _ground_frame(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    *,
    seed_minimums: bool,
) -> GroundedDomains:
    """Ground one jointly constrained hidden-card frame."""

    card_count = domains.shape[0]
    if card_count == 0:
        return GroundedDomains(domains, jnp.asarray(True), jnp.zeros((0,), jnp.int8))
    zero_loads = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)
    initial = (
        jnp.full((card_count,), -1, dtype=jnp.int8),
        zero_loads,
        zero_loads,
        jnp.asarray(True),
    )
    if seed_minimums:
        initial = _minimum_seed(
            domains,
            card_valid,
            capacities,
            promised,
            promise_capacities,
            promise_minimums,
        )
    return _complete_matching(
        domains,
        card_valid,
        capacities,
        promised,
        promise_capacities,
        promise_minimums,
        initial,
    )


def _retain_matching(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    base_feasible: jax.Array,
    base_matching: jax.Array,
    initial: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Retain the maximal prefix-safe subset of one witness."""

    card_count = domains.shape[0]

    def retain(card, state):
        matching, loads, promise_loads = state
        identity = jnp.clip(base_matching[card].astype(jnp.int32), 0, NUM_IDENTITIES - 1)
        identity_bit = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
        candidate = (
            base_feasible
            & card_valid[card]
            & (base_matching[card] >= 0)
            & (base_matching[card] < NUM_IDENTITIES)
            & ((domains[card] & identity_bit) != 0)
            & (matching[card] < 0)
        )
        fits = (loads[identity] < capacities[identity]) & (
            promise_loads[identity] + promised[card].astype(jnp.int8)
            <= promise_capacities[identity]
        )
        keep = candidate & fits
        matching = matching.at[card].set(
            jnp.where(keep, base_matching[card], matching[card])
        )
        loads = loads.at[identity].add(keep.astype(jnp.int8))
        promise_loads = promise_loads.at[identity].add(
            (keep & promised[card]).astype(jnp.int8)
        )
        return matching, loads, promise_loads

    return lax.fori_loop(0, card_count, retain, initial)


def _repair_frame(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    base_feasible: jax.Array,
    base_matching: jax.Array,
    max_repairs: int,
    seed_minimums: bool,
) -> GroundedDomains:
    """Repair one matching after candidate edges have been deleted."""

    card_count = domains.shape[0]
    if card_count == 0:
        return GroundedDomains(domains, base_feasible, jnp.zeros((0,), jnp.int8))
    positive = jnp.bitwise_or.reduce(
        jnp.where(capacities > 0, IDENTITY_BITS, jnp.uint32(0))
    )
    domains = jnp.where(card_valid, domains & positive, jnp.uint32(0))
    zero_loads = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)
    seed = (
        jnp.full((card_count,), -1, dtype=jnp.int8),
        zero_loads,
        zero_loads,
        jnp.asarray(True),
    )
    if seed_minimums:
        seed = _minimum_seed(
            domains,
            card_valid,
            capacities,
            promised,
            promise_capacities,
            promise_minimums,
        )
    matching, loads, promise_loads = _retain_matching(
        domains,
        card_valid,
        capacities,
        promised,
        promise_capacities,
        base_feasible,
        base_matching,
        seed[:3],
    )

    def repair(_, state):
        current, current_loads, current_promise_loads, feasible = state
        unmatched = card_valid & (current < 0)
        present = jnp.any(unmatched)
        root = jnp.argmax(unmatched).astype(jnp.int32)
        current, current_loads, current_promise_loads, found = _augment_matching(
            domains,
            card_valid,
            capacities,
            promised,
            promise_capacities,
            promise_minimums,
            current,
            current_loads,
            current_promise_loads,
            root,
            feasible & present,
        )
        return (
            current,
            current_loads,
            current_promise_loads,
            feasible & (~present | found),
        )

    matching, loads, promise_loads, feasible = lax.fori_loop(
        0,
        max_repairs,
        repair,
        (matching, loads, promise_loads, base_feasible & seed[-1]),
    )
    feasible &= ~jnp.any(card_valid & (matching < 0))
    feasible &= jnp.all(promise_loads >= promise_minimums)
    supported = _supported_identity_masks(
        domains,
        card_valid,
        capacities,
        promised,
        promise_capacities,
        promise_minimums,
        matching,
        loads,
        promise_loads,
        feasible,
    )
    matching = jnp.where(feasible & card_valid, matching, jnp.int8(-1))
    return GroundedDomains(supported, feasible, matching)


def _flatten_inputs(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
) -> tuple[
    tuple[int, ...],
    int,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Flatten independent leading coordinates into one frame axis."""

    leading_shape = domains.shape[:-1]
    card_count = domains.shape[-1]
    frame_count = math.prod(leading_shape)
    return (
        leading_shape,
        card_count,
        domains.reshape((frame_count, card_count)),
        card_valid.reshape((frame_count, card_count)),
        capacities.reshape((frame_count, NUM_IDENTITIES)),
        promised.reshape((frame_count, card_count)),
        promise_capacities.reshape((frame_count, NUM_IDENTITIES)),
        promise_minimums.reshape((frame_count, NUM_IDENTITIES)),
    )


def _normalize_promises(
    domains: jax.Array,
    capacities: jax.Array,
    promised: jax.Array | bool | None,
    promise_capacities: jax.Array | None,
    promise_minimums: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Broadcast optional promise constraints over independent frames."""

    promised_array = jnp.asarray(False if promised is None else promised, dtype=jnp.bool_)
    promised_array = jnp.broadcast_to(promised_array, domains.shape)
    if promise_capacities is None:
        promise_capacities = jnp.ones_like(capacities)
    promise_capacities = jnp.broadcast_to(
        jnp.asarray(promise_capacities, dtype=jnp.int8), capacities.shape
    )
    if promise_minimums is None:
        promise_minimums = jnp.zeros_like(capacities)
    promise_minimums = jnp.broadcast_to(
        jnp.asarray(promise_minimums, dtype=jnp.int8), capacities.shape
    )
    return promised_array, promise_capacities, promise_minimums


def _reshape_result(
    result: GroundedDomains,
    leading_shape: tuple[int, ...],
    card_count: int,
) -> GroundedDomains:
    """Restore independent leading coordinates after frame grounding."""

    return GroundedDomains(
        identity_masks=result.identity_masks.reshape((*leading_shape, card_count)),
        feasible=result.feasible.reshape(leading_shape),
        matching=result.matching.reshape((*leading_shape, card_count)),
    )


def ground_domains(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    *,
    promised: jax.Array | bool | None = None,
    promise_capacities: jax.Array | None = None,
    promise_minimums: jax.Array | None = None,
) -> GroundedDomains:
    """Ground card domains under physical and optional promise capacities."""

    seed_minimums = promise_minimums is not None
    promised, promise_capacities, promise_minimums = _normalize_promises(
        domains, capacities, promised, promise_capacities, promise_minimums
    )
    flattened = _flatten_inputs(
        domains,
        card_valid,
        capacities,
        promised,
        promise_capacities,
        promise_minimums,
    )
    leading, card_count, *arrays = flattened
    result = jax.vmap(partial(_ground_frame, seed_minimums=seed_minimums))(*arrays)
    return _reshape_result(result, leading, card_count)


def repair_grounding(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    base_feasible: jax.Array,
    base_matching: jax.Array,
    *,
    max_repairs: int,
    promised: jax.Array | bool | None = None,
    promise_capacities: jax.Array | None = None,
    promise_minimums: jax.Array | None = None,
) -> GroundedDomains:
    """Repair a witness after domain or promise constraints change."""

    seed_minimums = promise_minimums is not None
    promised, promise_capacities, promise_minimums = _normalize_promises(
        domains, capacities, promised, promise_capacities, promise_minimums
    )
    flattened = _flatten_inputs(
        domains,
        card_valid,
        capacities,
        promised,
        promise_capacities,
        promise_minimums,
    )
    leading, card_count, *arrays = flattened
    frame_count = math.prod(leading)
    flat_feasible = base_feasible.reshape((frame_count,))
    flat_matching = base_matching.reshape((frame_count, card_count))
    repair = partial(
        _repair_frame,
        max_repairs=max_repairs,
        seed_minimums=seed_minimums,
    )
    result = jax.vmap(repair)(
        *arrays,
        flat_feasible,
        flat_matching,
    )
    return _reshape_result(result, leading, card_count)
