"""Exact bit-packed grounding for Candidate Identity Masks."""

from __future__ import annotations

import math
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


def _augment_matching(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    matching: jax.Array,
    loads: jax.Array,
    spare_identities: jax.Array,
    root: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Apply one deterministic grouped-capacity augmenting path."""

    card_count = domains.shape[0]
    card_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32)
    )
    root_bit = jnp.left_shift(jnp.uint32(1), root.astype(jnp.uint32))
    layers = jnp.zeros((card_count,), dtype=jnp.uint32)
    initial = (
        jnp.where(active, root_bit, jnp.uint32(0)),
        jnp.where(active, root_bit, jnp.uint32(0)),
        jnp.uint32(0),
        jnp.int32(0),
        jnp.int32(0),
        layers,
        jnp.asarray(False),
    )

    def expand(depth, state):
        frontier, seen_cards, seen_ids, endpoint, end_depth, path, found = state
        exploring = active & ~found & (frontier != 0)
        path = path.at[depth].set(jnp.where(exploring, frontier, 0))
        adjacent = jnp.bitwise_or.reduce(
            jnp.where((frontier & card_bits) != 0, domains, jnp.uint32(0))
        )
        new_ids = jnp.where(exploring, adjacent & ~seen_ids, jnp.uint32(0))
        free = new_ids & spare_identities
        found_now = exploring & (free != 0)
        free_index = jnp.argmax((free & IDENTITY_BITS) != 0).astype(jnp.int32)
        safe_matching = jnp.clip(matching.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
        matched_bits = jnp.left_shift(jnp.uint32(1), safe_matching.astype(jnp.uint32))
        discovered = (
            card_valid
            & (matching >= 0)
            & ((matched_bits & new_ids) != 0)
            & ((card_bits & seen_cards) == 0)
        )
        next_cards = jnp.bitwise_or.reduce(
            jnp.where(discovered, card_bits, jnp.uint32(0))
        )
        return (
            jnp.where(exploring & ~found_now, next_cards, jnp.uint32(0)),
            seen_cards | jnp.where(exploring, next_cards, jnp.uint32(0)),
            seen_ids | new_ids,
            jnp.where(found_now, free_index, endpoint),
            jnp.where(found_now, depth, end_depth),
            path,
            found | found_now,
        )

    _, _, _, endpoint, end_depth, layers, found = lax.fori_loop(
        0, card_count, expand, initial
    )

    def flip(step, state):
        current_matching, identity = state
        use_step = found & (step <= end_depth)
        depth = jnp.maximum(end_depth - step, 0)
        safe_identity = jnp.clip(identity, 0, NUM_IDENTITIES - 1)
        identity_bit = jnp.left_shift(jnp.uint32(1), safe_identity.astype(jnp.uint32))
        candidates = layers[depth] & jnp.bitwise_or.reduce(
            jnp.where(
                card_valid & ((domains & identity_bit) != 0),
                card_bits,
                jnp.uint32(0),
            )
        )
        card = jnp.argmax((candidates & card_bits) != 0).astype(jnp.int32)
        previous = current_matching[card].astype(jnp.int32)
        changed = current_matching.at[card].set(identity.astype(jnp.int8))
        return jnp.where(use_step, changed, current_matching), jnp.where(
            use_step, previous, identity
        )

    matching, _ = lax.fori_loop(0, card_count, flip, (matching, endpoint))
    safe_endpoint = jnp.clip(endpoint, 0, NUM_IDENTITIES - 1)
    increment = jnp.where(found, jnp.int8(1), jnp.int8(0))
    loads = loads.at[safe_endpoint].add(increment)
    endpoint_bit = jnp.left_shift(
        jnp.uint32(1), safe_endpoint.astype(jnp.uint32)
    )
    became_full = found & (loads[safe_endpoint] >= capacities[safe_endpoint])
    spare_identities &= jnp.where(
        became_full, ~endpoint_bit, jnp.bitwise_not(jnp.uint32(0))
    )
    return matching, loads, spare_identities, found


def _supported_identity_masks(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    matching: jax.Array,
    loads: jax.Array,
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
    reach = jnp.where(card_valid, card_bits, jnp.uint32(0))

    def add_edge(owner, current):
        can_displace = card_valid & (matching[owner] >= 0) & (
            (domains & matched_bits[owner]) != 0
        )
        return current | jnp.where(can_displace, card_bits[owner], jnp.uint32(0))

    reach = lax.fori_loop(0, card_count, add_edge, reach)

    def close(pivot, current):
        through_pivot = (current & card_bits[pivot]) != 0
        return jnp.where(through_pivot, current | current[pivot], current)

    reach = lax.fori_loop(0, card_count, close, reach)
    spare = jnp.bitwise_or.reduce(
        jnp.where(loads < capacities, IDENTITY_BITS, jnp.uint32(0))
    )
    free_cards = jnp.bitwise_or.reduce(
        jnp.where(card_valid & ((domains & spare) != 0), card_bits, jnp.uint32(0))
    )
    reaches_free = jnp.bitwise_or.reduce(
        jnp.where(
            card_valid & ((reach & free_cards) != 0), card_bits, jnp.uint32(0)
        )
    )

    def support(card, masks):
        predecessors = jnp.bitwise_or.reduce(
            jnp.where(
                card_valid & ((reach & card_bits[card]) != 0),
                card_bits,
                jnp.uint32(0),
            )
        )
        displaceable = predecessors | reaches_free
        replaceable = jnp.bitwise_or.reduce(
            jnp.where(
                card_valid & (matching >= 0) & ((displaceable & card_bits) != 0),
                matched_bits,
                jnp.uint32(0),
            )
        )
        supported = domains[card] & (spare | replaceable | matched_bits[card])
        publish = feasible & card_valid[card]
        return masks.at[card].set(jnp.where(publish, supported, jnp.uint32(0)))

    return lax.fori_loop(
        0, card_count, support, jnp.zeros((card_count,), dtype=jnp.uint32)
    )


def _ground_frame(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
) -> GroundedDomains:
    """Ground one jointly constrained hidden-card frame."""

    card_count = domains.shape[0]
    if card_count == 0:
        return GroundedDomains(domains, jnp.asarray(True), jnp.zeros((0,), jnp.int8))
    positive = jnp.bitwise_or.reduce(
        jnp.where(capacities > 0, IDENTITY_BITS, jnp.uint32(0))
    )
    domains = jnp.where(card_valid, domains & positive, jnp.uint32(0))
    matching = jnp.full((card_count,), -1, dtype=jnp.int8)
    loads = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)

    def assign(card, state):
        current, current_loads, spare, feasible = state
        active = feasible & card_valid[card]
        current, current_loads, spare, found = _augment_matching(
            domains,
            card_valid,
            capacities,
            current,
            current_loads,
            spare,
            card,
            active,
        )
        return current, current_loads, spare, feasible & (~card_valid[card] | found)

    matching, loads, _, feasible = lax.fori_loop(
        0, card_count, assign, (matching, loads, positive, jnp.asarray(True))
    )
    supported = _supported_identity_masks(
        domains, card_valid, capacities, matching, loads, feasible
    )
    matching = jnp.where(feasible & card_valid, matching, jnp.int8(-1))
    return GroundedDomains(supported, feasible, matching)


def _repair_frame(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    base_feasible: jax.Array,
    base_matching: jax.Array,
    max_repairs: int,
) -> GroundedDomains:
    """Repair one matching after candidate edges have been deleted."""

    card_count = domains.shape[0]
    if card_count == 0:
        return GroundedDomains(domains, base_feasible, jnp.zeros((0,), jnp.int8))
    positive = jnp.bitwise_or.reduce(
        jnp.where(capacities > 0, IDENTITY_BITS, jnp.uint32(0))
    )
    domains = jnp.where(card_valid, domains & positive, jnp.uint32(0))
    safe_base = jnp.clip(base_matching.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    base_bits = jnp.left_shift(jnp.uint32(1), safe_base.astype(jnp.uint32))
    retained = (
        base_feasible
        & card_valid
        & (base_matching >= 0)
        & (base_matching < NUM_IDENTITIES)
        & ((domains & base_bits) != 0)
    )
    matching = jnp.where(retained, base_matching.astype(jnp.int8), jnp.int8(-1))
    loads = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)

    def count(card, current):
        identity = jnp.clip(matching[card].astype(jnp.int32), 0, NUM_IDENTITIES - 1)
        increment = jnp.where(matching[card] >= 0, jnp.int8(1), jnp.int8(0))
        return current.at[identity].add(increment)

    loads = lax.fori_loop(0, card_count, count, loads)
    spare = jnp.bitwise_or.reduce(
        jnp.where(loads < capacities, IDENTITY_BITS, jnp.uint32(0))
    )

    def repair(_, state):
        current, current_loads, current_spare, feasible = state
        unmatched = card_valid & (current < 0)
        present = jnp.any(unmatched)
        root = jnp.argmax(unmatched).astype(jnp.int32)
        current, current_loads, current_spare, found = _augment_matching(
            domains,
            card_valid,
            capacities,
            current,
            current_loads,
            current_spare,
            root,
            feasible & present,
        )
        return (
            current,
            current_loads,
            current_spare,
            feasible & (~present | found),
        )

    matching, loads, _, feasible = lax.fori_loop(
        0,
        max_repairs,
        repair,
        (matching, loads, spare, base_feasible),
    )
    feasible &= ~jnp.any(card_valid & (matching < 0))
    supported = _supported_identity_masks(
        domains, card_valid, capacities, matching, loads, feasible
    )
    matching = jnp.where(feasible & card_valid, matching, jnp.int8(-1))
    return GroundedDomains(supported, feasible, matching)


def _flatten_inputs(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
) -> tuple[tuple[int, ...], int, jax.Array, jax.Array, jax.Array]:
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
    )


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
) -> GroundedDomains:
    """Ground jointly constrained card domains over all leading frames."""

    leading, card_count, flat_domains, flat_valid, flat_capacities = _flatten_inputs(
        domains, card_valid, capacities
    )
    result = jax.vmap(_ground_frame)(flat_domains, flat_valid, flat_capacities)
    return _reshape_result(result, leading, card_count)


def repair_grounding(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    base_feasible: jax.Array,
    base_matching: jax.Array,
    *,
    max_repairs: int,
) -> GroundedDomains:
    """Repair matching witnesses after domain edges are deleted."""

    leading, card_count, flat_domains, flat_valid, flat_capacities = _flatten_inputs(
        domains, card_valid, capacities
    )
    frame_count = math.prod(leading)
    flat_feasible = base_feasible.reshape((frame_count,))
    flat_matching = base_matching.reshape((frame_count, card_count))
    result = jax.vmap(
        lambda domain, valid, capacity, feasible, matching: _repair_frame(
            domain,
            valid,
            capacity,
            feasible,
            matching,
            max_repairs,
        )
    )(
        flat_domains,
        flat_valid,
        flat_capacities,
        flat_feasible,
        flat_matching,
    )
    return _reshape_result(result, leading, card_count)
