"""Exact packed identity support from the shared capacitated matching.

Duplicate projection uses the HSM's unique useful-copy capacities (zero or one).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .types import IDENTITY_BITS, NUM_IDENTITIES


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
        jnp.where(available, IDENTITY_BITS, jnp.uint32(0)), axis=-1
    )
    return domain & available_mask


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


def _card_support(
    card: jax.Array,
    incoming_promised: jax.Array,
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    reach: jax.Array,
    reaches_free: jax.Array,
    releasable: jax.Array,
    card_bits: jax.Array,
) -> jax.Array:
    """Project incoming card types through one shared residual relation."""

    safe_matching = jnp.clip(matching.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    matched_bits = jnp.left_shift(jnp.uint32(1), safe_matching.astype(jnp.uint32))
    has_release_source = jnp.any(releasable & ((reach & card_bits[card]) != 0))
    displaceable = (
        card_valid
        & (matching >= 0)
        & (
            ((reach & card_bits[card]) != 0)
            | (has_release_source & ((reaches_free & card_bits) != 0))
        )
    )
    allowed = _replacement_allowed(
        safe_matching,
        incoming_promised[:, None],
        promised,
        promise_capacities,
        promise_minimums,
        promise_loads,
    )
    replaceable = jnp.bitwise_or.reduce(
        jnp.where(displaceable & allowed, matched_bits, jnp.uint32(0)), axis=-1
    )
    terminal = _terminal_identities(
        domains[card],
        incoming_promised[:, None],
        capacities,
        loads,
        promise_capacities,
        promise_loads,
    )
    terminal = jnp.where(has_release_source, terminal, jnp.uint32(0))
    return domains[card] & (terminal | replaceable)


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
    *,
    project_duplicate_trash: bool = False,
) -> tuple[jax.Array, jax.Array | None]:
    """Project exact support and optional duplicate Trash from one closure."""

    card_count = domains.shape[0]
    if card_count == 0:
        return domains, domains if project_duplicate_trash else None
    card_bits = jnp.left_shift(jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32))
    safe_matching = jnp.clip(matching.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    matched_bits = jnp.left_shift(jnp.uint32(1), safe_matching.astype(jnp.uint32))
    above_minimum = promise_loads[safe_matching] > promise_minimums[safe_matching]
    releasable = card_valid & (matching >= 0) & (~promised | above_minimum)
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
        jnp.where(card_valid & ((reach & free_cards) != 0), card_bits, jnp.uint32(0))
    )
    incoming = promised[None]
    if project_duplicate_trash:
        incoming = jnp.concatenate((incoming, jnp.ones_like(incoming)), axis=0)
    # A hypothetical new promise cannot fulfill an existing Prompt obligation.
    zero_minimum_mask = jnp.bitwise_or.reduce(
        jnp.where(promise_minimums == 0, IDENTITY_BITS, jnp.uint32(0))
    )

    def support(card, result):
        masks, duplicates = result
        candidates = _card_support(
            card,
            incoming[:, card],
            domains,
            card_valid,
            capacities,
            promised,
            promise_capacities,
            promise_minimums,
            matching,
            loads,
            promise_loads,
            reach,
            reaches_free,
            releasable,
            card_bits,
        )
        ordinary = candidates[0] | (domains[card] & matched_bits[card])
        publish = feasible & card_valid[card]
        masks = masks.at[card].set(jnp.where(publish, ordinary, jnp.uint32(0)))
        if project_duplicate_trash:
            # Unlike ordinary support, the extra useful copy cannot retain its
            # matched identity unconditionally: its useful capacity may be full.
            useful = candidates[1] & zero_minimum_mask
            duplicate = ordinary & ~useful
            duplicates = duplicates.at[card].set(
                jnp.where(publish & ~promised[card], duplicate, jnp.uint32(0))
            )
        return masks, duplicates

    empty = jnp.zeros((card_count,), dtype=jnp.uint32)
    return lax.fori_loop(
        0, card_count, support, (empty, empty if project_duplicate_trash else None)
    )
