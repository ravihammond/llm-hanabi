"""Exact packed identity support from the shared capacitated matching.

Duplicate projection uses the HSM's unique useful-copy capacities (zero or one).
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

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


def _alternating_card_edges(
    domains: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    matching: jax.Array,
    promise_loads: jax.Array,
    card_bits: jax.Array,
) -> jax.Array:
    """Pack every typed replacement edge without filtering card validity.

    Args:
        domains: Packed candidate identities for each incoming card.
        promised: Useful-copy type of each incoming and displaced card.
        promise_capacities: Maximum useful copies by identity.
        promise_minimums: Required useful copies by identity.
        matching: Identity currently owned by each displaced card.
        promise_loads: Useful-copy loads of the current matching.
        card_bits: One packed bit per potential displaced card.

    Returns:
        Packed outgoing owners per incoming card. Callers apply their existing
        incoming-row or outgoing-owner validity constraints to these edges.
    """

    safe_matching = jnp.clip(matching.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    matched_bits = jnp.left_shift(jnp.uint32(1), safe_matching.astype(jnp.uint32))
    allowed = _replacement_allowed(
        safe_matching[None, :],
        promised[:, None],
        promised[None, :],
        promise_capacities,
        promise_minimums,
        promise_loads,
    )
    # Row i is the incoming card; column j is the current identity owner.
    edges = (
        (matching[None, :] >= 0)
        & ((domains[:, None] & matched_bits[None, :]) != 0)
        & allowed
    )
    return jnp.bitwise_or.reduce(
        jnp.where(edges, card_bits[None, :], jnp.uint32(0)), axis=1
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
    """Construct typed adjacency in parallel and close it with fixed pivots.

    Args:
        domains: Packed candidate identities for each incoming card.
        card_valid: Which incoming cards are present.
        promised: Useful-copy type of each incoming and displaced card.
        promise_capacities: Maximum useful copies by identity.
        promise_minimums: Required useful copies by identity.
        matching: Identity currently owned by each displaced card.
        promise_loads: Useful-copy loads of the current matching.
        card_bits: One packed bit per card.

    Returns:
        Packed reachable cards for every incoming card, including itself.
    """

    card_count = domains.shape[0]
    edges = _alternating_card_edges(
        domains,
        promised,
        promise_capacities,
        promise_minimums,
        matching,
        promise_loads,
        card_bits,
    )
    reach = jnp.where(card_valid, card_bits | edges, jnp.uint32(0))

    def close(pivot, current):
        """Apply one original fixed-order transitive-closure pivot."""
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


class _SupportWitness(NamedTuple):
    """Exact matching constraints and loads shared by every card projection."""

    domains: jax.Array
    card_valid: jax.Array
    capacities: jax.Array
    promised: jax.Array
    promise_capacities: jax.Array
    promise_minimums: jax.Array
    matching: jax.Array
    loads: jax.Array
    promise_loads: jax.Array
    feasible: jax.Array


class _SupportGraph(NamedTuple):
    """One residual closure and the packed masks needed by every card."""

    reach: jax.Array
    reaches_free: jax.Array
    releasable: jax.Array
    card_bits: jax.Array
    matched_bits: jax.Array
    zero_minimum_mask: jax.Array


def _support_graph(witness: _SupportWitness) -> _SupportGraph:
    """Prepare one exact residual relation for all ordinary and useful queries.

    Args:
        witness: Current exact matching and its physical/useful constraints.

    Returns:
        Shared closure, free-path membership, and typed release masks.
    """

    card_count = witness.domains.shape[0]
    card_bits = jnp.left_shift(jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32))
    safe = jnp.clip(witness.matching.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    matched_bits = jnp.left_shift(jnp.uint32(1), safe.astype(jnp.uint32))
    above_minimum = witness.promise_loads[safe] > witness.promise_minimums[safe]
    releasable = (
        witness.card_valid
        & (witness.matching >= 0)
        & (~witness.promised | above_minimum)
    )
    reach = _alternating_reach(
        witness.domains,
        witness.card_valid,
        witness.promised,
        witness.promise_capacities,
        witness.promise_minimums,
        witness.matching,
        witness.promise_loads,
        card_bits,
    )
    free_cards = _terminating_card_bits(
        witness.domains,
        witness.card_valid,
        witness.capacities,
        witness.promised,
        witness.promise_capacities,
        witness.loads,
        witness.promise_loads,
        card_bits,
    )
    reaches_free = jnp.bitwise_or.reduce(
        jnp.where(
            witness.card_valid & ((reach & free_cards) != 0), card_bits, jnp.uint32(0)
        )
    )
    # A hypothetical new promise cannot fulfill an existing Prompt obligation.
    zero_minimum_mask = jnp.bitwise_or.reduce(
        jnp.where(witness.promise_minimums == 0, IDENTITY_BITS, jnp.uint32(0))
    )
    return _SupportGraph(
        reach, reaches_free, releasable, card_bits, matched_bits, zero_minimum_mask
    )


def _project_card_support(
    witness: _SupportWitness,
    graph: _SupportGraph,
    project_duplicate_trash: bool,
    card: jax.Array,
) -> tuple[jax.Array, jax.Array | None]:
    """Project one card through the existing shared residual relation.

    Args:
        witness: Current exact matching and its physical/useful constraints.
        graph: Already-prepared residual closure and packed support masks.
        project_duplicate_trash: Whether to also query a hypothetical useful copy.
        card: Fixed card index being projected.

    Returns:
        Ordinary and optional duplicate masks for the selected card.
    """

    incoming = witness.promised[card][None]
    if project_duplicate_trash:
        incoming = jnp.concatenate((incoming, jnp.ones_like(incoming)), axis=0)
    candidates = _card_support(
        card,
        incoming,
        witness.domains,
        witness.card_valid,
        witness.capacities,
        witness.promised,
        witness.promise_capacities,
        witness.promise_minimums,
        witness.matching,
        witness.loads,
        witness.promise_loads,
        graph.reach,
        graph.reaches_free,
        graph.releasable,
        graph.card_bits,
    )
    ordinary = candidates[0] | (witness.domains[card] & graph.matched_bits[card])
    publish = witness.feasible & witness.card_valid[card]
    masks = jnp.where(publish, ordinary, jnp.uint32(0))
    duplicates = None
    if project_duplicate_trash:
        # An additional useful copy cannot retain its matched identity when
        # that identity's useful-copy capacity is already full.
        useful = candidates[1] & graph.zero_minimum_mask
        duplicate = ordinary & ~useful
        duplicates = jnp.where(
            publish & ~witness.promised[card], duplicate, jnp.uint32(0)
        )
    return masks, duplicates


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
    """Project exact support and optional duplicate Trash from one closure.

    Args:
        domains: Packed candidate identities for every card.
        card_valid: Which cards are present in the matching frame.
        capacities: Remaining physical copies by identity.
        promised: Which cards consume useful-copy capacity.
        promise_capacities: Maximum useful copies by identity.
        promise_minimums: Required useful copies by identity.
        matching: Identity currently assigned to each card.
        loads: Physical identity loads of the matching.
        promise_loads: Useful-copy identity loads of the matching.
        feasible: Whether the matching satisfies all constraints.
        project_duplicate_trash: Whether to derive duplicate masks as well.

    Returns:
        Exact ordinary identity support and optional duplicate masks per card.
    """

    card_count = domains.shape[0]
    if card_count == 0:
        return domains, domains if project_duplicate_trash else None
    witness = _SupportWitness(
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
    graph = _support_graph(witness)
    support = partial(_project_card_support, witness, graph, project_duplicate_trash)
    return jax.vmap(support)(jnp.arange(card_count, dtype=jnp.int32))
