"""Exact fixed-shape grounding for Candidate Identity Masks."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from jax import lax

from .types import (
    IDENTITY_BITS,
    IDENTITY_COLORS,
    IDENTITY_COPY_COUNTS,
    IDENTITY_INDEX,
    IDENTITY_RANKS,
    NUM_IDENTITIES,
)

_MATCH_BATCH_SIZE = 128


@struct.dataclass
class GroundedDomains:
    """Exact marginal support of one capacitated assignment relation."""

    identity_masks: jax.Array
    feasible: jax.Array


def public_copy_capacities(
    fireworks: jax.Array,
    discards: jax.Array,
) -> jax.Array:
    """Return copies not publicly played or discarded."""

    played = fireworks[..., IDENTITY_COLORS] > IDENTITY_RANKS
    remaining = IDENTITY_COPY_COUNTS - discards - played.astype(jnp.int8)
    return jnp.maximum(remaining, 0)


def _identity_edges(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
) -> jax.Array:
    """Return each valid card's available identity edges."""

    return (
        card_valid[:, None]
        & (capacities[None, :] > 0)
        & ((domains[:, None] & IDENTITY_BITS[None, :]) != 0)
    )


def _augment_matching(
    compatible: jax.Array,
    match_card_identity: jax.Array,
    occupancy: jax.Array,
    capacities: jax.Array,
    start_card: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Find and apply one bounded capacitated augmenting path."""

    card_count = compatible.shape[0]
    card_axis = jnp.arange(card_count, dtype=jnp.int32)
    frontier = card_axis == start_card
    seen_cards = frontier
    seen_identities = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.bool_)
    parent_identity = jnp.full((card_count,), -1, dtype=jnp.int32)
    identity_from_card = jnp.full((NUM_IDENTITIES,), -1, dtype=jnp.int32)
    found_identity = jnp.asarray(-1, dtype=jnp.int32)

    def expand(state):
        depth, current, seen_card, seen_identity, parent, source, found = state
        edges = current[:, None] & compatible & ~seen_identity[None, :]
        new_identities = jnp.any(edges, axis=0)
        source = jnp.where(new_identities, jnp.argmax(edges, axis=0), source)
        available = new_identities & (occupancy < capacities)
        has_available = jnp.any(available)
        found = jnp.where((found < 0) & has_available, jnp.argmax(available), found)
        occupied = new_identities[:, None] & (
            IDENTITY_INDEX[:, None] == match_card_identity[None, :]
        )
        discovered = jnp.any(occupied, axis=0) & ~seen_card
        parent = jnp.where(discovered, jnp.argmax(occupied, axis=0), parent)
        return (
            depth + 1,
            discovered & ~has_available,
            seen_card | discovered,
            seen_identity | new_identities,
            parent,
            source,
            found,
        )

    def can_expand(state):
        depth, frontier_value, _, _, _, _, found = state
        return (depth < card_count) & (found < 0) & jnp.any(frontier_value)

    _, _, _, _, parent_identity, identity_from_card, found_identity = lax.while_loop(
        can_expand,
        expand,
        (
            jnp.int32(0),
            frontier,
            seen_cards,
            seen_identities,
            parent_identity,
            identity_from_card,
            found_identity,
        ),
    )

    def flip(state):
        depth, matching, identity = state
        safe_identity = jnp.maximum(identity, 0)
        card = identity_from_card[safe_identity]
        safe_card = jnp.maximum(card, 0)
        previous_identity = parent_identity[safe_card]
        return depth + 1, matching.at[safe_card].set(identity), previous_identity

    def can_flip(state):
        depth, _, identity = state
        return (depth < card_count) & (identity >= 0)

    _, matching, _ = lax.while_loop(
        can_flip, flip, (jnp.int32(0), match_card_identity, found_identity)
    )
    return matching, found_identity >= 0


def _complete_matching(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return one complete identity matching and its compatibility graph."""

    compatible = _identity_edges(domains, card_valid, capacities)
    matching = jnp.full((domains.shape[0],), -1, dtype=jnp.int32)
    occupancy = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)
    feasible = jnp.asarray(True, dtype=jnp.bool_)

    def match_card(card, state):
        def augment(value):
            next_matching, found = _augment_matching(
                compatible, value[0], value[1], capacities, card
            )
            next_occupancy = jnp.sum(
                next_matching[:, None] == IDENTITY_INDEX[None, :],
                axis=0,
                dtype=jnp.int8,
            )
            return next_matching, next_occupancy, value[2] & found

        return lax.cond(card_valid[card], augment, lambda value: value, state)

    matching, occupancy, feasible = lax.fori_loop(
        0, domains.shape[0], match_card, (matching, occupancy, feasible)
    )
    return matching, occupancy, feasible, compatible


def _supported_identities(
    compatible: jax.Array,
    matching: jax.Array,
    occupancy: jax.Array,
    capacities: jax.Array,
    feasible: jax.Array,
) -> jax.Array:
    """Return identity edges participating in a complete matching."""

    card_count = compatible.shape[0]
    safe_identity = jnp.maximum(matching, 0)
    transitions = compatible[:, safe_identity] & (matching[None, :] >= 0)
    reachable = transitions | jnp.eye(card_count, dtype=jnp.bool_)

    def close(pivot, current):
        return current | (current[:, pivot, None] & current[pivot, None, :])

    reachable = lax.fori_loop(0, card_count, close, reachable)
    available = occupancy < capacities
    free_option = jnp.any(compatible & available[None, :], axis=1)
    reaches_free = jnp.any(reachable & free_option[None, :], axis=1)
    owners = matching[None, :] == IDENTITY_INDEX[:, None]
    owner_proof = reaches_free[None, :] | reachable.T
    replaceable = jnp.any(owner_proof[:, None, :] & owners[None, :, :], axis=2)
    return (
        compatible
        & feasible
        & (available[None, :] | replaceable | (matching[:, None] == IDENTITY_INDEX))
    )


def _ground_one(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Ground one fixed-card assignment relation."""

    matching, occupancy, feasible, compatible = _complete_matching(
        domains, card_valid, capacities
    )
    supported = _supported_identities(
        compatible, matching, occupancy, capacities, feasible
    )
    masks = jnp.bitwise_or.reduce(
        jnp.where(supported, IDENTITY_BITS[None, :], jnp.uint32(0)),
        axis=1,
    )
    return jnp.where(card_valid & feasible, masks, jnp.uint32(0)), feasible


def _feasible_one(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
) -> jax.Array:
    """Test one fixed-card assignment relation."""

    return _complete_matching(domains, card_valid, capacities)[2]


def _homogeneous_grounding(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
) -> tuple[GroundedDomains, jax.Array]:
    """Solve frames whose valid cards all share one domain."""

    common = jnp.bitwise_or.reduce(
        jnp.where(card_valid, domains, jnp.uint32(0)), axis=-1
    )
    homogeneous = jnp.all(~card_valid | (domains == common[..., None]), axis=-1)
    members = (common[..., None] & IDENTITY_BITS) != 0
    supported = jnp.bitwise_or.reduce(
        jnp.where(members & (capacities > 0), IDENTITY_BITS, jnp.uint32(0)),
        axis=-1,
    )
    available = jnp.sum(
        jnp.where(members, capacities, jnp.int8(0)), axis=-1, dtype=jnp.int16
    )
    required = jnp.sum(card_valid, axis=-1, dtype=jnp.int16)
    feasible = available >= required
    masks = jnp.where(
        card_valid & feasible[..., None], supported[..., None], jnp.uint32(0)
    )
    return GroundedDomains(masks, feasible), homogeneous


def domains_feasible(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
) -> jax.Array:
    """Return whether every valid card has a complete assignment."""

    simple, homogeneous = _homogeneous_grounding(domains, card_valid, capacities)

    def solve_exact(_):
        card_count = domains.shape[-1]
        flat_domains = domains.reshape((-1, card_count))
        flat_valid = card_valid.reshape((-1, card_count))
        flat_capacities = capacities.reshape((-1, NUM_IDENTITIES))
        feasible = lax.map(
            lambda frame: _feasible_one(*frame),
            (flat_domains, flat_valid, flat_capacities),
            batch_size=_MATCH_BATCH_SIZE,
        )
        return feasible.reshape(domains.shape[:-1])

    return lax.cond(
        jnp.all(homogeneous), lambda _: simple.feasible, solve_exact, operand=None
    )


def ground_domains(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
) -> GroundedDomains:
    """Return identities occurring in at least one complete assignment."""

    simple, homogeneous = _homogeneous_grounding(domains, card_valid, capacities)

    def solve_exact(_):
        card_count = domains.shape[-1]
        flat_domains = domains.reshape((-1, card_count))
        flat_valid = card_valid.reshape((-1, card_count))
        flat_capacities = capacities.reshape((-1, NUM_IDENTITIES))
        masks, feasible = lax.map(
            lambda frame: _ground_one(*frame),
            (flat_domains, flat_valid, flat_capacities),
            batch_size=_MATCH_BATCH_SIZE,
        )
        return GroundedDomains(
            identity_masks=masks.reshape(domains.shape),
            feasible=feasible.reshape(domains.shape[:-1]),
        )

    return lax.cond(jnp.all(homogeneous), lambda _: simple, solve_exact, operand=None)
