"""Fixed-bound deterministic paths for exact capacitated matching."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from .grounding_support import (
    _alternating_card_edges,
    _replacement_allowed,
    _terminal_identities,
)
from .types import FULL_IDENTITY_MASK, NUM_IDENTITIES


class MatchingProblem(NamedTuple):
    """Shared card domains and physical and useful-copy capacity bounds."""

    domains: jax.Array
    card_valid: jax.Array
    capacities: jax.Array
    promised: jax.Array
    promise_capacities: jax.Array
    promise_minimums: jax.Array


def _first_set_bit(mask: jax.Array) -> jax.Array:
    """Return the lowest set bit's index, or zero for an empty packed mask.

    Args:
        mask: Unsigned 32-bit masks with arbitrary leading batch dimensions.

    Returns:
        Signed indices matching a Boolean least-index argmax, including zero
        when no bit is set.
    """

    lowest = mask & (jnp.uint32(0) - mask)
    index = jnp.int32(31) - lax.clz(lowest).astype(jnp.int32)
    return jnp.maximum(index, jnp.int32(0))


def _search_tables(
    problem: MatchingProblem,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    card_bits: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Precompute invariant typed neighbors and free identities for one search.

    Args:
        problem: Card domains and physical and useful-copy capacity bounds.
        matching: Original card assignments, with -1 for unmatched cards.
        loads: Physical identity loads of the original witness.
        promise_loads: Useful-copy identity loads of the original witness.
        card_bits: One packed bit for each frame card.

    Returns:
        Packed outgoing card neighbors and free identity masks for each card.
    """

    neighbors = _alternating_card_edges(
        problem.domains,
        problem.promised,
        problem.promise_capacities,
        problem.promise_minimums,
        matching,
        promise_loads,
        card_bits,
    )
    # Search filters displaced cards; residual closure filters incoming cards.
    valid_cards = jnp.bitwise_or.reduce(
        jnp.where(problem.card_valid, card_bits, jnp.uint32(0))
    )
    free_by_type = _terminal_identities(
        FULL_IDENTITY_MASK,
        jnp.asarray([False, True])[:, None],
        problem.capacities,
        loads,
        problem.promise_capacities,
        promise_loads,
    )
    free = problem.domains & free_by_type[problem.promised.astype(jnp.int32)]
    return neighbors & valid_cards, free


def _expand_frontier(
    neighbors: jax.Array,
    free_identities: jax.Array,
    card_bits: jax.Array,
    active: jax.Array,
    depth: jax.Array,
    state: tuple[jax.Array, ...],
) -> tuple[jax.Array, ...]:
    """Advance one fixed breadth-first layer using invariant search tables.

    Args:
        neighbors: Packed outgoing card neighbors for each card.
        free_identities: Free identity masks for each card's promise type.
        card_bits: One packed bit for each frame card.
        active: Whether this frame requires an augmentation.
        depth: Fixed breadth-first layer index.
        state: Current frontier, visited cards, endpoint, layers, and success.

    Returns:
        Updated frontier, visited cards, endpoint, layers, and success.
    """

    frontier, seen_cards, endpoint, end_depth, path, found = state
    exploring = active & ~found & (frontier != 0)
    path = path.at[depth].set(jnp.where(exploring, frontier, 0))
    in_frontier = (frontier & card_bits) != 0
    free = jnp.bitwise_or.reduce(
        jnp.where(in_frontier, free_identities, jnp.uint32(0))
    )
    found_now = exploring & (free != 0)
    free_index = _first_set_bit(free)
    next_cards = jnp.bitwise_or.reduce(
        jnp.where(in_frontier, neighbors, jnp.uint32(0))
    ) & ~seen_cards
    return (
        jnp.where(exploring & ~found_now, next_cards, jnp.uint32(0)),
        seen_cards | jnp.where(exploring, next_cards, jnp.uint32(0)),
        jnp.where(found_now, free_index, endpoint),
        jnp.where(found_now, depth, end_depth),
        path,
        found | found_now,
    )


def _find_augmenting_path(
    problem: MatchingProblem,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    root: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Find one deterministic promise-aware augmenting path.

    Args:
        problem: Packed card domains and physical and useful-copy bounds.
        matching: Current card assignments, with -1 for unmatched cards.
        loads: Physical identity loads of the original witness.
        promise_loads: Useful-copy identity loads of the original witness.
        root: Unmatched card at which the search starts.
        active: Whether this frame requires an augmentation.

    Returns:
        Endpoint identity, endpoint depth, packed layers, and search success.
    """
    card_count = problem.domains.shape[0]
    card_bits = jnp.left_shift(jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32))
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

    neighbors, free = _search_tables(
        problem, matching, loads, promise_loads, card_bits
    )
    expand = partial(_expand_frontier, neighbors, free, card_bits, active)

    _, _, endpoint, end_depth, layers, found = lax.fori_loop(
        0, card_count, expand, initial
    )
    return endpoint, end_depth, layers, found


def _path_card(
    problem: MatchingProblem,
    loads: jax.Array,
    promise_loads: jax.Array,
    card_bits: jax.Array,
    layers: jax.Array,
    end_depth: jax.Array,
    step: jax.Array,
    identity: jax.Array,
    displaced_promised: jax.Array,
) -> jax.Array:
    """Select the first card preserving the original path's typed edge rules.

    Args:
        problem: Packed card domains and physical and useful-copy bounds.
        loads: Physical identity loads of the original witness.
        promise_loads: Useful-copy identity loads of the original witness.
        card_bits: One packed bit for each frame card.
        layers: Packed card membership for each breadth-first layer.
        end_depth: Depth of the first discovered free endpoint.
        step: Fixed backward traversal index.
        identity: Identity currently being assigned while traversing backward.
        displaced_promised: Promise type of the card displaced in the previous step.

    Returns:
        The first eligible card in the selected backward layer.
    """

    depth = jnp.maximum(end_depth - step, 0)
    safe_identity = jnp.clip(identity, 0, NUM_IDENTITIES - 1)
    identity_bit = jnp.left_shift(jnp.uint32(1), safe_identity.astype(jnp.uint32))
    terminal = (loads[safe_identity] < problem.capacities[safe_identity]) & (
        promise_loads[safe_identity] + problem.promised.astype(jnp.int8)
        <= problem.promise_capacities[safe_identity]
    )
    replacement = _replacement_allowed(
        safe_identity,
        problem.promised,
        displaced_promised,
        problem.promise_capacities,
        problem.promise_minimums,
        promise_loads,
    )
    typed = jnp.where(step == 0, terminal, replacement)
    candidates = layers[depth] & jnp.bitwise_or.reduce(
        jnp.where(
            problem.card_valid & typed & ((problem.domains & identity_bit) != 0),
            card_bits,
            jnp.uint32(0),
        )
    )
    card = _first_set_bit(candidates)
    return card


def _flip_path(
    problem: MatchingProblem,
    loads: jax.Array,
    promise_loads: jax.Array,
    card_bits: jax.Array,
    end_depth: jax.Array,
    layers: jax.Array,
    found: jax.Array,
    step: jax.Array,
    state: tuple[jax.Array, ...],
) -> tuple[jax.Array, ...]:
    """Apply one fixed backward path step with the original no-op mask.

    Args:
        problem: Packed card domains and physical and useful-copy bounds.
        loads: Physical identity loads of the original witness.
        promise_loads: Useful-copy identity loads of the original witness.
        card_bits: One packed bit for each frame card.
        end_depth: Depth of the first discovered free endpoint.
        layers: Packed card membership for each breadth-first layer.
        found: Whether the search found an augmenting path.
        step: Fixed backward traversal index.
        state: Current assignments, displaced identity, and displaced type.

    Returns:
        Updated assignments, displaced identity, and displaced promise type.
    """

    current_matching, identity, displaced_promised = state
    use_step = found & (step <= end_depth)
    card = _path_card(
        problem,
        loads,
        promise_loads,
        card_bits,
        layers,
        end_depth,
        step,
        identity,
        displaced_promised,
    )
    previous = current_matching[card].astype(jnp.int32)
    selected = use_step & (jnp.arange(current_matching.shape[0]) == card)
    current_matching = jnp.where(selected, identity.astype(jnp.int8), current_matching)
    return (
        current_matching,
        jnp.where(use_step, previous, identity),
        jnp.where(use_step, problem.promised[card], displaced_promised),
    )


def _matching_load_deltas(
    before: jax.Array, after: jax.Array, promised: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Reduce signed assignment changes without replacing the original counters.

    Args:
        before: Card assignments before the path, negative when unmatched.
        after: Card assignments after the path, negative when unmatched.
        promised: Fixed useful-copy type of each card.

    Returns:
        Physical and useful-copy load deltas by identity. Clipping follows the
        original per-step counters even for out-of-range positive assignments.
    """

    identities = jnp.arange(NUM_IDENTITIES)[None, :]
    old = jnp.clip(before.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    new = jnp.clip(after.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    old_membership = (before[:, None] >= 0) & (old[:, None] == identities)
    new_membership = (after[:, None] >= 0) & (new[:, None] == identities)
    delta = new_membership.astype(jnp.int8) - old_membership.astype(jnp.int8)
    physical = jnp.sum(delta, axis=0, dtype=jnp.int8)
    useful = jnp.sum(delta * promised[:, None], axis=0, dtype=jnp.int8)
    return physical, useful


def _apply_augmenting_path(
    problem: MatchingProblem,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    path: tuple[jax.Array, ...],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Flip a typed path, then apply its signed load changes in parallel.

    Args:
        problem: Packed card domains and physical and useful-copy bounds.
        matching: Current card assignments, with -1 for unmatched cards.
        loads: Physical identity loads of the original witness.
        promise_loads: Useful-copy identity loads of the original witness.
        path: Endpoint identity, depth, packed layers, and success flag.

    Returns:
        Updated assignments, physical loads, and useful-copy loads.
    """

    endpoint, end_depth, layers, found = path
    card_count = problem.domains.shape[0]
    card_bits = jnp.left_shift(jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32))

    flip = partial(
        _flip_path, problem, loads, promise_loads, card_bits, end_depth, layers, found
    )

    updated, _, _ = lax.fori_loop(
        0,
        card_count,
        flip,
        (matching, endpoint, jnp.asarray(False)),
    )
    physical_delta, useful_delta = _matching_load_deltas(
        matching, updated, problem.promised
    )
    return updated, loads + physical_delta, promise_loads + useful_delta


def _augment_matching(
    problem: MatchingProblem,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    root: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Apply one deterministic augmenting path using unchanged fixed loop bounds.

    Args:
        problem: Packed card domains and physical and useful-copy bounds.
        matching: Current card assignments, with -1 for unmatched cards.
        loads: Physical identity loads of the original witness.
        promise_loads: Useful-copy identity loads of the original witness.
        root: Unmatched card at which the search starts.
        active: Whether this frame requires an augmentation.

    Returns:
        Updated assignments and loads, followed by augmentation success.
    """

    path = _find_augmenting_path(problem, matching, loads, promise_loads, root, active)
    matching, loads, promise_loads = _apply_augmenting_path(
        problem, matching, loads, promise_loads, path
    )
    return matching, loads, promise_loads, path[-1]
