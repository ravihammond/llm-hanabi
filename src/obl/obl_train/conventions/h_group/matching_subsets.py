# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find exact small-frame support from tight card-subset capacity bounds.

For identity j, let Pj/Oj be its allowed promised/ordinary card positions and
c/u/l its physical maximum, useful maximum, and useful minimum. Every subset S
must satisfy |S| <= F(S) and D(S) <= |S|. F sums each identity's contribution:
zero for neither neighborhood, min(c,u) for promised only, c-l for ordinary
only, and c for both. D sums l where Pj is contained in S.

These are all Hoffman cuts of the card-to-useful-to-physical assignment network:
after choosing the card subset, minimizing the two identity-node cut choices
leaves exactly these two bounds. Integer flow therefore makes them sufficient
as well as necessary, including positive useful-copy minimums.

Forcing one allowed edge can violate only a tight bound. An upper-tight subset
excludes edges of outside cards whose identity contribution would not increase.
A lower-tight subset requires its promised cards to choose positive-minimum
identities whose entire promised neighborhood lies inside. Promoting an ordinary
card only relaxes lower bounds, so its useful support needs upper cuts alone.
Visit eight subsets at a time and accumulate packed masks for every card; never
materialize a subset-by-card-by-identity bank or modify the supplied witness.
"""

from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import mask_reductions


MAX_SUBSET_CARDS = 10
_SUBSET_TILE_SIZE = 8


class _SubsetProblem(NamedTuple):
    """Keep shared identity neighborhoods, bit coordinates, and copy bounds."""

    useful_neighbors: jax.Array
    ordinary_neighbors: jax.Array
    valid_cards: jax.Array
    card_bits: jax.Array
    identity_bits: jax.Array
    promised: jax.Array
    capacities: jax.Array
    maximums: jax.Array
    minimums: jax.Array


class _SubsetCarry(NamedTuple):
    """Keep the next tile, complete feasibility, and supported card masks."""

    tile: jax.Array
    feasible: jax.Array
    supported: jax.Array
    promoted: jax.Array | None


def _prepare_problem(
    domains: jax.Array, valid: jax.Array, capacities: jax.Array,
    promised: jax.Array, maximums: jax.Array, minimums: jax.Array,
) -> _SubsetProblem:
    """Pack identity neighborhoods before visiting any card subset.

    Args:
        domains: Allowed identity masks [N].
        valid: Present-card flags [N].
        capacities: Physical upper bounds [25].
        promised: Useful-card flags [N].
        maximums: Useful upper bounds [25].
        minimums: Useful lower bounds [25].

    Returns:
        Shared neighborhoods, bit coordinates, and signed arithmetic bounds.
    """
    # Every subset uses the same valid card positions and identity limits.
    cards = jnp.left_shift(
        jnp.uint32(1), jnp.arange(domains.size, dtype=jnp.uint32)
    )
    identities = jnp.left_shift(
        jnp.uint32(1), jnp.arange(hsm_types.NUM_IDENTITIES, dtype=jnp.uint32)
    )
    allowed = valid[:, None] & ((domains[:, None] & identities[None]) != 0)
    useful = mask_reductions.union(
        jnp.where(allowed & promised[:, None], cards[:, None], 0), axis=0
    )
    ordinary = mask_reductions.union(
        jnp.where(allowed & ~promised[:, None], cards[:, None], 0), axis=0
    )
    present = mask_reductions.union(jnp.where(valid, cards, 0))
    return _SubsetProblem(
        useful, ordinary, present, cards, identities, promised,
        capacities.astype(jnp.int32), maximums.astype(jnp.int32),
        minimums.astype(jnp.int32),
    )


def _tile_constraints(
    problem: _SubsetProblem, subsets: jax.Array,
) -> tuple[jax.Array, ...]:
    """Reduce subset bounds and identities that cannot increase a tight bound.

    Args:
        problem: Immutable neighborhoods and bounds for one frame.
        subsets: Consecutive uint32 subset masks [_SUBSET_TILE_SIZE].

    Returns:
        Upper/lower sums and useful, ordinary, and lower forbidden masks.
    """
    # Each identity contributes according to the two neighborhoods touched.
    useful = (subsets[:, None] & problem.useful_neighbors[None]) != 0
    ordinary = (subsets[:, None] & problem.ordinary_neighbors[None]) != 0
    capacity = problem.capacities
    maximum, minimum = problem.maximums, problem.minimums
    upper = jnp.where(
        ordinary, jnp.where(useful, capacity, capacity - minimum),
        jnp.where(useful, jnp.minimum(capacity, maximum), 0),
    )
    contained = (problem.useful_neighbors[None] & ~subsets[:, None]) == 0
    lower = jnp.where(contained, minimum, 0)
    useful_increase = jnp.where(
        useful, 0, jnp.where(ordinary, minimum, jnp.minimum(capacity, maximum))
    )
    ordinary_increase = jnp.where(
        ordinary, 0,
        jnp.where(useful, jnp.maximum(capacity - maximum, 0), capacity - minimum),
    )
    forbidden_useful = mask_reductions.union(
        jnp.where(useful_increase == 0, problem.identity_bits, 0), axis=1
    )
    forbidden_ordinary = mask_reductions.union(
        jnp.where(ordinary_increase == 0, problem.identity_bits, 0), axis=1
    )
    forbidden_lower = mask_reductions.union(
        jnp.where(~contained | (minimum == 0), problem.identity_bits, 0), axis=1
    )
    return (
        jnp.sum(upper, axis=1), jnp.sum(lower, axis=1),
        forbidden_useful, forbidden_ordinary, forbidden_lower,
    )


def _visit_subsets(
    problem: _SubsetProblem, subset_count: int, carry: _SubsetCarry,
) -> _SubsetCarry:
    """Prune every card's unsupported edges from one tile of tight cuts.

    Args:
        problem: Shared assignment constraints.
        subset_count: Total 2**N before filtering absent-card subsets.
        carry: Prior support masks and current tile cursor.

    Returns:
        Next cursor and intersected ordinary/promoted support masks.
    """
    # A violated cut rejects the frame; tight cuts remove individual edges.
    subsets = carry.tile.astype(jnp.uint32) * _SUBSET_TILE_SIZE + jnp.arange(
        _SUBSET_TILE_SIZE, dtype=jnp.uint32
    )
    selected = (subsets < subset_count) & ((subsets & ~problem.valid_cards) == 0)
    size = lax.population_count(subsets).astype(jnp.int32)
    upper, lower, forbid_useful, forbid_ordinary, forbid_lower = (
        _tile_constraints(problem, subsets)
    )
    feasible = carry.feasible & jnp.all(
        ~selected | ((upper >= size) & (lower <= size))
    )
    upper_tight = selected & (upper == size)
    lower_tight = selected & (lower == size)
    inside = (subsets[:, None] & problem.card_bits[None]) != 0
    upper_forbid = jnp.where(
        problem.promised[None], forbid_useful[:, None], forbid_ordinary[:, None]
    )
    upper_forbid = jnp.where(upper_tight[:, None] & ~inside, upper_forbid, 0)
    lower_forbid = jnp.where(
        lower_tight[:, None] & inside & problem.promised[None],
        forbid_lower[:, None], 0,
    )
    forbidden = mask_reductions.union(upper_forbid | lower_forbid, axis=0)
    promoted = carry.promoted
    if promoted is not None:
        promotion_forbid = jnp.where(
            upper_tight[:, None] & ~inside, forbid_useful[:, None], 0
        )
        promoted &= ~mask_reductions.union(promotion_forbid, axis=0)
    return _SubsetCarry(
        carry.tile + 1, feasible, carry.supported & ~forbidden, promoted
    )


def project_support(
    domains: jax.Array, card_valid: jax.Array, capacities: jax.Array,
    promised: jax.Array, maximums: jax.Array, minimums: jax.Array,
    feasible: jax.Array, *, project_duplicate_trash: bool = False,
) -> tuple[jax.Array, jax.Array | None]:
    """Find small-frame support while carrying only packed card masks.

    Args:
        domains: Allowed packed identities [N], with 1 <= N <= MAX_SUBSET_CARDS.
        card_valid: Present flags [N].
        capacities: Physical maxima [25].
        promised: Useful flags [N].
        maximums: Useful maxima [25].
        minimums: Useful minima [25].
        feasible: Original complete-witness feasibility scalar.
        project_duplicate_trash: Whether to retain the existing duplicate
            contract, which excludes positive-minimum useful candidates.

    Returns:
        Supported identity masks and optional duplicate masks, both [N].
        Invalid bounds, failed cuts, or false input feasibility clear all masks.
    """
    # Invalid bounds cannot enter the cut's useful-copy reserve arithmetic.
    problem = _prepare_problem(
        domains, card_valid, capacities, promised, maximums, minimums
    )
    bounds = (
        (problem.capacities >= 0) & (problem.maximums >= 0)
        & (problem.minimums >= 0)
        & (problem.minimums <= problem.capacities)
        & (problem.minimums <= problem.maximums)
    )
    supported = jnp.where(
        card_valid, domains & hsm_types.FULL_IDENTITY_MASK, jnp.uint32(0)
    )
    promoted = (
        jnp.where(~promised, supported, jnp.uint32(0))
        if project_duplicate_trash else None
    )
    initial = _SubsetCarry(
        jnp.int32(0), feasible & jnp.all(bounds), supported, promoted
    )
    subset_count = 1 << domains.shape[0]
    tile_count = (subset_count + _SUBSET_TILE_SIZE - 1) // _SUBSET_TILE_SIZE
    result = lax.while_loop(
        lambda carry: (carry.tile < tile_count) & carry.feasible,
        lambda carry: _visit_subsets(problem, subset_count, carry), initial,
    )
    supported = jnp.where(result.feasible, result.supported, jnp.uint32(0))
    duplicates = None
    if project_duplicate_trash:
        zero_minimum = mask_reductions.union(
            jnp.where(minimums == 0, problem.identity_bits, 0)
        )
        useful = result.promoted & zero_minimum
        duplicates = jnp.where(
            card_valid & ~promised, supported & ~useful, jnp.uint32(0)
        )
    return supported, duplicates
