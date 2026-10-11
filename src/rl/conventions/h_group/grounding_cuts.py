# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Solve independent physical and useful-copy constraints with exact subset cuts.

Each occupied-card subset must have enough physical and useful copies. Tight
cuts also determine which individual identities can occur in complete answers.
"""

import functools

from jax import lax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions


def _physical_subset_unions(domains, valid):
    """Prepare every occupied-slot subset without expanding identity coordinates.

    Args:
        domains: Packed independent physical domains shaped [N], with N <= 10.
        valid: Occupied-card flags shaped [N].

    Returns:
        Subset ordinals, packed domain unions, and occupied subset sizes.
    """
    # Padding contributes neither a domain nor a demand to any subset.
    subsets = jnp.arange(1 << domains.shape[0], dtype=jnp.uint32)
    card_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(domains.size, dtype=jnp.uint32)
    )
    occupied = mask_reductions.union(jnp.where(valid, card_bits, 0))

    def include(card, unions):
        """Add one card to the subsets containing its occupied position.

        Args:
            card: Slot index in the fixed, at-most-ten-card loop.
            unions: Packed domain union for every slot subset.

        Returns:
            Subset unions including this card wherever it is present.
        """
        # Each pass updates one packed word per subset, never an identity table.
        inside = valid[card] & ((subsets & card_bits[card]) != 0)
        return unions | jnp.where(inside, domains[card], jnp.uint32(0))

    unions = jnp.zeros_like(subsets)
    if domains.size:
        unions = lax.fori_loop(0, domains.size, include, unions)
    sizes = lax.population_count(subsets & occupied).astype(jnp.int32)
    return subsets, unions, sizes


def _physical_subset_capacities(unions, capacities, card_count):
    """Count available copies in packed subset neighborhoods.

    Args:
        unions: Packed identity union for each subset.
        capacities: Nonnegative physical-copy ceilings shaped [25].
        card_count: Static frame width, at most ten cards.

    Returns:
        Capacity totals per subset using at most four packed binary planes.
    """
    # More copies than frame positions cannot constrain an assignment. Binary
    # planes also preserve callers with capacities above the standard deck's three.
    counts = jnp.clip(capacities, 0, card_count).astype(jnp.uint32)
    weights = jnp.left_shift(
        jnp.uint32(1), jnp.arange(max(card_count, 1).bit_length(), dtype=jnp.uint32)
    )
    planes = mask_reductions.union(jnp.where(
        (counts[None, :] & weights[:, None]) != 0,
        hsm_types.IDENTITY_BITS[None, :], jnp.uint32(0),
    ), axis=1)
    copies = lax.population_count(unions[:, None] & planes[None, :])
    return jnp.sum(copies * weights[None, :], axis=1).astype(jnp.int32)


def _tight_cut_forbidden(weak, strong, capacities, upper, minimums, slacks):
    """Pack the weak and strong edges forbidden by each tight subset cut.

    Args:
        weak: Weak identity neighborhoods on subset coordinates.
        strong: Strong identity neighborhoods on the same coordinates.
        capacities: Physical capacities bounded by the frame width, [25].
        upper: Useful upper capacities bounded by the frame width, [25].
        minimums: Valid useful lower capacities, [25].
        slacks: Upper and lower circulation-cut slacks on subset coordinates.

    Returns:
        Packed weak and strong forbidden identities for every subset.
    """
    # The four local gateway choices collapse to these identity predicates.
    predicates = jnp.stack((
        capacities <= upper, capacities == minimums, minimums == 0,
        jnp.minimum(capacities, upper) == 0,
    ))
    fits_useful, all_reserved, no_minimum, unavailable = mask_reductions.union(
        jnp.where(predicates, hsm_types.IDENTITY_BITS, jnp.uint32(0)), axis=1
    )
    unseen = ~(weak | strong)
    weak_forbidden = weak | (strong & fits_useful) | (unseen & all_reserved)
    strong_forbidden = strong | (weak & no_minimum) | (unseen & unavailable)

    # Lower tight cuts forbid every weak edge, and strong edges whose gateway
    # is already present or has no lower demand to discharge.
    upper_slack, lower_slack = slacks
    weak_forbidden = jnp.where(upper_slack == 0, weak_forbidden, jnp.uint32(0))
    weak_forbidden |= jnp.where(lower_slack == 0, hsm_types.FULL_IDENTITY_MASK, 0)
    strong_forbidden = jnp.where(upper_slack == 0, strong_forbidden, jnp.uint32(0))
    strong_forbidden |= jnp.where(lower_slack == 0, strong | no_minimum, 0)
    return weak_forbidden, strong_forbidden


def _independent_tight_cuts(
    domains, valid, capacities, promised, upper, minimums, live, *, feasibility_only=False,
):
    """Prepare the two complete circulation-cut families for one frame.

    Args:
        domains: Independent physical identity masks [N], with N <= 10.
        valid: Occupied positions [N].
        capacities: Physical ceilings [25].
        promised: Strong-evidence flags [N].
        upper: Useful ceilings [25].
        minimums: Useful floors [25].
        live: Packed publicly useful identities.
        feasibility_only: Whether to stop before preparing per-card exclusions.

    Returns:
        Feasibility alone, or subsets, strong domains, forbidden banks and feasibility.
    """
    # Reject contradictions before clipping redundant large capacities. A floor
    # above the total frame width can never be supplied by its occupied cards.
    width = domains.size
    valid_bounds = jnp.all(
        (capacities >= 0) & (upper >= 0) & (minimums >= 0)
        & (minimums <= capacities) & (minimums <= upper) & (minimums <= width)
    )
    capacities, upper, minimums = (
        jnp.clip(value, 0, width).astype(jnp.int32)
        for value in (capacities, upper, minimums)
    )
    strong_domains = jnp.where(promised, domains & live, jnp.uint32(0))
    subsets, weak, sizes = _physical_subset_unions(domains & ~strong_domains, valid)
    _, strong, _ = _physical_subset_unions(strong_domains, valid)
    count = functools.partial(_physical_subset_capacities, card_count=width)
    upper_slack = (
        count(weak, capacities) + count(strong & ~weak, jnp.minimum(capacities, upper))
        - count(weak & ~strong, minimums) - sizes
    )
    lower_slack = (
        jnp.sum(valid, dtype=jnp.int32) - sizes - jnp.sum(minimums)
        + count(strong, minimums)
    )
    feasible = valid_bounds & jnp.all(upper_slack >= 0) & jnp.all(lower_slack >= 0)
    if feasibility_only:
        return feasible
    forbidden = _tight_cut_forbidden(
        weak, strong, capacities, upper, minimums, (upper_slack, lower_slack)
    )
    return subsets, strong_domains, *forbidden, feasible


def independent_identity_support(
    domains, valid, capacities, promised, promise_capacities, promise_minimums,
    publicly_useful_bits, *, project_duplicate_trash=False, feasibility_only=False,
    target_positions=None,
):
    """Project exact independent physical and useful support without traversal.

    Args:
        domains: Packed card domains [N], with N <= 10.
        valid: Occupied flags [N].
        capacities: Physical-copy ceilings [25].
        promised: Strong-evidence flags [N].
        promise_capacities: Useful-copy ceilings [25].
        promise_minimums: Useful-copy floors [25].
        publicly_useful_bits: Packed live identities; dead copies charge no use.
        project_duplicate_trash: Whether to return duplication, requiring
            zero-or-one useful ceilings.
        feasibility_only: Whether to return only the complete cut feasibility.
        target_positions: Optional requested card positions [Q], in caller order.
            None requests all cards; missing and out-of-range positions return zero.

    Returns:
        Supported masks, feasibility, and optional duplicate masks on the requested
        positions, or all N cards when no target list is supplied.
        Infeasible and absent cards have zero support. All loops have at most
        ten card positions and every subset table has at most 1,024 entries.
        A feasibility-only request returns that Boolean without card masks.

    Raises:
        ValueError: The independent frame has more than ten slots.
    """
    # Physical-only frames are the same cut calculation with no strong edges.
    if domains.size > 10:
        raise ValueError(
            "Independent subset grounding supports at most ten frame slots."
        )
    domains = jnp.where(valid, domains, jnp.uint32(0))
    cuts = _independent_tight_cuts(
        domains, valid, capacities, promised, promise_capacities, promise_minimums,
        publicly_useful_bits, feasibility_only=feasibility_only,
    )
    if feasibility_only:
        return cuts
    subsets, strong, weak_block, strong_block, feasible = cuts
    targets = (jnp.arange(domains.size, dtype=jnp.int32) if target_positions is None
               else jnp.asarray(target_positions, jnp.int32))
    promotion = mask_reductions.union(jnp.where(
        (promise_capacities > 0) & (promise_minimums == 0),
        hsm_types.IDENTITY_BITS, jnp.uint32(0),
    ))

    def project(position, result):
        """Project one card from the shared tight cuts, including promotion.

        Args:
            position: Output position in the caller's requested-card list.
            result: Ordinary and duplicate masks already completed.

        Returns:
            The two mask arrays including this position's exact support.
        """
        # Only cuts outside this card can block its required identity edge.
        card, present = position, True
        if target_positions is not None:
            card = targets[position]
            present = (card >= 0) & (card < domains.size)
            card = jnp.clip(card, 0, domains.size - 1)
        outside = (subsets & (jnp.uint32(1) << card.astype(jnp.uint32))) == 0
        weak_forbidden = mask_reductions.union(jnp.where(outside, weak_block, 0))
        strong_forbidden = mask_reductions.union(jnp.where(outside, strong_block, 0))
        ordinary = (domains[card] & ~strong[card] & ~weak_forbidden) | (
            strong[card] & ~strong_forbidden
        )
        useful = domains[card] & (
            (publicly_useful_bits & promotion & ~strong_forbidden)
            | (~publicly_useful_bits & ~weak_forbidden)
        )
        supported, duplicates = result
        supported = supported.at[position].set(jnp.where(feasible & present, ordinary, 0))
        duplicates = duplicates.at[position].set(jnp.where(
            feasible & present & ~promised[card], ordinary & ~useful, jnp.uint32(0)
        ))
        return supported, duplicates

    empty = jnp.zeros(targets.shape, jnp.uint32)
    supported, duplicates = (empty, empty)
    if domains.size and targets.size:
        supported, duplicates = lax.fori_loop(0, targets.size, project, (empty, empty))
    return supported, feasible, duplicates if project_duplicate_trash else None


