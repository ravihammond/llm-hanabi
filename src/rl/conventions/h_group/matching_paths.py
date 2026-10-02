# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Rearrange card assignments to fit one more card.

Start with an unassigned card and search for an unused allowed identity in
augment_matching. Move already assigned cards along a chain when needed to make
space, checking physical and useful-copy limits at every replacement. Apply the
chosen changes and update both copy-count arrays.

Handle one set of N card positions, which must fit in a uint32 card mask, and 25
identity counts. Use bounded JAX loops and return new arrays. Keep the
input assignment and counts when a search is disabled.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

from rl.conventions.h_group import grounding_support
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions


class MatchingProblem(NamedTuple):
    """Store allowed card identities and physical and useful-copy limits.

    Store which cards are present, which identities they may have, and which
    cards must be useful. Separate per-identity counts limit all physical copies
    and set the minimum and maximum numbers of useful copies.

    Attributes:
        domains: Uint32 allowed identity masks shaped [N].
        card_valid: Boolean present-card flags shaped [N].
        capacities: Physical-copy upper counts shaped [25].
        promised: Useful-copy flags shaped [N].
        promise_capacities: Useful-copy upper counts shaped [25].
        promise_minimums: Useful-copy lower counts shaped [25].
        publicly_useful_bits: Scalar packed publicly live identities.
    """

    domains: jax.Array
    card_valid: jax.Array
    capacities: jax.Array
    promised: jax.Array
    promise_capacities: jax.Array
    promise_minimums: jax.Array
    publicly_useful_bits: jax.Array


def _search_tables(
    problem: MatchingProblem,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    card_bits: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Find allowed card replacements and unused identity choices.

    Build each card's list of replaceable assigned cards and remove absent
    destinations. Calculate free identities separately for ordinary and promised
    useful cards, then select the matching free-identity mask for each card.

    Args:
        problem: One MatchingProblem with N cards and 25 identities.
        matching: Original identity assignments shaped [N], -1 if unmatched.
        loads: Original assigned physical-copy counts shaped [25].
        promise_loads: Original assigned useful-copy counts shaped [25].
        card_bits: Uint32 single-card bits shaped [N], bit i denoting card i.

    Returns:
        A tuple (neighbors, free), each [N]. Neighbors packs displaced-card
        indices reachable from each incoming card; free packs physical
        identities that can accept that card's promise type. Absent destination
        cards are excluded.
    """
    neighbors = grounding_support.alternating_card_edges(
        problem.domains,
        problem.promised,
        problem.promise_capacities,
        problem.promise_minimums,
        matching,
        promise_loads,
        card_bits,
        problem.publicly_useful_bits,
    )
    # Search filters displaced cards; residual closure filters incoming cards.
    valid_cards = mask_reductions.union(
        jnp.where(problem.card_valid, card_bits, jnp.uint32(0))
    )
    free_by_type = grounding_support.terminal_identities(
        hsm_types.FULL_IDENTITY_MASK,
        jnp.asarray([False, True])[:, None],
        problem.capacities,
        loads,
        problem.promise_capacities,
        promise_loads,
        problem.publicly_useful_bits,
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
    """Visit one layer of cards in the assignment search.

    Save the current cards in the path table and look for an identity with free
    capacity. Choose the lowest such identity when found; otherwise add unseen
    replaceable cards to the next layer and keep track of visited cards.

    Args:
        neighbors: Packed outgoing card neighbors shaped [N].
        free_identities: Packed free identities for each card's promise type,
            [N].
        card_bits: Uint32 single-card bits shaped [N].
        active: Scalar flag requesting assignment attempt in this frame.
        depth: Scalar current breadth-first layer index, within [0, N).
        state: Tuple (frontier, seen, endpoint, end_depth, layers, found).
            Frontier and seen are scalar card masks; endpoint/depth are scalar
            indices; layers is [N] packed card masks; found is scalar Boolean.

    Returns:
        The updated six-element state tuple. The first free endpoint uses the
        lowest identity index; completed or inactive searches stop adding work.
    """

    # Save the current cards in the path table and look for an identity with free
    # capacity.
    frontier, seen_cards, endpoint, end_depth, path, found = state
    exploring = active & ~found & (frontier != 0)
    path = path.at[depth].set(jnp.where(exploring, frontier, 0))
    in_frontier = (frontier & card_bits) != 0
    free = mask_reductions.union(jnp.where(in_frontier, free_identities, jnp.uint32(0)))
    found_now = exploring & (free != 0)
    free_index = mask_reductions.first_set_bit(free)
    next_cards = (
        mask_reductions.union(jnp.where(in_frontier, neighbors, jnp.uint32(0)))
        & ~seen_cards
    )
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
    """Find a chain of assignments that makes room for an unmatched card.

    Start the search with the requested card and prepare its replacement and
    free-copy choices. Visit replacement layers in order until a free identity
    is found, saving the layers so the chosen changes can be applied backward.

    Args:
        problem: One MatchingProblem with at least one frame-card position.
        matching: Current assignments shaped [N], -1 if unmatched.
        loads: Assigned physical-copy counts shaped [25].
        promise_loads: Assigned useful-copy counts shaped [25].
        root: Scalar valid index of the unmatched card requesting assignment.
        active: Scalar flag enabling this search.

    Returns:
        A tuple (endpoint, depth, layers, found): scalar free identity and final
        search layer indices, [N] packed breadth-first layers, and scalar
        success. When no path is found, endpoint/depth are placeholders and must
        not be applied.
    """

    # Start the search with the requested card and prepare its replacement and free-copy
    # choices.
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

    neighbors, free = _search_tables(problem, matching, loads, promise_loads, card_bits)
    expand = functools.partial(_expand_frontier, neighbors, free, card_bits, active)

    def searching(carry):
        """Continue while an unvisited layer can still find an assignment.

        Args:
            carry: Current depth and the six-element search state.

        Returns:
            Whether another bounded search layer can change the result.
        """
        # Finished searches have no remaining path entries to record.
        depth, state = carry
        return (depth < card_count) & (state[0] != 0) & ~state[-1]

    def visit(carry):
        """Record the next layer before testing whether the search is done.

        Args:
            carry: Current depth and the six-element search state.

        Returns:
            Next depth and the updated search state.
        """
        # Keep the original breadth-first order and endpoint selection.
        depth, state = carry
        return depth + 1, expand(depth, state)

    _, result = lax.while_loop(searching, visit, (jnp.int32(0), initial))
    _, _, endpoint, end_depth, layers, found = result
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
    """Choose the first eligible card in the current backward search layer.

    Read the saved layer for this backward step and find cards that allow the
    identity being placed. Check free-copy limits at the endpoint or replacement
    limits at earlier steps, then choose the lowest eligible card index.

    Args:
        problem: One MatchingProblem with N card positions.
        loads: Original assigned physical-copy counts shaped [25].
        promise_loads: Original assigned useful-copy counts shaped [25].
        card_bits: Uint32 single-card bits shaped [N].
        layers: Packed breadth-first card membership shaped [N].
        end_depth: Scalar depth of the discovered free endpoint.
        step: Scalar backward iteration index; zero denotes the endpoint.
        identity: Scalar identity currently being assigned backward.
        displaced_promised: Scalar useful flag of the displaced successor.

    Returns:
        The scalar least eligible card index, or zero if the layer is empty.
        Callers must gate applying this placeholder with search success/depth.
    """

    # Read the saved layer for this backward step and find cards that allow the identity
    # being placed.
    depth = jnp.maximum(end_depth - step, 0)
    safe_identity = jnp.clip(identity, 0, hsm_types.NUM_IDENTITIES - 1)
    identity_bit = jnp.left_shift(jnp.uint32(1), safe_identity.astype(jnp.uint32))
    terminal = (loads[safe_identity] < problem.capacities[safe_identity]) & (
        promise_loads[safe_identity] + grounding_support.useful_copy_charge(
            problem.promised, safe_identity, problem.publicly_useful_bits
        ).astype(jnp.int8)
        <= problem.promise_capacities[safe_identity]
    )
    replacement = grounding_support.replacement_allowed(
        safe_identity,
        problem.promised,
        displaced_promised,
        problem.promise_capacities,
        problem.promise_minimums,
        promise_loads,
        problem.publicly_useful_bits,
    )
    typed = jnp.where(step == 0, terminal, replacement)
    candidates = layers[depth] & mask_reductions.union(
        jnp.where(
            problem.card_valid & typed & ((problem.domains & identity_bit) != 0),
            card_bits,
            jnp.uint32(0),
        )
    )
    card = mask_reductions.first_set_bit(candidates)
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
    """Apply one backward step of a successful assignment chain.

    Choose the card that will take the current identity and save its previous
    assignment. Write the new identity only for a valid step of a found path,
    then carry the displaced identity and useful flag to the next backward step.

    Args:
        problem: One MatchingProblem with N card positions.
        loads: Original assigned physical-copy counts shaped [25].
        promise_loads: Original assigned useful-copy counts shaped [25].
        card_bits: Uint32 single-card bits shaped [N].
        end_depth: Scalar depth of the free endpoint.
        layers: Packed breadth-first membership shaped [N].
        found: Scalar success flag for the path being applied.
        step: Scalar backward iteration index, with zero at the endpoint.
        state: Tuple (matching, identity, displaced_promised), containing [N]
            assignments, the scalar identity to place, and its displaced useful
            flag.

    Returns:
        The updated three-element tuple. Unsuccessful paths and steps beyond the
        endpoint depth leave every component unchanged.
    """

    # Choose the card that will take the current identity and save its previous
    # assignment.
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
    before: jax.Array, after: jax.Array, promised: jax.Array,
    publicly_useful_bits: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Count how physical and useful-copy loads change between assignments.

    Mark each old and new assigned identity and subtract the old membership from
    the new membership. Sum those changes once for all cards and once for cards
    marked promised to get the two per-identity load differences.

    Args:
        before: Assignments before the path shaped [N], negative if unmatched.
        after: Assignments after the path with the same shape.
        promised: Fixed strong-evidence flags shaped [N].
        publicly_useful_bits: Scalar packed publicly live identities.

    Returns:
        A tuple (physical_delta, useful_delta), each int8 [25]. Nonnegative
        out-of-range assignments are clipped to the identity range before
        counting.
    """

    # Mark each old and new assigned identity and subtract the old membership from the new
    # membership.
    identities = jnp.arange(hsm_types.NUM_IDENTITIES)[None, :]
    old = jnp.clip(before.astype(jnp.int32), 0, hsm_types.NUM_IDENTITIES - 1)
    new = jnp.clip(after.astype(jnp.int32), 0, hsm_types.NUM_IDENTITIES - 1)
    old_membership = (before[:, None] >= 0) & (old[:, None] == identities)
    new_membership = (after[:, None] >= 0) & (new[:, None] == identities)
    delta = new_membership.astype(jnp.int8) - old_membership.astype(jnp.int8)
    physical = jnp.sum(delta, axis=0, dtype=jnp.int8)
    charges = grounding_support.useful_copy_charge(
        promised[:, None], identities, publicly_useful_bits
    )
    useful = jnp.sum(delta * charges, axis=0, dtype=jnp.int8)
    return physical, useful


def _apply_augmenting_path(
    problem: MatchingProblem,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    path: tuple[jax.Array, ...],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Apply a found assignment chain and update its copy counts.

    Walk backward through the saved layers, moving each chosen identity to its
    new card. Compare the original and updated assignments, then add the
    physical and useful-copy count differences to the supplied loads.

    Args:
        problem: One MatchingProblem with N card positions.
        matching: Original assignments shaped [N], -1 if unmatched.
        loads: Original assigned physical-copy counts shaped [25].
        promise_loads: Original assigned useful-copy counts shaped [25].
        path: Tuple (endpoint, depth, layers, found) from _find_augmenting_path.

    Returns:
        A tuple (matching, physical_loads, useful_loads), shaped [N], [25],
        [25]. When found is false all supplied values are retained; inputs are
        not mutated.
    """

    # Walk backward through the saved layers, moving each chosen identity to its new card.
    endpoint, end_depth, layers, found = path
    card_count = problem.domains.shape[0]
    card_bits = jnp.left_shift(jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32))

    flip = functools.partial(
        _flip_path,
        problem,
        loads,
        promise_loads,
        card_bits,
        end_depth,
        layers,
        found,
    )

    # Only the discovered path changes assignments; the original tail is idle.
    steps = jnp.minimum(card_count, jnp.where(found, end_depth + 1, 0))
    updated, _, _ = lax.fori_loop(
        0,
        steps,
        flip,
        (matching, endpoint, jnp.asarray(False)),
    )
    physical_delta, useful_delta = _matching_load_deltas(
        matching, updated, problem.promised, problem.publicly_useful_bits
    )
    return updated, loads + physical_delta, promise_loads + useful_delta


def augment_matching(
    problem: MatchingProblem,
    matching: jax.Array,
    loads: jax.Array,
    promise_loads: jax.Array,
    root: jax.Array,
    active: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Try to fit one unassigned card by moving existing assignments.

    Start from an assignment that already meets the useful-copy minimums. Find
    a replacement chain that ends at an allowed free copy, then apply its
    changes and update both copy-count arrays. Return the new assignment and a
    success flag, keeping all input values when no path is found or work is
    disabled.

    Args:
        problem: One MatchingProblem with 1 <= N <= 32 card positions.
        matching: Current assignments shaped [N], -1 if unmatched.
        loads: Assigned physical-copy counts of matching shaped [25].
        promise_loads: Assigned useful-copy counts of matching shaped [25].
            The starting assignment must already meet problem.promise_minimums.
        root: Scalar valid index of the unmatched present card to assign.
        active: Scalar flag enabling assignment attempt; false requests no
            changes.

    Returns:
        A tuple (matching, physical_loads, useful_loads, found), shaped [N],
        [25], [25], and scalar. Failure or inactive work preserves the card
        assignment and loads and returns false. Successful paths preserve the
        useful-copy lower bounds and respect the upper bounds.
    """

    # Start from an assignment that already meets the useful-copy minimums.
    path = _find_augmenting_path(problem, matching, loads, promise_loads, root, active)
    matching, loads, promise_loads = _apply_augmenting_path(
        problem, matching, loads, promise_loads, path
    )
    return matching, loads, promise_loads, path[-1]
