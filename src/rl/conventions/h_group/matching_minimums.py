# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Translate required useful copies into reversed card-assignment problems."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import grounding_support
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import matching_paths


def _slot_domains(
    problem: matching_paths.MatchingProblem,
) -> tuple[jax.Array, ...]:
    """List cards that can supply each required useful copy.

    Repeat identity IDs according to their required minimum counts. For each
    required copy, find present promised cards that allow its identity and pack
    those eligible card indices into a mask.

    Args:
        problem: One MatchingProblem with N <= 25 cards and nonnegative
            useful-copy minimum counts.

    Returns:
        A tuple (identities, valid, domains), each [N]. Each valid slot demands
        one useful copy of its identity; its uint32 domain encodes eligible
        original card indices, not physical identities. Unused slots have zero
        domains.
    """
    # Reserve enough eligible positions to satisfy required useful copies.
    card_count = problem.domains.shape[0]
    slots = jnp.arange(card_count, dtype=jnp.int8)
    cumulative = jnp.cumsum(problem.promise_minimums, dtype=jnp.int8)

    slot_identities = jnp.sum(
        slots[:, None] >= cumulative[None, :], axis=1, dtype=jnp.int8
    )
    slot_valid = slots < jnp.sum(problem.promise_minimums)
    card_bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32)
    )

    identities = jnp.clip(slot_identities, 0, hsm_types.NUM_IDENTITIES - 1)
    identity_bits = jnp.left_shift(
        jnp.uint32(1), identities.astype(jnp.uint32)
    )
    eligible = (
        problem.card_valid[None, :]
        & grounding_support.useful_copy_charge(
            problem.promised[None, :], identities[:, None],
            problem.publicly_useful_bits,
        )
        & ((problem.domains[None, :] & identity_bits[:, None]) != 0)
    )
    slot_domains = mask_reductions.union(
        jnp.where(eligible, card_bits[None, :], jnp.uint32(0)), axis=1
    )
    return slot_identities, slot_valid, jnp.where(slot_valid, slot_domains, 0)


def demand_problem(problem):
    """Make each required useful copy choose one distinct eligible card.

    Args:
        problem: One MatchingProblem with 1 <= N <= 25 card positions.

    Returns:
        Reversed MatchingProblem and demanded physical identities shaped [N].
        Reversed identities denote original card positions with unit capacity.
        Physical capacity counts keep the original problem's dtype.
    """
    # Reversing the edges reserves useful copies before ordinary cards compete.
    identities, valid, domains = _slot_domains(problem)
    card_count = problem.domains.shape[0]
    capacities = jnp.zeros(
        (hsm_types.NUM_IDENTITIES,), dtype=problem.capacities.dtype
    )
    capacities = capacities.at[:card_count].set(1)
    demand = matching_paths.MatchingProblem(
        domains, valid, capacities,
        jnp.zeros((card_count,), dtype=jnp.bool_),
        jnp.ones((hsm_types.NUM_IDENTITIES,), dtype=jnp.int8),
        jnp.zeros((hsm_types.NUM_IDENTITIES,), dtype=jnp.int8),
        hsm_types.FULL_IDENTITY_MASK,
    )
    return demand, identities


def restore_matching(problem, identities, matching, feasible):
    """Invert required-copy assignments into the original card coordinates.

    Args:
        problem: Original MatchingProblem with 1 <= N <= 25 card positions.
        identities: Physical identity requested by each reversed demand slot.
        matching: Original card positions assigned to demand slots, or -1.
        feasible: Scalar indicating that all reversed demands were assigned.

    Returns:
        Original matching [N], physical and useful loads [25], and feasibility.
        Invalid bounds fail even when the reversed assignment itself succeeds.
    """
    # Unit reverse capacities make the accepted slot-to-card map one-to-one.
    card_count = problem.domains.shape[0]
    cards = jnp.clip(matching.astype(jnp.int32), 0, card_count - 1)
    identities = jnp.clip(
        identities.astype(jnp.int32), 0, hsm_types.NUM_IDENTITIES - 1
    )
    valid = jnp.arange(card_count) < jnp.sum(problem.promise_minimums)
    use = feasible & valid
    by_card = use[:, None] & (
        cards[:, None] == jnp.arange(card_count)[None, :]
    )
    restored = jnp.max(
        jnp.where(by_card, identities[:, None].astype(jnp.int8), jnp.int8(-1)),
        axis=0, initial=jnp.int8(-1),
    )
    by_identity = identities[:, None] == jnp.arange(hsm_types.NUM_IDENTITIES)
    loads = jnp.sum(by_identity & use[:, None], axis=0, dtype=jnp.int8)
    valid_bounds = (problem.promise_minimums <= problem.promise_capacities) & (
        problem.promise_minimums <= problem.capacities
    )
    return restored, loads, loads, feasible & jnp.all(valid_bounds)
