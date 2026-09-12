"""Exact bit-packed grounding for Candidate Identity Masks."""

from __future__ import annotations

import math
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from .grounding_support import _supported_identity_masks
from .matching_paths import MatchingProblem, _augment_matching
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
    duplicate_identity_masks: jax.Array | None = None


def public_copy_capacities(
    fireworks: jax.Array,
    discards: jax.Array,
) -> jax.Array:
    """Return copies not publicly played or discarded."""

    played = fireworks[..., IDENTITY_COLORS] > IDENTITY_RANKS
    remaining = IDENTITY_COPY_COUNTS - discards - played.astype(jnp.int8)
    return jnp.maximum(remaining, 0)


def _project_matching(
    problem: MatchingProblem,
    initial: tuple[jax.Array, ...],
    *,
    project_duplicate_trash: bool,
) -> GroundedDomains:
    """Project one completed witness through the shared exact residual support.

    Args:
        problem: Packed card domains and physical and useful-copy bounds.
        initial: Seeded assignments, physical loads, useful loads, and feasibility.
        project_duplicate_trash: Whether to derive useful-copy support from the same residual graph.

    Returns:
        Exact supported identities, feasibility, and the completed witness.
    """

    matching, loads, promise_loads, feasible = initial
    feasible &= jnp.all(promise_loads >= problem.promise_minimums)
    supported, duplicates = _supported_identity_masks(
        *problem,
        matching,
        loads,
        promise_loads,
        feasible,
        project_duplicate_trash=project_duplicate_trash,
    )
    matching = jnp.where(feasible & problem.card_valid, matching, jnp.int8(-1))
    return GroundedDomains(supported, feasible, matching, duplicates)


def _positive_domains(problem: MatchingProblem) -> MatchingProblem:
    """Remove identities with no remaining physical copies from present cards.

    Args:
        problem: Packed card domains and physical and useful-copy bounds.

    Returns:
        The same constraints with physically exhausted identities removed.
    """

    positive = jnp.bitwise_or.reduce(
        jnp.where(problem.capacities > 0, IDENTITY_BITS, jnp.uint32(0))
    )
    domains = jnp.where(problem.card_valid, problem.domains & positive, jnp.uint32(0))
    return problem._replace(domains=domains)


def _complete_matching(
    problem: MatchingProblem,
    initial: tuple[jax.Array, ...],
    *,
    project_duplicate_trash: bool = False,
) -> GroundedDomains:
    """Complete and project a matching from a lower-feasible seed.

    Args:
        problem: Packed card domains and physical and useful-copy bounds.
        initial: Seeded assignments, physical loads, useful loads, and feasibility.
        project_duplicate_trash: Whether to derive useful-copy support from the same residual graph.

    Returns:
        Exact support and a witness after all fixed assignment steps.
    """

    card_count = problem.domains.shape[0]
    if card_count == 0:
        return GroundedDomains(
            problem.domains,
            initial[-1],
            jnp.zeros((0,), jnp.int8),
            problem.domains if project_duplicate_trash else None,
        )
    problem = _positive_domains(problem)

    def assign(card: jax.Array, state: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        """Assign one present unmatched card in the original fixed card order."""
        current, loads, promise_loads, feasible = state
        needed = problem.card_valid[card] & (current[card] < 0)
        current, loads, promise_loads, found = _augment_matching(
            problem, current, loads, promise_loads, card, feasible & needed
        )
        return current, loads, promise_loads, feasible & (~needed | found)

    assigned = lax.fori_loop(0, card_count, assign, initial)
    return _project_matching(
        problem, assigned, project_duplicate_trash=project_duplicate_trash
    )


def _minimum_slot_domains(problem: MatchingProblem) -> tuple[jax.Array, ...]:
    """Build the exact reversed matching problem for demanded promise slots.

    Args:
        problem: Packed card domains and physical and useful-copy bounds.

    Returns:
        Slot identities, slot validity, and reversed candidate masks.
    """

    card_count = problem.domains.shape[0]
    slots = jnp.arange(card_count, dtype=jnp.int8)
    cumulative = jnp.cumsum(problem.promise_minimums, dtype=jnp.int8)

    slot_identities = jnp.sum(
        slots[:, None] >= cumulative[None, :], axis=1, dtype=jnp.int8
    )
    slot_valid = slots < jnp.sum(problem.promise_minimums)
    card_bits = jnp.left_shift(jnp.uint32(1), jnp.arange(card_count, dtype=jnp.uint32))

    identities = jnp.clip(slot_identities, 0, NUM_IDENTITIES - 1)
    identity_bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    eligible = (
        problem.card_valid[None, :]
        & problem.promised[None, :]
        & ((problem.domains[None, :] & identity_bits[:, None]) != 0)
    )
    slot_domains = jnp.bitwise_or.reduce(
        jnp.where(eligible, card_bits[None, :], jnp.uint32(0)), axis=1
    )
    return slot_identities, slot_valid, jnp.where(slot_valid, slot_domains, 0)


def _minimum_seed(problem: MatchingProblem) -> tuple[jax.Array, ...]:
    """Match required promise slots to distinct promised cards.

    Args:
        problem: Packed card domains and physical and useful-copy bounds.

    Returns:
        Seeded assignments, physical and useful loads, and seed feasibility.
    """

    card_count = problem.domains.shape[0]
    slot_identities, slot_valid, slot_domains = _minimum_slot_domains(problem)
    reverse_capacities = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)
    reverse_capacities = reverse_capacities.at[:card_count].set(1)
    empty_matching = jnp.full((card_count,), -1, dtype=jnp.int8)
    zero_loads = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)
    demand_problem = MatchingProblem(
        slot_domains,
        slot_valid,
        reverse_capacities,
        jnp.zeros((card_count,), dtype=jnp.bool_),
        jnp.ones((NUM_IDENTITIES,), dtype=jnp.int8),
        jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8),
    )
    demand = _complete_matching(
        demand_problem, (empty_matching, zero_loads, zero_loads, jnp.asarray(True))
    )
    cards = jnp.clip(demand.matching.astype(jnp.int32), 0, card_count - 1)
    identities = jnp.clip(slot_identities.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    use = demand.feasible & slot_valid
    # Unit capacities in the reversed problem give each used slot a distinct
    # card. Invert that one-to-one assignment without sequential scatters.
    by_card = use[:, None] & (cards[:, None] == jnp.arange(card_count)[None, :])
    matching = jnp.max(
        jnp.where(by_card, identities[:, None].astype(jnp.int8), jnp.int8(-1)),
        axis=0,
        initial=jnp.int8(-1),
    )
    by_identity = identities[:, None] == jnp.arange(NUM_IDENTITIES)[None, :]
    loads = jnp.sum(by_identity & use[:, None], axis=0, dtype=jnp.int8)
    promise_loads = loads
    valid_bounds = (problem.promise_minimums <= problem.promise_capacities) & (
        problem.promise_minimums <= problem.capacities
    )
    return matching, loads, promise_loads, demand.feasible & jnp.all(valid_bounds)


def _empty_matching(card_count: int) -> tuple[jax.Array, ...]:
    """Create an empty feasible witness with physical and promise loads."""

    zero_loads = jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8)
    return (
        jnp.full((card_count,), -1, dtype=jnp.int8),
        zero_loads,
        zero_loads,
        jnp.asarray(True),
    )


def _ground_frame(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    promised: jax.Array,
    promise_capacities: jax.Array,
    promise_minimums: jax.Array,
    *,
    seed_minimums: bool,
    project_duplicate_trash: bool = False,
) -> GroundedDomains:
    """Ground one jointly constrained hidden-card frame.

    Args:
        domains: Packed candidate identities for each card.
        card_valid: Which cards are present in the matching frame.
        capacities: Remaining physical copies by identity.
        promised: Which cards consume useful-copy capacity.
        promise_capacities: Maximum useful copies by identity.
        promise_minimums: Required useful copies by identity.
        seed_minimums: Whether the fixed lower-bound seeding stage is required.
        project_duplicate_trash: Whether to derive useful-copy support from the same residual graph.

    Returns:
        Exact supported identities and one feasible matching when it exists.
    """

    problem = MatchingProblem(
        domains, card_valid, capacities, promised, promise_capacities, promise_minimums
    )
    card_count = domains.shape[0]
    if card_count == 0:
        return GroundedDomains(
            domains,
            jnp.asarray(True),
            jnp.zeros((0,), jnp.int8),
            domains if project_duplicate_trash else None,
        )
    initial = _minimum_seed(problem) if seed_minimums else _empty_matching(card_count)
    return _complete_matching(
        problem, initial, project_duplicate_trash=project_duplicate_trash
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
    """Retain the same greedy witness with parallel typed prefix counts.

    Args:
        domains: Packed allowed identities for every frame card.
        card_valid: Present frame cards.
        capacities: Maximum physical copies by identity.
        promised: Which cards consume useful-copy capacity.
        promise_capacities: Maximum useful copies by identity.
        base_feasible: Whether the previous witness can supply retained edges.
        base_matching: Previous identity assignment for each card.
        initial: Seeded matching, physical loads, and promised loads.

    Returns:
        The same matching and loads as scanning candidates in card order.
    """

    matching, loads, promise_loads = initial
    identity = jnp.clip(base_matching.astype(jnp.int32), 0, NUM_IDENTITIES - 1)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity.astype(jnp.uint32))
    candidate = (
        base_feasible
        & card_valid
        & (base_matching >= 0)
        & (base_matching < NUM_IDENTITIES)
        & ((domains & identity_bits) != 0)
        & (matching < 0)
    )
    slots = jnp.arange(domains.shape[0])
    prefix = (identity[:, None] == identity[None, :]) & (
        slots[None, :] <= slots[:, None]
    )
    promise_rank = jnp.sum(prefix & (candidate & promised)[None, :], axis=1)
    promise_budget = (
        promise_capacities[identity].astype(jnp.int32) - promise_loads[identity]
    )
    # An invalid promise seed also rejects unpromised candidates in the old
    # greedy scan; retain that behavior before evaluating physical capacity.
    eligible = (
        candidate
        & (promise_budget >= 0)
        & (~promised | (promise_rank <= promise_budget))
    )
    physical_rank = jnp.sum(prefix & eligible[None, :], axis=1)
    keep = eligible & (
        physical_rank <= capacities[identity].astype(jnp.int32) - loads[identity]
    )
    membership = identity[:, None] == jnp.arange(NUM_IDENTITIES)[None, :]
    loads += jnp.sum(membership & keep[:, None], axis=0, dtype=jnp.int8)
    promise_loads += jnp.sum(
        membership & (keep & promised)[:, None], axis=0, dtype=jnp.int8
    )
    return jnp.where(keep, base_matching, matching), loads, promise_loads


def _repair_unmatched(
    problem: MatchingProblem,
    initial: tuple[jax.Array, ...],
    max_repairs: int,
) -> tuple[jax.Array, ...]:
    """Repair unmatched cards using the original fixed augmentation budget.

    Args:
        problem: Packed card domains and physical and useful-copy bounds.
        initial: Seeded assignments, physical loads, useful loads, and feasibility.
        max_repairs: Fixed maximum number of attempted augmentations.

    Returns:
        Assignments, loads, and feasibility after the fixed repair budget.
    """

    def repair(_, state):
        """Try the first unmatched card, preserving inactive-row no-op masks."""
        current, loads, promise_loads, feasible = state
        unmatched = problem.card_valid & (current < 0)
        present = jnp.any(unmatched)
        root = jnp.argmax(unmatched).astype(jnp.int32)
        current, loads, promise_loads, found = _augment_matching(
            problem, current, loads, promise_loads, root, feasible & present
        )
        return current, loads, promise_loads, feasible & (~present | found)

    result = lax.fori_loop(0, max_repairs, repair, initial)
    feasible = result[-1] & ~jnp.any(problem.card_valid & (result[0] < 0))
    return (*result[:3], feasible)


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
    *,
    project_duplicate_trash: bool = False,
) -> GroundedDomains:
    """Repair one matching after candidate edges have been deleted.

    Args:
        domains: Packed candidate identities for each card.
        card_valid: Which cards are present in the matching frame.
        capacities: Remaining physical copies by identity.
        promised: Which cards consume useful-copy capacity.
        promise_capacities: Maximum useful copies by identity.
        promise_minimums: Required useful copies by identity.
        base_feasible: Whether the previous witness is feasible.
        base_matching: Previous assignments available for retention.
        max_repairs: Fixed maximum number of attempted augmentations.
        seed_minimums: Whether the fixed lower-bound seeding stage is required.
        project_duplicate_trash: Whether to derive useful-copy support from the same residual graph.

    Returns:
        Exact supported identities and the repaired witness when feasible.
    """

    card_count = domains.shape[0]
    if card_count == 0:
        return GroundedDomains(
            domains,
            base_feasible,
            jnp.zeros((0,), jnp.int8),
            domains if project_duplicate_trash else None,
        )
    problem = _positive_domains(
        MatchingProblem(
            domains,
            card_valid,
            capacities,
            promised,
            promise_capacities,
            promise_minimums,
        )
    )
    seed = _minimum_seed(problem) if seed_minimums else _empty_matching(card_count)
    retained = _retain_matching(
        problem.domains,
        card_valid,
        capacities,
        promised,
        promise_capacities,
        base_feasible,
        base_matching,
        seed[:3],
    )
    initial = (*retained, base_feasible & seed[-1])
    repaired = _repair_unmatched(problem, initial, max_repairs)
    return _project_matching(
        problem, repaired, project_duplicate_trash=project_duplicate_trash
    )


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

    promised_array = jnp.asarray(
        False if promised is None else promised, dtype=jnp.bool_
    )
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
        duplicate_identity_masks=(
            None
            if result.duplicate_identity_masks is None
            else result.duplicate_identity_masks.reshape((*leading_shape, card_count))
        ),
    )


def ground_domains(
    domains: jax.Array,
    card_valid: jax.Array,
    capacities: jax.Array,
    *,
    promised: jax.Array | bool | None = None,
    promise_capacities: jax.Array | None = None,
    promise_minimums: jax.Array | None = None,
    project_duplicate_trash: bool = False,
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
    frame = partial(
        _ground_frame,
        seed_minimums=seed_minimums,
        project_duplicate_trash=project_duplicate_trash,
    )
    result = jax.vmap(frame)(*arrays)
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
    project_duplicate_trash: bool = False,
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
        project_duplicate_trash=project_duplicate_trash,
    )
    result = jax.vmap(repair)(
        *arrays,
        flat_feasible,
        flat_matching,
    )
    return _reshape_result(result, leading, card_count)
