# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check grounded support against independent complete-card assignments."""

import functools
import itertools
import random
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import copy_grounding


class _Problem(NamedTuple):
    """Describe a small-card, three-identity assignment case."""

    domains: tuple[int, ...]
    valid: tuple[bool, ...]
    promised: tuple[bool, ...]
    capacities: tuple[int, ...]
    maximums: tuple[int, ...]
    minimums: tuple[int, ...]


def _enumerated_support(
    problem: _Problem, promised: tuple[bool, ...],
) -> tuple[bool, tuple[int, ...]]:
    """Enumerate allowed assignments and directly count physical/useful copies.

    Args:
        problem: Small case with three identities and four card positions.
        promised: Original useful flags or one ordinary card promoted to useful.

    Returns:
        Feasibility and every identity observed in a complete valid assignment.
    """
    # This oracle counts concrete assignments without using graph or subset cuts.
    choices = [
        tuple(identity for identity in range(3) if mask & (1 << identity))
        if valid else (-1,)
        for mask, valid in zip(problem.domains, problem.valid)
    ]
    feasible, supported = False, [0] * 4
    for assignment in itertools.product(*choices):
        physical, useful = [0] * 3, [0] * 3
        for card, identity in enumerate(assignment):
            if identity >= 0:
                physical[identity] += 1
                useful[identity] += int(promised[card])
        if not all(
            physical[identity] <= problem.capacities[identity]
            and problem.minimums[identity] <= useful[identity]
            <= problem.maximums[identity]
            for identity in range(3)
        ):
            continue
        feasible = True
        for card, identity in enumerate(assignment):
            if identity >= 0:
                supported[card] |= 1 << identity
    return feasible, tuple(supported)


def _expected_support(problem: _Problem) -> tuple[tuple[int, ...], ...]:
    """Derive ordinary and existing-contract duplicate masks by enumeration.

    Args:
        problem: Small exact assignment case.

    Returns:
        Ordinary support and duplicate masks, each with four card positions.
    """
    # Positive minima retain the existing duplicate projection's exclusion rule.
    feasible, supported = _enumerated_support(problem, problem.promised)
    duplicates = [0] * 4
    zero_minimum = sum(
        1 << identity for identity, minimum in enumerate(problem.minimums)
        if minimum == 0
    )
    if feasible:
        for card, (valid, promised) in enumerate(
            zip(problem.valid, problem.promised)
        ):
            if valid and not promised:
                flags = list(problem.promised)
                flags[card] = True
                _, useful = _enumerated_support(problem, tuple(flags))
                duplicates[card] = supported[card] & ~(
                    useful[card] & zero_minimum
                )
    return supported, tuple(duplicates)


def _random_problem(generator: random.Random, binary: bool) -> _Problem:
    """Mix witness-backed cases with potentially contradictory lower bounds.

    Args:
        generator: Reproducible source of small domains and capacities.
        binary: Whether useful maxima must be zero or one for duplicates.

    Returns:
        A four-card assignment problem with absent and useful positions.
    """
    # Half the draws retain a known witness so feasible support stays exercised.
    witness = tuple(generator.randrange(3) for _ in range(4))
    valid = tuple(generator.random() < .8 for _ in range(4))
    promised = tuple(generator.choice((False, True)) for _ in range(4))
    retain_witness = generator.choice((False, True))
    domains = tuple(
        generator.randrange(8) | ((1 << identity) if retain_witness else 0)
        for identity in witness
    )
    physical = tuple(
        sum(live and identity == current for live, identity in zip(valid, witness))
        for current in range(3)
    )
    useful = tuple(
        sum(live and flag and identity == current
            for live, flag, identity in zip(valid, promised, witness))
        for current in range(3)
    )
    capacities = tuple(
        count + generator.randrange(2) if retain_witness else generator.randrange(4)
        for count in physical
    )
    maximums = tuple(
        generator.randrange(2) if binary else count + generator.randrange(2)
        for count in useful
    )
    minimums = tuple(
        generator.randrange(count + 1) if retain_witness else generator.randrange(3)
        for count in useful
    )
    return _Problem(domains, valid, promised, capacities, maximums, minimums)


def _problems(binary: bool) -> list[_Problem]:
    """Include cross-type lower bounds, zero-minimum semantics, and random ties.

    Args:
        binary: Whether useful maxima must respect the duplicate contract.

    Returns:
        Same-shaped curated and reproducible random oracle cases.
    """
    # The first case is infeasible only when ordinary capacity reserves minima.
    cases = [
        _Problem((3, 1, 0, 0), (True, True, False, False),
                 (True, False, False, False), (1, 1, 0), (1, 1, 0), (1, 0, 0)),
        _Problem((3, 3, 0, 0), (True, True, False, False),
                 (True, False, False, False), (2, 2, 0), (1, 1, 0), (1, 0, 0)),
        _Problem((1, 1, 2, 0), (True, True, True, False),
                 (True, False, False, False), (2, 1, 0), (1, 1, 0), (1, 0, 0)),
    ]
    generator = random.Random(7401)
    cases.extend(_random_problem(generator, binary) for _ in range(61))
    return cases


def _project_cases(
    cases: list[_Problem], duplicates: bool, feasible: jax.Array,
) -> tuple[jax.Array, jax.Array | None]:
    """Run all small cases through the public complete matching repair.

    Args:
        cases: Card cases with three explicit identity bounds.
        duplicates: Static optional duplicate projection flag.
        feasible: Input complete-witness feasibility flags aligned with cases.

    Returns:
        Batched support and optional duplicate masks.
    """
    # Pad only identity counts; absent card slots remain part of the test cases.
    columns = tuple(zip(*cases))
    arrays = [jnp.asarray(values) for values in columns]
    arrays[0] = arrays[0].astype(jnp.uint32)
    for index in (3, 4, 5):
        arrays[index] = jnp.pad(arrays[index], ((0, 0), (0, 22))).astype(jnp.int8)
    domains, valid, promised, capacities, maximums, minimums = arrays
    project = jax.jit(functools.partial(
        copy_grounding.repair_grounding,
        max_repairs=domains.shape[-1], project_duplicate_trash=duplicates,
    ))
    result = project(
        domains, valid, capacities, feasible,
        jnp.full(domains.shape, -1, dtype=jnp.int8),
        promised=promised, promise_capacities=maximums,
        promise_minimums=minimums,
    )
    return result.identity_masks, result.duplicate_identity_masks


@pytest.mark.jax
@pytest.mark.parametrize("duplicates", (False, True), ids=("ordinary", "duplicates"))
def test_grounded_support_matches_complete_assignments(duplicates: bool) -> None:
    """Compare every edge with complete assignments, including useful promotion.

    Args:
        duplicates: Whether to verify the existing binary-useful duplicate rule.
    """
    # Infeasible constraints are checked even when the incoming witness flag is true.
    cases = _problems(duplicates)
    expected = [_expected_support(problem) for problem in cases]
    supported, duplicate_masks = _project_cases(
        cases, duplicates, jnp.ones(len(cases), dtype=jnp.bool_)
    )
    np.testing.assert_array_equal(supported, [values[0] for values in expected])
    if duplicates:
        np.testing.assert_array_equal(
            duplicate_masks, [values[1] for values in expected]
        )


@pytest.mark.jax
def test_failed_witness_cannot_publish_grounded_support() -> None:
    """Keep failed earlier matching work from publishing any otherwise valid edge."""
    # Exact feasibility must not override the caller's bounded-repair gate.
    cases = _problems(True)
    supported, duplicates = _project_cases(
        cases, True, jnp.zeros(len(cases), dtype=jnp.bool_)
    )
    np.testing.assert_array_equal(supported, np.zeros((len(cases), 4), dtype=np.uint32))
    np.testing.assert_array_equal(
        duplicates, np.zeros((len(cases), 4), dtype=np.uint32)
    )


def _place_cards(values, positions, fill=0):
    """Place four original card values into a padded eight-slot frame.

    Args:
        values: Original values in four-card order.
        positions: Distinct destination slots for those values.
        fill: Value assigned to every absent destination slot.

    Returns:
        Eight values retaining the original card order at the requested slots.
    """
    # Moving card coordinates must not change any physical or useful-copy rule.
    padded = [fill] * 8
    for position, value in zip(positions, values):
        padded[position] = value
    return tuple(padded)


@pytest.mark.jax
def test_padded_frames_preserve_complete_assignment_support() -> None:
    """Check sparse eight-slot frames against independent four-card assignments."""
    # Include empty frames with and without impossible useful-copy minimums;
    # The latter must still fail even when every card position is absent.
    cases = _problems(True) + [
        _Problem((0,) * 4, (False,) * 4, (False,) * 4,
                 (1, 1, 1), (1, 1, 1), minimums)
        for minimums in ((0, 0, 0), (1, 0, 0))
    ]
    expanded, expected = [], []
    for positions in ((0, 1, 2, 3), (0, 2, 5, 7), (4, 5, 6, 7)):
        for problem in cases:
            expanded.append(_Problem(
                _place_cards(problem.domains, positions),
                _place_cards(problem.valid, positions, False),
                _place_cards(problem.promised, positions, False),
                problem.capacities, problem.maximums, problem.minimums,
            ))
            expected.append(tuple(
                _place_cards(masks, positions)
                for masks in _expected_support(problem)
            ))

    # Mixed occupancy patterns exercise independent rows of the shared repair.
    supported, duplicates = _project_cases(
        expanded, True, jnp.ones(len(expanded), dtype=jnp.bool_)
    )
    np.testing.assert_array_equal(supported, [values[0] for values in expected])
    np.testing.assert_array_equal(duplicates, [values[1] for values in expected])
