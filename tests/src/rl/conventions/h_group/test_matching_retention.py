# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check retained and repaired witnesses through the public grounding interface."""

from __future__ import annotations

import itertools
import random
from typing import NamedTuple

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import copy_grounding


class _RepairCase(NamedTuple):
    """Describe a small public repair problem and its previous witness.

    Attributes:
        domains: Four packed card domains over identities zero through three.
        valid: Whether each card position is occupied.
        capacities: Physical upper capacities for those four identities.
        promised: Whether each card has strong useful-copy evidence.
        upper: Useful upper capacities for the four identities.
        minimums: Useful lower capacities for the four identities.
        live: Packed identities that still consume useful-copy capacity.
        previous: Previous identities, including missing or invalid entries.
        feasible: Whether the previous boundary was feasible.
    """

    domains: tuple[int, ...]
    valid: tuple[bool, ...]
    capacities: tuple[int, ...]
    promised: tuple[bool, ...]
    upper: tuple[int, ...]
    minimums: tuple[int, ...]
    live: int
    previous: tuple[int, ...]
    feasible: bool = True


def _random_case(seed: int) -> _RepairCase:
    """Generate a reproducible four-identity repair problem.

    Args:
        seed: Seed controlling domains, copy limits, and previous assignments.

    Returns:
        A complete public repair input, including possibly impossible bounds.
    """
    # Vary the old witness independently so repair cannot assume it remains valid.
    generator = random.Random(seed)
    return _RepairCase(
        tuple(generator.randrange(1, 16) for _ in range(4)),
        tuple(generator.choice((False, True)) for _ in range(4)),
        tuple(generator.randrange(6) for _ in range(4)),
        tuple(generator.choice((False, True)) for _ in range(4)),
        tuple(generator.randrange(4) for _ in range(4)),
        tuple(generator.choice((0, 0, 0, 1)) for _ in range(4)),
        generator.randrange(16),
        tuple(generator.choice((-1, 0, 1, 2, 3, 25)) for _ in range(4)),
        generator.choice((False, True, True, True)),
    )


def _assignment_is_valid(case: _RepairCase, assignment: tuple[int, ...]) -> bool:
    """Check copy counts directly for one complete assignment.

    Args:
        case: Domains and physical/useful copy bounds for four card positions.
        assignment: One identity per occupied card, with -1 for absent cards.

    Returns:
        Whether physical and identity-dependent useful counts meet every bound.
    """
    # Count actual assigned cards; an obsolete identity consumes no useful copy.
    physical = [0] * 4
    useful = [0] * 4
    for card, identity in enumerate(assignment):
        if not case.valid[card]:
            continue
        physical[identity] += 1
        useful[identity] += int(
            case.promised[card] and bool(case.live & (1 << identity))
        )

    return all(
        physical[identity] <= case.capacities[identity]
        and case.minimums[identity] <= useful[identity] <= case.upper[identity]
        for identity in range(4)
    )


def _complete_assignments(case: _RepairCase) -> list[tuple[int, ...]]:
    """Find exact solutions independently by enumerating a tiny test domain.

    Args:
        case: Four-card public repair inputs.

    Returns:
        Every complete satisfying assignment, or none for an impossible frame.
    """
    # The oracle uses direct assignment counts rather than the runtime cut algebra.
    choices = [
        tuple(identity for identity in range(4) if mask & (1 << identity))
        if occupied else (-1,)
        for mask, occupied in zip(case.domains, case.valid)
    ]
    return [
        assignment for assignment in itertools.product(*choices)
        if _assignment_is_valid(case, assignment)
    ]


def _repair_cases(cases: list[_RepairCase]) -> copy_grounding.GroundedDomains:
    """Repair a batch through the production interface with real copy bounds.

    Args:
        cases: Compatible four-card frames to repair in one compiled call.

    Returns:
        Public support, feasibility, and complete matching witnesses.
    """
    # Pad identity counts to the production universe without adding card choices.
    def counts(name: str) -> jnp.ndarray:
        """Expand four-identity capacities to the production's 25 identities.

        Args:
            name: Named copy-count field in each repair case.

        Returns:
            Batched int8 counts, with zero capacity for all other identities.
        """
        # Unused identities remain unavailable to every test frame.
        return jnp.asarray([getattr(case, name) + (0,) * 21 for case in cases], jnp.int8)

    previous = jnp.asarray([case.previous for case in cases], jnp.int32)
    result = copy_grounding.repair_grounding(
        jnp.asarray([case.domains for case in cases], jnp.uint32),
        jnp.asarray([case.valid for case in cases], jnp.bool_),
        counts("capacities"),
        jnp.asarray([case.feasible for case in cases], jnp.bool_),
        previous,
        promised=jnp.asarray([case.promised for case in cases], jnp.bool_),
        promise_capacities=counts("upper"),
        promise_minimums=counts("minimums"),
        publicly_useful_bits=jnp.asarray([case.live for case in cases], jnp.uint32),
    )
    assert previous.tolist() == [list(case.previous) for case in cases]
    return result


def _assert_public_results(cases: list[_RepairCase]) -> None:
    """Compare public support and witnesses with independent complete solutions.

    Args:
        cases: Four-card problems whose results must preserve repair contracts.
    """
    # Feasibility and every supported identity have an independent full witness.
    result = _repair_cases(cases)
    feasible = result.feasible.tolist()
    supports = result.identity_masks.tolist()
    matching = result.matching.tolist()
    for row, case in enumerate(cases):
        solutions = _complete_assignments(case)
        expected = case.feasible and bool(solutions)
        assert feasible[row] == expected, (row, case)
        if not expected:
            assert supports[row] == [0] * 4
            assert matching[row] == [-1] * 4
            continue

        # Rank complete worlds by the documented card-order preference: retain
        # that card's old identity when possible, then take the lowest identity.
        # This oracle selects among enumerated worlds without the solver's cuts.
        canonical = min(solutions, key=lambda assignment: tuple(
            (identity != previous, identity)
            for identity, previous in zip(assignment, case.previous)
        ))
        assert tuple(matching[row]) == canonical, (row, case, matching[row], canonical)
        masks = [0] * 4
        for assignment in solutions:
            for card, identity in enumerate(assignment):
                if identity >= 0:
                    masks[card] |= 1 << identity
        assert supports[row] == masks, (row, case)

        # A complete prior witness stays unchanged; absent slots carry no identity.
        previous = tuple(
            identity if occupied else -1
            for identity, occupied in zip(case.previous, case.valid)
        )
        if previous in solutions:
            assert tuple(matching[row]) == previous, (row, case)


@pytest.mark.jax
def test_repair_retains_valid_witnesses_and_rebuilds_invalid_assignments() -> None:
    """Preserve valid witnesses and repair changed domains and copy obligations."""
    # Exercise reasons an old assignment can fail without prescribing repair order.
    baseline = _RepairCase(
        (3, 3, 4, 8), (True, True, True, False), (1, 1, 1, 0),
        (True, False, True, False), (1, 1, 1, 0), (0, 0, 1, 0),
        15, (1, 0, 2, 25),
    )
    cases = [
        baseline,
        baseline._replace(previous=(-1, 25, -1, 0)),
        baseline._replace(domains=(1, 3, 4, 8)),
        baseline._replace(previous=(0, 0, 2, -1)),
        baseline._replace(feasible=False),
        _RepairCase(
            (3, 3, 0, 0), (True, True, False, False), (2, 2, 0, 0),
            (True, True, False, False), (1, 1, 0, 0), (0, 0, 0, 0),
            15, (0, 0, -1, -1),
        ),
        _RepairCase(
            (1, 3, 0, 0), (True, True, False, False), (1, 1, 0, 0),
            (False, True, False, False), (1, 1, 0, 0), (0, 1, 0, 0),
            15, (0, 0, -1, -1),
        ),
        _RepairCase(
            (1, 1, 0, 0), (True, True, False, False), (2, 0, 0, 0),
            (True, True, False, False), (0, 0, 0, 0), (0, 0, 0, 0),
            14, (0, 0, -1, -1),
        ),
        baseline._replace(valid=(False,) * 4, minimums=(0, 0, 0, 0)),
        baseline._replace(valid=(False,) * 4),
        baseline._replace(upper=(0, 0, 0, 0)),
    ]
    _assert_public_results(cases)


@pytest.mark.jax
def test_repair_witnesses_and_support_match_small_complete_assignment_oracle() -> None:
    """Verify public repair across reproducible independent constraint changes."""
    # Previous identities never substitute for complete physical/useful proofs.
    _assert_public_results([_random_case(seed) for seed in range(128)])
