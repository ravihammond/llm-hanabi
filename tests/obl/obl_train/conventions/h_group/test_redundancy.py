"""Independent assignment checks for ordinary and useful duplicate support."""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.copy_grounding import ground_domains
from obl.obl_train.conventions.h_group.redundancy import _target_support


@dataclass(frozen=True)
class _AssignmentCase:
    """Four card slots and three identities in one counterfactual frame."""

    domains: tuple[int, ...]
    valid: tuple[bool, ...]
    promised: tuple[bool, ...]
    capacities: tuple[int, ...]
    promise_capacities: tuple[int, ...]
    minimums: tuple[int, ...]
    target_slot: int
    useful_eligible: int


def _fixed_cases() -> list[_AssignmentCase]:
    """Cover ambiguous duplicates, lower bounds, and infeasible frames."""

    base = _AssignmentCase(
        (3, 3, 3, 0), (True, True, True, False), (True, True, False, False),
        (2, 2, 0), (1, 1, 0), (0, 0, 0), 2, 3,
    )
    return [
        base,
        replace(base, promised=(True, False, False, False)),
        replace(base, target_slot=0),
        replace(base, target_slot=0, minimums=(1, 1, 0)),
        replace(base, minimums=(1, 1, 0), useful_eligible=0),
        replace(base, minimums=(1, 0, 0), useful_eligible=2),
        replace(base, capacities=(1, 1, 0)),
        replace(base, domains=(1, 1, 2, 0)),
        replace(
            base, domains=(1, 2, 1, 0), promised=(False, True, False, False),
            minimums=(1, 0, 0), useful_eligible=2,
        ),
        replace(
            base, domains=(1, 2, 4, 0), capacities=(1, 1, 1),
            promise_capacities=(1, 1, 1), useful_eligible=4,
        ),
    ]


def _random_cases(count: int) -> list[_AssignmentCase]:
    """Generate small frames satisfying the omitted-target Prompt invariant."""

    generator = random.Random(83)
    cases = []
    for _ in range(count):
        target = generator.randrange(4)
        valid = tuple(
            slot == target or generator.choice((False, True)) for slot in range(4)
        )
        promised = tuple(generator.choice((False, True)) for _ in range(4))
        upper = tuple(generator.randrange(2) for _ in range(3))
        minimums = tuple(generator.randrange(limit + 1) for limit in upper)
        eligible = generator.randrange(8)
        if not promised[target]:
            # Remaining supplier obligations exclude noncandidate targets.
            eligible &= ~sum(
                1 << identity for identity, value in enumerate(minimums) if value
            )
        cases.append(_AssignmentCase(
            tuple(generator.randrange(8) for _ in range(4)), valid, promised,
            tuple(generator.randrange(3) for _ in range(3)), upper, minimums,
            target, eligible,
        ))
    return cases


def _oracle_target_support(case: _AssignmentCase, useful: bool) -> int:
    """Enumerate every physical assignment without using the matching solver."""

    slots = [slot for slot, valid in enumerate(case.valid) if valid]
    choices = [
        [identity for identity in range(3) if case.domains[slot] & (1 << identity)]
        for slot in slots
    ]
    support = 0
    for assignment in itertools.product(*choices):
        target_identity = assignment[slots.index(case.target_slot)]
        if useful and not case.useful_eligible & (1 << target_identity):
            continue
        physical_counts = [assignment.count(identity) for identity in range(3)]
        promise_counts = [
            sum(
                assigned == identity
                and (case.promised[slot] or (useful and slot == case.target_slot))
                for slot, assigned in zip(slots, assignment)
            )
            for identity in range(3)
        ]
        physical_ok = all(
            count <= limit for count, limit in zip(physical_counts, case.capacities)
        )
        promises_ok = all(
            minimum <= count <= limit
            for count, minimum, limit in zip(
                promise_counts, case.minimums, case.promise_capacities
            )
        )
        if physical_ok and promises_ok:
            support |= 1 << target_identity
    return support


def _case_arrays(cases: list[_AssignmentCase]) -> tuple[jax.Array, ...]:
    """Pack independent cases onto two leading coordinates for the real helper."""

    arrays = []
    for field, dtype in (
        ("domains", jnp.uint32), ("valid", jnp.bool_), ("promised", jnp.bool_),
        ("capacities", jnp.int8), ("promise_capacities", jnp.int8),
        ("minimums", jnp.int8),
    ):
        rows = [getattr(case, field) for case in cases]
        if len(rows[0]) == 3:
            rows = [row + (0,) * 22 for row in rows]
        arrays.append(jnp.asarray(rows, dtype=dtype).reshape(2, -1, len(rows[0])))
    targets = [[slot == case.target_slot for slot in range(4)] for case in cases]
    arrays.append(jnp.asarray(targets, dtype=jnp.bool_).reshape(2, -1, 4))
    arrays.append(
        jnp.asarray([case.useful_eligible for case in cases], dtype=jnp.uint32)
        .reshape(2, -1)
    )
    return tuple(arrays)


@pytest.mark.jax
def test_target_support_matches_independent_assignments() -> None:
    """Promised and unpromised targets retain exact ordinary and useful support."""

    cases = _fixed_cases() + _random_cases(118)
    expected = [
        [_oracle_target_support(case, useful) for useful in (False, True)]
        for case in cases
    ]
    arrays = _case_arrays(cases)
    domains, valid, promised, capacities, upper, minimums, target, eligible = arrays
    literal_domains = jnp.where(valid, jnp.uint32(7), jnp.uint32(0))
    literal = ground_domains(literal_domains, valid, capacities)

    result = jax.jit(_target_support)(
        domains, promised, target, eligible, valid, capacities, upper, minimums,
        literal.feasible, literal.matching,
    )

    assert result.shape == (2, 64, 2)
    assert result.reshape(-1, 2).tolist() == expected
