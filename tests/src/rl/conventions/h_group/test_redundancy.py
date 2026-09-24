# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compare possible and useful target identities with enumeration.

Build small cases with ambiguous cards, useful promises, and copy-count bounds.
Independently enumerate target identities, then compare them with the compiled
production calculation across two batch dimensions.
"""

from __future__ import annotations

import dataclasses
import itertools
import random

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import convention_trash
from rl.conventions.h_group import copy_grounding


@dataclasses.dataclass(frozen=True)
class _AssignmentCase:
    """Store four card positions and the target's useful-copy constraints.

    Keep each card's possible identities and useful-promise flag with counts for
    three identities. Select one target slot and the identities it may supply as
    useful for the two comparisons.

    Attributes:
        domains: Allowed identity bits for four card positions.
        valid: Flags selecting present card positions.
        promised: Flags selecting useful cards.
        capacities: Physical copy limits for three identities.
        promise_capacities: Useful-copy maximums for those identities.
        minimums: Required useful-copy counts for those identities.
        target_slot: Present card position whose support is compared.
        useful_eligible: Identity bits the target may supply as useful.
    """

    domains: tuple[int, ...]
    valid: tuple[bool, ...]
    promised: tuple[bool, ...]
    capacities: tuple[int, ...]
    promise_capacities: tuple[int, ...]
    minimums: tuple[int, ...]
    target_slot: int
    useful_eligible: int


def _fixed_cases() -> list[_AssignmentCase]:
    """Build controlled cases for ordinary and useful target support.

    Start with ambiguous duplicate copies and vary the target, promise minimums,
    and useful eligibility. Include exhausted copies and forced identities to
    cover both valid and impossible assignments.

    Returns:
        A list of ten controlled cases with varied duplicate and useful-copy
        conditions.
    """

    # Assemble the controlled card and promise limits for ordinary and useful support
    # cases.
    base = _AssignmentCase(
        (3, 3, 3, 0),
        (True, True, True, False),
        (True, True, False, False),
        (2, 2, 0),
        (1, 1, 0),
        (0, 0, 0),
        2,
        3,
    )
    return [
        base,
        dataclasses.replace(base, promised=(True, False, False, False)),
        dataclasses.replace(base, target_slot=0),
        dataclasses.replace(base, target_slot=0, minimums=(1, 1, 0)),
        dataclasses.replace(base, minimums=(1, 1, 0), useful_eligible=0),
        dataclasses.replace(base, minimums=(1, 0, 0), useful_eligible=2),
        dataclasses.replace(base, capacities=(1, 1, 0)),
        dataclasses.replace(base, domains=(1, 1, 2, 0)),
        dataclasses.replace(
            base,
            domains=(1, 2, 1, 0),
            promised=(False, True, False, False),
            minimums=(1, 0, 0),
            useful_eligible=2,
        ),
        dataclasses.replace(
            base,
            domains=(1, 2, 4, 0),
            capacities=(1, 1, 1),
            promise_capacities=(1, 1, 1),
            useful_eligible=4,
        ),
    ]


def _random_cases(count: int) -> list[_AssignmentCase]:
    """Generate small target cases with compatible promise bounds.

    Choose present cards, masks, physical counts, and zero-or-one useful limits
    from a fixed seed. Keep the target present and remove required useful
    identities from its eligibility when the target is not already promised.

    Args:
        count: Number of random four-card cases to generate.

    Returns:
        A list of count reproducible _AssignmentCase values.
    """
    generator = random.Random(83)
    cases = []
    for _ in range(count):
        target = generator.randrange(4)
        valid = tuple(
            slot == target or generator.choice((False, True))
            for slot in range(4)
        )
        promised = tuple(generator.choice((False, True)) for _ in range(4))
        upper = tuple(generator.randrange(2) for _ in range(3))
        minimums = tuple(generator.randrange(limit + 1) for limit in upper)
        eligible = generator.randrange(8)
        if not promised[target]:
            # Remaining supplier obligations exclude noncandidate targets.
            eligible &= ~sum(
                1 << identity
                for identity, value in enumerate(minimums)
                if value
            )
        cases.append(
            _AssignmentCase(
                tuple(generator.randrange(8) for _ in range(4)),
                valid,
                promised,
                tuple(generator.randrange(3) for _ in range(3)),
                upper,
                minimums,
                target,
                eligible,
            )
        )
    return cases


def _oracle_target_support(case: _AssignmentCase, useful: bool) -> int:
    """Enumerate the identities a target can supply under the limits.

    List assignments for all present cards and count physical and useful copies.
    Optionally count the target as useful and restrict it to eligible
    identities, then combine its identities from assignments satisfying every
    bound.

    Args:
        case: Four-card case with three identity counts and one present target
            slot.
        useful: Whether to require the target to count as a useful copy in the
            assignment.

    Returns:
        An identity bit mask combining the target identities from all valid
        assignments.
    """

    # Enumerate valid assignments and collect the target’s possible and useful
    # identities.
    slots = [slot for slot, valid in enumerate(case.valid) if valid]
    choices = [
        [
            identity
            for identity in range(3)
            if case.domains[slot] & (1 << identity)
        ]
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
                and (
                    case.promised[slot] or (useful and slot == case.target_slot)
                )
                for slot, assigned in zip(slots, assignment)
            )
            for identity in range(3)
        ]
        physical_ok = all(
            count <= limit
            for count, limit in zip(physical_counts, case.capacities)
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
    """Place case fields into arrays with two leading dimensions.

    Collect matching fields from all cases and pad three-identity counts to 25
    entries. Split the cases across two leading rows and add target-position and
    useful-eligibility masks.

    Args:
        cases: Nonempty, even-sized list of four-card cases to split over two
            leading rows.

    Returns:
        A tuple (domains, valid, promised, capacities, upper, minimums, target,
        eligible). Leading dimensions are [2, len(cases) / 2]; card fields add
        four entries, copy counts add 25, and eligible adds no axis.
    """

    # Convert each case field into arrays with the original two leading dimensions.
    arrays = []
    for field, dtype in (
        ("domains", jnp.uint32),
        ("valid", jnp.bool_),
        ("promised", jnp.bool_),
        ("capacities", jnp.int8),
        ("promise_capacities", jnp.int8),
        ("minimums", jnp.int8),
    ):
        rows = [getattr(case, field) for case in cases]
        if len(rows[0]) == 3:
            rows = [row + (0,) * 22 for row in rows]
        arrays.append(
            jnp.asarray(rows, dtype=dtype).reshape(2, -1, len(rows[0]))
        )
    targets = [
        [slot == case.target_slot for slot in range(4)] for case in cases
    ]
    arrays.append(jnp.asarray(targets, dtype=jnp.bool_).reshape(2, -1, 4))
    arrays.append(
        jnp.asarray(
            [case.useful_eligible for case in cases], dtype=jnp.uint32
        ).reshape(2, -1)
    )
    return (
        arrays[0],
        arrays[1],
        arrays[2],
        arrays[3],
        arrays[4],
        arrays[5],
        arrays[6],
        arrays[7],
    )


@pytest.mark.jax
def test_target_support_matches_independent_assignments() -> None:
    """Check possible and useful identities against complete assignments.

    Combine fixed and random cases, enumerate both target roles, and solve the
    literal card sets. Run the production target comparison with those
    assignments and compare its two masks for every case.
    """

    # Evaluate target support and compare its possible and useful masks with exhaustive
    # assignments.
    cases = _fixed_cases() + _random_cases(118)
    expected = [
        [_oracle_target_support(case, useful) for useful in (False, True)]
        for case in cases
    ]
    arrays = _case_arrays(cases)
    domains, valid, promised, capacities, upper, minimums, target, eligible = (
        arrays
    )
    literal_domains = jnp.where(valid, jnp.uint32(7), jnp.uint32(0))
    literal = copy_grounding.ground_domains(literal_domains, valid, capacities)

    result = jax.jit(convention_trash._target_support)(
        domains,
        promised,
        target,
        eligible,
        valid,
        capacities,
        upper,
        minimums,
        literal.feasible,
        literal.matching,
    )

    assert result.shape == (2, 64, 2)
    assert result.reshape(-1, 2).tolist() == expected


def _literal_support_cases() -> list[_AssignmentCase]:
    """Separate safe literal reuse from remaining convention restrictions.

    Returns:
        Eight cases covering eligibility, visible useful copies, required copies,
        promised cards, narrowed domains, absent slots, and infeasible hands.
    """
    # Start with three unconstrained cards whose complete literal support is known.
    base = _AssignmentCase(
        (3, 3, 3, 0), (True, True, True, False),
        (False, False, False, False), (2, 2, 0), (1, 1, 0), (0, 0, 0), 2, 3,
    )
    return [
        base,
        dataclasses.replace(base, useful_eligible=1),
        dataclasses.replace(base, promise_capacities=(0, 1, 0)),
        dataclasses.replace(base, minimums=(1, 0, 0), useful_eligible=2),
        dataclasses.replace(base, promised=(True, False, False, False)),
        dataclasses.replace(base, domains=(3, 3, 1, 0)),
        dataclasses.replace(base, promised=(False, False, False, True)),
        dataclasses.replace(base, capacities=(1, 1, 0)),
    ]


@pytest.mark.jax
def test_literal_support_reuse_preserves_target_comparisons() -> None:
    """Check literal reuse and its fallbacks against complete assignments."""
    # Ground the broad literal hands independently of each omitted query's promises.
    cases = _literal_support_cases()
    domains, valid, promised, capacities, upper, minimums, target, eligible = (
        _case_arrays(cases)
    )
    literal = copy_grounding.ground_domains(
        jnp.where(valid, jnp.uint32(3), jnp.uint32(0)), valid, capacities
    )
    proven = copy_grounding.literal_support_is_complete(
        domains, promised, minimums, valid, literal.identity_masks
    )
    assert proven.reshape(-1).tolist() == [
        True, True, True, False, False, False, True, False
    ]

    # Even reused domains must respect this target's eligibility and visible copies.
    actual = jax.jit(convention_trash._target_support)(
        domains, promised, target, eligible, valid, capacities, upper, minimums,
        literal.feasible, literal.matching, literal_support_complete=proven,
    )
    expected = [
        [_oracle_target_support(case, useful) for useful in (False, True)]
        for case in cases
    ]
    assert actual.reshape(-1, 2).tolist() == expected
