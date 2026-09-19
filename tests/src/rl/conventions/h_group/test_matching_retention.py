# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compare retained assignments with a simple ordered reference.

Build controlled and random states containing earlier assignments, preassigned
cards, and copy loads. Compare the compiled retention helper with a Python loop
that accepts old assignments one card at a time.
"""

from __future__ import annotations

import random
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import copy_grounding


class _RetentionCase(NamedTuple):
    """Store an old assignment and the limits used when retaining it.

    Keep four card positions with their current choices, previous identities,
    and preassigned identities. Store physical and useful-copy loads separately
    so the reference can test even inconsistent starting loads.

    Attributes:
        domains: Allowed identity bits for each card.
        valid: Flags selecting present card positions.
        capacities: Physical copies allowed per identity.
        promised: Flags selecting cards that also count as useful.
        promise_capacities: Useful copies allowed per identity.
        feasible: Whether retention is enabled for this case.
        previous: Earlier identity per card, possibly unset or invalid.
        seeded: Already assigned identity per card, or -1.
        loads: Physical copy counts before retaining old assignments.
        promise_loads: Useful-copy counts before retaining old assignments.
    """

    domains: tuple[int, ...]
    valid: tuple[bool, ...]
    capacities: tuple[int, ...]
    promised: tuple[bool, ...]
    promise_capacities: tuple[int, ...]
    feasible: bool
    previous: tuple[int, ...]
    seeded: tuple[int, ...]
    loads: tuple[int, ...]
    promise_loads: tuple[int, ...]


def _random_case(seed: int) -> _RetentionCase:
    """Generate a reproducible assignment-retention case.

    Choose four card masks and earlier identities, including unset and invalid
    identities. Add random present-card flags, preassigned cards, copy limits,
    and starting loads to exercise retention checks.

    Args:
        seed: Seed controlling the random card masks, earlier assignments, and
            starting loads.

    Returns:
        A _RetentionCase with four card entries and 25 entries in each
        copy-count array.
    """

    # Use the fixed generator to build bounded prior-assignment and capacity cases.
    generator = random.Random(seed)
    return _RetentionCase(
        tuple(generator.randrange(1, 16) for _ in range(4)),
        tuple(generator.choice((False, True)) for _ in range(4)),
        tuple(generator.randrange(5) for _ in range(4)) + (0,) * 21,
        tuple(generator.choice((False, True)) for _ in range(4)),
        tuple(generator.randrange(3) for _ in range(4)) + (0,) * 21,
        generator.choice((False, True, True, True)),
        tuple(generator.choice((-1, 0, 1, 2, 3, 25)) for _ in range(4)),
        tuple(generator.choice((-1, -1, -1, 0, 1)) for _ in range(4)),
        tuple(generator.randrange(5) for _ in range(4)) + (0,) * 21,
        tuple(generator.randrange(4) for _ in range(4)) + (0,) * 21,
    )


def _negative_promise_budget_case() -> _RetentionCase:
    """Build a case whose useful-copy load already exceeds its limit.

    Create four cards sharing two identities and start one identity above its
    useful-copy maximum. Keep every card unassigned so the reference must reject
    even ordinary copies of that overfull identity.

    Returns:
        The controlled case that leaves identity zero over its useful-copy
        maximum.
    """

    # Prepare prior useful-copy loads that already exceed the allowed promise budget.
    return _RetentionCase(
        (1, 2, 1, 2),
        (True,) * 4,
        (3, 3) + (0,) * 23,
        (False, False, True, True),
        (0, 1) + (0,) * 23,
        True,
        (0, 1, 0, 1),
        (-1,) * 4,
        (1, 0) + (0,) * 23,
        (1, 0) + (0,) * 23,
    )


def _reference_retention(case: _RetentionCase) -> tuple[list[int], ...]:
    """Retain allowed old assignments in card order.

    Copy the starting assignments and loads, then visit each previous identity.
    Keep it only for an unassigned present card when the identity is allowed and
    both copy limits permit it, updating loads after each accepted card.

    Args:
        case: Four-card inputs containing previous and preassigned identities
            with their copy limits and current loads.

    Returns:
        A tuple (matching, loads, promise_loads) containing the retained
        identity per card and the resulting physical and useful counts per
        identity.
    """

    # Visit old card assignments in order and keep only those still permitted by the
    # limits.
    matching = list(case.seeded)
    loads = list(case.loads)
    promise_loads = list(case.promise_loads)
    for card, identity in enumerate(case.previous):
        if not case.feasible or not case.valid[card] or matching[card] >= 0:
            continue
        if not 0 <= identity < 25 or not case.domains[card] & (1 << identity):
            continue
        if loads[identity] >= case.capacities[identity]:
            continue
        promised = int(case.promised[card])
        if (
            promise_loads[identity] + promised
            > case.promise_capacities[identity]
        ):
            continue
        matching[card] = identity
        loads[identity] += 1
        promise_loads[identity] += promised
    return matching, loads, promise_loads


@pytest.mark.jax
def test_matching_retention_agrees_with_sequential_reference() -> None:
    """Check compiled retention against the ordered Python reference.

    Combine the overfull-load case with 512 random cases and calculate the
    reference results. Run the production helper as one compiled batch and
    compare assignments, physical loads, and useful loads.
    """

    # Compare compiled assignment retention with the independent ordered Python
    # calculation.
    cases = [_negative_promise_budget_case()] + [
        _random_case(seed) for seed in range(512)
    ]
    expected = [_reference_retention(case) for case in cases]
    dtypes = (
        jnp.uint32,
        jnp.bool_,
        jnp.int8,
        jnp.bool_,
        jnp.int8,
        jnp.bool_,
        jnp.int8,
        jnp.int8,
        jnp.int8,
        jnp.int8,
    )
    columns = [
        jnp.asarray([case[column] for case in cases], dtype=dtype)
        for column, dtype in enumerate(dtypes)
    ]
    actual = jax.jit(jax.vmap(copy_grounding._retain_matching))(
        *columns[:7], tuple(columns[7:])
    )
    assert expected[0][0] == [-1, 1, -1, 1]
    for column, values in enumerate(actual):
        assert values.tolist() == [case[column] for case in expected]
