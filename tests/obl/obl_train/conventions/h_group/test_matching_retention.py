"""Independent fixed-order reference for parallel matching-witness retention."""

from __future__ import annotations

import random
from typing import NamedTuple

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.copy_grounding import _retain_matching


class _RetentionCase(NamedTuple):
    """A prior witness, arbitrary seed loads, and the current matching bounds."""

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
    """Generate a bounded case including invalid seeds and unavailable edges.

    Args:
        seed: Deterministic case identifier.

    Returns:
        Four cards using four possible identities and padded identity capacities.
    """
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
    """Require even unpromised candidates to reject an overfull promise seed."""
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
    """Retain legal prior edges one card at a time, independently of prefix ranks.

    Args:
        case: Prior assignments, arbitrary seed state, and capacity constraints.

    Returns:
        Sequentially retained assignments and their physical and promised loads.
    """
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
        if promise_loads[identity] + promised > case.promise_capacities[identity]:
            continue
        matching[card] = identity
        loads[identity] += 1
        promise_loads[identity] += promised
    return matching, loads, promise_loads


@pytest.mark.jax
def test_matching_retention_agrees_with_independent_sequential_reference() -> None:
    """Parallel retention preserves greedy edge order and arbitrary seed loads."""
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
    actual = jax.jit(jax.vmap(_retain_matching))(*columns[:7], tuple(columns[7:]))
    assert expected[0][0] == [-1, 1, -1, 1]
    for column, values in enumerate(actual):
        assert values.tolist() == [case[column] for case in expected]
