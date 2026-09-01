"""Behavioral tests for exact Candidate Identity Mask grounding."""

from __future__ import annotations

import itertools

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.copy_grounding import (
    domains_feasible,
    ground_domains,
    public_copy_capacities,
)


def _mask(*identities: int) -> int:
    """Pack identity indices into one Candidate Identity Mask."""

    return sum(1 << identity for identity in identities)


def _oracle(
    domains: tuple[int, ...],
    valid: tuple[bool, ...],
    capacities: tuple[int, ...],
) -> tuple[bool, list[int]]:
    """Enumerate one tiny assignment relation independently for tests."""

    rows = [index for index, is_valid in enumerate(valid) if is_valid]
    options = [
        [identity for identity in range(25) if domains[row] & (1 << identity)]
        for row in rows
    ]
    solutions = []
    for assignment in itertools.product(*options):
        counts = [assignment.count(identity) for identity in range(25)]
        if all(count <= capacity for count, capacity in zip(counts, capacities)):
            solutions.append(assignment)
    masks = [0] * len(domains)
    for assignment in solutions:
        for row, identity in zip(rows, assignment):
            masks[row] |= 1 << identity
    return bool(solutions), masks


@pytest.mark.jax
def test_ground_domains_removes_an_exhausted_unique_identity() -> None:
    """An identity with no remaining physical copy cannot survive."""

    red_one = 0
    blue_five = 24
    domains = jnp.asarray(
        [_mask(red_one, blue_five), _mask(red_one)],
        dtype=jnp.uint32,
    )
    valid = jnp.asarray([True, True])
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[red_one].set(2)

    grounded = ground_domains(domains, valid, capacities)

    assert bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [_mask(red_one), _mask(red_one)]


@pytest.mark.jax
def test_ground_domains_removes_an_identity_blocked_by_a_hall_set() -> None:
    """Joint copy pressure removes an edge that is individually nonempty."""

    domains = jnp.asarray([_mask(0, 1), _mask(0, 1), _mask(1, 2)], dtype=jnp.uint32)
    valid = jnp.asarray([True, True, True])
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[:3].set(1)

    grounded = ground_domains(domains, valid, capacities)

    assert bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [_mask(0, 1), _mask(0, 1), _mask(2)]


@pytest.mark.jax
def test_ground_domains_respects_repeated_rank_multiplicities() -> None:
    """Three rank-1 and two rank-2 copies support five hidden cards."""

    domain = _mask(0, 1)
    domains = jnp.full((5,), domain, dtype=jnp.uint32)
    valid = jnp.ones((5,), dtype=jnp.bool_)
    capacities = (
        jnp.zeros((25,), dtype=jnp.int8).at[:2].set(jnp.asarray([3, 2], dtype=jnp.int8))
    )

    grounded = ground_domains(domains, valid, capacities)

    assert bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [domain] * 5


@pytest.mark.jax
def test_infeasible_relation_zeros_valid_and_padded_rows() -> None:
    """An impossible complete assignment publishes no marginal support."""

    domains = jnp.asarray([_mask(4), _mask(4), _mask(0, 1)], dtype=jnp.uint32)
    valid = jnp.asarray([True, True, False])
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[4].set(1)

    grounded = ground_domains(domains, valid, capacities)

    assert not bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [0, 0, 0]
    assert not bool(domains_feasible(domains, valid, capacities))


@pytest.mark.jax
def test_ground_domains_supports_arbitrary_leading_axes() -> None:
    """Batch and variant coordinates do not change relation semantics."""

    domains = jnp.asarray(
        [
            [[_mask(0, 1), _mask(0)], [_mask(2), _mask(2, 3)]],
            [[_mask(4), _mask(0, 4)], [_mask(1, 2), _mask(1, 2)]],
        ],
        dtype=jnp.uint32,
    )
    valid = jnp.ones(domains.shape, dtype=jnp.bool_)
    capacities = jnp.zeros((2, 2, 25), dtype=jnp.int8)
    capacities = capacities.at[0, 0, :2].set(jnp.asarray([1, 1], dtype=jnp.int8))
    capacities = capacities.at[0, 1, 2:4].set(jnp.asarray([1, 1], dtype=jnp.int8))
    capacities = capacities.at[1, 0, [0, 4]].set(1)
    capacities = capacities.at[1, 1, 1:3].set(1)

    grounded = ground_domains(domains, valid, capacities)

    assert grounded.feasible.tolist() == [[True, True], [True, True]]
    assert grounded.identity_masks.shape == domains.shape


@pytest.mark.jax
def test_ground_domains_matches_independent_small_assignment_oracle() -> None:
    """Exact marginals agree with explicit tiny complete assignments."""

    cases = (
        ((_mask(0, 1), _mask(0)), (1, 1)),
        ((_mask(0, 1), _mask(1, 2), _mask(0, 2)), (1, 1, 1)),
        ((_mask(0), _mask(0, 1), _mask(1), _mask(1, 2)), (1, 2, 1)),
        (
            (_mask(0, 4), _mask(4), _mask(0, 1), _mask(1, 2), _mask(2, 4)),
            (2, 1, 1, 0, 1),
        ),
    )
    for raw_domains, leading_capacities in cases:
        capacities = leading_capacities + (0,) * (25 - len(leading_capacities))
        valid = (True,) * len(raw_domains)
        expected = _oracle(raw_domains, valid, capacities)
        grounded = ground_domains(
            jnp.asarray(raw_domains, dtype=jnp.uint32),
            jnp.asarray(valid),
            jnp.asarray(capacities, dtype=jnp.int8),
        )

        assert bool(grounded.feasible) is expected[0]
        assert grounded.identity_masks.tolist() == expected[1]


@pytest.mark.jax
def test_public_copy_capacities_subtracts_plays_and_discards() -> None:
    """Public zones consume standard-deck copies exactly once."""

    fireworks = jnp.asarray([[1, 0, 0, 0, 0]], dtype=jnp.int8)
    discards = jnp.zeros((1, 25), dtype=jnp.int8).at[0, 1].set(1)

    capacities = public_copy_capacities(fireworks, discards)

    assert capacities[0, :5].tolist() == [2, 1, 2, 2, 1]
