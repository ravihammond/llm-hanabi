"""Behavioral tests for exact Candidate Identity Mask grounding."""

from __future__ import annotations

import itertools
import random

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.copy_grounding import (
    ground_domains,
    public_copy_capacities,
    repair_grounding,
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
def test_ground_domains_treats_an_empty_frame_as_feasible() -> None:
    """A frame with no card variables has one empty assignment."""

    grounded = ground_domains(
        jnp.zeros((0,), dtype=jnp.uint32),
        jnp.zeros((0,), dtype=jnp.bool_),
        jnp.zeros((25,), dtype=jnp.int8),
    )

    assert bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == []
    assert grounded.matching.tolist() == []


@pytest.mark.jax
def test_ground_domains_ignores_every_padded_card() -> None:
    """Padding contributes no demand and publishes no support or witness."""

    grounded = ground_domains(
        jnp.asarray([_mask(0), _mask(1)], dtype=jnp.uint32),
        jnp.asarray([False, False]),
        jnp.zeros((25,), dtype=jnp.int8),
    )

    assert bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [0, 0]
    assert grounded.matching.tolist() == [-1, -1]


@pytest.mark.jax
def test_ground_domains_rejects_an_empty_valid_domain() -> None:
    """A real card without an available identity makes the frame infeasible."""

    grounded = ground_domains(
        jnp.asarray([0, _mask(0)], dtype=jnp.uint32),
        jnp.asarray([True, True]),
        jnp.zeros((25,), dtype=jnp.int8).at[0].set(2),
    )

    assert not bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [0, 0]
    assert grounded.matching.tolist() == [-1, -1]


@pytest.mark.jax
def test_ground_domains_returns_a_deterministic_matching_witness() -> None:
    """Grounding retains one stable matching for downstream repairs."""

    domains = jnp.asarray([_mask(0, 1), _mask(0)], dtype=jnp.uint32)
    valid = jnp.asarray([True, True])
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[:2].set(1)

    grounded = ground_domains(domains, valid, capacities)

    assert grounded.matching.dtype == jnp.int8
    assert grounded.matching.tolist() == [1, 0]


@pytest.mark.jax
def test_repair_grounding_rebuilds_loads_after_assigned_edges_are_deleted() -> None:
    """Repair moves retained assignments without preserving stale loads."""

    capacities = jnp.zeros((25,), dtype=jnp.int8).at[:2].set(1)
    valid = jnp.asarray([True, True])
    initial = ground_domains(
        jnp.asarray([_mask(0), _mask(1)], dtype=jnp.uint32),
        valid,
        capacities,
    )
    restricted = jnp.asarray([_mask(1), _mask(0, 1)], dtype=jnp.uint32)

    repaired = repair_grounding(
        restricted,
        valid,
        capacities,
        initial.feasible,
        initial.matching,
        max_repairs=2,
    )

    assert bool(repaired.feasible)
    assert repaired.matching.tolist() == [1, 0]
    assert repaired.identity_masks.tolist() == [_mask(1), _mask(0)]


@pytest.mark.jax
def test_repair_grounding_handles_multiple_deleted_matching_edges() -> None:
    """Batched repairs equal fresh grounding after one to three deletions."""

    valid = jnp.ones((3, 3), dtype=jnp.bool_)
    capacities = jnp.zeros((3, 25), dtype=jnp.int8).at[:, :4].set(1)
    initial_domains = jnp.asarray(
        [[_mask(0), _mask(1), _mask(2)]] * 3,
        dtype=jnp.uint32,
    )
    restricted = jnp.asarray(
        [
            [_mask(3), _mask(1), _mask(2)],
            [_mask(1), _mask(0), _mask(2)],
            [_mask(1), _mask(2), _mask(0)],
        ],
        dtype=jnp.uint32,
    )
    initial = ground_domains(initial_domains, valid, capacities)

    repaired = repair_grounding(
        restricted,
        valid,
        capacities,
        initial.feasible,
        initial.matching,
        max_repairs=3,
    )
    fresh = ground_domains(restricted, valid, capacities)

    assert repaired.feasible.tolist() == fresh.feasible.tolist()
    assert repaired.identity_masks.tolist() == fresh.identity_masks.tolist()


@pytest.mark.jax
def test_repair_grounding_rejects_more_deletions_than_its_static_bound() -> None:
    """Unmatched cards remaining after the repair budget make the frame infeasible."""

    valid = jnp.ones((3,), dtype=jnp.bool_)
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[:3].set(1)
    initial = ground_domains(
        jnp.asarray([_mask(0), _mask(1), _mask(2)], dtype=jnp.uint32),
        valid,
        capacities,
    )

    repaired = repair_grounding(
        jnp.asarray([_mask(1), _mask(2), _mask(0)], dtype=jnp.uint32),
        valid,
        capacities,
        initial.feasible,
        initial.matching,
        max_repairs=2,
    )

    assert not bool(repaired.feasible)
    assert repaired.identity_masks.tolist() == [0, 0, 0]
    assert repaired.matching.tolist() == [-1, -1, -1]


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
def test_ground_domains_retains_edges_supported_by_paths_and_cycles() -> None:
    """Alternating paths to spare capacity and cycles retain exact support."""

    domains = jnp.asarray(
        [
            [[_mask(0, 1), _mask(0, 2), 0]],
            [[_mask(0, 1), _mask(1, 2), _mask(0, 2)]],
        ],
        dtype=jnp.uint32,
    ).reshape((2, 3))
    valid = jnp.asarray([[True, True, False], [True, True, True]])
    capacities = jnp.zeros((2, 25), dtype=jnp.int8).at[:, :3].set(1)

    grounded = ground_domains(domains, valid, capacities)

    assert grounded.identity_masks.tolist() == domains.tolist()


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
def test_ground_domains_matches_every_three_card_unit_capacity_relation() -> None:
    """Every tiny relation agrees with independent assignment enumeration."""

    cases = [
        (domains, capacities)
        for domains in itertools.product(range(1, 8), repeat=3)
        for capacities in itertools.product(range(2), repeat=3)
    ]
    full_capacities = [capacities + (0,) * 22 for _, capacities in cases]
    expected = [
        _oracle(domains, (True, True, True), capacities)
        for (domains, _), capacities in zip(cases, full_capacities)
    ]

    grounded = ground_domains(
        jnp.asarray([domains for domains, _ in cases], dtype=jnp.uint32),
        jnp.ones((len(cases), 3), dtype=jnp.bool_),
        jnp.asarray(full_capacities, dtype=jnp.int8),
    )

    assert grounded.feasible.tolist() == [feasible for feasible, _ in expected]
    assert grounded.identity_masks.tolist() == [masks for _, masks in expected]


@pytest.mark.jax
def test_ground_domains_has_identical_eager_and_compiled_results() -> None:
    """Compilation preserves masks, feasibility, and transient witnesses."""

    domains = jnp.asarray(
        [
            [_mask(0, 1), _mask(0), _mask(2)],
            [_mask(0, 1), _mask(1, 2), _mask(0, 2)],
        ],
        dtype=jnp.uint32,
    )
    valid = jnp.ones(domains.shape, dtype=jnp.bool_)
    capacities = jnp.zeros((2, 25), dtype=jnp.int8).at[:, :3].set(1)

    eager = ground_domains(domains, valid, capacities)
    compiled = jax.jit(ground_domains)(domains, valid, capacities)

    for actual, expected in zip(
        jax.tree_util.tree_leaves(compiled),
        jax.tree_util.tree_leaves(eager),
    ):
        assert actual.tolist() == expected.tolist()


@pytest.mark.jax
def test_ground_domains_matches_random_tractable_relations() -> None:
    """Random capacities and padding agree with the assignment oracle."""

    generator = random.Random(0)
    raw_cases = [
        (
            tuple(generator.randrange(1, 16) for _ in range(4)),
            tuple(generator.choice((False, True)) for _ in range(4)),
            tuple(generator.randrange(4) for _ in range(4)) + (0,) * 21,
        )
        for _ in range(128)
    ]
    expected = [_oracle(*case) for case in raw_cases]

    grounded = ground_domains(
        jnp.asarray([case[0] for case in raw_cases], dtype=jnp.uint32),
        jnp.asarray([case[1] for case in raw_cases], dtype=jnp.bool_),
        jnp.asarray([case[2] for case in raw_cases], dtype=jnp.int8),
    )

    assert grounded.feasible.tolist() == [feasible for feasible, _ in expected]
    assert grounded.identity_masks.tolist() == [masks for _, masks in expected]


@pytest.mark.jax
def test_public_copy_capacities_subtracts_plays_and_discards() -> None:
    """Public zones consume standard-deck copies exactly once."""

    fireworks = jnp.asarray([[1, 0, 0, 0, 0]], dtype=jnp.int8)
    discards = jnp.zeros((1, 25), dtype=jnp.int8).at[0, 1].set(1)

    capacities = public_copy_capacities(fireworks, discards)

    assert capacities[0, :5].tolist() == [2, 1, 2, 2, 1]
