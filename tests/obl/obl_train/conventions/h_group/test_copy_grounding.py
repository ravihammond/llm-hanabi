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


@pytest.mark.jax
def test_ambiguous_secured_cards_make_an_unpromised_copy_trash() -> None:
    """Two distinct useful twos cover both colors without knowing their order."""

    red_two, yellow_two = 1, 6
    pair = _mask(red_two, yellow_two)
    domains = jnp.full((3,), pair, dtype=jnp.uint32)
    capacities = jnp.zeros((25,), dtype=jnp.int8)
    capacities = capacities.at[jnp.asarray([red_two, yellow_two])].set(2)

    result = ground_domains(
        domains,
        jnp.ones((3,), dtype=jnp.bool_),
        capacities,
        promised=jnp.asarray([True, True, False]),
        project_duplicate_trash=True,
    )

    assert bool(result.feasible)
    assert result.identity_masks.tolist() == [pair, pair, pair]
    assert result.duplicate_identity_masks.tolist() == [0, 0, pair]


@pytest.mark.jax
def test_duplicate_trash_respects_capacities_minimums_and_leading_axes() -> None:
    """Exact copies and Prompt obligations agree with independent assignments."""

    generator = random.Random(23)
    cases = [
        (
            tuple(generator.randrange(1, 16) for _ in range(4)),
            tuple(generator.choice((False, True)) for _ in range(4)),
            tuple(generator.randrange(1, 4) for _ in range(4)) + (0,) * 21,
            tuple(generator.choice((False, True)) for _ in range(4)),
            tuple(generator.choice((0, 1, 1, 1)) for _ in range(4)) + (0,) * 21,
            tuple(generator.choice((0, 0, 0, 1)) for _ in range(4)) + (0,) * 21,
        )
        for _ in range(512)
    ]
    expected = [_oracle(*case) for case in cases]
    arrays = [
        jnp.asarray([case[column] for case in cases], dtype=dtype).reshape(8, 64, -1)
        for column, dtype in enumerate(
            (jnp.uint32, jnp.bool_, jnp.int8, jnp.bool_, jnp.int8, jnp.int8)
        )
    ]
    domains, valid, capacities, promised, upper, minimums = arrays
    kwargs = dict(
        promised=promised,
        promise_capacities=upper,
        promise_minimums=minimums,
        project_duplicate_trash=True,
    )
    eager = ground_domains(domains, valid, capacities, **kwargs)
    compiled = jax.jit(ground_domains, static_argnames=("project_duplicate_trash",))(
        domains, valid, capacities, **kwargs
    )
    literal = ground_domains(domains, valid, capacities)
    repaired = jax.jit(
        repair_grounding, static_argnames=("max_repairs", "project_duplicate_trash")
    )(
        domains,
        valid,
        capacities,
        literal.feasible,
        literal.matching,
        max_repairs=4,
        **kwargs,
    )

    assert literal.duplicate_identity_masks is None
    for result in (eager, compiled, repaired):
        assert result.feasible.reshape(-1).tolist() == [row[0] for row in expected]
        assert result.identity_masks.reshape(-1, 4).tolist() == [
            row[1] for row in expected
        ]
        assert result.duplicate_identity_masks.reshape(-1, 4).tolist() == [
            row[2] for row in expected
        ]


def _oracle(
    domains: tuple[int, ...],
    valid: tuple[bool, ...],
    capacities: tuple[int, ...],
    promised: tuple[bool, ...] | None = None,
    promise_capacities: tuple[int, ...] | None = None,
    promise_minimums: tuple[int, ...] | None = None,
) -> tuple[bool, list[int], list[int]]:
    """Enumerate one tiny assignment relation independently for tests."""

    promised = promised or (False,) * len(domains)
    promise_capacities = promise_capacities or (1,) * 25
    promise_minimums = promise_minimums or (0,) * 25
    rows = [index for index, is_valid in enumerate(valid) if is_valid]
    options = [
        [identity for identity in range(25) if domains[row] & (1 << identity)]
        for row in rows
    ]
    solutions = []
    for assignment in itertools.product(*options):
        counts = [assignment.count(identity) for identity in range(25)]
        promise_counts = [
            sum(
                identity == assigned and promised[row]
                for row, assigned in zip(rows, assignment)
            )
            for identity in range(25)
        ]
        physical_ok = all(
            count <= capacity for count, capacity in zip(counts, capacities)
        )
        promise_ok = all(
            minimum <= count <= capacity
            for count, minimum, capacity in zip(
                promise_counts, promise_minimums, promise_capacities
            )
        )
        if physical_ok and promise_ok:
            solutions.append(assignment)
    masks = [0] * len(domains)
    useful = [0] * len(domains)
    for assignment in solutions:
        secured = {
            identity for row, identity in zip(rows, assignment) if promised[row]
        }
        for row, identity in zip(rows, assignment):
            masks[row] |= 1 << identity
            if promised[row] or (
                identity not in secured and promise_capacities[identity] > 0
            ):
                useful[row] |= 1 << identity
    return bool(solutions), masks, [mask & ~live for mask, live in zip(masks, useful)]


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
        project_duplicate_trash=True,
    )

    assert bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == []
    assert grounded.matching.tolist() == []
    assert grounded.duplicate_identity_masks.tolist() == []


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
def test_promise_capacity_propagates_exact_and_ambiguous_promises() -> None:
    """Promise capacity removes only identities without a joint witness."""

    valid = jnp.asarray([True, True])
    promised = jnp.asarray([True, True])
    promise_capacities = jnp.ones((25,), dtype=jnp.int8)
    physical_capacities = jnp.zeros((25,), dtype=jnp.int8).at[:2].set(2)
    exact_domains = jnp.asarray([_mask(0), _mask(0, 1)], dtype=jnp.uint32)
    literal = ground_domains(exact_domains, valid, physical_capacities)

    exact = repair_grounding(
        exact_domains,
        valid,
        physical_capacities,
        literal.feasible,
        literal.matching,
        promised=promised,
        promise_capacities=promise_capacities,
        max_repairs=2,
    )

    assert bool(exact.feasible)
    assert exact.identity_masks.tolist() == [_mask(0), _mask(1)]

    blue_four, blue_five = 23, 24
    ambiguous_domain = _mask(blue_four, blue_five)
    ambiguous = ground_domains(
        jnp.full((2,), ambiguous_domain, dtype=jnp.uint32),
        valid,
        jnp.zeros((25,), dtype=jnp.int8).at[blue_four:].set(1),
        promised=promised,
        promise_capacities=promise_capacities,
    )

    assert bool(ambiguous.feasible)
    assert ambiguous.identity_masks.tolist() == [ambiguous_domain, ambiguous_domain]


@pytest.mark.jax
def test_promise_minimum_preserves_group_alternatives_and_repairs_exactly() -> None:
    """A Prompt lower bound keeps alternatives until another card is excluded."""

    question, first_other, second_other = 0, 1, 2
    domains = jnp.asarray(
        [_mask(question, first_other), _mask(question, second_other)],
        dtype=jnp.uint32,
    )
    valid = jnp.asarray([True, True])
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[:3].set(1)
    promised = jnp.asarray([True, True])
    promise_capacities = jnp.ones((25,), dtype=jnp.int8)
    promise_minimums = jnp.zeros((25,), dtype=jnp.int8).at[question].set(1)

    ambiguous = ground_domains(
        domains,
        valid,
        capacities,
        promised=promised,
        promise_capacities=promise_capacities,
        promise_minimums=promise_minimums,
    )
    expected = _oracle(
        tuple(map(int, domains)),
        (True, True),
        tuple(map(int, capacities)),
        (True, True),
        tuple(map(int, promise_capacities)),
        tuple(map(int, promise_minimums)),
    )

    assert bool(ambiguous.feasible) is expected[0]
    assert ambiguous.identity_masks.tolist() == expected[1] == domains.tolist()

    restricted = domains.at[0].set(_mask(first_other))
    repaired = repair_grounding(
        restricted,
        valid,
        capacities,
        ambiguous.feasible,
        ambiguous.matching,
        promised=promised,
        promise_capacities=promise_capacities,
        promise_minimums=promise_minimums,
        max_repairs=2,
    )
    expected = _oracle(
        tuple(map(int, restricted)),
        (True, True),
        tuple(map(int, capacities)),
        (True, True),
        tuple(map(int, promise_capacities)),
        tuple(map(int, promise_minimums)),
    )

    assert bool(repaired.feasible) is expected[0]
    assert repaired.identity_masks.tolist() == expected[1] == [
        _mask(first_other),
        _mask(question),
    ]


@pytest.mark.jax
def test_promise_capacity_does_not_consume_unpromised_physical_copies() -> None:
    """An unpromised card may share an identity with one useful promise."""

    grounded = ground_domains(
        jnp.asarray([_mask(0), _mask(0)], dtype=jnp.uint32),
        jnp.asarray([True, True]),
        jnp.zeros((25,), dtype=jnp.int8).at[0].set(2),
        promised=jnp.asarray([True, False]),
        promise_capacities=jnp.ones((25,), dtype=jnp.int8),
    )

    assert bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [_mask(0), _mask(0)]


@pytest.mark.jax
def test_promise_capacity_rejects_an_infeasible_network() -> None:
    """Two exact useful promises cannot consume one promise slot."""

    grounded = ground_domains(
        jnp.asarray([_mask(0), _mask(0)], dtype=jnp.uint32),
        jnp.asarray([True, True]),
        jnp.zeros((25,), dtype=jnp.int8).at[0].set(2),
        promised=jnp.asarray([True, True]),
        promise_capacities=jnp.ones((25,), dtype=jnp.int8),
    )

    assert not bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [0, 0]
    assert grounded.matching.tolist() == [-1, -1]


@pytest.mark.jax
def test_promise_grounding_matches_independent_assignment_oracle() -> None:
    """Typed promise marginals equal explicit complete assignments."""

    cases = [
        (domains, promised)
        for domains in itertools.product(range(1, 8), repeat=3)
        for promised in itertools.product((False, True), repeat=3)
    ]
    capacities = (2, 2, 2) + (0,) * 22
    promise_capacities = (1, 1, 1) + (0,) * 22
    expected = [
        _oracle(
            domains,
            (True, True, True),
            capacities,
            promised,
            promise_capacities,
        )
        for domains, promised in cases
    ]

    grounded = ground_domains(
        jnp.asarray([domains for domains, _ in cases], dtype=jnp.uint32),
        jnp.ones((len(cases), 3), dtype=jnp.bool_),
        jnp.asarray([capacities] * len(cases), dtype=jnp.int8),
        promised=jnp.asarray([promised for _, promised in cases]),
        promise_capacities=jnp.asarray(
            [promise_capacities] * len(cases), dtype=jnp.int8
        ),
        project_duplicate_trash=True,
    )

    assert grounded.feasible.tolist() == [row[0] for row in expected]
    assert grounded.identity_masks.tolist() == [row[1] for row in expected]

    assert grounded.duplicate_identity_masks.tolist() == [row[2] for row in expected]

@pytest.mark.jax
def test_promise_repair_matches_fresh_grounding_across_leading_axes() -> None:
    """Witness repair preserves exact batch and variant marginals."""

    domains = jnp.asarray(
        [
            [[_mask(0), _mask(0, 1)], [_mask(1, 2), _mask(1, 2)]],
            [[_mask(2, 3), _mask(2, 3)], [_mask(3), _mask(3, 4)]],
        ],
        dtype=jnp.uint32,
    )
    valid = jnp.ones(domains.shape, dtype=jnp.bool_)
    capacities = jnp.full((2, 2, 25), 2, dtype=jnp.int8)
    promised = jnp.ones(domains.shape, dtype=jnp.bool_)
    promise_capacities = jnp.ones((2, 2, 25), dtype=jnp.int8)
    literal = ground_domains(domains, valid, capacities)

    repaired = repair_grounding(
        domains,
        valid,
        capacities,
        literal.feasible,
        literal.matching,
        promised=promised,
        promise_capacities=promise_capacities,
        max_repairs=2,
    )
    fresh = ground_domains(
        domains,
        valid,
        capacities,
        promised=promised,
        promise_capacities=promise_capacities,
    )

    assert repaired.feasible.tolist() == fresh.feasible.tolist()
    assert repaired.identity_masks.tolist() == fresh.identity_masks.tolist()
    assert repaired.identity_masks.shape == domains.shape


@pytest.mark.jax
def test_promise_grounding_has_identical_eager_and_compiled_results() -> None:
    """JIT preserves promise support and repaired witnesses."""

    domains = jnp.asarray([_mask(0), _mask(0, 1)], dtype=jnp.uint32)
    valid = jnp.asarray([True, True])
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[:2].set(2)
    promised = jnp.asarray([True, True])
    promise_capacities = jnp.ones((25,), dtype=jnp.int8)
    promise_minimums = jnp.zeros((25,), dtype=jnp.int8).at[0].set(1)
    literal = ground_domains(domains, valid, capacities)
    kwargs = {
        "promised": promised,
        "promise_capacities": promise_capacities,
        "promise_minimums": promise_minimums,
    }

    eager = ground_domains(domains, valid, capacities, **kwargs)
    compiled = jax.jit(ground_domains)(domains, valid, capacities, **kwargs)
    eager_repair = repair_grounding(
        domains,
        valid,
        capacities,
        literal.feasible,
        literal.matching,
        max_repairs=2,
        **kwargs,
    )
    compiled_repair = jax.jit(repair_grounding, static_argnames=("max_repairs",))(
        domains,
        valid,
        capacities,
        literal.feasible,
        literal.matching,
        max_repairs=2,
        **kwargs,
    )

    for actual, expected in zip(
        jax.tree_util.tree_leaves((compiled, compiled_repair)),
        jax.tree_util.tree_leaves((eager, eager_repair)),
    ):
        assert actual.tolist() == expected.tolist()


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

    assert grounded.feasible.tolist() == [row[0] for row in expected]
    assert grounded.identity_masks.tolist() == [row[1] for row in expected]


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

    assert grounded.feasible.tolist() == [row[0] for row in expected]
    assert grounded.identity_masks.tolist() == [row[1] for row in expected]


@pytest.mark.jax
def test_public_copy_capacities_subtracts_plays_and_discards() -> None:
    """Public zones consume standard-deck copies exactly once."""

    fireworks = jnp.asarray([[1, 0, 0, 0, 0]], dtype=jnp.int8)
    discards = jnp.zeros((1, 25), dtype=jnp.int8).at[0, 1].set(1)

    capacities = public_copy_capacities(fireworks, discards)

    assert capacities[0, :5].tolist() == [2, 1, 2, 2, 1]
