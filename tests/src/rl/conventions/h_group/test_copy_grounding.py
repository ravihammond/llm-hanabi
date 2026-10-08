# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check card assignments against physical and useful-copy limits.

Build small card sets whose assignments can be enumerated independently. Compare
the solver's feasibility, possible identities, duplicate Trash, and repaired
assignments across ordinary and compiled calls.
"""

from __future__ import annotations

import itertools
import random

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import copy_grounding


def _mask(*identities: int) -> int:
    """Pack identity indices into one integer mask.

    Create one bit at each supplied identity index and add the bits together.
    Use the resulting mask to state small card possibilities explicitly in the
    tests.

    Args:
        *identities: Distinct identity indices, from 0 through 24, whose bits
            are set.

    Returns:
        An integer with one bit for each requested identity.
    """

    # Set one identity bit for each supplied index and combine them into a mask.
    return sum(1 << identity for identity in identities)


@pytest.mark.jax
def test_ambiguous_secured_cards_make_an_unpromised_copy_trash() -> None:
    """Check duplicate Trash from two ambiguous useful promises.

    Give three cards the same R2/Y2 possibilities and promise the first two as
    useful. Check that all identities remain possible while only the unpromised
    third card is always a duplicate.
    """

    # Reserve the ambiguous useful copies and inspect the remaining unpromised card’s
    # Trash status.
    red_two, yellow_two = 1, 6
    pair = _mask(red_two, yellow_two)
    domains = jnp.full((3,), pair, dtype=jnp.uint32)
    capacities = jnp.zeros((25,), dtype=jnp.int8)
    capacities = capacities.at[jnp.asarray([red_two, yellow_two])].set(2)

    result = copy_grounding.ground_domains(
        domains,
        jnp.ones((3,), dtype=jnp.bool_),
        capacities,
        promised=jnp.asarray([True, True, False]),
        project_duplicate_trash=True,
    )

    assert bool(result.feasible)
    assert result.identity_masks.tolist() == [pair, pair, pair]
    assert result.duplicate_identity_masks.tolist() == [0, 0, pair]


def _random_promise_cases() -> list[tuple]:
    """Generate small reproducible card-and-promise cases.

    Use a fixed random seed to choose four card masks, present-card flags, and
    physical and useful-copy counts. Build 512 cases and pad unused identity
    counts to 25 entries.

    Returns:
        A list of (domains, valid, capacities, promised, promise_capacities,
        promise_minimums) tuples. Card fields have four entries and copy-count
        fields have 25.
    """

    # Use the fixed generator seed to assemble small card domains and useful-copy
    # limits.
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
    return cases


@pytest.mark.jax
def test_batched_duplicate_trash_respects_capacities_and_minimums() -> None:
    """Compare batched promise results with enumerated assignments.

    Arrange the generated cases along two leading dimensions and solve them
    normally, compiled, and by repairing literal assignments. Compare
    feasibility, possible identities, and duplicate masks with the independent
    enumerator.
    """

    # Solve the batched promise cases and compare their support with complete
    # assignments.
    cases = _random_promise_cases()
    expected = [_oracle(*case) for case in cases]
    arrays = [
        jnp.asarray([case[column] for case in cases], dtype=dtype).reshape(
            8, 64, -1
        )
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
    eager = copy_grounding.ground_domains(domains, valid, capacities, **kwargs)
    compiled = jax.jit(
        copy_grounding.ground_domains,
        static_argnames=("project_duplicate_trash",),
    )(domains, valid, capacities, **kwargs)
    literal = copy_grounding.ground_domains(domains, valid, capacities)
    repaired = jax.jit(
        copy_grounding.repair_grounding,
        static_argnames=("project_duplicate_trash",),
    )(
        domains,
        valid,
        capacities,
        literal.feasible,
        literal.matching,
        **kwargs,
    )

    assert literal.duplicate_identity_masks is None
    for result in (eager, compiled, repaired):
        assert result.feasible.reshape(-1).tolist() == [
            row[0] for row in expected
        ]
        assert result.identity_masks.reshape(-1, 4).tolist() == [
            row[1] for row in expected
        ]
        assert result.duplicate_identity_masks.reshape(-1, 4).tolist() == [
            row[2] for row in expected
        ]


def _assignment_satisfies_capacities(
    assignment, rows, promised, capacities, promise_capacities, promise_minimums
) -> bool:
    """Check one assignment against physical and useful-copy counts.

    Count every physical identity and count it again only for promised cards.
    Require physical counts to fit their limits and useful counts to lie between
    their minimums and maximums.

    Args:
        assignment: Identity indices assigned to the present cards in rows
            order.
        rows: Original card positions corresponding to assignment entries.
        promised: Per-card flags selecting cards that must count as useful
            copies.
        capacities: Physical copy limits for the 25 identities.
        promise_capacities: Useful-copy maximums for each of the 25 identities.
        promise_minimums: Useful-copy minimums for each of the 25 identities.

    Returns:
        True when all physical and useful-copy constraints hold for the
        assignment.
    """

    # Count assigned copies and check both physical capacity and useful-promise
    # requirements.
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
    return physical_ok and promise_ok


def _oracle(
    domains: tuple[int, ...],
    valid: tuple[bool, ...],
    capacities: tuple[int, ...],
    promised: tuple[bool, ...] | None = None,
    promise_capacities: tuple[int, ...] | None = None,
    promise_minimums: tuple[int, ...] | None = None,
) -> tuple[bool, list[int], list[int]]:
    """Enumerate complete assignments and their possible useful identities.

    Fill omitted promise settings, list each present card's choices, and retain
    combinations within all copy limits. Collect supported identities per card
    and mark those that cannot provide a useful copy in any retained assignment.

    Args:
        domains: Identity bit masks for the card positions being checked.
        valid: Flags selecting present cards; absent positions create no demand.
        capacities: Physical copy limits for the 25 identities.
        promised: Optional per-card useful-promise flags; omitted flags default
            to false.
        promise_capacities: Optional useful-copy maximums per identity; omitted
            maximums default to one.
        promise_minimums: Optional useful-copy minimums per identity; omitted
            minimums default to zero.

    Returns:
        A tuple (feasible, masks, duplicate_masks): whether any complete
        assignment exists, supported identity bits per card, and supported
        identities that cannot supply a useful copy. Absent positions have zero
        masks.
    """

    # Enumerate complete assignments and accumulate the useful identities supported by
    # valid ones.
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
        if _assignment_satisfies_capacities(
            assignment,
            rows,
            promised,
            capacities,
            promise_capacities,
            promise_minimums,
        ):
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
    return (
        bool(solutions),
        masks,
        [mask & ~live for mask, live in zip(masks, useful)],
    )


@pytest.mark.jax
def test_ground_domains_removes_an_exhausted_unique_identity() -> None:
    """Check that identities with no remaining copy are removed.

    Offer B5 as an alternative to R1 while only two R1 copies are available.
    Solve the two-card set and check that both cards retain only R1.
    """

    # Exhaust the unique copy and check that no valid card domain retains it.
    red_one = 0
    blue_five = 24
    domains = jnp.asarray(
        [_mask(red_one, blue_five), _mask(red_one)],
        dtype=jnp.uint32,
    )
    valid = jnp.asarray([True, True])
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[red_one].set(2)

    grounded = copy_grounding.ground_domains(domains, valid, capacities)

    assert bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [_mask(red_one), _mask(red_one)]


@pytest.mark.jax
def test_ground_domains_treats_an_empty_frame_as_feasible() -> None:
    """Check that an empty card set has a valid empty assignment.

    Solve arrays with zero card positions and request duplicate masks. Require
    feasibility and empty support, assignment, and duplicate arrays.
    """

    # Solve an empty frame and require the valid empty assignment.
    grounded = copy_grounding.ground_domains(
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
    """Check that absent cards use no copies and publish no identities.

    Supply two nonempty card masks but mark both positions absent with no copies
    available. Check that the set is feasible and that support is zero with both
    assignment entries unset.
    """

    # Populate padding entries and confirm they neither consume copies nor publish
    # support.
    grounded = copy_grounding.ground_domains(
        jnp.asarray([_mask(0), _mask(1)], dtype=jnp.uint32),
        jnp.asarray([False, False]),
        jnp.zeros((25,), dtype=jnp.int8),
    )

    assert bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [0, 0]
    assert grounded.matching.tolist() == [-1, -1]


@pytest.mark.jax
def test_ground_domains_rejects_an_empty_valid_domain() -> None:
    """Check that a present card needs at least one possible identity.

    Solve a two-card set whose first present card has an empty mask. Require
    infeasibility and clear both supported identities and saved assignments.
    """

    # Leave a present card with no possible identity and require infeasibility.
    grounded = copy_grounding.ground_domains(
        jnp.asarray([0, _mask(0)], dtype=jnp.uint32),
        jnp.asarray([True, True]),
        jnp.zeros((25,), dtype=jnp.int8).at[0].set(2),
    )

    assert not bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [0, 0]
    assert grounded.matching.tolist() == [-1, -1]


@pytest.mark.jax
def test_ground_domains_returns_a_deterministic_matching_witness() -> None:
    """Check the exact assignment retained for a constrained pair.

    Give the first card two choices and the second only the first identity, with
    one copy of each. Check that the saved int8 assignment uses the second
    identity for the flexible card.
    """

    # Solve the constrained pair and compare the exact retained identity assignment.
    domains = jnp.asarray([_mask(0, 1), _mask(0)], dtype=jnp.uint32)
    valid = jnp.asarray([True, True])
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[:2].set(1)

    grounded = copy_grounding.ground_domains(domains, valid, capacities)

    assert grounded.matching.dtype == jnp.int8
    assert grounded.matching.tolist() == [1, 0]


@pytest.mark.jax
def test_repair_rebuilds_loads_after_assigned_edges_are_deleted() -> None:
    """Check that repair recalculates copy use after changing identities.

    Start with two exact assignments, then force the first card to take the
    second identity. Repair both positions and check the swapped assignment and
    exact supported masks.
    """

    # Delete assigned possibilities and check that repair rebuilds the resulting copy
    # counts.
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[:2].set(1)
    valid = jnp.asarray([True, True])
    initial = copy_grounding.ground_domains(
        jnp.asarray([_mask(0), _mask(1)], dtype=jnp.uint32),
        valid,
        capacities,
    )
    restricted = jnp.asarray([_mask(1), _mask(0, 1)], dtype=jnp.uint32)

    repaired = copy_grounding.repair_grounding(
        restricted,
        valid,
        capacities,
        initial.feasible,
        initial.matching,
    )

    assert bool(repaired.feasible)
    assert repaired.matching.tolist() == [1, 0]
    assert repaired.identity_masks.tolist() == [_mask(1), _mask(0)]


@pytest.mark.jax
def test_complete_repair_keeps_alternatives_after_all_recipient_slots_change():
    """Keep complete support when a required supplier can change positions.

    A joint ten-slot frame has two possible suppliers in the first hand and
    five newly restricted cards in the recipient hand. Reserving the required
    supplier can displace an old assignment independently of those five changes.
    """
    # Both supplier assignments are valid. Their old witness must not limit the
    # complete consequences of the recipient's new literal information.
    domains = jnp.asarray([3, 3, 0, 0, 0, 4, 8, 16, 32, 64], jnp.uint32)
    valid = jnp.asarray([True, True, False, False, False] + [True] * 5)
    capacities = jnp.zeros(25, jnp.int8).at[:12].set(1)
    previous = jnp.asarray([1, 0, -1, -1, -1, 7, 8, 9, 10, 11], jnp.int8)
    result = copy_grounding.repair_grounding(
        domains, valid, capacities, jnp.asarray(True), previous,
        promised=jnp.asarray([True, True] + [False] * 8),
        promise_minimums=jnp.zeros(25, jnp.int8).at[0].set(1),
    )

    # Either original supplier may satisfy the minimum; every recipient card
    # follows its exact new identity. No attempt allowance is part of knowledge.
    assert bool(result.feasible)
    assert result.identity_masks.tolist() == domains.tolist()
    assert sorted(result.matching[:2].tolist()) == [0, 1]
    assert result.matching[2:].tolist() == [-1, -1, -1, 2, 3, 4, 5, 6]


@pytest.mark.jax
def test_promise_capacity_propagates_exact_and_ambiguous_promises() -> None:
    """Check useful-copy limits for exact and ambiguous promises.

    Repair a pair with one exact promised card and check that it excludes the
    same identity from the other. Solve an ambiguous B4/B5 pair separately and
    check that both cards retain both choices.
    """

    # Combine exact and ambiguous promises and inspect the useful-copy limits they
    # propagate.
    valid = jnp.asarray([True, True])
    promised = jnp.asarray([True, True])
    promise_capacities = jnp.ones((25,), dtype=jnp.int8)
    physical_capacities = jnp.zeros((25,), dtype=jnp.int8).at[:2].set(2)
    exact_domains = jnp.asarray([_mask(0), _mask(0, 1)], dtype=jnp.uint32)
    literal = copy_grounding.ground_domains(
        exact_domains, valid, physical_capacities
    )

    exact = copy_grounding.repair_grounding(
        exact_domains,
        valid,
        physical_capacities,
        literal.feasible,
        literal.matching,
        promised=promised,
        promise_capacities=promise_capacities,
    )

    assert bool(exact.feasible)
    assert exact.identity_masks.tolist() == [_mask(0), _mask(1)]

    blue_four, blue_five = 23, 24
    ambiguous_domain = _mask(blue_four, blue_five)
    ambiguous = copy_grounding.ground_domains(
        jnp.full((2,), ambiguous_domain, dtype=jnp.uint32),
        valid,
        jnp.zeros((25,), dtype=jnp.int8).at[blue_four:].set(1),
        promised=promised,
        promise_capacities=promise_capacities,
    )

    assert bool(ambiguous.feasible)
    assert ambiguous.identity_masks.tolist() == [
        ambiguous_domain,
        ambiguous_domain,
    ]


def _assert_grounding_matches_oracle(
    result, domains, constraints, expected_masks: list[int]
) -> None:
    """Compare feasibility and support with independently listed assignments.

    Enumerate the supplied card set under the same copy and promise constraints.
    Check the solver's feasibility and masks against both the enumerator and the
    explicitly expected masks.

    Args:
        result: GroundedDomains result whose feasibility and support are
            checked.
        domains: Identity bit masks for the card positions being checked.
        constraints: Oracle arguments after domains: valid flags, physical
            capacities, promise flags, useful maximums, and useful minimums.
        expected_masks: Explicit expected identity mask for each card position.
    """

    # Compare the solver’s feasibility and supported identities with independently
    # enumerated assignments.
    expected = _oracle(tuple(map(int, domains)), *constraints)
    assert bool(result.feasible) is expected[0]
    assert result.identity_masks.tolist() == expected[1] == expected_masks


@pytest.mark.jax
def test_promise_minimum_preserves_and_repairs_group_alternatives() -> None:
    """Check that a required useful identity can move between candidates.

    Require one shared identity among two promised cards with different
    alternatives. Check that both candidates stay ambiguous initially, then
    exclude the identity from the first and require it on the second after
    repair.
    """

    # Require a useful identity, change its available candidates, and check repair
    # preserves the alternatives.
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
    constraints = dict(
        promised=promised,
        promise_capacities=promise_capacities,
        promise_minimums=promise_minimums,
    )

    ambiguous = copy_grounding.ground_domains(
        domains,
        valid,
        capacities,
        **constraints,
    )
    oracle_constraints = (
        (True, True),
        tuple(map(int, capacities)),
        (True, True),
        tuple(map(int, promise_capacities)),
        tuple(map(int, promise_minimums)),
    )
    _assert_grounding_matches_oracle(
        ambiguous, domains, oracle_constraints, domains.tolist()
    )

    restricted = domains.at[0].set(_mask(first_other))
    repaired = copy_grounding.repair_grounding(
        restricted,
        valid,
        capacities,
        ambiguous.feasible,
        ambiguous.matching,
        **constraints,
    )
    _assert_grounding_matches_oracle(
        repaired,
        restricted,
        oracle_constraints,
        [_mask(first_other), _mask(question)],
    )


@pytest.mark.jax
def test_promise_capacity_does_not_consume_unpromised_physical_copies() -> None:
    """Check that an ordinary copy can coexist with a useful promise.

    Give two exact cards the same identity with two physical copies available.
    Promise only the first as useful and check that both cards remain possible
    under a one-useful-copy limit.
    """

    # Place an ordinary copy beside a useful promise and retain its independent physical
    # capacity.
    grounded = copy_grounding.ground_domains(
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
    """Check that two useful promises cannot share one useful copy.

    Give two exact cards the same identity and promise both as useful despite a
    useful-copy limit of one. Require infeasibility with cleared support and
    assignments even though two physical copies exist.
    """

    # Request two useful promises from one useful copy and require rejection.
    grounded = copy_grounding.ground_domains(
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
    """Compare every small promise case with complete assignments.

    Enumerate three-card masks and all promised-card flag combinations over
    three identities. Solve the whole batch and compare feasibility, possible
    identities, and duplicate masks with the independent results.
    """

    # Solve the small promise cases and compare each result with exhaustive assignments.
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

    grounded = copy_grounding.ground_domains(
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

    assert grounded.duplicate_identity_masks.tolist() == [
        row[2] for row in expected
    ]


@pytest.mark.jax
def test_promise_repair_matches_fresh_grounding_across_leading_axes() -> None:
    """Check promise repair across game and interpretation dimensions.

    Build a two-by-two collection of card pairs and solve them without promises.
    Add useful promises through repair and compare its support and feasibility
    with a fresh solve of the same shapes.
    """

    # Repair the batched promise states and compare them with fresh solutions at every
    # leading index.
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
    literal = copy_grounding.ground_domains(domains, valid, capacities)

    repaired = copy_grounding.repair_grounding(
        domains,
        valid,
        capacities,
        literal.feasible,
        literal.matching,
        promised=promised,
        promise_capacities=promise_capacities,
    )
    fresh = copy_grounding.ground_domains(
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
    """Check that compilation preserves promise solving and repair.

    Build a pair with useful-copy maximums and a required minimum. Run fresh
    solving and repair with and without JIT, then compare every returned array.
    """

    # Run promise solving and repair eagerly and under JIT, then compare their complete
    # results.
    domains = jnp.asarray([_mask(0), _mask(0, 1)], dtype=jnp.uint32)
    valid = jnp.asarray([True, True])
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[:2].set(2)
    promised = jnp.asarray([True, True])
    promise_capacities = jnp.ones((25,), dtype=jnp.int8)
    promise_minimums = jnp.zeros((25,), dtype=jnp.int8).at[0].set(1)
    literal = copy_grounding.ground_domains(domains, valid, capacities)
    kwargs = {
        "promised": promised,
        "promise_capacities": promise_capacities,
        "promise_minimums": promise_minimums,
    }

    eager = copy_grounding.ground_domains(domains, valid, capacities, **kwargs)
    compiled = jax.jit(copy_grounding.ground_domains)(
        domains, valid, capacities, **kwargs
    )
    eager_repair = copy_grounding.repair_grounding(
        domains,
        valid,
        capacities,
        literal.feasible,
        literal.matching,
        **kwargs,
    )
    compiled_repair = jax.jit(copy_grounding.repair_grounding)(
        domains,
        valid,
        capacities,
        literal.feasible,
        literal.matching,
        **kwargs,
    )

    for actual, expected in zip(
        jax.tree_util.tree_leaves((compiled, compiled_repair)),
        jax.tree_util.tree_leaves((eager, eager_repair)),
    ):
        assert actual.tolist() == expected.tolist()


@pytest.mark.jax
def test_repair_grounding_handles_multiple_deleted_matching_edges() -> None:
    """Check repairs after one, two, or three assignments become invalid.

    Start three card sets with the same exact assignment, then replace different
    numbers of allowed identities. Repair the complete constraints and compare
    each result with a fresh solve.
    """

    # Delete several retained assignments and check repair for each deletion count.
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
    initial = copy_grounding.ground_domains(initial_domains, valid, capacities)

    repaired = copy_grounding.repair_grounding(
        restricted,
        valid,
        capacities,
        initial.feasible,
        initial.matching,
    )
    fresh = copy_grounding.ground_domains(restricted, valid, capacities)

    assert repaired.feasible.tolist() == fresh.feasible.tolist()
    assert repaired.identity_masks.tolist() == fresh.identity_masks.tolist()


@pytest.mark.jax
def test_batched_repair_preserves_complete_support_and_prior_feasibility() -> None:
    """Solve changed rows completely while retaining prior failed contexts."""
    # Change zero through three cards, then keep the final failed row excluded.
    identities = [[0, 1, 2], [3, 1, 2], [3, 4, 2], [3, 4, 5], [3, 4, 5]]
    domain_masks = [
        [_mask(identity) for identity in row] + [_mask(6)] for row in identities
    ]
    result = jax.jit(copy_grounding.repair_grounding)(
        jnp.asarray(domain_masks, dtype=jnp.uint32),
        jnp.asarray([[True, True, True, False]] * 5),
        jnp.ones((5, 25), dtype=jnp.int8),
        jnp.asarray([True, True, True, True, False]),
        jnp.asarray([[0, 1, 2, -1]] * 5, dtype=jnp.int8),
    )
    expected_feasible = [True, True, True, True, False]
    expected_masks = [
        masks[:3] + [0] if feasible else [0] * 4
        for masks, feasible in zip(domain_masks, expected_feasible)
    ]
    expected_matching = [
        row + [-1] if feasible else [-1] * 4
        for row, feasible in zip(identities, expected_feasible)
    ]

    assert result.feasible.tolist() == expected_feasible
    assert result.identity_masks.tolist() == expected_masks
    assert result.matching.tolist() == expected_matching


@pytest.mark.jax
def test_empty_repair_preserves_prior_feasibility_and_result_types() -> None:
    """Check compiled repair of empty rows with different prior feasibility.

    Repair two rows without any card positions and request duplicate support.
    Keep each prior feasibility flag and return empty card arrays with the
    support and assignment types used by ordinary repair results.
    """

    # Compile repair for empty rows and retain their prior feasibility and output types.
    result = jax.jit(
        copy_grounding.repair_grounding,
        static_argnames=("project_duplicate_trash",),
    )(
        jnp.zeros((2, 0), dtype=jnp.uint32),
        jnp.zeros((2, 0), dtype=jnp.bool_),
        jnp.zeros((2, 25), dtype=jnp.int8),
        jnp.asarray([True, False]),
        jnp.zeros((2, 0), dtype=jnp.int32),
        project_duplicate_trash=True,
    )

    assert result.feasible.tolist() == [True, False]
    assert result.identity_masks.shape == (2, 0)
    assert result.identity_masks.dtype == jnp.uint32
    assert result.duplicate_identity_masks.shape == (2, 0)
    assert result.duplicate_identity_masks.dtype == jnp.uint32
    assert result.matching.shape == (2, 0)
    assert result.matching.dtype == jnp.int8


@pytest.mark.jax
def test_repair_finds_complete_cyclic_reassignment() -> None:
    """Find the full cyclic reassignment after every saved edge is deleted."""
    # The saved witness is only a preference; changed domains determine support.
    valid = jnp.ones((3,), dtype=jnp.bool_)
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[:3].set(1)
    initial = copy_grounding.ground_domains(
        jnp.asarray([_mask(0), _mask(1), _mask(2)], dtype=jnp.uint32),
        valid,
        capacities,
    )

    repaired = copy_grounding.repair_grounding(
        jnp.asarray([_mask(1), _mask(2), _mask(0)], dtype=jnp.uint32),
        valid,
        capacities,
        initial.feasible,
        initial.matching,
    )

    assert bool(repaired.feasible)
    assert repaired.identity_masks.tolist() == [2, 4, 1]
    assert repaired.matching.tolist() == [1, 2, 0]


@pytest.mark.jax
def test_ground_domains_removes_an_identity_blocked_by_a_hall_set() -> None:
    """Check copy constraints that require considering several cards.

    Let two cards compete for two identities and offer one of those identities
    to a third card. Check that the third card must take its other identity
    because the first two consume both shared copies.
    """

    # Constrain several cards to a shared identity set and inspect support removed from
    # the other card.
    domains = jnp.asarray(
        [_mask(0, 1), _mask(0, 1), _mask(1, 2)], dtype=jnp.uint32
    )
    valid = jnp.asarray([True, True, True])
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[:3].set(1)

    grounded = copy_grounding.ground_domains(domains, valid, capacities)

    assert bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [
        _mask(0, 1),
        _mask(0, 1),
        _mask(2),
    ]


@pytest.mark.jax
def test_ground_domains_retains_edges_supported_by_paths_and_cycles() -> None:
    """Check identities supported by reassignment chains and cycles.

    Solve one card set with spare copies and another whose cards can exchange
    identities in a cycle. Check that every supplied possibility remains
    supported in both cases.
    """

    # Build reassignment chains and cycles and check that all supported possibilities
    # remain.
    domains = jnp.asarray(
        [
            [[_mask(0, 1), _mask(0, 2), 0]],
            [[_mask(0, 1), _mask(1, 2), _mask(0, 2)]],
        ],
        dtype=jnp.uint32,
    ).reshape((2, 3))
    valid = jnp.asarray([[True, True, False], [True, True, True]])
    capacities = jnp.zeros((2, 25), dtype=jnp.int8).at[:, :3].set(1)

    grounded = copy_grounding.ground_domains(domains, valid, capacities)

    assert grounded.identity_masks.tolist() == domains.tolist()


@pytest.mark.jax
def test_ground_domains_respects_repeated_rank_multiplicities() -> None:
    """Check five ambiguous cards against three ones and two twos.

    Give every card the same two possible identities and set their copy counts
    to three and two. Require a complete assignment while preserving both
    possibilities for every card.
    """

    # Assign five ambiguous cards against the original three-one and two-two copy
    # limits.
    domain = _mask(0, 1)
    domains = jnp.full((5,), domain, dtype=jnp.uint32)
    valid = jnp.ones((5,), dtype=jnp.bool_)
    capacities = (
        jnp.zeros((25,), dtype=jnp.int8)
        .at[:2]
        .set(jnp.asarray([3, 2], dtype=jnp.int8))
    )

    grounded = copy_grounding.ground_domains(domains, valid, capacities)

    assert bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [domain] * 5


@pytest.mark.jax
def test_infeasible_relation_zeros_valid_and_padded_rows() -> None:
    """Check that an impossible card set clears all support rows.

    Require two present cards to share the only copy of one identity and include
    an absent third position. Check that the set is infeasible and all three
    support masks are zero.
    """

    # Make the card relation impossible and require zero support for real and padded
    # rows.
    domains = jnp.asarray([_mask(4), _mask(4), _mask(0, 1)], dtype=jnp.uint32)
    valid = jnp.asarray([True, True, False])
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[4].set(1)

    grounded = copy_grounding.ground_domains(domains, valid, capacities)

    assert not bool(grounded.feasible)
    assert grounded.identity_masks.tolist() == [0, 0, 0]


@pytest.mark.jax
def test_ground_domains_supports_arbitrary_leading_axes() -> None:
    """Check that independent leading dimensions preserve result shapes.

    Build four independent card pairs arranged along two leading axes, each with
    its own copy counts. Solve them together and check feasibility and unchanged
    card-array dimensions.
    """

    # Solve independent frames across extra leading dimensions and inspect the output
    # shapes.
    domains = jnp.asarray(
        [
            [[_mask(0, 1), _mask(0)], [_mask(2), _mask(2, 3)]],
            [[_mask(4), _mask(0, 4)], [_mask(1, 2), _mask(1, 2)]],
        ],
        dtype=jnp.uint32,
    )
    valid = jnp.ones(domains.shape, dtype=jnp.bool_)
    capacities = jnp.zeros((2, 2, 25), dtype=jnp.int8)
    capacities = capacities.at[0, 0, :2].set(
        jnp.asarray([1, 1], dtype=jnp.int8)
    )
    capacities = capacities.at[0, 1, 2:4].set(
        jnp.asarray([1, 1], dtype=jnp.int8)
    )
    capacities = capacities.at[1, 0, [0, 4]].set(1)
    capacities = capacities.at[1, 1, 1:3].set(1)

    grounded = copy_grounding.ground_domains(domains, valid, capacities)

    assert grounded.feasible.tolist() == [[True, True], [True, True]]
    assert grounded.identity_masks.shape == domains.shape


@pytest.mark.jax
def test_ground_domains_matches_independent_small_assignment_oracle() -> None:
    """Compare selected small card sets with direct enumeration.

    Try controlled card sets with different counts and overlapping
    possibilities. Enumerate each set independently and compare the solver's
    feasibility and supported identities.
    """

    # Compare selected small card relations with complete independent enumeration.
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
        grounded = copy_grounding.ground_domains(
            jnp.asarray(raw_domains, dtype=jnp.uint32),
            jnp.asarray(valid),
            jnp.asarray(capacities, dtype=jnp.int8),
        )

        assert bool(grounded.feasible) is expected[0]
        assert grounded.identity_masks.tolist() == expected[1]


@pytest.mark.jax
def test_grounding_matches_all_three_card_unit_capacity_relations() -> None:
    """Compare every three-card case with zero-or-one copy limits.

    Enumerate all nonempty masks over three identities and every zero-or-one
    copy-count combination. Solve the cases together and compare feasibility and
    support with independently enumerated assignments.
    """

    # Enumerate every three-card relation with unit capacities and compare the solver’s
    # support.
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

    grounded = copy_grounding.ground_domains(
        jnp.asarray([domains for domains, _ in cases], dtype=jnp.uint32),
        jnp.ones((len(cases), 3), dtype=jnp.bool_),
        jnp.asarray(full_capacities, dtype=jnp.int8),
    )

    assert grounded.feasible.tolist() == [row[0] for row in expected]
    assert grounded.identity_masks.tolist() == [row[1] for row in expected]


@pytest.mark.jax
def test_ground_domains_has_identical_eager_and_compiled_results() -> None:
    """Check that JIT preserves every card-assignment result.

    Solve two small card sets with and without compilation. Compare all returned
    arrays, including supported identities, feasibility, and the saved
    assignment.
    """

    # Evaluate the same card domains eagerly and under JIT, then compare every result
    # field.
    domains = jnp.asarray(
        [
            [_mask(0, 1), _mask(0), _mask(2)],
            [_mask(0, 1), _mask(1, 2), _mask(0, 2)],
        ],
        dtype=jnp.uint32,
    )
    valid = jnp.ones(domains.shape, dtype=jnp.bool_)
    capacities = jnp.zeros((2, 25), dtype=jnp.int8).at[:, :3].set(1)

    eager = copy_grounding.ground_domains(domains, valid, capacities)
    compiled = jax.jit(copy_grounding.ground_domains)(
        domains, valid, capacities
    )

    for actual, expected in zip(
        jax.tree_util.tree_leaves(compiled),
        jax.tree_util.tree_leaves(eager),
    ):
        assert actual.tolist() == expected.tolist()


@pytest.mark.jax
def test_ground_domains_matches_random_tractable_relations() -> None:
    """Compare random small card sets with direct enumeration.

    Generate 128 reproducible four-card cases with varied copy counts and absent
    positions. Solve the batch and compare feasibility and possible identities
    with complete assignments listed independently.
    """

    # Generate bounded random relations and compare them with exhaustive assignments.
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

    grounded = copy_grounding.ground_domains(
        jnp.asarray([case[0] for case in raw_cases], dtype=jnp.uint32),
        jnp.asarray([case[1] for case in raw_cases], dtype=jnp.bool_),
        jnp.asarray([case[2] for case in raw_cases], dtype=jnp.int8),
    )

    assert grounded.feasible.tolist() == [row[0] for row in expected]
    assert grounded.identity_masks.tolist() == [row[1] for row in expected]


@pytest.mark.jax
def test_public_copy_capacities_subtracts_plays_and_discards() -> None:
    """Check remaining copies after one play and one discard.

    Mark R1 as played and one R2 as discarded. Calculate public copy capacities
    and compare all five red ranks with their expected remaining counts.
    """

    # Record a public play and discard, then inspect the remaining physical copy counts.
    fireworks = jnp.asarray([[1, 0, 0, 0, 0]], dtype=jnp.int8)
    discards = jnp.zeros((1, 25), dtype=jnp.int8).at[0, 1].set(1)

    capacities = copy_grounding.public_copy_capacities(fireworks, discards)

    assert capacities[0, :5].tolist() == [2, 1, 2, 2, 1]
