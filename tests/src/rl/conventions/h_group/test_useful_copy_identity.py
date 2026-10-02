# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep physical identity support when useful-copy commitments expire."""

import itertools

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import copy_grounding


@pytest.mark.jax
def test_dead_alternative_preserves_physical_support_and_live_guarantees():
    """Retain dead R2 while reserving at most one useful G2.

    Two strongly supported cards may both be R2 after R2 becomes dead. An
    independently grounded G2 still occupies its physical copy, while at most
    one of the strong cards can reserve the other G2 as useful.
    """
    # The first two cards carry mixed evidence; the third is only literal G2.
    red_two, green_two = 1 << 1, 1 << 11
    pair = red_two | green_two
    domains = jnp.asarray([pair, pair, green_two], dtype=jnp.uint32)
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[1].set(2).at[11].set(2)
    useful_caps = jnp.ones((25,), dtype=jnp.int8).at[1].set(0)
    result = copy_grounding.ground_domains(
        domains, jnp.ones((3,), dtype=jnp.bool_), capacities,
        promised=jnp.asarray([True, True, False]),
        promise_capacities=useful_caps,
        publicly_useful_bits=jnp.uint32(green_two),
        project_duplicate_trash=True,
    )

    # Both strong cards may be dead simultaneously, so G2 has an absence witness.
    assert bool(result.feasible)
    assert result.identity_masks.tolist() == [pair, pair, green_two]
    assert result.duplicate_identity_masks.tolist() == [0, 0, 0]


@pytest.mark.jax
def test_live_minimum_repairs_mixed_cards_and_proves_duplicate_absence():
    """Require one live G2 while keeping the other strong card physically R2.

    The literal witness starts with both strong cards assigned dead R2. Repair
    must move one to G2, preserve the alternative suppliers, and establish that
    the third card's G2 is duplicated under every complete assignment.
    """
    # The live obligation survives even though either supplier may instead be dead.
    red_two, green_two = 1 << 1, 1 << 11
    pair = red_two | green_two
    domains = jnp.asarray([pair, pair, pair], dtype=jnp.uint32)
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[1].set(2).at[11].set(2)
    useful_caps = jnp.ones((25,), dtype=jnp.int8).at[1].set(0)
    minimums = jnp.zeros((25,), dtype=jnp.int8).at[11].set(1)
    literal = copy_grounding.ground_domains(
        domains, jnp.ones((3,), dtype=jnp.bool_), capacities,
    )
    result = copy_grounding.repair_grounding(
        domains, jnp.ones((3,), dtype=jnp.bool_), capacities,
        literal.feasible, literal.matching, max_repairs=3,
        promised=jnp.asarray([True, True, False]),
        promise_capacities=useful_caps, promise_minimums=minimums,
        publicly_useful_bits=jnp.uint32(green_two), project_duplicate_trash=True,
    )

    # R2 retains an absence witness; G2 must have an independently strong supplier.
    assert bool(result.feasible)
    assert result.identity_masks.tolist() == [pair, pair, pair]
    assert result.matching[:2].tolist().count(11) == 1
    assert result.duplicate_identity_masks.tolist() == [0, 0, green_two]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("identity", "physical_copies", "expected"),
    [(1, 2, True), (1, 1, False), (11, 2, False)],
)
def test_dead_assignments_charge_physical_capacity_and_live_ones_charge_both(
    identity, physical_copies, expected,
):
    """Allow repeated dead R2 only while its physical copies remain available.

    Args:
        identity: R2 or G2 assigned to both strongly supported cards.
        physical_copies: Remaining physical copies of that identity.
        expected: Independently specified feasibility under the two capacities.
    """
    # Repeated R2 consumes no useful copies; repeated live G2 always consumes two.
    domains = jnp.full((2,), 1 << identity, dtype=jnp.uint32)
    capacities = jnp.zeros((25,), dtype=jnp.int8).at[identity].set(physical_copies)
    result = copy_grounding.ground_domains(
        domains, jnp.ones((2,), dtype=jnp.bool_), capacities,
        promised=True, publicly_useful_bits=jnp.uint32(1 << 11),
    )

    assert bool(result.feasible) is expected


def _mixed_copy_cases():
    """Build bounded three-card problems with different live-copy obligations.

    Returns:
        Cases containing domains, strong flags, live identities, physical limits,
        useful limits, and useful minimums for three identities.
    """
    # Cross overlapping domains with both dead identities and constrained live ones.
    domains = ((1, 3, 7), (3, 6, 5), (7, 7, 7), (4, 4, 4))
    strengths = ((True, True, False), (False, True, False), (True, True, True))
    limits = (
        ((1, 2, 1), (1, 1, 1), (0, 0, 0)),
        ((2, 2, 2), (1, 1, 1), (0, 0, 1)),
        ((2, 1, 1), (1, 0, 1), (0, 0, 0)),
    )
    return [
        (cards, strong, live, *bounds)
        for cards, strong, live, bounds in itertools.product(
            domains, strengths, (0b110, 0b101), limits
        )
    ]


def _enumerated_copy_support(case):
    """Enumerate tiny physical hands independently of the production matcher.

    Args:
        case: Three-card domains, evidence strength, public usefulness, and limits.

    Returns:
        Feasibility, complete identity support, and duplicate masks per card.
    """
    # Enumerate concrete assignments only in this small, independent test oracle.
    domains, strong, live, capacities, maximums, minimums = case
    possible, absent = [0] * 3, [0] * 3
    feasible = False
    for assignment in itertools.product(range(3), repeat=3):
        if any(not (domains[card] & (1 << identity))
               for card, identity in enumerate(assignment)):
            continue
        physical = [assignment.count(identity) for identity in range(3)]
        useful = [
            sum(strong[card] and identity == assigned and bool(live & (1 << identity))
                for card, assigned in enumerate(assignment))
            for identity in range(3)
        ]
        if any(physical[i] > capacities[i] or not minimums[i] <= useful[i] <= maximums[i]
               for i in range(3)):
            continue
        feasible = True
        for card, identity in enumerate(assignment):
            possible[card] |= 1 << identity
            # Promotion cannot fulfill an unrelated existing useful minimum.
            promoted = useful[identity] + int(bool(live & (1 << identity)))
            if not strong[card] and minimums[identity] == 0 and promoted <= maximums[identity]:
                absent[card] |= 1 << identity
    duplicates = [0 if strong[i] else possible[i] & ~absent[i] for i in range(3)]
    return feasible, possible, duplicates


@jax.jit
def _solve_mixed_copy_cases(domains, strong, live, capacities, maximums, minimums):
    """Compare fresh solving and literal-witness repair in one compiled batch.

    Args:
        domains: Batched three-card identity masks.
        strong: Batched strong-evidence flags for those cards.
        live: Batched publicly live identity masks.
        capacities: Batched physical-copy limits padded to 25 identities.
        maximums: Batched useful-copy upper limits on those identity axes.
        minimums: Batched useful-copy lower limits on those identity axes.

    Returns:
        Fresh and repaired production grounding results for every small case.
    """
    # Reuse a literal witness without importing any oracle knowledge into production.
    valid = jnp.ones(domains.shape, dtype=jnp.bool_)
    options = dict(
        promised=strong, publicly_useful_bits=live,
        promise_capacities=maximums, promise_minimums=minimums,
        project_duplicate_trash=True,
    )
    literal = copy_grounding.ground_domains(domains, valid, capacities)
    fresh = copy_grounding.ground_domains(domains, valid, capacities, **options)
    repaired = copy_grounding.repair_grounding(
        domains, valid, capacities, literal.feasible, literal.matching,
        max_repairs=3, **options,
    )
    return fresh, repaired


@pytest.mark.jax
def test_mixed_live_dead_support_matches_exhaustive_tiny_assignments():
    """Match every supported identity and duplicate against 72 exhaustive cases."""
    # Each selected problem exhausts all 27 concrete hands over three identities.
    cases = _mixed_copy_cases()
    expected = [_enumerated_copy_support(case) for case in cases]
    domains, strong, live, capacities, maximums, minimums = zip(*cases)
    counts = [
        jnp.pad(jnp.asarray(values, dtype=jnp.int8), ((0, 0), (0, 22)))
        for values in (capacities, maximums, minimums)
    ]
    results = _solve_mixed_copy_cases(
        jnp.asarray(domains, dtype=jnp.uint32), jnp.asarray(strong),
        jnp.asarray(live, dtype=jnp.uint32), *counts,
    )

    for result in results:
        assert result.feasible.tolist() == [case[0] for case in expected]
        assert result.identity_masks.tolist() == [case[1] for case in expected]
        assert result.duplicate_identity_masks.tolist() == [case[2] for case in expected]
