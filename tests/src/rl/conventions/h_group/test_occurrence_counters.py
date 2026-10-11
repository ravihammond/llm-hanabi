# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compare identity and color bounds with complete small assignments."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import batching, copy_grounding, occurrence_counters
from tests.src.rl.conventions.h_group import test_occurrence_grounding as occurrence_oracle


_A, _B, _C = 0, 20, 10
_A_BIT, _B_BIT, _C_BIT = 1 << _A, 1 << _B, 1 << _C
_ALL = _A_BIT | _B_BIT | _C_BIT


@pytest.mark.jax
def test_game_mapped_color_counts_reset_across_empty_identity_layers():
    """Keep one-color limits exact when neighbouring games use different colors."""
    # Three cards must share a color. Crossing an unused rank five must clear
    # the marker while two cards remain, before the last-card shortcut applies.
    foreign = [1 << identity for identity in (15, 16, 17, 18)]
    domains = jnp.asarray([
        [1, 2 | 32, 4 | 64, 1 << 20] + foreign,
        [32, 64 | 1024, 128 | 2048, 1 << 20] + foreign,
        [1, 32, 64, 1 << 20] + foreign,
    ], jnp.uint32)
    counters = occurrence_counters.Counters(
        jnp.zeros((3, 4), jnp.uint32).at[:, 0].set(7),
        jnp.zeros((3, 4), jnp.uint32).at[:, 0].set(
            occurrence_counters.color_mask((1 << 25) - 1)
        ),
        jnp.zeros((3, 4), jnp.int32).at[:, 0].set(1),
    )
    arguments = (
        domains, jnp.ones_like(domains, jnp.bool_),
        jnp.asarray([(3, 2, 2, 2, 1) * 5] * 3, jnp.int8),
        jnp.ones((3,), jnp.bool_), jnp.full(domains.shape, -1, jnp.int8), counters,
    )

    def repair(domains, valid, capacities, feasible, matching, counters):
        """Apply each game's original color restriction through public repair.

        Args:
            domains: Original literal identities for both hands.
            valid: Occupied frame positions.
            capacities: Physical copies available for each identity.
            feasible: Existing frame feasibility.
            matching: Missing witness requiring exact reconstruction.
            counters: The same game's one-color bound on its first three cards.

        Returns:
            Exact support, feasibility, and a complete assignment per game.
        """
        # Pair geometry identifies the four observer slots without adding a rule.
        pairs = jnp.zeros((*domains.shape[:-1], 4, 4, 25), jnp.uint32)
        return copy_grounding.repair_grounding(
            domains, valid, capacities, feasible, matching,
            incompatibilities=pairs, counters=counters,
        )

    mapped = jax.jit(lambda *values: batching.map_games(repair, *values))
    result = mapped(*arguments)
    assert result.identity_masks.tolist() == [
        [1, 2, 4, 1 << 20] + foreign, [32, 64, 128, 1 << 20] + foreign, [0] * 8,
    ]
    assert result.matching.tolist() == [
        [0, 1, 2, 20, 15, 16, 17, 18], [5, 6, 7, 20, 15, 16, 17, 18], [-1] * 8,
    ]
    assert result.feasible.tolist() == [True, True, False]
    # Reordering games cannot borrow a neighbour's prefix or color allowance.
    order = jnp.asarray([2, 0, 1])
    moved = mapped(*jax.tree.map(lambda value: value[order], arguments))
    for original, reordered in zip(jax.tree.leaves(result), jax.tree.leaves(moved)):
        assert jnp.array_equal(reordered, original[order])


def _frame(width, observer=None):
    """Build a physical H4/H5 frame with at most 243 complete assignments.

    Args:
        width: Observer and neighboring actor hand width.
        observer: Optional observer domains; defaults to three identities each.

    Returns:
        An immutable occurrence case with real Hanabi copy capacities.
    """
    # Separate identity layers exercise forward and reverse checkpoint boundaries.
    observer = [_ALL] * width if observer is None else observer
    actor = [1 << identity for identity in (4, 9, 14, 19, 24)[:width]]
    case = occurrence_oracle._plain_case(
        observer + actor, occurrence_oracle._factor_rows(2 * width, {}),
    )
    return case._replace(capacities=(3, 2, 2, 2, 1) * 5)


def _pair_bank(width):
    """Provide unrestricted pair geometry for an observer hand.

    Args:
        width: Number of observer positions.

    Returns:
        Mutable directed pair exclusions, initially empty.
    """
    # Empty exclusions still convey the exact observer width to public repair.
    return [[[0] * 25 for _ in range(width)] for _ in range(width)]


def _counter_allows(assignment, factors, color_factors=()):
    """Evaluate each bound directly on its complete cohort assignment.

    Args:
        assignment: Complete identities, with -1 in absent slots.
        factors: Triples of position subset, identity mask, and upper bound.
        color_factors: Factor indices that count colors rather than identities.

    Returns:
        Whether all bounds hold, including empty and negative-bound cases.
    """
    # A Python set counts repeated identities once without reproducing the DP.
    return all(
        len({
            identity // 5 if index in color_factors else identity
            for slot, identity in enumerate(assignment)
            if identity >= 0 and positions & (1 << slot)
            and identities & (1 << identity)
        }) <= budget
        for index, (positions, identities, budget) in enumerate(factors)
    )


def _support(case, solutions):
    """Derive ordinary and extra-useful-copy support from complete witnesses.

    Args:
        case: Physical and useful-copy constraints.
        solutions: Complete assignments satisfying every supplied constraint.

    Returns:
        Exact ordinary support and duplicate-trash masks by position.
    """
    support, promotion = [0] * len(case.domains), [0] * len(case.domains)
    for assignment in solutions:
        useful = [0] * 25
        for card, identity in enumerate(assignment):
            if identity >= 0 and case.promised[card] and case.live & (1 << identity):
                useful[identity] += 1
        for card, identity in enumerate(assignment):
            if identity < 0:
                continue
            bit = 1 << identity
            support[card] |= bit
            if not case.live & bit or useful[identity] < case.upper[identity]:
                promotion[card] |= bit
    duplicates = [
        0 if strong else ordinary & ~extra
        for strong, ordinary, extra in zip(case.promised, support, promotion)
    ]
    return support, duplicates


def _assert_repair(case, factors, pairs, *, previous=None, duplicates=False, color_factors=()):
    """Compare public repair with exhaustive assignments and exact projections.

    Args:
        case: Complete physical, useful, and unary occurrence constraints.
        factors: At most four unmarked identity-mask counter triples.
        pairs: Directed pair exclusions, also supplying the observer geometry.
        previous: Optional saved witness that may violate the new counters.
        duplicates: Whether to request extra-useful-copy duplication output.
        color_factors: Factor indices that count colors rather than identities.

    Returns:
        The public result and independently accepted complete assignments.
    """
    worlds, _, _ = occurrence_oracle._oracle(case, pairs)
    solutions = [world for world in worlds if _counter_allows(world, factors, color_factors)]
    support, duplicate_masks = _support(case, solutions)
    padded = tuple(factors) + ((0, 0, 0),) * (4 - len(factors))
    positions, identities, budgets = zip(*padded)
    # The oracle uses explicit factor indices; only the public descriptor is packed.
    identities = jnp.asarray(identities, jnp.uint32)
    for index in color_factors:
        identities = identities.at[index].set(occurrence_counters.color_mask(identities[index]))
    counters = occurrence_counters.Counters(
        jnp.asarray(positions, jnp.uint32), identities,
        jnp.asarray(budgets, jnp.int32),
    )
    previous = (-1,) * len(case.domains) if previous is None else previous
    result = copy_grounding.repair_grounding(
        jnp.asarray(case.domains, jnp.uint32), jnp.asarray(case.valid, jnp.bool_),
        jnp.asarray(case.capacities, jnp.int8), jnp.asarray(True),
        jnp.asarray(previous, jnp.int32),
        promised=jnp.asarray(case.promised, jnp.bool_),
        promise_capacities=jnp.asarray(case.upper, jnp.int8),
        promise_minimums=jnp.asarray(case.minimums, jnp.int8),
        publicly_useful_bits=jnp.uint32(case.live),
        occurrence_masks=jnp.asarray(case.factors, jnp.uint32),
        incompatibilities=jnp.asarray(pairs, jnp.uint32), counters=counters,
        project_duplicate_trash=duplicates,
    )
    assert bool(result.feasible) == bool(solutions)
    assert result.identity_masks.tolist() == support
    if solutions:
        assert tuple(result.matching.tolist()) in solutions
    else:
        assert result.matching.tolist() == [-1] * len(case.domains)
    if duplicates:
        assert result.duplicate_identity_masks.tolist() == duplicate_masks
    else:
        assert result.duplicate_identity_masks is None
    return result, solutions


@pytest.mark.jax
@pytest.mark.parametrize("width", [4, 5])
@pytest.mark.parametrize("with_pairs", [False, True])
def test_overlapping_counters_compose_with_pair_exclusions(width, with_pairs):
    """Require exact projections for overlapping cohorts and optional NANDs.

    Args:
        width: Observer and neighboring actor hand width.
        with_pairs: Whether to conjoin directed binary exclusions.
    """
    case, pairs = _frame(width), _pair_bank(width)
    factors = (
        (0b111, _A_BIT | _B_BIT, 1),
        (((1 << width) - 1) ^ ((1 << (width - 3)) - 1), _B_BIT | _C_BIT, 1),
    )
    # Shared cards couple the two bounds; pair exclusions add a separate operator.
    if with_pairs:
        pairs[0][width - 1][_A] = _C_BIT
        pairs[0][width - 1][_C] = _A_BIT
    _, solutions = _assert_repair(case, factors, pairs)
    unrestricted, _, _ = occurrence_oracle._oracle(case, pairs)
    assert 0 < len(solutions) < len(unrestricted)


@pytest.mark.jax
@pytest.mark.parametrize("width", [4, 5])
def test_repeated_identity_counts_once_and_outside_cards_do_not_count(width):
    """Count one identity for two matching cards, excluding neighboring cards.

    Args:
        width: Observer and neighboring actor hand width.
    """
    identities = [_A, _A, _C, _B, _C][:width]
    case = _frame(width, [1 << identity for identity in identities])
    domains = list(case.domains)
    # Both hands contain B outside the restricted pair of A cards.
    domains[width] = _B_BIT
    case = case._replace(domains=tuple(domains))
    result, solutions = _assert_repair(
        case, ((0b11, _A_BIT | _B_BIT, 1),), _pair_bank(width),
    )
    assert len(solutions) == 1
    assert result.identity_masks.tolist() == list(case.domains)


@pytest.mark.jax
@pytest.mark.parametrize("width", [4, 5])
def test_counter_replaces_saved_witness_and_projects_unary_remainder(width):
    """A consumed budget excludes a later identity while preserving other support.

    Args:
        width: Observer and neighboring actor hand width.
    """
    observer = [_A_BIT, _ALL, _C_BIT, _C_BIT] + ([_B_BIT] if width == 5 else [])
    case = _frame(width, observer)
    previous = tuple([_A, _B, _C, _C] + ([_B] if width == 5 else [])
                     + [4, 9, 14, 19, 24][:width])
    factors, pairs = ((0b11, _A_BIT | _B_BIT, 1),), _pair_bank(width)
    worlds, _, _ = occurrence_oracle._oracle(case, pairs)
    # The old witness is physically sound but fails the newly supplied counter.
    assert previous in worlds
    assert not _counter_allows(previous, factors)
    result, _ = _assert_repair(case, factors, pairs, previous=previous)
    assert result.identity_masks.tolist()[1] == _A_BIT | _C_BIT
    assert tuple(result.matching.tolist()) != previous


@pytest.mark.jax
@pytest.mark.parametrize("width", [4, 5])
def test_counter_terminal_ignores_absent_observer_position(width):
    """Accept a proper occupied subset without charging its absent counter slot.

    Args:
        width: Observer and neighboring actor hand width.
    """
    observer = [_A_BIT | _B_BIT, _A_BIT | _C_BIT] + [_C_BIT] * (width - 3) + [_ALL]
    case = _frame(width, observer)
    valid = list(case.valid)
    # Keep an ambiguous domain in the absent slot to test occupancy normalization.
    valid[width - 1] = False
    case = case._replace(valid=tuple(valid))
    result, solutions = _assert_repair(
        case, (((1 << width) - 1, _A_BIT | _B_BIT, 1),), _pair_bank(width),
    )
    assert solutions
    assert result.identity_masks.tolist()[width - 1] == 0
    assert result.matching.tolist()[width - 1] == -1


@pytest.mark.jax
@pytest.mark.parametrize("budget", [0, -1])
def test_zero_budget_is_unary_exclusion_and_negative_budget_is_false(budget):
    """Preserve exact defensive semantics when no positive counter is needed.

    Args:
        budget: Zero for a unary prohibition, or negative for an impossible bound.
    """
    # Fixed A and B outside the cohort remain legal under its zero budget.
    case = _frame(4, [_ALL, _ALL, _A_BIT, _B_BIT])
    result, solutions = _assert_repair(
        case, ((0b11, _A_BIT | _B_BIT, budget),), _pair_bank(4),
    )
    if budget == 0:
        assert len(solutions) == 1
        assert result.identity_masks.tolist()[:2] == [_C_BIT, _C_BIT]
    else:
        assert not solutions


@pytest.mark.jax
def test_counter_support_preserves_useful_copy_and_dead_absence_projection():
    """Conjoin counters with a strong supplier and project weak-copy duplication."""
    case = _frame(4, [_A_BIT, _A_BIT | _B_BIT, _B_BIT | _C_BIT, _C_BIT])
    minimums = [0] * 25
    # The first A consumes useful capacity; its weak duplicate cannot add a copy.
    minimums[_A] = 1
    case = case._replace(
        promised=(True,) + (False,) * 7, minimums=tuple(minimums),
        live=_A_BIT | _B_BIT,
    )
    result, solutions = _assert_repair(
        case, ((0b111, _A_BIT | _B_BIT, 1),), _pair_bank(4), duplicates=True,
    )
    assert len(solutions) == 1
    assert result.identity_masks.tolist()[:4] == [_A_BIT, _A_BIT, _C_BIT, _C_BIT]
    assert result.duplicate_identity_masks.tolist() == [0, _A_BIT] + [0] * 6


@pytest.mark.jax
def test_four_positive_counters_retain_saturated_radix_sixteen_state():
    """Keep all four consumed bounds live while neutral identities remain."""
    case = _frame(5, [_A_BIT] + [_ALL] * 4)
    # A in slot zero consumes every bound. Three incident cards still remain,
    # so the saturated four-bit counter must survive before unary absorption.
    factors = tuple((cohort, _A_BIT | _B_BIT, 1) for cohort in (15, 7, 13, 11))
    result, solutions = _assert_repair(case, factors, _pair_bank(5))
    assert solutions
    assert result.identity_masks.tolist()[:5] == [_A_BIT] + [_A_BIT | _C_BIT] * 3 + [_ALL]
    assert any(world[:4] == (_A, _C, _C, _C) for world in solutions)


@pytest.mark.jax
def test_counter_descriptor_broadcasts_shared_cohorts_and_distinct_frame_budgets():
    """Keep two frames' feasibility separate when only their counter budgets differ."""
    case = _frame(4, [_A_BIT, _B_BIT, _C_BIT, _C_BIT])
    worlds, _, _ = occurrence_oracle._oracle(case, _pair_bank(4))
    expected = [
        [world for world in worlds if _counter_allows(world, ((0b11, _A_BIT | _B_BIT, budget),))]
        for budget in (1, 2)
    ]
    # Shared cohort leaves broadcast, while each frame retains its own budget.
    counters = occurrence_counters.Counters(
        jnp.asarray([0b11, 0, 0, 0], jnp.uint32),
        jnp.asarray([_A_BIT | _B_BIT, 0, 0, 0], jnp.uint32),
        jnp.asarray([[1, 0, 0, 0], [2, 0, 0, 0]], jnp.int32),
    )
    result = copy_grounding.repair_grounding(
        jnp.broadcast_to(jnp.asarray(case.domains, jnp.uint32), (2, 8)),
        jnp.broadcast_to(jnp.asarray(case.valid, jnp.bool_), (2, 8)),
        jnp.broadcast_to(jnp.asarray(case.capacities, jnp.int8), (2, 25)),
        jnp.ones((2,), jnp.bool_), jnp.full((2, 8), -1, jnp.int32),
        occurrence_masks=jnp.asarray(case.factors, jnp.uint32),
        incompatibilities=jnp.asarray(_pair_bank(4), jnp.uint32), counters=counters,
    )
    assert [bool(solutions) for solutions in expected] == [False, True]
    assert result.feasible.tolist() == [False, True]
    assert result.identity_masks.tolist() == [_support(case, solutions)[0] for solutions in expected]
    assert result.matching.tolist()[0] == [-1] * 8
    assert tuple(result.matching.tolist()[1]) in expected[1]
    assert result.duplicate_identity_masks is None


@pytest.mark.jax
@pytest.mark.parametrize("width", [4, 5])
def test_color_cofactor_keeps_same_color_later_rank_and_rejects_future_color(width):
    """Count repeated ranks of one color once in the last-card cofactor.

    Args:
        width: Observer and neighboring actor hand width.
    """
    # After R1, the last incident card may still be R2, but may not add yellow.
    case = _frame(width, [1, (1 << 1) | (1 << 5)] + [_C_BIT] * (width - 2))
    factors = ((0b11, 1 | (1 << 1) | (1 << 5), 1),)
    result, solutions = _assert_repair(case, factors, _pair_bank(width), color_factors=(0,))
    assert len(solutions) == 1
    assert result.identity_masks.tolist()[:2] == [1, 1 << 1]


@pytest.mark.jax
def test_empty_rank_five_still_resets_color_presence_before_the_next_color():
    """Reject red plus yellow even when the separating rank has no occurrence."""
    # At R1 there are still two incident cards. Skipping the empty R5 edge would
    # mistake Y1 for another red hit, then incorrectly permit same-color Y2.
    case = _frame(4, [1, 1 << 5, 1 << 6, 1 << 20])
    case = case._replace(domains=case.domains[:4] + tuple(1 << i for i in (2, 7, 12, 17)))
    factors = ((0b111, 1 | (1 << 5) | (1 << 6), 1),)
    worlds, _, _ = occurrence_oracle._oracle(case, _pair_bank(4))
    assert len(worlds) == 1
    _, solutions = _assert_repair(case, factors, _pair_bank(4), color_factors=(0,))
    assert not solutions


def _color_reset_merge_frame(width):
    """Correlate two prior color histories with different actor reach subsets.

    Args:
        width: Observer and neighboring actor hand width.

    Returns:
        Physical frame with four complete counter-compatible assignments.
    """
    # R1/Y1 scarcity sends the matching actor card to G3. At the empty Y5 edge,
    # the same observer subset therefore carries different actor subsets.
    observer = [1 | (1 << 5), (1 << 10) | (1 << 15), (1 << 11) | (1 << 16)]
    observer += [1 << identity for identity in (20, 21)[:width - 3]]
    case = _frame(width, observer)
    actor = [1 | (1 << 12), (1 << 5) | (1 << 12)]
    actor += [1 << identity for identity in (22, 23, 24)[:width - 2]]
    capacities = list(case.capacities)
    for identity in (0, 5, 12):
        capacities[identity] = 1
    return case._replace(domains=tuple(observer + actor), capacities=tuple(capacities))


@pytest.mark.jax
@pytest.mark.parametrize("width", [4, 5])
def test_color_reset_merges_equal_keys_without_losing_actor_support_or_witness(width):
    """Union both actor reach words when color reset erases a seen-bit difference.

    Args:
        width: Observer and neighboring actor hand width.
    """
    case = _color_reset_merge_frame(width)
    counted = sum(1 << identity for identity in (0, 5, 10, 11, 15, 16))
    result, solutions = _assert_repair(
        case, ((0b111, counted, 2),), _pair_bank(width), color_factors=(0,),
    )
    # The R-history and Y-history merge after Y5; each permits green or white.
    assert len(solutions) == 4
    assert result.identity_masks.tolist() == list(case.domains)
    assert {world[width:width + 2] for world in solutions} == {(12, 5), (0, 12)}


@pytest.mark.jax
def test_color_and_identity_factors_keep_their_distinct_counting_units():
    """Conjoin one-color support with a separate identity-distinct upper bound."""
    observer = [(1 << rank) | (1 << (5 + rank)) for rank in range(3)] + [_C_BIT]
    case = _frame(4, observer)
    colors = sum(1 << identity for identity in (0, 1, 2, 5, 6, 7))
    factors = ((0b111, colors, 1), (0b11, 1 | (1 << 1) | (1 << 5), 1))
    # Color alone permits R1/R2/R3 or Y1/Y2/Y3. The identity factor excludes
    # the former because it counts R1 and R2 separately, but does not count Y2.
    result, solutions = _assert_repair(case, factors, _pair_bank(4), color_factors=(0,))
    assert len(solutions) == 1
    assert result.identity_masks.tolist()[:4] == [1 << 5, 1 << 6, 1 << 7, _C_BIT]


@pytest.mark.jax
def test_color_descriptor_rejects_unknown_bits_instead_of_erasing_them():
    """Keep malformed identity-mask bits observable to descriptor validation."""
    case = _frame(4, [1, 1 << 1, _C_BIT, _C_BIT])
    # Bit 31 is the public color marker; bit 30 has no descriptor meaning.
    identities = occurrence_counters.color_mask(jnp.uint32((1 << 30) | 1 | (1 << 1) | (1 << 5)))
    counters = occurrence_counters.Counters(
        jnp.asarray([0b11, 0, 0, 0], jnp.uint32),
        jnp.asarray([identities, 0, 0, 0], jnp.uint32), jnp.asarray([1, 0, 0, 0], jnp.int32),
    )
    result = copy_grounding.repair_grounding(
        jnp.asarray(case.domains, jnp.uint32), jnp.asarray(case.valid, jnp.bool_),
        jnp.asarray(case.capacities, jnp.int8), jnp.asarray(True), jnp.full((8,), -1, jnp.int32),
        incompatibilities=jnp.asarray(_pair_bank(4), jnp.uint32), counters=counters,
    )
    assert not bool(result.feasible)
    assert result.identity_masks.tolist() == [0] * 8
    assert result.matching.tolist() == [-1] * 8


@pytest.mark.jax
def test_two_color_factors_preserve_saturated_state_before_neutral_continuation():
    """Keep the largest disjoint-color radix product through neutral later cards."""
    case = _frame(5, [1 << identity for identity in (0, 15, 5, 10, 20)])
    factors = (
        (0b00011, (1 << 0) | (1 << 5), 1),
        (0b11100, (1 << 0) | (1 << 5) | (1 << 10), 2),
    )
    # The factors have radices three and five. After G5 their spent counts are
    # one and two with cleared presence bits, while incident W1 and B1 remain.
    # Both later cards are outside their factors' counted identity masks, so
    # saturation must preserve this physical witness through neutral transitions.
    result, solutions = _assert_repair(
        case, factors, _pair_bank(5), color_factors=(0, 1),
    )
    expected = (0, 15, 5, 10, 20, 4, 9, 14, 19, 24)
    assert solutions == [expected]
    assert result.identity_masks.tolist() == list(case.domains)
    assert result.matching.tolist() == list(expected)
