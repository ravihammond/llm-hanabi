# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check joint identity occurrence constraints through production grounding."""

import itertools
import random
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import batching
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import identity_coverage


def _distinct_occurrences(card_count, groups):
    """Pack permitted identity occurrences for overlapping distinct-card groups.

    Args:
        card_count: Number of fixed card positions in this small frame.
        groups: Packed position sets whose cards must have distinct identities.

    Returns:
        Uint32 occurrence words shaped [25, ceil(2**card_count / 32)].
    """
    # Each factor concerns one identity's occupied positions, not a complete hand.
    words = [0] * max(1, (1 << card_count) // 32)
    for subset in range(1 << card_count):
        if all((subset & group).bit_count() <= 1 for group in groups):
            words[subset // 32] |= 1 << (subset % 32)
    return jnp.asarray([words] * 25, dtype=jnp.uint32)


@pytest.mark.jax
def test_overlapping_distinct_groups_retain_joint_identity_support():
    """Compose overlapping prefix constraints before projecting card identities."""
    # Card zero is A. Distinct pairs (0, 1) and (1, 2) jointly require A, B, A.
    # Ordinary copy limits alone also permit A, A, B and must not replace them.
    result = copy_grounding.ground_domains(
        jnp.asarray([1, 3, 3], dtype=jnp.uint32),
        jnp.ones((3,), dtype=jnp.bool_),
        jnp.zeros((25,), dtype=jnp.int8).at[:2].set(jnp.asarray([2, 1], jnp.int8)),
        occurrence_masks=_distinct_occurrences(3, (0b011, 0b110)),
    )

    assert bool(result.feasible)
    assert result.identity_masks.tolist() == [1, 2, 1]
    assert result.matching.tolist() == [0, 1, 0]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("strong_target", "required_identity", "target_identities", "expected"),
    [(False, 0, 1, False), (True, 0, 1, True),
     (False, 1, 1, True), (False, 1, 2, False)],
)
def test_raw_absence_mode_keeps_original_useful_obligations(
    strong_target, required_identity, target_identities, expected,
):
    """Prepare absence before projection without promoting away an unmet floor.

    Args:
        strong_target: Whether the target already carries a strong promise.
        required_identity: Identity an original strong card must supply.
        target_identities: Raw identities permitted by the target comparison.
        expected: Independently specified complete-query feasibility.
    """
    # The target is A and the other card is B. A weak A cannot satisfy an A
    # floor; an already strong A can, without being charged a second time.
    domains = jnp.asarray([1, 2], dtype=jnp.uint32)
    valid = jnp.ones((2,), dtype=jnp.bool_)
    promised = jnp.asarray([strong_target, True])
    factors = identity_coverage.absence_occurrences(
        jnp.asarray([True, False]), domains, valid,
        target_identities=jnp.uint32(target_identities),
    )
    result = copy_grounding.repair_grounding(
        domains, valid, jnp.ones((25,), dtype=jnp.int8),
        jnp.asarray(True), jnp.asarray([0, 1], dtype=jnp.int8),
        promised=promised, promise_capacities=jnp.ones((25,), dtype=jnp.int8),
        promise_minimums=jnp.zeros((25,), dtype=jnp.int8).at[required_identity].set(1),
        occurrence_masks=factors,
    )

    assert bool(result.feasible) is expected
    assert result.identity_masks.tolist() == ([1, 2] if expected else [0, 0])
    assert result.matching.tolist() == ([0, 1] if expected else [-1, -1])


@pytest.mark.jax
@pytest.mark.parametrize(
    ("upper_b", "visible", "live", "eligible", "strong_target", "expected"),
    [(1, 0, 7, 3, False, 2), (0, 0, 7, 3, False, 0),
     (1, 2, 7, 3, False, 0), (1, 0, 5, 3, False, 0),
     (1, 0, 7, 1, False, 0), (1, 0, 7, 3, True, 2)],
)
def test_prepared_absence_uses_raw_eligibility_and_supplier_context(
    upper_b, visible, live, eligible, strong_target, expected,
):
    """Exclude hidden or visible suppliers without a precomputed absence result.

    Args:
        upper_b: Remaining useful capacity for target alternative B.
        visible: Visible weak-positive identities outside the hidden frame.
        live: Publicly live identities, including the required strong C.
        eligible: Original target eligibility before projecting any support.
        strong_target: Whether the target already consumes its useful copy.
        expected: Literal expected target support after the complete comparison.
    """
    # A weak positive A blocks the target's A; only a live, eligible B with
    # useful room and no visible supplier can survive. Strong C keeps its floor.
    domains = jnp.asarray([3, 1, 4], dtype=jnp.uint32)
    valid = jnp.ones((3,), dtype=jnp.bool_)
    promised = jnp.asarray([strong_target, False, True])
    upper = jnp.ones((25,), dtype=jnp.int8).at[1].set(upper_b)
    restricted, factors = identity_coverage.prepare_absence(
        domains, valid, promised, upper, jnp.asarray([True, False, False]),
        jnp.uint32(eligible), jnp.asarray([0, 1, 0], dtype=jnp.uint32),
        jnp.uint32(visible), jnp.uint32(live),
    )
    result = copy_grounding.repair_grounding(
        restricted, valid, jnp.full((25,), 2, dtype=jnp.int8),
        jnp.asarray(True), jnp.asarray([1, 0, 2], dtype=jnp.int8),
        promised=promised, promise_capacities=upper,
        promise_minimums=jnp.zeros((25,), dtype=jnp.int8).at[2].set(1),
        publicly_useful_bits=jnp.uint32(live), occurrence_masks=factors,
    )

    assert bool(result.feasible) is bool(expected)
    assert result.identity_masks.tolist() == ([expected, 1, 4] if expected else [0, 0, 0])
    assert result.matching.tolist() == ([1, 0, 2] if expected else [-1, -1, -1])

    # The public support-only operation must keep those same supplier rules
    # when it omits assignment reconstruction before compilation.
    absence = identity_coverage.absence_support(
        domains, valid, jnp.full((25,), 2, dtype=jnp.int8), promised, upper,
        jnp.zeros((25,), dtype=jnp.int8).at[2].set(1),
        jnp.asarray(True), jnp.asarray([1, 0, 2], dtype=jnp.int8),
        jnp.asarray([True, False, False]), jnp.uint32(eligible),
        jnp.asarray([0, 1, 0], dtype=jnp.uint32), jnp.uint32(visible), jnp.uint32(live),
    )
    assert int(absence) == expected


class _OccurrenceCase(NamedTuple):
    """Store complete constraints for an independently enumerable test frame.

    Attributes:
        domains: Packed physical card domains.
        valid: Occupied positions, including any padded slots.
        capacities: Twenty-five physical copy ceilings.
        promised: Strong-evidence flags by card.
        upper: Twenty-five useful-copy ceilings.
        minimums: Twenty-five useful-copy floors.
        live: Packed identities that consume useful-copy capacity.
        factors: Twenty-five rows of packed allowed occurrence subsets.
    """

    domains: tuple[int, ...]
    valid: tuple[bool, ...]
    capacities: tuple[int, ...]
    promised: tuple[bool, ...]
    upper: tuple[int, ...]
    minimums: tuple[int, ...]
    live: int
    factors: tuple[tuple[int, ...], ...]


def _factor_rows(card_count, restricted):
    """Pack independently specified allowed subsets for selected identities.

    Args:
        card_count: Static width of the card frame.
        restricted: Mapping from identity to its complete set of allowed subsets.

    Returns:
        Twenty-five immutable packed occurrence rows.
    """
    # Unmentioned identities remain unrestricted, including unused padding bits.
    word_count = max(1, ((1 << card_count) + 31) // 32)
    rows = [(0xFFFFFFFF,) * word_count for _ in range(25)]
    for identity, allowed in restricted.items():
        words = [0] * word_count
        for subset in allowed:
            words[subset // 32] |= 1 << (subset % 32)
        rows[identity] = tuple(words)
    return tuple(rows)


def _plain_case(domains, factors, *, valid=None):
    """Build an unpromised frame with room for each of its first three identities.

    Args:
        domains: Packed card domains over the first three identities.
        factors: Packed identity-local occurrence restrictions.
        valid: Optional occupied-card flags; every position is occupied by default.

    Returns:
        A complete frame ready for public grounding or repair.
    """
    # Generous physical counts isolate relationships from accidental copy deductions.
    count = len(domains)
    return _OccurrenceCase(
        tuple(domains), tuple(valid) if valid is not None else (True,) * count,
        (count,) * 3 + (0,) * 22, (False,) * count,
        (1,) * 25, (0,) * 25, (1 << 25) - 1, factors,
    )


def _assignment_allowed(case, assignment):
    """Check one complete assignment by counting copies and its exact occurrences.

    Args:
        case: Physical, useful, and occurrence constraints for the frame.
        assignment: Identity per position, with -1 for absent positions.

    Returns:
        Whether the assignment satisfies every supplied constraint.
    """
    # This independent oracle counts actual cards instead of reproducing the DP.
    copies, useful, occurrences = [0] * 25, [0] * 25, [0] * 25
    for card, identity in enumerate(assignment):
        if not case.valid[card]:
            continue
        copies[identity] += 1
        useful[identity] += int(case.promised[card] and bool(case.live & (1 << identity)))
        occurrences[identity] |= 1 << card
    for identity, subset in enumerate(occurrences):
        if copies[identity] > case.capacities[identity]:
            return False
        if not case.minimums[identity] <= useful[identity] <= case.upper[identity]:
            return False
        if not case.factors[identity][subset // 32] & (1 << (subset % 32)):
            return False
    return True


def _oracle(case, incompatible=None):
    """Enumerate small complete assignments and independently derive public facts.

    Args:
        case: A small frame with at most five ambiguous positions.
        incompatible: Optional directed observer pair exclusions.

    Returns:
        Complete witnesses, ordinary support, and additional-useful-copy duplication.
    """
    # Fixed or absent positions have one choice, keeping even the ten-slot case tiny.
    choices = [
        tuple(identity for identity in range(25) if mask & (1 << identity))
        if occupied else (-1,)
        for mask, occupied in zip(case.domains, case.valid)
    ]
    solutions = [
        assignment for assignment in itertools.product(*choices)
        if _assignment_allowed(case, assignment)
        and _assignment_obeys_pairs(assignment, incompatible)
    ]
    support, promotion = [0] * len(choices), [0] * len(choices)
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
    return solutions, support, duplicates


def _assignment_obeys_pairs(assignment, incompatible):
    """Check binary restrictions directly on one independently enumerated world.

    Args:
        assignment: Complete identities, with -1 for absent positions.
        incompatible: Optional observer pair exclusion rows.

    Returns:
        Whether every present observer pair satisfies its directed restrictions.
    """
    # Physical-only neighbors still participate in the ordinary copy oracle.
    if incompatible is None:
        return True
    return not any(
        assignment[left] >= 0 and assignment[right] >= 0
        and rows[assignment[left]] & (1 << assignment[right])
        for left, neighbors in enumerate(incompatible)
        for right, rows in enumerate(neighbors)
    )


def _run_case(case, *, previous=None, feasible=True, duplicates=True, incompatible=None):
    """Run a complete occurrence case through public grounding or repair.

    Args:
        case: Complete immutable frame constraints.
        previous: Optional old witness; omitted inputs request fresh grounding.
        feasible: Prior feasibility used only for repair.
        duplicates: Whether to request the optional duplication output.
        incompatible: Optional observer pair exclusions for joint repair.

    Returns:
        The public GroundedDomains result.
    """
    # Both public entry points receive the original relationship bank unchanged.
    arrays = (
        jnp.asarray(case.domains, jnp.uint32),
        jnp.asarray(case.valid, jnp.bool_),
        jnp.asarray(case.capacities, jnp.int8),
    )
    options = dict(
        promised=jnp.asarray(case.promised, jnp.bool_),
        promise_capacities=jnp.asarray(case.upper, jnp.int8),
        promise_minimums=jnp.asarray(case.minimums, jnp.int8),
        publicly_useful_bits=jnp.uint32(case.live),
        occurrence_masks=jnp.asarray(case.factors, jnp.uint32),
        project_duplicate_trash=duplicates,
    )
    if previous is None and incompatible is None:
        return copy_grounding.ground_domains(*arrays, **options)
    if incompatible is not None:
        options["incompatibilities"] = jnp.asarray(incompatible, jnp.uint32)
    if previous is None:
        previous = (-1,) * len(case.domains)
    return copy_grounding.repair_grounding(
        *arrays, jnp.asarray(feasible), jnp.asarray(previous, jnp.int32), **options
    )


def _assert_case(case, *, previous=None, feasible=True, duplicates=True, incompatible=None):
    """Require exact public support and a genuinely satisfying complete witness.

    Args:
        case: Complete occurrence-grounding problem.
        previous: Optional witness to retain or repair.
        feasible: Prior feasibility, which repair cannot restore from false.
        duplicates: Whether duplication should be present in the result.
        incompatible: Optional directed observer pair exclusions.

    Returns:
        The checked public grounding result.
    """
    # Independent complete assignments establish expected support and witness validity.
    solutions, support, duplicated = _oracle(case, incompatible)
    result = _run_case(
        case, previous=previous, feasible=feasible, duplicates=duplicates,
        incompatible=incompatible,
    )
    expected = bool(solutions) and (previous is None or feasible)
    assert bool(result.feasible) == expected
    assert result.identity_masks.tolist() == (support if expected else [0] * len(case.domains))
    if duplicates:
        assert result.duplicate_identity_masks.tolist() == (
            duplicated if expected else [0] * len(case.domains)
        )
    else:
        assert result.duplicate_identity_masks is None
    if expected:
        assert tuple(result.matching.tolist()) in solutions
        normalized = None if previous is None else tuple(
            identity if occupied else -1 for identity, occupied in zip(previous, case.valid)
        )
        if normalized in solutions:
            assert tuple(result.matching.tolist()) == normalized
    else:
        assert result.matching.tolist() == [-1] * len(case.domains)
    return result


def _random_occurrence_case(seed):
    """Generate a bounded arbitrary occurrence problem over three identities.

    Args:
        seed: Fixed seed controlling masks, card evidence, and copy bounds.

    Returns:
        A four-card case small enough for complete independent enumeration.
    """
    # Arbitrary local subset sets exercise relationships beyond all-different factors.
    generator = random.Random(seed)
    factors = _factor_rows(4, {
        identity: {subset for subset in range(16) if generator.randrange(4) != 0}
        for identity in range(3)
    })
    upper = tuple(generator.randrange(2) for _ in range(3))
    return _OccurrenceCase(
        tuple(generator.randrange(1, 8) for _ in range(4)),
        (True, True, True, seed % 4 != 0),
        tuple(generator.randrange(1, 4) for _ in range(3)) + (0,) * 22,
        tuple(generator.choice((False, True)) for _ in range(4)),
        upper + (0,) * 22,
        tuple(limit if generator.randrange(4) == 0 else 0 for limit in upper) + (0,) * 22,
        generator.randrange(8), factors,
    )


@pytest.mark.jax
@pytest.mark.parametrize("duplicates", [False, True])
def test_occurrence_support_matches_independent_complete_assignments(duplicates):
    """Check arbitrary occurrence factors against a tiny exhaustive oracle.

    Args:
        duplicates: Whether to verify the optional additional-useful-copy output.
    """
    # Each frame has at most 81 complete assignments and independently varied factors.
    for seed in range(12):
        _assert_case(_random_occurrence_case(seed), duplicates=duplicates)


@pytest.mark.jax
@pytest.mark.parametrize("relationship", ["equality", "supplier_or"])
def test_relationship_survives_unchanged_marginals_and_a_later_restriction(relationship):
    """Retain a relation that initially changes no individual card mask.

    Args:
        relationship: Equality of two cards or at least one supplier of identity zero.
    """
    # Both relations leave A/B possible on each card until later evidence arrives.
    allowed = {0: {0, 3}, 1: {0, 3}} if relationship == "equality" else {0: {1, 2, 3}}
    case = _plain_case((3, 3), _factor_rows(2, allowed))
    before = _assert_case(case)
    assert before.identity_masks.tolist() == [3, 3]

    # Preserve the same factor bank when one card gains literal identity evidence.
    domains, expected = ((1, 3), [1, 1]) if relationship == "equality" else ((2, 3), [2, 1])
    after = _assert_case(case._replace(domains=domains), previous=before.matching.tolist())
    assert after.identity_masks.tolist() == expected


@pytest.mark.jax
def test_occurrence_repair_preserves_valid_witness_and_prior_failure():
    """Keep a valid complete old witness and never revive prior infeasibility."""
    # The supplied B/B witness differs from a lowest-identity preference but satisfies equality.
    case = _plain_case((3, 3), _factor_rows(2, {0: {0, 3}, 1: {0, 3}}))
    _assert_case(case, previous=(1, 1))
    _assert_case(case, previous=(1, 1), feasible=False)
    _assert_case(case, previous=(0, 1))


@pytest.mark.jax
@pytest.mark.parametrize("allow_empty", [False, True])
def test_empty_frame_still_obeys_its_empty_occurrence_factors(allow_empty):
    """Require the empty occurrence for every identity, even with no cards.

    Args:
        allow_empty: Whether identity zero permits its only possible occurrence.
    """
    # A factor excluding the empty set is inconsistent when there are no cards.
    factors = _factor_rows(0, {0: {0} if allow_empty else set()})
    _assert_case(_plain_case((), factors))


@pytest.mark.jax
@pytest.mark.parametrize("padded", [False, True])
def test_ten_slot_occurrences_cross_word_boundaries_and_ignore_absent_slots(padded):
    """Preserve cross-word relationships with only four ambiguous positions.

    Args:
        padded: Whether the other six positions are absent rather than fixed cards.
    """
    # Partner slots straddle bit five, so their occurrence ordinals occupy different words.
    ambiguous = (0, 4, 5, 9)
    first_pair, second_pair = (1 << 0) | (1 << 5), (1 << 4) | (1 << 9)
    factors = _factor_rows(10, {0: {first_pair, second_pair}, 1: {first_pair, second_pair}})
    domains = tuple(3 if card in ambiguous else 4 for card in range(10))
    valid = tuple(not padded or card in ambiguous for card in range(10))
    case = _plain_case(domains, factors, valid=valid)._replace(capacities=(2, 2, 6) + (0,) * 22)
    before = _assert_case(case)
    narrowed = case._replace(domains=(1,) + domains[1:])
    after = _assert_case(narrowed, previous=before.matching.tolist())
    assert [after.identity_masks.tolist()[card] for card in ambiguous] == [1, 2, 1, 2]


def _sparse_occurrence_games():
    """Build distinct games whose related pairs occupy distant occurrence words.

    Returns:
        Ordinary, narrowed, partially absent, and contradictory ten-slot cases.
    """
    # A and B each occupy either slots 0/5 or slots 4/9. Their occurrence
    # ordinals are 33 and 528; neither relationship belongs to the first word.
    pairs = {(1 << 0) | (1 << 5), (1 << 4) | (1 << 9)}
    factors = _factor_rows(10, {0: pairs, 1: pairs})
    domains = (3, 4, 8, 16, 3, 3, 32, 64, 128, 3)
    base = _plain_case(domains, factors)._replace(
        capacities=(2, 2) + (1,) * 23, promised=(True,) + (False,) * 9,
    )
    narrowed = base._replace(domains=(1,) + domains[1:])
    absent = base._replace(valid=tuple(card in (0, 4, 5, 9) for card in range(10)))
    impossible = base._replace(factors=_factor_rows(10, {0: set(), 1: pairs}))
    return base, narrowed, absent, impossible


@pytest.mark.jax
@pytest.mark.parametrize("keep_previous", [False, True])
def test_mapped_occurrences_keep_original_coordinates_and_independent_answers(keep_previous):
    """Keep distant card relationships independent across reordered games.

    Args:
        keep_previous: Whether each possible game supplies a valid old witness.
    """
    # Complete independent enumeration supplies the answers, including which
    # unpromised partner is duplicated by the positively known first card.
    cases = _sparse_occurrence_games()
    expected = [_oracle(case) for case in cases]
    dtypes = (jnp.uint32, jnp.bool_, jnp.int8, jnp.bool_,
              jnp.int8, jnp.int8, jnp.uint32, jnp.uint32)
    inputs = _OccurrenceCase(*(
        jnp.asarray([getattr(case, field) for case in cases], dtype)
        for field, dtype in zip(_OccurrenceCase._fields, dtypes)
    ))
    previous = jnp.asarray([
        solutions[-1] if keep_previous and solutions else (-1,) * 10
        for solutions, _, _ in expected
    ], jnp.int8)
    repair = jax.jit(lambda frame, old: batching.map_games(
        lambda lane, witness: _run_case(lane, previous=witness), frame, old,
    ))
    result = repair(inputs, previous)
    for game, (solutions, support, duplicates) in enumerate(expected):
        assert bool(result.feasible[game]) == bool(solutions)
        assert result.identity_masks[game].tolist() == support
        assert result.duplicate_identity_masks[game].tolist() == duplicates
        if solutions:
            assert tuple(result.matching[game].tolist()) in solutions
            if keep_previous:
                np.testing.assert_array_equal(result.matching[game], previous[game])
        else:
            assert result.matching[game].tolist() == [-1] * 10

    # A failed neighbour and a change in game order cannot alter another hand.
    order = jnp.asarray([3, 1, 0, 2])
    reordered = repair(jax.tree.map(lambda value: value[order], inputs), previous[order])
    for observed, original in zip(jax.tree.leaves(reordered), jax.tree.leaves(result)):
        np.testing.assert_array_equal(observed, original[order])


@pytest.mark.jax
def test_occurrence_duplication_preserves_existing_minima_and_dead_identities():
    """Require original useful suppliers before testing an extra useful copy."""
    # Equality makes the weak A duplicate its strong supplier; dead C cards charge nothing.
    factors = _factor_rows(4, {
        identity: {subset for subset in range(16) if subset & 3 in (0, 3)}
        for identity in (0, 1)
    })
    case = _plain_case((3, 3, 4, 4), factors)._replace(
        capacities=(2, 2, 2) + (0,) * 22,
        promised=(True, False, True, False),
        upper=(1, 1, 0) + (0,) * 22,
        minimums=(1, 0, 0) + (0,) * 22,
        live=3,
    )
    result = _assert_case(case)
    assert result.identity_masks.tolist() == [1, 1, 4, 4]
    assert result.duplicate_identity_masks.tolist() == [0, 1, 0, 0]

    # Promoting an unpromised target cannot rescue an already unsatisfied minimum.
    impossible = _assert_case(case._replace(promised=(False, False, True, False)))
    assert not bool(impossible.feasible)


@pytest.mark.jax
@pytest.mark.parametrize("observer_width,frame_width", [(2, 4), (4, 8), (5, 5), (5, 10)])
def test_cross_identity_relations_match_complete_assignment_oracle(observer_width, frame_width):
    """Keep pair exclusions exact across physical and useful-copy dependencies.

    Args:
        observer_width: Number of observer slots constrained by pair relations.
        frame_width: Observer and physical-neighbor slots, including padding.
    """
    generator = random.Random(461)
    for sample in range(8):
        # At most five positions are ambiguous, so the independent oracle has
        # at most 243 worlds even when the production frame contains ten cards.
        domains = [generator.randrange(1, 8) for _ in range(min(frame_width, 5))]
        domains += [1 << (3 + index) for index in range(frame_width - len(domains))]
        valid = [True] * frame_width
        valid[1] = sample != 6
        pairs = [[[0] * 25 for _ in range(observer_width)] for _ in range(observer_width)]
        for left in range(observer_width):
            for right in range(left + 1, observer_width):
                for identity in range(3):
                    pairs[left][right][identity] = generator.randrange(8)
        capacities = tuple(generator.randrange(1, 4) for _ in range(3)) + (1,) * 22
        if sample == 0:
            domains[:min(frame_width, 5)] = [7] * min(frame_width, 5)
            capacities = (3, 3, 3) + (1,) * 22
            pairs = [[[0] * 25 for _ in range(observer_width)] for _ in range(observer_width)]
            pairs[0][1][0], pairs[0][1][1] = 2, 1
        factors = _factor_rows(frame_width, {})
        case = _plain_case(domains, factors, valid=valid)._replace(
            capacities=capacities,
            promised=tuple(sample % 2 == 1 and card == 0 for card in range(frame_width)),
            minimums=(int(sample == 3),) + (0,) * 24,
            live=3 if sample == 5 else (1 << 25) - 1,
        )
        _assert_case(case, incompatible=pairs)


@pytest.mark.jax
@pytest.mark.parametrize("hole", [False, True])
def test_cross_identity_relations_keep_ambiguous_actor_occurrences(hole):
    """Keep complete two-hand explanations across sparse and occupied actor slots.

    Args:
        hole: Whether the middle ambiguous actor position is absent.
    """
    # Both hands contain alternatives. The highest actor slot can share A with
    # the first slot or C with the middle slot, but never A with the middle one.
    domains = (3, 6, 1 << 3, 1 << 4, 1 << 5, 3, 1 << 6, 5, 1 << 7, 7)
    cohort = (1 << 7) | (1 << 9)
    factors = _factor_rows(10, {
        0: {subset for subset in range(1 << 10) if subset & cohort != cohort},
    })
    valid = tuple(card != 7 or not hole for card in range(10))
    case = _plain_case(domains, factors, valid=valid)._replace(
        capacities=(3, 2, 2, 2, 1) * 5, promised=(True,) + (False,) * 9,
    )
    pairs = [[[0] * 25 for _ in range(5)] for _ in range(5)]
    pairs[0][1][0] = 1 << 2
    solutions, _, _ = _oracle(case, pairs)
    assert any(world[5] == world[9] == 0 for world in solutions)
    if not hole:
        assert any(world[7] == world[9] == 2 for world in solutions)

    # Enumerating complete hands establishes support and useful-copy answers
    # independently. A valid saved assignment must survive the same repair.
    _assert_case(case, incompatible=pairs)
    _assert_case(case, incompatible=pairs, previous=solutions[-1])


def _staggered_identity_case(profile):
    """Give each observer card a different five-identity color domain.

    Args:
        profile: Fixed color rotation and independent pair-restriction seed.

    Returns:
        Complete occurrence case, directed exclusions and one known valid hand.
    """
    # Distinct colors put different cards' alternatives in different identity
    # layers. Early choices can exclude several later choices without fixing them.
    colors = tuple((card + profile) % 5 for card in range(5))
    domains = tuple(31 << (5 * color) for color in colors)
    fixed = tuple(5 * color for color in range(5))
    case = _plain_case(domains + tuple(1 << identity for identity in fixed),
                       _factor_rows(10, {}))._replace(
        capacities=(3, 2, 2, 2, 1) * 5,
        promised=(True,) + (False,) * 9,
    )
    pairs = [[[0] * 25 for _ in range(5)] for _ in range(5)]
    generator = random.Random(711 + profile)
    for source in range(5):
        for target in range(source + 1, 5):
            for rank in range(5):
                # Never exclude the all-rank-five hand. Every other restriction
                # is independently generated rather than derived from the solver.
                excluded = generator.sample(range(4 if rank == 4 else 5), 2)
                pairs[source][target][5 * colors[source] + rank] = sum(
                    1 << (5 * colors[target] + other) for other in excluded
                )
    preferred = tuple(5 * color + 4 for color in colors) + fixed
    return case, pairs, preferred


@pytest.mark.jax
@pytest.mark.parametrize("profile", [0, 1])
def test_cross_identity_relations_preserve_staggered_five_value_domains(profile):
    """Retain exact support when different cards span different identity layers.

    Args:
        profile: Color order and pair restrictions for this independent case.
    """
    # Enumerate all 3,125 complete observer hands independently. The supplied
    # all-rank-five witness also checks that a valid preferred hand survives.
    case, pairs, preferred = _staggered_identity_case(profile)
    solutions, _, _ = _oracle(case, pairs)
    assert preferred in solutions
    _assert_case(case, incompatible=pairs)
    _assert_case(case, incompatible=pairs, previous=preferred)


@pytest.mark.jax
@pytest.mark.parametrize("identities,fixed", [
    pytest.param((0, 1, 2, 3, 4), (5, 6, 7, 8, 9), id="early-identities"),
    pytest.param((9, 10, 14, 19, 20), (0, 5, 15, 21, 24), id="later-identities"),
])
def test_five_identity_domains_preserve_joint_pair_exclusions(identities, fixed):
    """Retain complete support across early and later identity boundaries.

    Args:
        identities: Five alternatives for every constrained observer card.
        fixed: Exact identities for the five other hidden-frame positions.
    """
    # All five observer cards use the largest supported local domain. The
    # independent oracle visits at most 3,125 assignments, with fixed actor cards.
    # The later case requires nonempty work on both sides of rebuilt boundaries.
    domains = (sum(1 << identity for identity in identities),) * 5
    domains += tuple(1 << identity for identity in fixed)
    pairs = [[[0] * 25 for _ in range(5)] for _ in range(5)]
    for left in range(5):
        for right in range(left + 1, 5):
            first = identities[(left + right) % 5]
            second = identities[(left + right + 1) % 5]
            pairs[left][right][first] = 1 << second
            pairs[left][right][second] = 1 << first

    # Real Hanabi copy multiplicities admit complete hands while excluding
    # some repeated identities independently of the retained pair constraints.
    case = _plain_case(domains, _factor_rows(10, {}))._replace(
        capacities=(3, 2, 2, 2, 1) * 5,
    )
    result = _assert_case(case, incompatible=pairs)
    assert bool(result.feasible)
