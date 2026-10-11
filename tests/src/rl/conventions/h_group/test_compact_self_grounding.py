"""Solve one hidden hand in its own numerical space, preserving public frames."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import belief_projection
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import occurrence_counters
from tests.src.rl.conventions.h_group import test_grouped_omission_reuse as owner_cases
from tests.src.rl.conventions.h_group import test_redundancy_projection as cases


@pytest.mark.jax
@pytest.mark.parametrize("constraints", ["plain", "occurrence", "cross"])
def test_support_only_repair_keeps_complete_possibilities_without_assignment(constraints):
    """Omit unused assignment code while preserving exact card possibilities.

    Args:
        constraints: Physical counts, an occurrence restriction, or a pair rule.
    """
    # Three cards permute R1/R2/R3, followed by known R4. The occurrence rule
    # puts R1 in the first two slots; the pair rule excludes the R1/R2 opening.
    occurrences = pairs = None
    expected = [7, 7, 7, 8, 0, 0, 0, 0]
    if constraints != "plain":
        occurrences = jnp.full((25, 8), 0xFFFFFFFF, jnp.uint32)
        occurrences = occurrences.at[0].set(0).at[0, 0].set((1 << 1) | (1 << 2))
        expected[2] = 6
    if constraints == "cross":
        pairs = jnp.zeros((4, 4, 25), jnp.uint32)
        pairs = pairs.at[0, 1, 0].set(1 << 1).at[1, 0, 1].set(1 << 0)
        expected[1] = 5
    result = copy_grounding.repair_grounding(
        jnp.asarray([7, 7, 7, 8, 0, 0, 0, 0], jnp.uint32),
        jnp.arange(8) < 4, jnp.ones((25,), jnp.int8), jnp.bool_(True),
        jnp.full((8,), -1, jnp.int8), occurrence_masks=occurrences,
        incompatibilities=pairs, self_hand_size=4, recover_matching=None,
    )

    # These masks come from the explicit permutations above. A missing witness
    # is deliberately marked absent and must never mean the problem was impossible.
    assert bool(result.feasible)
    np.testing.assert_array_equal(result.identity_masks, expected)
    np.testing.assert_array_equal(result.matching, [-1] * 8)


@pytest.mark.jax
def test_compact_self_grounding_preserves_occurrences_pairs_and_useful_limits():
    """Keep the unique complete assignment while dropping the empty second hand."""
    # Exactly the second card is R1, so the first must be R2. Their pair rule
    # then excludes Y2 from the third card, leaving the unique R2/R1/Y1/G1 hand.
    domains = jnp.asarray([3, 3, 96, 1024, 0, 0, 0, 0], jnp.uint32)
    valid = jnp.arange(8) < 4
    occurrences = jnp.full((25, 8), 0xFFFFFFFF, jnp.uint32)
    occurrences = occurrences.at[0].set(0).at[0, 0].set(1 << 0b0010)
    pairs = jnp.zeros((4, 4, 25), jnp.uint32)
    pairs = pairs.at[0, 2, 1].set(1 << 6).at[2, 0, 6].set(1 << 1)

    # R2 must also satisfy a genuine useful-copy promise. The old preferred hand
    # conflicts with the new facts and must be replaced by the same exact witness.
    result = copy_grounding.repair_grounding(
        domains, valid, jnp.ones((25,), jnp.int8), jnp.asarray(True),
        jnp.asarray([0, 1, 6, 10, -1, -1, -1, -1], jnp.int8),
        promised=jnp.arange(8) == 0,
        promise_minimums=jnp.zeros((25,), jnp.int8).at[1].set(1),
        occurrence_masks=occurrences, incompatibilities=pairs, self_hand_size=4,
    )

    assert bool(result.feasible)
    np.testing.assert_array_equal(result.identity_masks, [2, 1, 32, 1024, 0, 0, 0, 0])
    np.testing.assert_array_equal(result.matching, [1, 0, 5, 10, -1, -1, -1, -1])


@pytest.mark.jax
def test_literal_family_schedule_preserves_every_owner_frame_and_witness():
    """Restore compact SELF answers beside exact foreign-hand answers."""
    # Both owners keep different literal facts. Independent full-frame queries
    # remain the public numerical reference for the restored semantic layout.
    case = cases._Case("literal-families", domains=(3, 3, 4))
    state = cases._projection_inputs(case)[0]
    owner, physical, capacities = cases._literal_arrays(case)
    boundary = belief_projection.prepare_literal_boundary(
        state, owner, physical, capacities,
        jnp.zeros((1, 5), jnp.int8), jnp.zeros((1, 25), jnp.int8),
    )
    frames = boundary.frames
    expected = copy_grounding.ground_domains(frames.domains, frames.valid, frames.capacities)

    # Neither the hand coordinates nor the deterministic matching may change.
    assert boundary.grounded.identity_masks.shape == (1, 2, 2, 10)
    for observed, reference in zip(jax.tree.leaves(boundary.grounded), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(observed, reference)


@pytest.mark.jax
@pytest.mark.parametrize("hand_size", [4, 5])
@pytest.mark.parametrize("constraints", ["plain", "occurrence", "cross"])
def test_compact_self_keeps_preferred_and_canonical_complete_assignments(hand_size, constraints):
    """Preserve exact witnesses across all three numerical solver families.

    Args:
        hand_size: Four- or five-card production hand geometry.
        constraints: Physical counts alone, occurrence factors, or pair exclusions.
    """
    # The first three cards permute R1/R2/R3. Occurrence cases keep R1 in the
    # first two slots; cross cases also exclude the R1/R2 opening pair.
    width = 2 * hand_size
    domains = [7, 7, 7] + [1 << slot for slot in range(3, hand_size)] + [0] * hand_size
    occurrences = pairs = None
    if constraints != "plain":
        occurrences = jnp.full((25, (1 << width) // 32), 0xFFFFFFFF, jnp.uint32)
        occurrences = occurrences.at[0].set(0).at[0, 0].set((1 << 1) | (1 << 2))
    if constraints == "cross":
        pairs = jnp.zeros((hand_size, hand_size, 25), jnp.uint32)
        pairs = pairs.at[0, 1, 0].set(1 << 1).at[1, 0, 1].set(1 << 0)

    # A valid preferred assignment must survive. Without one, the existing
    # complete numerical contract supplies the exact deterministic reference.
    preferred = [1, 0, 2] + list(range(3, hand_size)) + [-1] * hand_size
    for matching in (preferred, [-1] * width):
        arguments = (
            jnp.asarray(domains, jnp.uint32), jnp.arange(width) < hand_size,
            jnp.ones((25,), jnp.int8), jnp.asarray(True), jnp.asarray(matching, jnp.int8),
        )
        options = dict(occurrence_masks=occurrences, incompatibilities=pairs)
        reference = copy_grounding.repair_grounding(*arguments, **options)
        compact = copy_grounding.repair_grounding(*arguments, **options, self_hand_size=hand_size)
        assert bool(compact.feasible)
        for observed, expected in zip(jax.tree.leaves(compact), jax.tree.leaves(reference)):
            np.testing.assert_array_equal(observed, expected)


@pytest.mark.jax
def test_compact_grouped_self_keeps_notes_and_requested_supplier_answers():
    """Apply compact geometry to convention proof and its absence questions."""
    # Y1 stays physically possible, while a visible strong Y1 supplier prevents
    # either requested hidden card from being an independent useful Y1.
    result = grouped_grounding.repair_query_frame(
        *owner_cases._literal_choice_inputs("visible"), self_hand_size=5,
        target_positions=jnp.asarray([0, 2], jnp.int32),
    )

    assert bool(result.complete)
    assert not bool(result.overflow)
    np.testing.assert_array_equal(result.grounding.identity_masks[:3], [39, 39, 39])
    np.testing.assert_array_equal(result.useful_masks, [7, 7])
    np.testing.assert_array_equal(result.grounding.matching[5:], [-1] * 5)
    assert int(result.focus_masks[0]) == 32


@pytest.mark.jax
def test_mixed_hand_families_keep_original_rows_and_foreign_copy_constraints():
    """Solve independent mixed requests with fixed geometries and restore order."""
    # The foreign row comes first and hides another R1, exhausting its only copy.
    # Its first two cards must both be R2; the SELF row can still contain an R1.
    domains = jnp.asarray([
        [3, 3, 4, 8, 1, 16, 32, 64], [3, 3, 4, 8, 0, 0, 0, 0],
    ], jnp.uint32)
    problem = copy_grounding.GroundingProblem(
        domains, domains != 0,
        jnp.broadcast_to(jnp.ones((25,), jnp.int8).at[1].set(2), (2, 25)),
        jnp.zeros_like(domains, jnp.bool_), jnp.ones((2, 25), jnp.int8),
        jnp.zeros((2, 25), jnp.int8), jnp.full((2,), hsm_types.FULL_IDENTITY_MASK),
    )
    result = copy_grounding.repair_hand_frames(
        problem, jnp.ones((2,), jnp.bool_),
        jnp.asarray([[-1] * 8, [0, 1, 2, 3, -1, -1, -1, -1]], jnp.int8),
        self_frames=jnp.asarray([False, True]),
    )

    # Grouping calculations by geometry must not mix their premises or row order.
    np.testing.assert_array_equal(result.feasible, [True, True])
    np.testing.assert_array_equal(result.identity_masks, [
        [2, 2, 4, 8, 1, 16, 32, 64], [3, 3, 4, 8, 0, 0, 0, 0],
    ])
    np.testing.assert_array_equal(result.matching[1], [0, 1, 2, 3, -1, -1, -1, -1])


@pytest.mark.jax
def test_compact_self_color_limit_survives_an_empty_color_boundary():
    """Keep a one-color promise even when no card is assigned at rank five."""
    # R1 and R2 already spend the only allowed color. The last two cards can
    # therefore be R3/R4, but never Y1/Y2 after crossing the unused R5 layer.
    domains = jnp.asarray([1, 2, 36, 72, 0, 0, 0, 0], jnp.uint32)
    counters = occurrence_counters.Counters(
        jnp.asarray([15, 0, 0, 0], jnp.uint32),
        jnp.asarray([occurrence_counters.color_mask(hsm_types.FULL_IDENTITY_MASK), 0, 0, 0]),
        jnp.asarray([1, 0, 0, 0], jnp.int8),
    )
    result = copy_grounding.repair_grounding(
        domains, domains != 0, jnp.ones((25,), jnp.int8), jnp.asarray(True),
        jnp.asarray([0, 1, 5, 6, -1, -1, -1, -1], jnp.int8),
        occurrence_masks=jnp.full((25, 8), 0xFFFFFFFF, jnp.uint32),
        incompatibilities=jnp.zeros((4, 4, 25), jnp.uint32),
        counters=counters, self_hand_size=4,
    )

    assert bool(result.feasible)
    np.testing.assert_array_equal(result.identity_masks, [1, 2, 4, 8, 0, 0, 0, 0])
    np.testing.assert_array_equal(result.matching, [0, 1, 2, 3, -1, -1, -1, -1])
