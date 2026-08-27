"""Fixed-seed correctness tests for the dense physical-mask prototype."""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

import jax.numpy as jnp
import numpy as np

_MODULE_PATH = Path(__file__).with_name("dense_mask.py")
_SPEC = importlib.util.spec_from_file_location("dense_mask", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
dense_mask = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dense_mask)


def _bit_domain(values: list[int]) -> np.uint32:
    return np.uint32(sum(1 << value for value in values))


def _reference_models(
    domains: np.ndarray, residual: np.ndarray, count: int
) -> list[tuple[int, ...]]:
    models: list[tuple[int, ...]] = []
    allowed = [
        [identity for identity in range(25) if domains[axis] & (1 << identity)]
        for axis in range(count)
    ]
    if np.any(residual < 0):
        return models
    for assignment in itertools.product(*allowed):
        used = np.bincount(assignment, minlength=25)
        if np.all(used <= residual):
            models.append(assignment)
    return models


def _prototype_base(
    domains: np.ndarray, residual: np.ndarray, count: int
) -> np.ndarray:
    valid = np.arange(4) < count
    words = dense_mask.build_physical_base(
        jnp.asarray(valid),
        jnp.asarray(domains, dtype=jnp.uint32),
        jnp.asarray(residual, dtype=jnp.int8),
        jnp.asarray(True),
    )
    return np.asarray(dense_mask.unpack_words(words))


def _model_indices(models: list[tuple[int, ...]]) -> set[int]:
    output: set[int] = set()
    for model in models:
        padded = model + (0,) * (4 - len(model))
        index = 0
        for value in padded:
            index = index * 25 + value
        output.add(index)
    return output


def test_word_round_trip_and_last_word_mask() -> None:
    values = np.zeros((dense_mask.ASSIGNMENT_COUNT,), dtype=np.bool_)
    values[[0, 1, 31, 32, dense_mask.ASSIGNMENT_COUNT - 1]] = True
    words = dense_mask.pack_words(jnp.asarray(values))
    np.testing.assert_array_equal(np.asarray(dense_mask.unpack_words(words)), values)
    assert int(np.asarray(words)[-1]) == 1
    assert dense_mask.LAST_WORD_MASK == 1


def test_empty_frontier_has_one_canonical_padded_model() -> None:
    domains = np.zeros((4,), dtype=np.uint32)
    residual = np.full((25,), 3, dtype=np.int8)
    base = _prototype_base(domains, residual, 0)
    assert np.flatnonzero(base).tolist() == [0]


def test_random_small_frontiers_match_complete_enumeration() -> None:
    rng = np.random.default_rng(20260826)
    for count in range(1, 5):
        for _ in range(8):
            domains = np.zeros((4,), dtype=np.uint32)
            for axis in range(count):
                size = int(rng.integers(1, 5))
                identities = rng.choice(8, size=size, replace=False).tolist()
                domains[axis] = _bit_domain(identities)
            residual = rng.integers(0, 4, size=25, dtype=np.int8)
            models = _reference_models(domains, residual, count)
            actual = set(np.flatnonzero(_prototype_base(domains, residual, count)))
            assert actual == _model_indices(models)


def test_negative_residual_empty_domain_and_nonprefix_are_rejected() -> None:
    domains = np.full((4,), _bit_domain([0, 1]), dtype=np.uint32)
    residual = np.full((25,), 3, dtype=np.int8)
    residual[7] = -1
    assert not np.any(_prototype_base(domains, residual, 4))
    domains[1] = 0
    residual[7] = 3
    assert not np.any(_prototype_base(domains, residual, 4))
    words = dense_mask.build_physical_base(
        jnp.asarray([True, False, True, False]),
        jnp.asarray(domains),
        jnp.asarray(residual),
        jnp.asarray(True),
    )
    assert not bool(jnp.any(words != 0))


def test_supported_domains_match_reference_models() -> None:
    domains = np.asarray(
        [_bit_domain([0, 1]), _bit_domain([0, 1]), _bit_domain([1, 2]), 0],
        dtype=np.uint32,
    )
    residual = np.full((25,), 3, dtype=np.int8)
    residual[0] = 1
    residual[1] = 1
    residual[2] = 1
    valid = jnp.asarray([True, True, True, False])
    words = dense_mask.build_physical_base(
        valid, jnp.asarray(domains), jnp.asarray(residual), jnp.asarray(True)
    )
    actual = np.asarray(dense_mask.supported_domains(words, valid))
    models = _reference_models(domains, residual, 3)
    expected = np.zeros((4,), dtype=np.uint32)
    for axis in range(3):
        expected[axis] = _bit_domain(sorted({model[axis] for model in models}))
    np.testing.assert_array_equal(actual, expected)


def test_rectangle_groups_and_historical_reduction_match_scalar_reference() -> None:
    full = np.uint32(dense_mask.FULL_IDENTITY_MASK)
    rectangles = np.asarray(
        [
            [_bit_domain([0]), full, full, full],
            [_bit_domain([1]), _bit_domain([2]), full, full],
            [_bit_domain([0]), _bit_domain([3]), full, full],
        ],
        dtype=np.uint32,
    )
    groups = dense_mask.compile_rectangle_groups(
        jnp.asarray([True, True, True]),
        jnp.asarray([0, 1, 2]),
        jnp.asarray(rectangles),
        group_count=4,
    )
    unpacked = np.asarray(jnp.stack([dense_mask.unpack_words(row) for row in groups]))
    axes = np.asarray(dense_mask.ASSIGNMENT_AXES)
    expected = np.zeros_like(unpacked)
    for rectangle, group in zip(rectangles, [0, 1, 2], strict=True):
        passes = np.all((rectangle[:, None] & (1 << axes)) != 0, axis=0)
        expected[group] |= passes
    np.testing.assert_array_equal(unpacked, expected)

    union = dense_mask.compile_rectangle_union_matmul(
        jnp.asarray([True, True, True]), jnp.asarray(rectangles)
    )
    np.testing.assert_array_equal(
        np.asarray(dense_mask.unpack_words(union)), np.any(expected[:3], axis=0)
    )

    domains = np.asarray([_bit_domain([0, 1]), _bit_domain([2, 3]), 0, 0])
    residual = np.full((25,), 3, dtype=np.int8)
    base = dense_mask.build_physical_base(
        jnp.asarray([True, True, False, False]),
        jnp.asarray(domains),
        jnp.asarray(residual),
        jnp.asarray(True),
    )
    valid_query, sat, universal_rule, universal_final = (
        dense_mask.historical_violation_query(
            base, groups, classifier_count=2
        )
    )
    assert bool(valid_query)
    assert bool(sat)
    assert np.asarray(universal_rule).tolist() == [False, False]
    assert not bool(universal_final)


def test_chronological_source_scan_queries_before_add_and_respects_cuts() -> None:
    source_by_transition = jnp.asarray([0, -1, 1, -1, -1], dtype=jnp.int32)
    source_valid = jnp.asarray([True, True, False, False, False])
    source_literal = jnp.zeros((5,), dtype=jnp.bool_)
    source_transition = jnp.asarray([0, 2, 0, 0, 0], dtype=jnp.int32)
    source_available = jnp.asarray([1, 3, 0, 0, 0], dtype=jnp.int32)
    source_focus = jnp.asarray([7, 7, -1, -1, -1], dtype=jnp.int32)
    words = (
        jnp.zeros((5, dense_mask.WORD_COUNT), dtype=jnp.uint32)
        .at[0, 0]
        .set(1)
        .at[1, 0]
        .set(2)
    )
    root_evaluable = jnp.ones((5,), dtype=jnp.bool_)
    root_is_play = jnp.asarray([True, True, False, True, True])
    root_boundary = jnp.arange(5, dtype=jnp.int32)
    played = jnp.asarray([7, 7, -1, 7, 7], dtype=jnp.int32)
    disabled = jnp.asarray(
        [[False, False, False, False, False], [False, True, False, False, False]]
    )
    output, fragment_ok = dense_mask.chronological_source_masks(
        source_by_transition,
        source_valid,
        source_literal,
        source_transition,
        source_available,
        source_focus,
        words,
        root_evaluable,
        root_is_play,
        root_boundary,
        played,
        disabled,
    )
    assert bool(fragment_ok)
    assert np.asarray(output[:, :, 0]).tolist() == [
        [0, 1, 0, 3, 3],
        [0, 1, 0, 1, 1],
    ]


def test_chronological_source_scan_rejects_literal_or_duplicate_mapping() -> None:
    source_by_transition = jnp.asarray([0, 0], dtype=jnp.int32)
    output, fragment_ok = dense_mask.chronological_source_masks(
        source_by_transition,
        jnp.asarray([True, False]),
        jnp.asarray([True, False]),
        jnp.asarray([0, 0]),
        jnp.asarray([1, 0]),
        jnp.asarray([3, -1]),
        jnp.zeros((2, dense_mask.WORD_COUNT), dtype=jnp.uint32),
        jnp.ones((2,), dtype=jnp.bool_),
        jnp.ones((2,), dtype=jnp.bool_),
        jnp.arange(2),
        jnp.asarray([3, 3]),
        jnp.zeros((1, 2), dtype=jnp.bool_),
    )
    assert not bool(fragment_ok)
    assert not bool(jnp.any(output))


def test_source_scan_rejects_invalid_reference_and_reverse_mismatch() -> None:
    """Reject both directions of malformed transition/Source ownership."""

    common = dict(
        source_literal=jnp.asarray([False]),
        source_transition=jnp.asarray([0]),
        source_available=jnp.asarray([1]),
        source_focus_card=jnp.asarray([3]),
        source_words=(
            jnp.zeros((1, dense_mask.WORD_COUNT), dtype=jnp.uint32)
            .at[0, 0]
            .set(1)
        ),
        root_evaluable=jnp.asarray([False, False]),
        root_is_play=jnp.asarray([False, False]),
        root_boundary=jnp.asarray([0, 1]),
        played_stable_card=jnp.asarray([-1, -1]),
        disabled_by_cut=jnp.zeros((1, 1), dtype=jnp.bool_),
    )
    invalid_output, invalid_ok = dense_mask.chronological_source_masks(
        source_by_transition=jnp.asarray([0, -1]),
        source_valid=jnp.asarray([False]),
        **common,
    )
    assert not bool(invalid_ok)
    assert not bool(jnp.any(invalid_output))

    reverse_output, reverse_ok = dense_mask.chronological_source_masks(
        source_by_transition=jnp.asarray([-1, 0]),
        source_valid=jnp.asarray([True]),
        **common,
    )
    assert not bool(reverse_ok)
    assert not bool(jnp.any(reverse_output))


def test_source_scan_rejects_root_geometry_and_noncanonical_tail() -> None:
    """Make root coordinates and packed tails part of the fragment check."""

    output, fragment_ok = dense_mask.chronological_source_masks(
        jnp.asarray([0]),
        jnp.asarray([True]),
        jnp.asarray([False]),
        jnp.asarray([0]),
        jnp.asarray([1]),
        jnp.asarray([3]),
        jnp.zeros((1, dense_mask.WORD_COUNT), dtype=jnp.uint32).at[0, -1].set(3),
        jnp.asarray([True]),
        jnp.asarray([True]),
        jnp.asarray([1]),
        jnp.asarray([3]),
        jnp.zeros((1, 1), dtype=jnp.bool_),
    )
    assert not bool(fragment_ok)
    assert not bool(jnp.any(output))


def test_grouped_pair_join_matches_row_loop_above_int8_range() -> None:
    """Compare like-for-like six-group outputs with 181 contributing rows."""

    count = 181
    full = np.uint32(dense_mask.FULL_IDENTITY_MASK)
    rectangles = np.full((count, 4), full, dtype=np.uint32)
    groups = np.arange(count, dtype=np.int32) % 6
    valid = np.ones((count,), dtype=np.bool_)
    expected = dense_mask.compile_rectangle_groups(
        jnp.asarray(valid),
        jnp.asarray(groups),
        jnp.asarray(rectangles),
        group_count=6,
    )
    actual, valid_input = dense_mask.compile_rectangle_groups_matmul(
        jnp.asarray(valid),
        jnp.asarray(groups),
        jnp.asarray(rectangles),
        group_count=6,
    )
    assert bool(valid_input)
    np.testing.assert_array_equal(actual, expected)
    assert np.asarray(actual[:, -1]).tolist() == [1] * 6


def test_historical_query_rejects_padding_only_world() -> None:
    """A high padding bit cannot manufacture satisfiability."""

    base = jnp.zeros((dense_mask.WORD_COUNT,), dtype=jnp.uint32).at[-1].set(2)
    grouped = jnp.zeros((2, dense_mask.WORD_COUNT), dtype=jnp.uint32)
    valid, sat, rule, final = dense_mask.historical_violation_query(
        base, grouped, classifier_count=1
    )
    assert not bool(valid)
    assert not bool(sat)
    assert not bool(jnp.any(rule))
    assert not bool(final)
