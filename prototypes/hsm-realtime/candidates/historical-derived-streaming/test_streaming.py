"""Differential tests for the exact historical derived-relation stream."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest


_HERE = Path(__file__).resolve().parent
_FROZEN = _HERE.parent / "historical-factorized"


def _load(name: str, path: Path):
    """Load one isolated prototype module by file path."""

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


factorized = _load("factorized", _FROZEN / "factorized.py")
adapter = _load("adapter", _FROZEN / "adapter.py")
capture = _load("capture", _FROZEN / "capture.py")
streaming = _load("historical_derived_streaming", _HERE / "streaming.py")


def _pack(values: np.ndarray) -> jax.Array:
    """Pack one exact assignment truth row with the frozen utility."""

    return factorized.dense_mask.pack_words(jnp.asarray(values))


def _empty_value(root_count: int = 5, cut_count: int = 2):
    """Build one canonical fixed-capacity synthetic factorized input."""

    base = np.zeros((factorized.ASSIGNMENT_COUNT,), bool)
    base[:4096] = True
    roots = np.arange(factorized.ROOT_CAPACITY) < root_count
    return factorized.FactorizedHistory(
        _pack(base),
        jnp.zeros((72, 42), dtype=jnp.bool_),
        jnp.zeros((72, 42, 4), dtype=jnp.uint32),
        jnp.zeros((72, 9), dtype=jnp.bool_),
        jnp.full((72,), -1, dtype=jnp.int32),
        jnp.zeros((72,), dtype=jnp.bool_),
        jnp.zeros((72,), dtype=jnp.bool_),
        jnp.zeros((72,), dtype=jnp.int16),
        jnp.zeros((72,), dtype=jnp.int16),
        jnp.zeros((72,), dtype=jnp.int32),
        jnp.asarray(roots),
        jnp.zeros((72,), dtype=jnp.bool_),
        jnp.arange(72, dtype=jnp.int16),
        jnp.full((72,), -1, dtype=jnp.int32),
        jnp.ones((72,), dtype=jnp.bool_),
        jnp.zeros((cut_count, 72), dtype=jnp.bool_),
        jnp.asarray(True),
        jnp.asarray(True),
        jnp.asarray(True),
        jnp.asarray(True),
    )


def _rank_value() -> object:
    """Construct roots at exact live ranks 0, 2, 8, 16, and 42."""

    value = _empty_value()
    rng = np.random.default_rng(20260826)
    valid = np.zeros((72, 42), bool)
    masks = np.zeros((72, 42, 4), np.uint32)
    for root, count in enumerate((0, 2, 8, 16, 42)):
        valid[root, :count] = True
        masks[root, :count] = rng.integers(
            1,
            factorized.FULL_IDENTITY_MASK + 1,
            size=(count, 4),
            dtype=np.uint32,
        )
    source_by_transition = np.full((72,), -1, np.int32)
    source_by_transition[4] = 0
    source_valid = np.zeros((72,), bool)
    source_valid[0] = True
    source_transition = np.zeros((72,), np.int16)
    source_transition[0] = 4
    source_available = np.zeros((72,), np.int16)
    source_available[0] = 5
    source_focus = np.zeros((72,), np.int32)
    source_focus[0] = 7
    return value._replace(
        descriptor_valid=jnp.asarray(valid),
        descriptor_axis_masks=jnp.asarray(masks),
        source_by_transition=jnp.asarray(source_by_transition),
        source_valid=jnp.asarray(source_valid),
        source_transition=jnp.asarray(source_transition),
        source_available=jnp.asarray(source_available),
        source_focus_card=jnp.asarray(source_focus),
    )


def _source_order_value() -> object:
    """Build correlated Two-Save/ordinary Source rows and two matching plays."""

    value = _empty_value(root_count=3, cut_count=2)
    full = np.uint32(factorized.FULL_IDENTITY_MASK)
    valid = np.zeros((72, 42), bool)
    masks = np.zeros((72, 42, 4), np.uint32)
    valid[0, [2, 41]] = True
    masks[0, [2, 41]] = full
    masks[0, 2, 0] = np.uint32(1)
    masks[0, 41, 0] = np.uint32(2)
    axes = np.asarray(factorized.dense_mask.ASSIGNMENT_AXES)
    base = (axes[0] == 0) | (axes[0] == 1)
    source_by_transition = np.full((72,), -1, np.int32)
    source_by_transition[0] = 0
    source_valid = np.zeros((72,), bool)
    source_valid[0] = True
    source_transition = np.zeros((72,), np.int16)
    source_available = np.zeros((72,), np.int16)
    source_available[0] = 1
    source_focus = np.zeros((72,), np.int32)
    source_focus[0] = 7
    root_is_play = np.zeros((72,), bool)
    root_is_play[:2] = True
    played = np.full((72,), -1, np.int32)
    played[:2] = 7
    cuts = np.zeros((2, 72), bool)
    cuts[1, 0] = True
    return value._replace(
        base_words=_pack(base),
        descriptor_valid=jnp.asarray(valid),
        descriptor_axis_masks=jnp.asarray(masks),
        source_by_transition=jnp.asarray(source_by_transition),
        source_valid=jnp.asarray(source_valid),
        source_transition=jnp.asarray(source_transition),
        source_available=jnp.asarray(source_available),
        source_focus_card=jnp.asarray(source_focus),
        root_is_play=jnp.asarray(root_is_play),
        played_stable_card=jnp.asarray(played),
        disabled_by_cut=jnp.asarray(cuts),
    )


def _assert_pass_equal(actual, expected) -> None:
    """Compare every shared observable field of two fixed-cut results."""

    for field in (
        "satisfiable",
        "universal_final_violation",
        "universal_rule_violation",
        "within_capacity",
        "valid_input",
    ):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


def _assert_resolution_equal(actual, expected) -> None:
    """Compare all observable fixed-point fields across result record types."""

    actual_leaves = jax.tree.leaves(actual.resolution)
    expected_leaves = jax.tree.leaves(expected.resolution)
    assert len(actual_leaves) == len(expected_leaves)
    for observed, reference in zip(actual_leaves, expected_leaves):
        np.testing.assert_array_equal(observed, reference)
    np.testing.assert_array_equal(actual.within_capacity, expected.within_capacity)
    np.testing.assert_array_equal(actual.valid_input, expected.valid_input)
    np.testing.assert_array_equal(actual.pass_count, expected.pass_count)


def _captured_value(boundary: int):
    """Capture a seed-zero history and add one meaningful disabled cut."""

    case = capture.capture_case(boundary)
    sources = np.flatnonzero(np.asarray(case.value.source_valid))
    value = case.value
    if sources.size:
        value = value._replace(
            disabled_by_cut=value.disabled_by_cut.at[1, int(sources[0])].set(True)
        )
    return case, value


def test_exhaustive_reduced_sufficiency_identity_matches_frozen_query() -> None:
    """Exhaust every two-world base/focus/good/response/scalar combination."""

    cases = np.asarray(
        [
            (base, focus, good, response, scalar)
            for base in range(4)
            for focus in range(4)
            for good in range(4)
            for response in range(4)
            for scalar in range(2)
        ],
        dtype=np.uint32,
    )

    def evaluate(row):
        base, focus, good, response, scalar_bit = row
        families = jnp.zeros((1, 5, 1), dtype=jnp.uint32)
        families = families.at[0, 0, 0].set(focus)
        families = families.at[0, 3, 0].set(good)
        scalar = jnp.zeros((1, 9), dtype=jnp.bool_).at[0, 8].set(scalar_bit != 0)
        frozen_rule, frozen_final = factorized._query(
            jnp.asarray([base], dtype=jnp.uint32),
            scalar,
            families,
            jnp.asarray([[[response]]], dtype=jnp.uint32),
        )
        _, derived_rule, derived_final = streaming._evaluate_root(
            jnp.asarray([base], dtype=jnp.uint32),
            scalar[0],
            jnp.asarray(True),
            jnp.asarray([focus], dtype=jnp.uint32),
            jnp.asarray([good], dtype=jnp.uint32),
            jnp.asarray([[response]], dtype=jnp.uint32),
        )
        satisfiable = base != 0
        return (
            frozen_rule[0, 0] & satisfiable,
            frozen_final[0, 0] & satisfiable,
            derived_rule[0],
            derived_final[0],
        )

    frozen_rule, frozen_final, derived_rule, derived_final = jax.jit(
        jax.vmap(evaluate)
    )(jnp.asarray(cases))
    jax.block_until_ready((frozen_rule, frozen_final, derived_rule, derived_final))
    np.testing.assert_array_equal(derived_rule, frozen_rule)
    np.testing.assert_array_equal(derived_final, frozen_final)


def test_rank_0_2_8_16_42_compilation_matches_frozen_oracle() -> None:
    """Compare every derived row and fixed-cut output across all rank buckets."""

    value = _rank_value()
    expected_compiled = factorized.compile_factorized_history_bucketed_jit(value)
    actual_compiled = streaming.compile_streaming_history_jit(value)
    pair_compiled = streaming.compile_streaming_history_pair_jit(value)
    expected = factorized.query_compiled_history_jit(
        expected_compiled, value.disabled_by_cut
    )
    actual = streaming.query_derived_history_jit(
        actual_compiled, value.disabled_by_cut
    )
    pair = streaming.query_derived_history_jit(pair_compiled, value.disabled_by_cut)
    jax.block_until_ready(
        (expected_compiled, actual_compiled, pair_compiled, expected, actual, pair)
    )
    families = expected_compiled.family_words
    np.testing.assert_array_equal(
        actual_compiled.effective_focus_words,
        families[:, 0] & ~(families[:, 1] | families[:, 2]),
    )
    np.testing.assert_array_equal(actual_compiled.good_touch_words, families[:, 3])
    np.testing.assert_array_equal(
        actual_compiled.source_words_by_transition,
        families[:, 2] | families[:, 4],
    )
    np.testing.assert_array_equal(
        pair_compiled.effective_focus_words,
        actual_compiled.effective_focus_words,
    )
    np.testing.assert_array_equal(
        pair_compiled.good_touch_words, actual_compiled.good_touch_words
    )
    np.testing.assert_array_equal(
        pair_compiled.source_words_by_transition,
        actual_compiled.source_words_by_transition,
    )
    assert bool(jnp.any(actual_compiled.axis_backend_selected[:5]))
    assert bool(jnp.any(~actual_compiled.axis_backend_selected[:5]))
    assert not bool(jnp.any(pair_compiled.axis_backend_selected))
    _assert_pass_equal(actual, expected)
    _assert_pass_equal(pair, expected)


def test_source_union_disable_and_query_before_add_match_frozen() -> None:
    """Preserve correlated Source union, disabled cuts, and chronological order."""

    value = _source_order_value()
    expected = factorized.evaluate_factorized_history_bucketed(value)
    actual = streaming.evaluate_streaming_history_jit(value)
    jax.block_until_ready((expected, actual))
    _assert_pass_equal(actual, expected)
    assert not bool(actual.universal_rule_violation[0, 0, 1])
    assert bool(actual.universal_rule_violation[0, 1, 1])
    assert not bool(actual.universal_rule_violation[1, 1, 1])


@pytest.mark.parametrize(
    "mutation",
    (
        "copy_certificate",
        "descriptor_fit",
        "illegal_scalar",
        "unguarded_source",
        "source_order",
        "noncanonical_tail",
    ),
)
def test_malformed_inputs_fail_closed(mutation: str) -> None:
    """Reject malformed exact-copy, fit, scalar, Source, and packed inputs."""

    value = _empty_value(root_count=2)
    if mutation == "copy_certificate":
        value = value._replace(shared_base_valid=jnp.asarray(False))
    elif mutation == "descriptor_fit":
        value = value._replace(root_capacity_fit=value.root_capacity_fit.at[0].set(False))
    elif mutation == "illegal_scalar":
        value = value._replace(scalar_violation=value.scalar_violation.at[0, 2].set(True))
    elif mutation == "unguarded_source":
        valid = value.descriptor_valid.at[0, 41].set(True)
        masks = value.descriptor_axis_masks.at[0, 41].set(jnp.uint32(1))
        value = value._replace(descriptor_valid=valid, descriptor_axis_masks=masks)
    elif mutation == "source_order":
        value = value._replace(source_by_transition=value.source_by_transition.at[0].set(0))
    else:
        value = value._replace(
            base_words=value.base_words.at[-1].set(jnp.uint32(0xFFFFFFFF))
        )
    compiled = streaming.compile_streaming_history_jit(value)
    actual = streaming.query_derived_history_jit(compiled, value.disabled_by_cut)
    jax.block_until_ready((compiled, actual))
    assert not bool(actual.valid_input)
    assert not bool(jnp.any(actual.satisfiable))
    assert not bool(jnp.any(actual.universal_rule_violation))
    assert not bool(jnp.any(actual.universal_final_violation))
    assert not bool(jnp.any(compiled.effective_focus_words))
    assert not bool(jnp.any(compiled.good_touch_words))
    assert not bool(jnp.any(compiled.source_words_by_transition))


@pytest.mark.parametrize("boundary", (0, 3, 18, 51, 71))
def test_captured_boundary_matches_frozen_compiled_oracle(boundary: int) -> None:
    """Compare all roots/cuts and retained relations on captured seed-zero plans."""

    _, value = _captured_value(boundary)
    expected_compiled = factorized.compile_factorized_history_bucketed_jit(value)
    actual_compiled = streaming.compile_streaming_history_jit(value)
    expected = factorized.query_compiled_history_jit(
        expected_compiled, value.disabled_by_cut
    )
    actual = streaming.query_derived_history_jit(
        actual_compiled, value.disabled_by_cut
    )
    stage0 = streaming.stage0_pass(actual_compiled)
    expected0 = factorized.query_compiled_history_jit(
        expected_compiled, jnp.zeros((1, 72), dtype=jnp.bool_)
    )
    jax.block_until_ready(
        (expected_compiled, actual_compiled, expected, actual, stage0, expected0)
    )
    families = expected_compiled.family_words
    np.testing.assert_array_equal(
        actual_compiled.effective_focus_words,
        families[:, 0] & ~(families[:, 1] | families[:, 2]),
    )
    np.testing.assert_array_equal(actual_compiled.good_touch_words, families[:, 3])
    np.testing.assert_array_equal(
        actual_compiled.source_words_by_transition, families[:, 2] | families[:, 4]
    )
    _assert_pass_equal(actual, expected)
    _assert_pass_equal(stage0, expected0)


def test_mcvp_captured_boundary_matches_frozen_compiled_oracle() -> None:
    """Preserve enabled MCVP scalar evidence through the fused scan."""

    case = capture.capture_case(18, mcvp_enabled=True)
    expected = factorized.evaluate_factorized_history_bucketed(case.value)
    actual = streaming.evaluate_streaming_history_jit(case.value)
    jax.block_until_ready((expected, actual))
    assert bool(jnp.any(case.value.scalar_violation[:, int(adapter.Classifier.MCVP)]))
    _assert_pass_equal(actual, expected)


def test_b51_two_stage_mistaken_resolution_matches_frozen_oracle() -> None:
    """Derive disabled Sources and Mistaken proofs from the same retained rows."""

    case = capture.capture_case(51)
    expected = jax.jit(adapter._resolve_prepared_bucketed)(
        case.request, case.history, case.value
    )
    actual = streaming.resolve_prepared_streaming_jit(
        case.request, case.history, case.value
    )
    jax.block_until_ready((expected, actual))
    _assert_resolution_equal(actual, expected)


def test_b0_no_positive_shortcut_matches_frozen_pass_zero() -> None:
    """Keep no-positive histories on the exact zero-pass fail-safe branch."""

    case = capture.capture_case(0)
    expected = jax.jit(adapter._resolve_prepared_bucketed)(
        case.request, case.history, case.value
    )
    actual = streaming.resolve_prepared_streaming_jit(
        case.request, case.history, case.value
    )
    jax.block_until_ready((expected, actual))
    _assert_resolution_equal(actual, expected)
    assert int(actual.pass_count) == 0


def test_vmap_width_two_heterogeneous_ranks_matches_scalar_and_frozen() -> None:
    """Preserve exact results across two heterogeneous simultaneous lanes."""

    first = _empty_value(root_count=2)
    second = _rank_value()
    batch = jax.tree.map(lambda left, right: jnp.stack((left, right)), first, second)
    actual = jax.jit(jax.vmap(streaming.evaluate_streaming_history))(batch)
    expected = (
        factorized.evaluate_factorized_history_bucketed(first),
        factorized.evaluate_factorized_history_bucketed(second),
    )
    scalar = (
        streaming.evaluate_streaming_history_jit(first),
        streaming.evaluate_streaming_history_jit(second),
    )
    jax.block_until_ready((actual, expected, scalar))
    for lane in range(2):
        _assert_pass_equal(
            jax.tree.map(lambda value: value[lane], actual),
            expected[lane],
        )
        _assert_pass_equal(
            jax.tree.map(lambda value: value[lane], actual), scalar[lane]
        )
