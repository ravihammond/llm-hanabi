"""Preserve original evidence reductions through the current shared union.

The removed prefix and keyed-lookup APIs are not restored. These component
tests supply their original prefix or matching-record windows to the canonical
reducer, while independent NumPy operations specify the expected words.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import provenance


_UNION = jax.jit(partial(provenance.union, axis=-1))


def _intersection_from_current_union(values, axis):
    """Read a universal mask restriction through the current union primitive.

    Args:
        values: Original packed words with their declared integer width.
        axis: Original static reduction axis.

    Returns:
        Shared bits, including the all-bits identity for an empty restriction.
    """
    # Current universal laws exclude the union of counterexamples. De Morgan's
    # identity lets the same real reducer keep the old intersection controls.
    return ~provenance.union(~values, axis)


_INTERSECTION = jax.jit(_intersection_from_current_union, static_argnames=('axis',))


def _prefix_windows(words):
    """Supply one original inclusive evidence window for each requested prefix.

    Args:
        words: Original evidence sequences with arbitrary leading game axes.

    Returns:
        Independently requested prefix windows, each ending in the record axis.
    """
    # These are reducer inputs, not another implementation of a production
    # prefix scheduler. Empty and future records contribute the empty set.
    positions = jnp.arange(words.shape[-1])
    included = positions[None, :] <= positions[:, None]
    return jnp.where(included, words[..., None, :], jnp.asarray(0, words.dtype))


def _matching_record_windows(keys, masks, queries, present=None):
    """Supply independently keyed evidence windows to the actual shared reducer.

    Args:
        keys: Original keys with their own broadcastable leading dimensions.
        masks: Original evidence words, optionally shared between frames.
        queries: Original requested keys, including duplicates and negative IDs.
        present: Optional per-frame original record membership flags.

    Returns:
        Words from present matching records, with absent evidence set to zero.
    """
    # The test describes the requested records explicitly. Only production's
    # union combines their words; no removed lookup compiler is reproduced.
    matching = queries[..., :, None] == keys[..., None, :]
    if present is not None:
        matching &= present[..., None, :]
    return jnp.where(matching, masks[..., None, :], jnp.asarray(0, masks.dtype))


@pytest.mark.jax
@pytest.mark.parametrize('dtype,empty_mask', (
    (jnp.uint8, 255), (jnp.uint32, 4294967295), (jnp.int32, -1)))
def test_original_intersections_keep_their_width_and_empty_identity(dtype, empty_mask):
    """Preserve every original integer-width and empty-intersection control.

    Args:
        dtype: Original uint8, uint32 or signed int32 representation.
        empty_mask: Original all-bits word for the absent restriction.
    """
    # Source 311's exact rows share one/two, while columns share six/three/one.
    values = jnp.asarray(((7, 3, 5), (6, 7, 3)), dtype)
    assert _INTERSECTION(values, axis=-1).tolist() == [1, 2]
    assert _INTERSECTION(values, axis=0).tolist() == [6, 3, 1]
    empty = _INTERSECTION(jnp.empty((2, 0), dtype), axis=-1)
    assert empty.tolist() == [empty_mask] * 2
    assert empty.dtype == values.dtype


@pytest.mark.jax
def test_original_zero_and_late_records_keep_their_prefix_and_query_evidence():
    """Retain the original holes, tenth record and repeated requested key order."""
    # Source 314 deliberately puts useful evidence beyond the old eight-row tile.
    keys = jnp.asarray(((3, 7, 3, 9, 7, 3, 9, 7, 3, 7),), jnp.int32)
    masks = jnp.asarray(((0,) * 10, (1, 0, 0, 0, 2, 0, 0, 0, 4, 8)), jnp.uint32)
    queries = jnp.asarray(((7, 0, 3, 7, 9),), jnp.int32)
    present = jnp.ones_like(masks, dtype=jnp.bool_).at[1, 4].set(False)
    np.testing.assert_array_equal(_UNION(_prefix_windows(masks)), (
        (0,) * 10, (1, 1, 1, 1, 3, 3, 3, 3, 7, 15)))
    np.testing.assert_array_equal(_UNION(_matching_record_windows(
        keys, masks, queries, present)), ((0,) * 5, (8, 0, 5, 8, 0)))

    # Reusing the same compiled reduction with an empty bank clears every answer.
    empty = jnp.zeros_like(masks)
    np.testing.assert_array_equal(_UNION(_prefix_windows(empty)), np.zeros((2, 10), np.uint32))
    np.testing.assert_array_equal(_UNION(_matching_record_windows(
        keys, empty, queries, present)), np.zeros((2, 5), np.uint32))


@pytest.mark.jax
@pytest.mark.parametrize('empty_sets', (False, True))
@pytest.mark.parametrize('width', (0, 1, 2, 7, 64, 70))
@pytest.mark.parametrize('leading_shape', ((), (3,), (2, 3)))
def test_original_prefix_windows_match_the_independent_ordered_oracle(
        width, leading_shape, empty_sets):
    """Preserve all 36 original prefix-width, game-axis and empty-bank controls.

    Args:
        width: Original zero through 70 record count.
        leading_shape: Independent original scalar, vector or matrix game axes.
        empty_sets: Whether every original evidence word is empty.
    """
    # Source 315 includes bit 31 and sparse holes in every retained prefix.
    shape = leading_shape + (width,)
    positions = np.arange(np.prod(shape), dtype=np.uint32).reshape(shape)
    masks = np.left_shift(np.uint32(1), positions % np.uint32(32))
    masks = np.where(positions % np.uint32(5) == 0, np.uint32(0), masks)
    if empty_sets:
        masks = np.zeros_like(masks)
    expected = np.bitwise_or.accumulate(masks, axis=-1)
    actual = _UNION(_prefix_windows(jnp.asarray(masks)))
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == jnp.uint32


@pytest.mark.jax
def test_original_shared_words_respect_each_frames_record_presence():
    """Keep both original presence controls despite their shared arbitrary masks."""
    # Source 313 retains negative/large keys and duplicate matches across row 8.
    keys = jnp.asarray((((-1, 5, 5, 50, 5, 99, 99, 0, 5),),), jnp.int32)
    keys = jnp.broadcast_to(keys, (1, 2, 9))
    masks = jnp.asarray((((3, 5, 8, 16, 32, 64, 128, 256, 512),),), jnp.uint32)
    present = jnp.asarray(((
        (False, True, True, True, False, False, False, True, True),
        (True, False, True, False, True, True, False, False, False)),))
    queries = jnp.asarray((((-1, 5, 50, 99),),), jnp.int32)
    observed = _UNION(_matching_record_windows(keys, masks, queries, present))
    np.testing.assert_array_equal(observed, (((0, 525, 16, 0), (3, 40, 0, 64)),))
    assert observed.dtype == jnp.uint32


@pytest.mark.jax
@pytest.mark.parametrize('width', (0, 1, 9, 70))
@pytest.mark.parametrize('pattern', ('none', 'early', 'holes', 'last'))
@pytest.mark.parametrize('broadcast', (False, True))
def test_original_query_windows_match_the_independent_broadcast_oracle(
        width, pattern, broadcast):
    """Keep all 32 original width, activity and independent broadcast controls.

    Args:
        width: Original zero through 70 record count.
        pattern: Original none, first-three, sparse-hole or final-only evidence.
        broadcast: Whether record and requested axes expand independently.
    """
    # Source 312's negative/duplicate keys stay ordinary keys even beside zeros.
    record_shape = (2, 1, width) if broadcast else (width,)
    positions = np.arange(np.prod(record_shape), dtype=np.uint32).reshape(record_shape)
    keys = (positions % np.uint32(5)).astype(np.int32) - 2
    slots = np.arange(width)
    active = {'none': np.zeros(width, bool), 'early': slots < 3,
              'holes': (slots % 4 == 1) & (slots < 13), 'last': slots == width - 1}[pattern]
    masks = np.where(active, np.left_shift(np.uint32(1), positions % np.uint32(32)), np.uint32(0))
    queries = np.asarray((-2, -1, 0, 1, 2, 9), np.int32)
    if broadcast:
        queries = np.broadcast_to(queries, (1, 3, queries.size))
    matches = queries[..., :, None] == keys[..., None, :]
    expected = np.bitwise_or.reduce(np.where(matches, masks[..., None, :], np.uint32(0)), axis=-1)
    actual = _UNION(_matching_record_windows(
        jnp.asarray(keys), jnp.asarray(masks), jnp.asarray(queries)))
    np.testing.assert_array_equal(actual, expected)
