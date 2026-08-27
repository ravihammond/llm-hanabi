"""Exact differentials for the sparse grouped rectangle prototype."""

from __future__ import annotations

import importlib.util
import itertools
from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_ROOT = Path(__file__).parent


def _load(name: str):
    """Load one isolated prototype module."""

    spec = importlib.util.spec_from_file_location(name, _ROOT / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


backend = _load("backend")
current_pair = _load("current_pair")
benchmark = _load("benchmark")
GROUP_COUNT = 18
CAPACITY = 42


def _pack_numpy(values: np.ndarray) -> np.ndarray:
    """Pack Boolean rows with the backend's little-endian convention."""

    word_count = (values.shape[-1] + 31) // 32
    padded = np.pad(values, [(0, 0), (0, word_count * 32 - values.shape[-1])])
    weights = np.left_shift(np.uint32(1), np.arange(32, dtype=np.uint32))
    return np.sum(
        padded.reshape(values.shape[0], word_count, 32).astype(np.uint32)
        * weights,
        axis=-1,
        dtype=np.uint32,
    )


def _random_case(rank: int, seed: int, *, capacity: int = CAPACITY):
    """Return one canonical full-universe random rectangle prefix."""

    rng = np.random.default_rng(seed)
    valid = np.arange(capacity) < rank
    groups = rng.integers(0, GROUP_COUNT, size=capacity, dtype=np.int32)
    masks = rng.integers(
        0, backend.FULL_IDENTITY_MASK + 1, size=(capacity, 4), dtype=np.uint32
    )
    groups[~valid] = 0
    masks[~valid] = 0
    return jnp.asarray(valid), jnp.asarray(groups), jnp.asarray(masks)


def _adversarial_case():
    """Build 42 colliding boxes including dense, empty, and singleton axes."""

    valid = np.ones((CAPACITY,), dtype=np.bool_)
    groups = np.arange(CAPACITY, dtype=np.int32) % GROUP_COUNT
    masks = np.empty((CAPACITY, 4), dtype=np.uint32)
    full = backend.FULL_IDENTITY_MASK
    for row in range(CAPACITY):
        for axis in range(4):
            selector = (row + axis) % 5
            identity = (7 * row + 3 * axis) % 25
            masks[row, axis] = (
                full ^ (1 << identity)
                if selector <= 1
                else full
                if selector == 2
                else 1 << identity
                if selector == 3
                else 0
            )
    return jnp.asarray(valid), jnp.asarray(groups), jnp.asarray(masks)


@cache
def _full_compilers():
    """Return three JIT compilers at the audited historical group width."""

    pair = jax.jit(
        lambda valid, groups, masks: current_pair.compile_current_pair(
            valid, groups, masks, group_count=GROUP_COUNT
        )
    )
    axis = jax.jit(
        lambda valid, groups, masks: backend.compile_axis_bitset_stream(
            valid, groups, masks, group_count=GROUP_COUNT
        )
    )
    tiled = jax.jit(
        lambda valid, groups, masks: backend.compile_tiled_assignment_stream(
            valid, groups, masks, group_count=GROUP_COUNT
        )
    )
    return pair, axis, tiled


def _assert_full_equal(inputs) -> None:
    """Compare both alternatives with the unchanged pair-matmul backend."""

    results = [compiler(*inputs) for compiler in _full_compilers()]
    jax.block_until_ready(results)
    expected = np.asarray(results[0].words)
    for result in results[1:]:
        assert bool(result.valid_input) == bool(results[0].valid_input)
        assert int(result.rectangle_count) == int(results[0].rectangle_count)
        np.testing.assert_array_equal(np.asarray(result.words), expected)


def test_exhaustive_reduced_three_identity_geometry() -> None:
    """Check all 8^4 signed axis-subset rectangles over a 3^4 universe."""

    geometry = backend.make_geometry(identity_count=3, tile_words=2)
    masks = np.asarray(
        list(itertools.product(range(1 << 3), repeat=4)), dtype=np.uint32
    )
    capacity = masks.shape[0]
    valid = jnp.ones((capacity,), dtype=jnp.bool_)
    groups = jnp.arange(capacity, dtype=jnp.int32)
    axis_compile = jax.jit(
        lambda v, g, m: backend._compile_axis_core(v, g, m, geometry, capacity)
    )
    tiled_compile = jax.jit(
        lambda v, g, m: backend._compile_tiled_core(v, g, m, geometry, capacity)
    )
    axis = axis_compile(valid, groups, jnp.asarray(masks))
    tiled = tiled_compile(valid, groups, jnp.asarray(masks))
    jax.block_until_ready((axis, tiled))

    assignment_axes = np.asarray(backend._assignment_axes(3))
    identity_bits = np.left_shift(np.uint32(1), assignment_axes)
    truth = np.all((masks[:, :, None] & identity_bits[None, :, :]) != 0, axis=1)
    expected = _pack_numpy(truth)
    assert bool(axis.valid_input & tiled.valid_input)
    assert int(axis.rectangle_count) == capacity
    np.testing.assert_array_equal(np.asarray(axis.words), expected)
    np.testing.assert_array_equal(np.asarray(tiled.words), expected)


def test_full_random_differential_across_live_ranks() -> None:
    """Compare full 25^4 packed masks across sparse and maximum ranks."""

    for case_id, rank in enumerate((0, 1, 2, 7, 16, 42)):
        _assert_full_equal(_random_case(rank, 20260826 + case_id))


def test_adversarial_rank_42_matches_current_pair() -> None:
    """Keep exactness with dense complements, zero boxes, and group collisions."""

    _assert_full_equal(_adversarial_case())


def test_empty_groups_and_last_word_are_canonical() -> None:
    """Preserve all-zero empty groups and the one-bit final packed word."""

    valid, groups, masks = _random_case(2, 17)
    groups = groups.at[:2].set(jnp.asarray([3, 3], dtype=jnp.int32))
    results = [compiler(valid, groups, masks) for compiler in _full_compilers()]
    jax.block_until_ready(results)
    empty_groups = [group for group in range(GROUP_COUNT) if group != 3]
    for result in results:
        words = np.asarray(result.words)
        assert not np.any(words[empty_groups])
        assert np.all((words[:, -1] & ~backend.LAST_WORD_MASK) == 0)


def test_malformed_prefix_group_and_mask_are_rejected() -> None:
    """Return zero groups for every malformed dynamic-prefix input."""

    valid, groups, masks = _random_case(2, 23)
    mutations = (
        (valid.at[1].set(False).at[2].set(True), groups, masks),
        (valid, groups.at[0].set(GROUP_COUNT), masks),
        (valid, groups, masks.at[0, 0].set(jnp.uint32(1 << 31))),
    )
    for inputs in mutations:
        results = [compiler(*inputs) for compiler in _full_compilers()]
        jax.block_until_ready(results)
        for result in results:
            assert not bool(result.valid_input)
            assert not bool(jnp.any(result.words))


def test_jit_vmap_matches_pair_for_heterogeneous_roots() -> None:
    """Exercise one compiled vmap with ranks 0, 2, 16, and 42."""

    cases = [_random_case(rank, 900 + rank) for rank in (0, 2, 16, 42)]
    batched = tuple(jnp.stack([case[field] for case in cases]) for field in range(3))
    pair, axis, tiled = _full_compilers()
    compilers = [jax.jit(jax.vmap(compiler)) for compiler in (pair, axis, tiled)]
    results = [compiler(*batched) for compiler in compilers]
    jax.block_until_ready(results)
    expected = np.asarray(results[0].words)
    for result in results[1:]:
        np.testing.assert_array_equal(np.asarray(result.words), expected)
        np.testing.assert_array_equal(
            np.asarray(result.valid_input), np.asarray(results[0].valid_input)
        )


def test_benchmark_differentials_never_use_self_as_reference() -> None:
    """Require alternatives to use the identical-input pair baseline."""

    def record(backend_name, mode, words):
        return {
            "backend": backend_name,
            "mode": mode,
            "workload": {"name": "case"},
            "_host_words": np.asarray(words, dtype=np.uint32),
        }

    records = [
        record("current_pair", "single_root", [1, 2]),
        record("axis_bitset_stream", "single_root", [1, 2]),
        record("current_pair", "root_batch_lax_map", [3, 4]),
        record("axis_bitset_stream", "root_batch_vmap", [3, 4]),
        record("tiled_assignment_stream", "root_batch_vmap", [3, 5]),
    ]
    benchmark._mark_differentials(records)
    assert records[0]["exact_match"] is None
    assert records[2]["exact_match"] is None
    assert records[1]["exact_match"] is True
    assert records[3]["exact_match"] is True
    assert records[4]["exact_match"] is False
    assert records[3]["reference_mode"] == "root_batch_lax_map"
