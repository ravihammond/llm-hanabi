"""PROTOTYPE: exact sparse rectangle compilers for four base-25 axes.

Question: can a live-rank device loop avoid the current dense pair-matmul cost
for historical roots without losing exact grouped packed-mask semantics at the
adversarial rank-42 bound?
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

NUM_AXES = 4
NUM_IDENTITIES = 25
WORD_BITS = 32
FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
DEFAULT_TILE_WORDS = 1024


class PackedGeometry(NamedTuple):
    """Static assignment geometry shared by both exact backends."""

    axis_identity_words: jax.Array
    tiled_assignment_axes: jax.Array
    full_words: jax.Array
    full_identity_mask: jax.Array
    last_word_mask: jax.Array


class PackedGroupResult(NamedTuple):
    """Exact grouped masks plus input-canonicality evidence."""

    words: jax.Array
    valid_input: jax.Array
    rectangle_count: jax.Array


def _assignment_axes(identity_count: int) -> jax.Array:
    """Return four mixed-radix digits for every complete assignment."""

    assignment_count = identity_count**NUM_AXES
    index = jnp.arange(assignment_count, dtype=jnp.int32)
    divisors = jnp.asarray(
        [identity_count**power for power in reversed(range(NUM_AXES))],
        dtype=jnp.int32,
    )
    return ((index[None, :] // divisors[:, None]) % identity_count).astype(
        jnp.uint8
    )


def _pack_boolean_rows(values: jax.Array) -> jax.Array:
    """Pack the last Boolean axis into canonical little-endian uint32 words."""

    width = values.shape[-1]
    word_count = (width + WORD_BITS - 1) // WORD_BITS
    padding = word_count * WORD_BITS - width
    pad_spec = [(0, 0)] * (values.ndim - 1) + [(0, padding)]
    padded = jnp.pad(values, pad_spec)
    word_shape = values.shape[:-1] + (word_count, WORD_BITS)
    bit_weights = jnp.left_shift(
        jnp.uint32(1), jnp.arange(WORD_BITS, dtype=jnp.uint32)
    )
    return jnp.sum(
        padded.reshape(word_shape).astype(jnp.uint32) * bit_weights,
        axis=-1,
        dtype=jnp.uint32,
    )


def make_geometry(
    identity_count: int = NUM_IDENTITIES,
    tile_words: int = DEFAULT_TILE_WORDS,
) -> PackedGeometry:
    """Build immutable packed constants outside the timed compiler path."""

    if not 0 < identity_count <= 31 or tile_words <= 0:
        raise ValueError("prototype geometry is outside uint32 bounds")
    axes = _assignment_axes(identity_count)
    identity = jnp.arange(identity_count, dtype=jnp.uint8)
    axis_words = _pack_boolean_rows(
        axes[:, None, :] == identity[None, :, None]
    )
    assignment_count = identity_count**NUM_AXES
    word_count = (assignment_count + WORD_BITS - 1) // WORD_BITS
    tile_count = (word_count + tile_words - 1) // tile_words
    padded_assignments = tile_count * tile_words * WORD_BITS
    tiled_axes = jnp.pad(
        axes, ((0, 0), (0, padded_assignments - assignment_count))
    ).reshape(NUM_AXES, tile_count, tile_words, WORD_BITS)
    remainder = assignment_count % WORD_BITS
    last_mask = (1 << remainder) - 1 if remainder else (1 << WORD_BITS) - 1
    full_words = jnp.full((word_count,), jnp.uint32(0xFFFFFFFF))
    full_words = full_words.at[-1].set(jnp.uint32(last_mask))
    return PackedGeometry(
        axis_words,
        tiled_axes,
        full_words,
        jnp.uint32((1 << identity_count) - 1),
        jnp.uint32(last_mask),
    )


FULL_GEOMETRY = make_geometry()
ASSIGNMENT_COUNT = NUM_IDENTITIES**NUM_AXES
WORD_COUNT = FULL_GEOMETRY.full_words.size
LAST_WORD_MASK = int(FULL_GEOMETRY.last_word_mask)


def _validate_shapes(valid, groups, masks, geometry, group_count):
    """Reject incompatible static geometry while tracing."""

    capacity = valid.size
    if group_count <= 0:
        raise ValueError("group_count must be positive")
    if valid.shape != (capacity,) or valid.dtype != jnp.bool_:
        raise ValueError("rectangle_valid must be a Boolean vector")
    if groups.shape != (capacity,) or not jnp.issubdtype(groups.dtype, jnp.integer):
        raise ValueError("rectangle_group must be an integer vector")
    if masks.shape != (capacity, NUM_AXES) or masks.dtype != jnp.uint32:
        raise ValueError("rectangle_axis_masks must be uint32 [R,4]")
    if geometry.axis_identity_words.shape[0] != NUM_AXES:
        raise ValueError("axis bitset geometry must have four axes")
    if geometry.full_words.ndim != 1 or geometry.full_words.size <= 0:
        raise ValueError("packed word geometry is invalid")


def _input_status(valid, groups, masks, geometry, group_count):
    """Return canonical-prefix status and the dynamic live rank."""

    count = jnp.sum(valid, dtype=jnp.int32)
    axis = jnp.arange(valid.size, dtype=jnp.int32)
    prefix = jnp.all(valid == (axis < count))
    low_bits = jnp.all(
        ~valid[:, None] | ((masks & ~geometry.full_identity_mask) == 0)
    )
    group_range = jnp.all(
        ~valid | ((groups >= 0) & (groups < group_count))
    )
    return prefix & low_bits & group_range, count


def _axis_allowed_words(allowed, axis, geometry):
    """Build one axis union through the smaller allowed/excluded identity set."""

    identity_count = geometry.axis_identity_words.shape[1]
    allowed_count = jax.lax.population_count(allowed).astype(jnp.int32)
    use_complement = allowed_count > identity_count // 2
    remaining = jnp.where(
        use_complement, geometry.full_identity_mask ^ allowed, allowed
    )
    initial_words = jnp.where(
        use_complement, geometry.full_words, jnp.zeros_like(geometry.full_words)
    )

    def has_bit(state):
        bits, _ = state
        return bits != 0

    def add_bit(state):
        bits, words = state
        low_bit = bits & (jnp.uint32(0) - bits)
        identity = jnp.int32(31) - jax.lax.clz(low_bit).astype(jnp.int32)
        identity_words = geometry.axis_identity_words[axis, identity]
        words = jnp.where(
            use_complement,
            words & ~identity_words,
            words | identity_words,
        )
        return bits & (bits - jnp.uint32(1)), words

    return jax.lax.while_loop(has_bit, add_bit, (remaining, initial_words))[1]


def _axis_rectangle_words(masks, geometry):
    """Intersect four exact prepacked axis unions for one rectangle."""

    def intersect(axis, words):
        return words & _axis_allowed_words(masks[axis], axis, geometry)

    return jax.lax.fori_loop(0, NUM_AXES, intersect, geometry.full_words)


def _compile_axis_core(valid, groups, masks, geometry, group_count):
    """Compile only the live prefix with prepacked axis-identity bitsets."""

    _validate_shapes(valid, groups, masks, geometry, group_count)
    valid_input, count = _input_status(
        valid, groups, masks, geometry, group_count
    )
    initial = jnp.zeros(
        (group_count, geometry.full_words.size), dtype=jnp.uint32
    )

    def add_rectangle(index, grouped):
        group = jnp.clip(groups[index].astype(jnp.int32), 0, group_count - 1)
        words = _axis_rectangle_words(masks[index], geometry)
        return grouped.at[group].set(grouped[group] | words)

    live_count = jnp.where(valid_input, count, jnp.int32(0))
    words = jax.lax.fori_loop(0, live_count, add_rectangle, initial)
    words = words.at[:, -1].set(words[:, -1] & geometry.last_word_mask)
    return PackedGroupResult(
        jnp.where(valid_input, words, jnp.uint32(0)), valid_input, count
    )


def _tiled_rectangle_words(masks, geometry):
    """Evaluate one rectangle in bounded packed-word tiles."""

    tiled_axes = geometry.tiled_assignment_axes
    tile_count = tiled_axes.shape[1]
    tile_words = tiled_axes.shape[2]
    padded = jnp.zeros((tile_count * tile_words,), dtype=jnp.uint32)
    weights = jnp.left_shift(
        jnp.uint32(1), jnp.arange(WORD_BITS, dtype=jnp.uint32)
    )

    def evaluate(tile, words):
        axes = tiled_axes[:, tile]
        identity_bits = jnp.left_shift(jnp.uint32(1), axes.astype(jnp.uint32))
        active = jnp.all((masks[:, None, None] & identity_bits) != 0, axis=0)
        packed = jnp.sum(
            active.astype(jnp.uint32) * weights,
            axis=1,
            dtype=jnp.uint32,
        )
        return jax.lax.dynamic_update_slice(words, packed, (tile * tile_words,))

    padded = jax.lax.fori_loop(0, tile_count, evaluate, padded)
    words = padded[: geometry.full_words.size]
    return words.at[-1].set(words[-1] & geometry.last_word_mask)


def _compile_tiled_core(valid, groups, masks, geometry, group_count):
    """Compile the live prefix by tiled assignment evaluation and segment OR."""

    _validate_shapes(valid, groups, masks, geometry, group_count)
    valid_input, count = _input_status(
        valid, groups, masks, geometry, group_count
    )
    initial = jnp.zeros(
        (group_count, geometry.full_words.size), dtype=jnp.uint32
    )

    def add_rectangle(index, grouped):
        group = jnp.clip(groups[index].astype(jnp.int32), 0, group_count - 1)
        words = _tiled_rectangle_words(masks[index], geometry)
        return grouped.at[group].set(grouped[group] | words)

    live_count = jnp.where(valid_input, count, jnp.int32(0))
    words = jax.lax.fori_loop(0, live_count, add_rectangle, initial)
    return PackedGroupResult(
        jnp.where(valid_input, words, jnp.uint32(0)), valid_input, count
    )


def compile_axis_bitset_stream(
    rectangle_valid,
    rectangle_group,
    rectangle_axis_masks,
    *,
    group_count: int,
) -> PackedGroupResult:
    """Compile exact groups with a dynamic live-rank axis-bitset loop."""

    return _compile_axis_core(
        rectangle_valid,
        rectangle_group,
        rectangle_axis_masks,
        FULL_GEOMETRY,
        group_count,
    )


def compile_tiled_assignment_stream(
    rectangle_valid,
    rectangle_group,
    rectangle_axis_masks,
    *,
    group_count: int,
) -> PackedGroupResult:
    """Compile exact groups with live rectangles and bounded assignment tiles."""

    return _compile_tiled_core(
        rectangle_valid,
        rectangle_group,
        rectangle_axis_masks,
        FULL_GEOMETRY,
        group_count,
    )


compile_axis_bitset_stream_jit = partial(
    jax.jit, static_argnames=("group_count",)
)(compile_axis_bitset_stream)
compile_tiled_assignment_stream_jit = partial(
    jax.jit, static_argnames=("group_count",)
)(compile_tiled_assignment_stream)
