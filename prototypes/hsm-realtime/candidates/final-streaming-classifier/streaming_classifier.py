"""PROTOTYPE: certified exact current selected-action streaming fold.

Only the source-reviewed five-player current-writer fragment is accepted.
Scalar rows fold without world masks, nonconstant rows use a tiled axis stream
or exact pair backend, and batch execution buckets homogeneous device lanes.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from obl.obl_train.conventions.h_group.replay.limits import NUM_IDENTITIES
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    LicenseKind,
    NUM_CLASSIFIERS,
)

_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent


def _load_module(name: str, path: Path):
    """Load one read-only sibling prototype without mutating package state."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load prototype dependency {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


normalizer = _load_module(
    "final_streaming_normalizer",
    _CANDIDATES / "integrated-dense-engine" / "normalizer.py",
)
dense_mask = _load_module(
    "final_streaming_dense_mask",
    _CANDIDATES / "dense-physical-mask" / "dense_mask.py",
)
sparse_backend = _load_module(
    "final_streaming_sparse_backend",
    _CANDIDATES / "sparse-rectangle-backend" / "backend.py",
)
certificates = _load_module(
    "final_streaming_certificates", _HERE / "certificates.py"
)

CurrentWriterCoordinate = certificates.CurrentWriterCoordinate
CurrentWriterProvenance = certificates.CurrentWriterProvenance
coordinate_from_boundary = certificates.coordinate_from_boundary
evidence_from_boundary = certificates.evidence_from_boundary

_FULL = jnp.uint32((1 << NUM_IDENTITIES) - 1)
_GROUP_COUNT = 2 * 2 * NUM_CLASSIFIERS
_MAX_CURRENT_RECTANGLES = certificates.MAX_CURRENT_RECTANGLES
_AXIS_SCAN_COST_LIMIT = 320
_PAIR_CHUNK_SIZE = 2
_TILE_WORDS = 128
_WORD_COUNT = dense_mask.WORD_COUNT
_PADDED_WORD_COUNT = ((_WORD_COUNT + _TILE_WORDS - 1) // _TILE_WORDS) * _TILE_WORDS
_TILE_COUNT = _PADDED_WORD_COUNT // _TILE_WORDS
_WORD_PADDING = _PADDED_WORD_COUNT - _WORD_COUNT
_AXIS_WORDS = jnp.pad(
    sparse_backend.FULL_GEOMETRY.axis_identity_words,
    ((0, 0), (0, 0), (0, _WORD_PADDING)),
)
_FULL_WORDS = jnp.pad(
    sparse_backend.FULL_GEOMETRY.full_words, (0, _WORD_PADDING)
)

BACKEND_UNSUPPORTED = -1
BACKEND_SCALAR = 0
BACKEND_AXIS_STREAM = 1
BACKEND_PAIR = 2


class StreamingSelectedFold(NamedTuple):
    """Compact exact result and specialization certificates."""

    valid_input: jax.Array
    satisfiable: jax.Array
    universal_rule_violation: jax.Array
    final_follow: jax.Array
    final_violation: jax.Array
    universal_final_violation: jax.Array
    rectangle_count: jax.Array
    scan_cost: jax.Array
    backend_id: jax.Array


class _LicenseGates(NamedTuple):
    """Current-writer Source gates after authenticated preparation."""

    enabled: jax.Array
    valid_input: jax.Array


class _FastProgram(NamedTuple):
    """Canonical scalar groups plus compact nonconstant rectangles."""

    scalar_group: jax.Array
    rectangle_valid: jax.Array
    rectangle_group: jax.Array
    rectangle_masks: jax.Array
    rectangle_count: jax.Array
    scan_cost: jax.Array
    valid_input: jax.Array


class _FoldAccumulator(NamedTuple):
    """Compact reductions retained while assignment tiles stream."""

    satisfiable: jax.Array
    outside_rule_violation: jax.Array
    outside_follow: jax.Array
    any_violation: jax.Array
    outside_violation: jax.Array


def _license_gates(plan, provenance):
    """Evaluate the sole retained current-writer nonphysical gate."""

    licenses = plan.action_licenses
    sources = plan.sources
    available = sources.valid & (
        sources.available_from_boundary <= provenance.request.target_boundary
    )
    source_id = licenses.source_id.astype(jnp.int32)
    in_range = (source_id >= 0) & (source_id < sources.valid.size)
    safe_source = jnp.clip(source_id, 0, sources.valid.size - 1)
    source_gate = (source_id < 0) | (in_range & available[safe_source])
    valid = jnp.all(~licenses.valid | ((source_id == -1) | in_range))
    return _LicenseGates(licenses.valid & source_gate, valid)


def _group_ids(plan, license_ids):
    """Encode kind, polarity, and classifier without collisions."""

    licenses = plan.action_licenses
    kind = licenses.kind[license_ids].astype(jnp.int32)
    negative = (~licenses.positive[license_ids]).astype(jnp.int32)
    classifier = licenses.classifier_id[license_ids].astype(jnp.int32)
    return (kind * 2 + negative) * NUM_CLASSIFIERS + classifier


def _compile_fast_program(plan, context, gates):
    """Normalize current rows and separate full-universe scalar groups."""

    ir = normalizer.normalize_action_license_rectangles(
        plan.action_licenses,
        plan.physical_predicate_sets,
        plan.action_licenses.valid,
        context.frontier_valid,
        context.frontier_cards,
        context.identity_domains,
        context.card_valid,
        context.satisfiable,
    )
    license_ids = ir.rectangle_license_id.astype(jnp.int32)
    groups = _group_ids(plan, license_ids)
    active = ir.rectangle_valid & gates.enabled[license_ids]
    full = active & jnp.all(ir.axis_masks == _FULL, axis=1)
    safe_group = jnp.clip(groups, 0, _GROUP_COUNT - 1)
    scalar_group = (
        jnp.zeros((_GROUP_COUNT,), dtype=jnp.bool_)
        .at[safe_group]
        .max(full, mode="drop")
    )
    nonconstant = active & ~full
    count = jnp.sum(nonconstant, dtype=jnp.int32)
    packed = jnp.nonzero(
        nonconstant, size=_MAX_CURRENT_RECTANGLES, fill_value=0
    )[0]
    valid = jnp.arange(_MAX_CURRENT_RECTANGLES, dtype=jnp.int32) < count
    rectangle_masks = jnp.where(
        valid[:, None], ir.axis_masks[packed], jnp.uint32(0)
    )
    rectangle_groups = jnp.where(valid, groups[packed], 0).astype(jnp.int32)
    width = lax.population_count(rectangle_masks).astype(jnp.int32)
    smaller = jnp.minimum(width, NUM_IDENTITIES - width)
    scan_cost = jnp.sum(jnp.where(valid[:, None], smaller, 0), dtype=jnp.int32)
    return _FastProgram(
        scalar_group,
        valid,
        rectangle_groups,
        rectangle_masks,
        count,
        scan_cost,
        ir.valid_input & gates.valid_input & (count <= _MAX_CURRENT_RECTANGLES),
    )


def _empty_accumulator():
    """Return the identity element for tile-wise selected folding."""

    return _FoldAccumulator(
        jnp.asarray(False),
        jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_),
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.asarray(False),
    )


def _consume_grouped(accumulator, base_words, grouped_words):
    """Fold one assignment tile after exact positive/negative reduction."""

    grouped = grouped_words.reshape(2, 2, NUM_CLASSIFIERS, -1)
    rule = grouped[:, 0] & ~grouped[:, 1]
    violation = rule[int(LicenseKind.VIOLATION)]
    follow = rule[int(LicenseKind.FOLLOW)] & ~violation
    hierarchy_violation = jnp.bitwise_or.reduce(violation, axis=0)
    hierarchy_follow = jnp.bitwise_or.reduce(follow, axis=0) & ~hierarchy_violation
    return _FoldAccumulator(
        accumulator.satisfiable | jnp.any(base_words != 0),
        accumulator.outside_rule_violation
        | jnp.any((base_words[None, :] & ~violation) != 0, axis=1),
        accumulator.outside_follow | jnp.any((base_words & ~hierarchy_follow) != 0),
        accumulator.any_violation | jnp.any((base_words & hierarchy_violation) != 0),
        accumulator.outside_violation
        | jnp.any((base_words & ~hierarchy_violation) != 0),
    )


def _finish_fold(accumulator, valid_input, rectangle_count, scan_cost, backend_id):
    """Convert compact outside/inside witnesses to the public fold schema."""

    satisfiable = valid_input & accumulator.satisfiable
    return StreamingSelectedFold(
        valid_input,
        satisfiable,
        satisfiable & ~accumulator.outside_rule_violation,
        satisfiable & ~accumulator.outside_follow,
        valid_input & accumulator.any_violation,
        satisfiable & ~accumulator.outside_violation,
        rectangle_count,
        scan_cost,
        jnp.asarray(backend_id, dtype=jnp.int8),
    )


def _invalid_fold():
    """Return no semantic answer for an unsupported or malformed input."""

    return StreamingSelectedFold(
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_),
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.asarray(False),
        jnp.asarray(-1, dtype=jnp.int32),
        jnp.asarray(-1, dtype=jnp.int32),
        jnp.asarray(BACKEND_UNSUPPORTED, dtype=jnp.int8),
    )


def _axis_allowed_tile(mask, axis, tile_start):
    """Build one exact axis union through the smaller identity side."""

    count = lax.population_count(mask).astype(jnp.int32)
    complement = count > NUM_IDENTITIES // 2
    remaining = jnp.where(complement, _FULL ^ mask, mask)
    full_tile = lax.dynamic_slice(_FULL_WORDS, (tile_start,), (_TILE_WORDS,))
    initial = jnp.where(complement, full_tile, jnp.zeros_like(full_tile))

    def has_bit(state):
        bits, _ = state
        return bits != 0

    def add_bit(state):
        bits, words = state
        low_bit = bits & (jnp.uint32(0) - bits)
        identity = jnp.int32(31) - lax.clz(low_bit).astype(jnp.int32)
        source = _AXIS_WORDS[axis, identity]
        identity_words = lax.dynamic_slice(source, (tile_start,), (_TILE_WORDS,))
        words = jnp.where(complement, words & ~identity_words, words | identity_words)
        return bits & (bits - jnp.uint32(1)), words

    return lax.while_loop(has_bit, add_bit, (remaining, initial))[1]


def _rectangle_tile(masks, tile_start):
    """Intersect four prepacked axis unions for one word tile."""

    initial = lax.dynamic_slice(_FULL_WORDS, (tile_start,), (_TILE_WORDS,))

    def intersect(axis, words):
        return words & _axis_allowed_tile(masks[axis], axis, tile_start)

    return lax.fori_loop(0, 4, intersect, initial)


def _axis_stream_fold(program, context, valid_input):
    """Stream rectangles through bounded tiles and retain only fold bits."""

    base = jnp.pad(context.base_words, (0, _WORD_PADDING))

    def consume_tile(tile, accumulator):
        start = tile * _TILE_WORDS
        full = lax.dynamic_slice(_FULL_WORDS, (start,), (_TILE_WORDS,))
        grouped = jnp.where(
            program.scalar_group[:, None], full[None, :], jnp.uint32(0)
        )

        def add_rectangle(index, current):
            group = jnp.clip(program.rectangle_group[index], 0, _GROUP_COUNT - 1)
            words = _rectangle_tile(program.rectangle_masks[index], start)
            return current.at[group].set(current[group] | words)

        live_count = jnp.minimum(program.rectangle_count, _MAX_CURRENT_RECTANGLES)
        grouped = lax.fori_loop(0, live_count, add_rectangle, grouped)
        base_tile = lax.dynamic_slice(base, (start,), (_TILE_WORDS,))
        return _consume_grouped(accumulator, base_tile, grouped)

    accumulated = lax.fori_loop(0, _TILE_COUNT, consume_tile, _empty_accumulator())
    return _finish_fold(
        accumulated,
        valid_input,
        program.rectangle_count,
        program.scan_cost,
        BACKEND_AXIS_STREAM,
    )


def _pair_fold(program, context, valid_input):
    """Run the exact high-scan pair join and immediately discard masks."""

    grouped, pair_valid = dense_mask.compile_rectangle_groups_matmul(
        program.rectangle_valid,
        program.rectangle_group,
        program.rectangle_masks,
        group_count=_GROUP_COUNT,
    )
    grouped = jnp.where(
        program.scalar_group[:, None],
        sparse_backend.FULL_GEOMETRY.full_words[None, :],
        grouped,
    )
    accumulated = _consume_grouped(_empty_accumulator(), context.base_words, grouped)
    return _finish_fold(
        accumulated,
        valid_input & pair_valid,
        program.rectangle_count,
        program.scan_cost,
        BACKEND_PAIR,
    )


def _scalar_fold(program, context, valid_input):
    """Resolve a world-constant classifier without constructing a mask."""

    grouped = program.scalar_group.reshape(2, 2, NUM_CLASSIFIERS)
    rule = grouped[:, 0] & ~grouped[:, 1]
    violation = rule[int(LicenseKind.VIOLATION)]
    follow = rule[int(LicenseKind.FOLLOW)] & ~violation
    hierarchy_violation = jnp.any(violation)
    hierarchy_follow = jnp.any(follow) & ~hierarchy_violation
    satisfiable = valid_input & context.satisfiable
    return StreamingSelectedFold(
        valid_input,
        satisfiable,
        satisfiable & violation,
        satisfiable & hierarchy_follow,
        satisfiable & hierarchy_violation,
        satisfiable & hierarchy_violation,
        program.rectangle_count,
        program.scan_cost,
        jnp.asarray(BACKEND_SCALAR, dtype=jnp.int8),
    )


def _prepare_current_program(plan, context, selected_action_id, provenance):
    """Validate the narrow profile and compile its fixed rectangle program."""

    supported = certificates.supported_current_writer(
        plan, context, selected_action_id, provenance
    )
    gates = _license_gates(plan, provenance)
    program = _compile_fast_program(plan, context, gates)
    return program, supported & program.valid_input


def classify_streaming_current_action(
    plan, *, context, selected_action_id, provenance
) -> StreamingSelectedFold:
    """Classify one certified current action and return compact evidence."""

    program, valid = _prepare_current_program(
        plan, context, selected_action_id, provenance
    )

    def classify_valid(_):
        def non_scalar(__):
            return lax.cond(
                program.scan_cost <= _AXIS_SCAN_COST_LIMIT,
                lambda ___: _axis_stream_fold(program, context, valid),
                lambda ___: _pair_fold(program, context, valid),
                None,
            )

        return lax.cond(
            program.rectangle_count == 0,
            lambda __: _scalar_fold(program, context, valid),
            non_scalar,
            None,
        )

    return lax.cond(valid, classify_valid, lambda _: _invalid_fold(), None)


def classify_streaming_axis_only_current_action(
    plan, *, context, selected_action_id, provenance
) -> StreamingSelectedFold:
    """Force the exact axis kernel for provisional worst-envelope comparison."""

    program, valid = _prepare_current_program(
        plan, context, selected_action_id, provenance
    )

    def classify_valid(_):
        return lax.cond(
            program.rectangle_count == 0,
            lambda __: _scalar_fold(program, context, valid),
            lambda __: _axis_stream_fold(program, context, valid),
            None,
        )

    return lax.cond(valid, classify_valid, lambda _: _invalid_fold(), None)


def _mask_fold(mask, value, fallback):
    """Select one batch result with rank-aware Boolean broadcasting."""

    def select(item, default):
        suffix = (1,) * (item.ndim - mask.ndim)
        return jnp.where(mask.reshape(mask.shape + suffix), item, default)

    return jax.tree.map(select, value, fallback)


def _invalid_batch(batch_size):
    """Return one compact unsupported result for every batch lane."""

    return StreamingSelectedFold(
        jnp.zeros((batch_size,), dtype=jnp.bool_),
        jnp.zeros((batch_size,), dtype=jnp.bool_),
        jnp.zeros((batch_size, NUM_CLASSIFIERS), dtype=jnp.bool_),
        jnp.zeros((batch_size,), dtype=jnp.bool_),
        jnp.zeros((batch_size,), dtype=jnp.bool_),
        jnp.zeros((batch_size,), dtype=jnp.bool_),
        jnp.full((batch_size,), -1, dtype=jnp.int32),
        jnp.full((batch_size,), -1, dtype=jnp.int32),
        jnp.full((batch_size,), BACKEND_UNSUPPORTED, dtype=jnp.int8),
    )


def _scatter_fold(base, lane_ids, live, updates):
    """Scatter compact lanes back without padded-ID collisions."""

    size = base.valid_input.size
    target = jnp.where(live, lane_ids, size)
    return jax.tree.map(
        lambda values, update: values.at[target].set(update, mode="drop"),
        base,
        updates,
    )


def _add_axis_bucket(outputs, programs, contexts, axis_lane):
    """Run only the axis kernel over one compact homogeneous lane bucket."""

    batch_size = axis_lane.size
    count = jnp.sum(axis_lane, dtype=jnp.int32)
    lane_ids = jnp.nonzero(axis_lane, size=batch_size, fill_value=0)[0]
    live = jnp.arange(batch_size, dtype=jnp.int32) < count
    gathered_programs = jax.tree.map(lambda value: value[lane_ids], programs)
    gathered_contexts = jax.tree.map(lambda value: value[lane_ids], contexts)
    values = jax.vmap(_axis_stream_fold)(gathered_programs, gathered_contexts, live)
    return _scatter_fold(outputs, lane_ids, live, values)


def _add_pair_bucket(outputs, programs, contexts, pair_lane):
    """Run pair-only vmaps in fixed chunks so peak join memory is bounded."""

    batch_size = pair_lane.size
    count = jnp.sum(pair_lane, dtype=jnp.int32)
    lane_ids = jnp.nonzero(pair_lane, size=batch_size, fill_value=0)[0]
    padded_size = (
        (batch_size + _PAIR_CHUNK_SIZE - 1) // _PAIR_CHUNK_SIZE
    ) * _PAIR_CHUNK_SIZE
    padded_ids = jnp.pad(lane_ids, (0, padded_size - batch_size))
    slot_live = jnp.arange(padded_size, dtype=jnp.int32) < count
    chunk_count = (count + _PAIR_CHUNK_SIZE - 1) // _PAIR_CHUNK_SIZE

    def has_chunk(state):
        chunk, _ = state
        return chunk < chunk_count

    def add_chunk(state):
        chunk, current = state
        start = chunk * _PAIR_CHUNK_SIZE
        ids = lax.dynamic_slice_in_dim(padded_ids, start, _PAIR_CHUNK_SIZE)
        live = lax.dynamic_slice_in_dim(slot_live, start, _PAIR_CHUNK_SIZE)
        selected_programs = jax.tree.map(lambda value: value[ids], programs)
        selected_contexts = jax.tree.map(lambda value: value[ids], contexts)
        values = jax.vmap(_pair_fold)(selected_programs, selected_contexts, live)
        return chunk + 1, _scatter_fold(current, ids, live, values)

    return lax.while_loop(
        has_chunk, add_chunk, (jnp.asarray(0, dtype=jnp.int32), outputs)
    )[1]


def classify_streaming_batch(
    plans, contexts, selected_action_ids, provenances
) -> StreamingSelectedFold:
    """Bucket current lanes on device without vmapping backend conditionals."""

    programs, valid = jax.vmap(_prepare_current_program)(
        plans, contexts, selected_action_ids, provenances
    )
    scalar_lane = valid & (programs.rectangle_count == 0)
    axis_lane = valid & (programs.rectangle_count > 0) & (
        programs.scan_cost <= _AXIS_SCAN_COST_LIMIT
    )
    pair_lane = valid & (programs.rectangle_count > 0) & ~axis_lane
    outputs = _invalid_batch(valid.size)
    scalar = jax.vmap(_scalar_fold)(programs, contexts, scalar_lane)
    outputs = _mask_fold(scalar_lane, scalar, outputs)
    outputs = lax.cond(
        jnp.any(axis_lane),
        lambda value: _add_axis_bucket(value, programs, contexts, axis_lane),
        lambda value: value,
        outputs,
    )
    return lax.cond(
        jnp.any(pair_lane),
        lambda value: _add_pair_bucket(value, programs, contexts, pair_lane),
        lambda value: value,
        outputs,
    )


classify_streaming_current_action_jit = jax.jit(
    classify_streaming_current_action
)
classify_streaming_axis_only_current_action_jit = jax.jit(
    classify_streaming_axis_only_current_action
)
classify_streaming_batch_jit = jax.jit(classify_streaming_batch)
