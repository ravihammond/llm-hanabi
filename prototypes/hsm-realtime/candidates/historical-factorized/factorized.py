"""Exact shared-primitive historical Violation and Source kernel."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp


IDENTITY_COUNT = 25
FRONTIER_COUNT = 4
PAIR_COUNT = IDENTITY_COUNT**2
ASSIGNMENT_COUNT = IDENTITY_COUNT**FRONTIER_COUNT
WORD_COUNT = (ASSIGNMENT_COUNT + 31) // 32
PADDED_ASSIGNMENT_COUNT = WORD_COUNT * 32
FULL_IDENTITY_MASK = (1 << IDENTITY_COUNT) - 1
LAST_WORD_MASK = (1 << (ASSIGNMENT_COUNT % 32)) - 1
ROOT_CAPACITY = 72
SOURCE_CAPACITY = 72
CLASSIFIER_COUNT = 9
PRIMITIVE_RANK = 42
FAMILY_COUNT = 5

FOCUSED_SLOT = 0
FINESSE_SLOT = 1
TWO_SAVE_START = 2
TWO_SAVE_STOP = 7
GOOD_TOUCH_START = 7
GOOD_TOUCH_STOP = 41
SOURCE_ORDINARY_SLOT = 41

FOCUSED_FAMILY = 0
FINESSE_FAMILY = 1
TWO_SAVE_FAMILY = 2
GOOD_TOUCH_FAMILY = 3
SOURCE_ORDINARY_FAMILY = 4

FOCUSED_CLUE = 0
PLAY_RESPONSE = 1
GOOD_TOUCH = 4

_FAMILY_BY_SLOT = jnp.asarray(
    [FOCUSED_FAMILY, FINESSE_FAMILY]
    + [TWO_SAVE_FAMILY] * 5
    + [GOOD_TOUCH_FAMILY] * 34
    + [SOURCE_ORDINARY_FAMILY],
    dtype=jnp.int32,
)
_SCALAR_ALLOWED = jnp.asarray(
    [False, True, False, False, False, False, True, True, True],
    dtype=jnp.bool_,
)
_HERE = Path(__file__).resolve().parent


def _load_dense_mask():
    """Load the reviewed chronological Source component read-only."""

    path = _HERE.parent / "dense-physical-mask" / "dense_mask.py"
    spec = importlib.util.spec_from_file_location("factorized_dense_mask", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dense_mask = _load_dense_mask()


class FactorizedHistory(NamedTuple):
    """Static input for one shared-base, all-roots historical evaluation."""

    base_words: jax.Array
    descriptor_valid: jax.Array
    descriptor_axis_masks: jax.Array
    scalar_violation: jax.Array
    source_by_transition: jax.Array
    source_valid: jax.Array
    source_literal: jax.Array
    source_transition: jax.Array
    source_available: jax.Array
    source_focus_card: jax.Array
    root_evaluable: jax.Array
    root_is_play: jax.Array
    root_boundary: jax.Array
    played_stable_card: jax.Array
    root_capacity_fit: jax.Array
    disabled_by_cut: jax.Array
    accepted_safe: jax.Array
    accepted_complete: jax.Array
    shared_base_valid: jax.Array
    primitive_ir_valid: jax.Array


class FactorizedPass(NamedTuple):
    """Exact fixed-cut arrays consumed by Mistaken Action reduction."""

    satisfiable: jax.Array
    universal_final_violation: jax.Array
    universal_rule_violation: jax.Array
    within_capacity: jax.Array
    valid_input: jax.Array
    family_words: jax.Array
    source_words: jax.Array


class CompiledFactorizedHistory(NamedTuple):
    """Cut-independent five-family compilation reused by both fixed-point passes."""

    base_words: jax.Array
    scalar_violation: jax.Array
    source_by_transition: jax.Array
    source_valid: jax.Array
    source_literal: jax.Array
    source_transition: jax.Array
    source_available: jax.Array
    source_focus_card: jax.Array
    root_evaluable: jax.Array
    root_is_play: jax.Array
    root_boundary: jax.Array
    played_stable_card: jax.Array
    within_capacity: jax.Array
    valid_input: jax.Array
    family_words: jax.Array
    source_words: jax.Array


def _check_shapes(value: FactorizedHistory) -> None:
    """Reject noncanonical static geometry while tracing."""

    expected = {
        "base_words": (WORD_COUNT,),
        "descriptor_valid": (ROOT_CAPACITY, PRIMITIVE_RANK),
        "descriptor_axis_masks": (ROOT_CAPACITY, PRIMITIVE_RANK, FRONTIER_COUNT),
        "scalar_violation": (ROOT_CAPACITY, CLASSIFIER_COUNT),
        "source_by_transition": (ROOT_CAPACITY,),
        "source_valid": (SOURCE_CAPACITY,),
        "source_literal": (SOURCE_CAPACITY,),
        "source_transition": (SOURCE_CAPACITY,),
        "source_available": (SOURCE_CAPACITY,),
        "source_focus_card": (SOURCE_CAPACITY,),
        "root_evaluable": (ROOT_CAPACITY,),
        "root_is_play": (ROOT_CAPACITY,),
        "root_boundary": (ROOT_CAPACITY,),
        "played_stable_card": (ROOT_CAPACITY,),
        "root_capacity_fit": (ROOT_CAPACITY,),
    }
    for name, shape in expected.items():
        if getattr(value, name).shape != shape:
            raise ValueError(f"{name} has shape {getattr(value, name).shape}, expected {shape}")
    if value.disabled_by_cut.ndim != 2 or value.disabled_by_cut.shape[1] != SOURCE_CAPACITY:
        raise ValueError("disabled_by_cut has the wrong Source width")


def _pack_rows(values: jax.Array) -> jax.Array:
    """Pack a leading batch of exact assignment truth rows."""

    padding = PADDED_ASSIGNMENT_COUNT - ASSIGNMENT_COUNT
    padded = jnp.pad(values, ((0, 0), (0, padding)))
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(32, dtype=jnp.uint32))
    return jnp.sum(
        padded.reshape(values.shape[0], WORD_COUNT, 32).astype(jnp.uint32)
        * bits[None, None, :],
        axis=-1,
        dtype=jnp.uint32,
    )


def _compile_one_root(inputs: tuple[jax.Array, jax.Array]):
    """Compile five unions while materializing only one root's pair joins."""

    valid, masks = inputs
    identities = jnp.arange(IDENTITY_COUNT, dtype=jnp.uint32)
    bits = jnp.left_shift(jnp.uint32(1), identities)
    membership = (masks[:, :, None] & bits[None, None, :]) != 0
    families = jnp.arange(FAMILY_COUNT, dtype=jnp.int32)
    row_active = valid[None, :] & (_FAMILY_BY_SLOT[None, :] == families[:, None])
    membership = membership[None, :] & row_active[:, :, None, None]
    left = (membership[:, :, 0, :, None] & membership[:, :, 1, None, :]).reshape(
        FAMILY_COUNT, PRIMITIVE_RANK, PAIR_COUNT
    )
    right = (membership[:, :, 2, :, None] & membership[:, :, 3, None, :]).reshape(
        FAMILY_COUNT, PRIMITIVE_RANK, PAIR_COUNT
    )
    joined = jnp.matmul(
        jnp.swapaxes(left.astype(jnp.int8), 1, 2),
        right.astype(jnp.int8),
        preferred_element_type=jnp.int32,
    )
    return _pack_rows(joined.reshape(FAMILY_COUNT, ASSIGNMENT_COUNT) > 0)


def _compile_rank(valid, masks, family_ids, rank: int):
    """Compile one statically sliced exact rank bucket."""

    valid = valid[:rank]
    masks = masks[:rank]
    family_ids = family_ids[:rank]
    identities = jnp.arange(IDENTITY_COUNT, dtype=jnp.uint32)
    bits = jnp.left_shift(jnp.uint32(1), identities)
    membership = (masks[:, :, None] & bits[None, None, :]) != 0
    families = jnp.arange(FAMILY_COUNT, dtype=jnp.int32)
    row_active = valid[None, :] & (family_ids[None, :] == families[:, None])
    membership = membership[None, :] & row_active[:, :, None, None]
    left = (membership[:, :, 0, :, None] & membership[:, :, 1, None, :]).reshape(
        FAMILY_COUNT, rank, PAIR_COUNT
    )
    right = (membership[:, :, 2, :, None] & membership[:, :, 3, None, :]).reshape(
        FAMILY_COUNT, rank, PAIR_COUNT
    )
    joined = jnp.matmul(
        jnp.swapaxes(left.astype(jnp.int8), 1, 2),
        right.astype(jnp.int8),
        preferred_element_type=jnp.int32,
    )
    return _pack_rows(joined.reshape(FAMILY_COUNT, ASSIGNMENT_COUNT) > 0)


def _compile_one_root_bucketed(inputs: tuple[jax.Array, jax.Array]):
    """Compact live rows, then dispatch exact rank 2/8/16/42 kernels."""

    valid, masks = inputs
    count = jnp.sum(valid, dtype=jnp.int32)
    ids = jnp.nonzero(valid, size=PRIMITIVE_RANK, fill_value=0)[0]
    compact_valid = jnp.arange(PRIMITIVE_RANK, dtype=jnp.int32) < count
    compact_masks = jnp.where(
        compact_valid[:, None], masks[ids], jnp.uint32(0)
    )
    compact_families = _FAMILY_BY_SLOT[ids]
    bucket = jnp.where(count <= 2, 0, jnp.where(count <= 8, 1, jnp.where(count <= 16, 2, 3)))
    branches = (
        lambda args: _compile_rank(*args, 2),
        lambda args: _compile_rank(*args, 8),
        lambda args: _compile_rank(*args, 16),
        lambda args: _compile_rank(*args, 42),
    )
    return jax.lax.switch(
        bucket, branches, (compact_valid, compact_masks, compact_families)
    )


def _descriptors_are_canonical(valid: jax.Array, masks: jax.Array) -> jax.Array:
    """Validate low bits, nonempty live boxes, and zero invalid padding."""

    low = (masks & ~jnp.uint32(FULL_IDENTITY_MASK)) == 0
    live = jnp.all(masks != 0, axis=-1)
    padding = jnp.all(masks == 0, axis=-1)
    family_slices = ((0, 1), (1, 2), (2, 7), (7, 41), (41, 42))
    prefix = jnp.asarray(True)
    for start, stop in family_slices:
        family = valid[:, start:stop]
        prior_false = jnp.cumsum((~family).astype(jnp.int8), axis=1) > 0
        prefix &= ~jnp.any(family & prior_false)
    return jnp.all(low) & jnp.all(jnp.where(valid, live, padding)) & prefix


def _source_words(value: FactorizedHistory, families: jax.Array) -> jax.Array:
    """Assemble each canonical Source from shared 2-Save and ordinary boxes."""

    transition = value.source_transition.astype(jnp.int32)
    in_range = (transition >= 0) & (transition < ROOT_CAPACITY)
    safe = jnp.clip(transition, 0, ROOT_CAPACITY - 1)
    words = families[safe, TWO_SAVE_FAMILY] | families[safe, SOURCE_ORDINARY_FAMILY]
    return jnp.where((value.source_valid & in_range)[:, None], words, jnp.uint32(0))


def _source_metadata_is_valid(value: FactorizedHistory):
    """Validate Source bijection/chronology without allocating packed words."""

    source_axis = jnp.arange(SOURCE_CAPACITY, dtype=jnp.int32)
    transition_axis = jnp.arange(ROOT_CAPACITY, dtype=jnp.int32)
    mapped_count = jnp.sum(
        value.source_by_transition[:, None] == source_axis[None, :],
        axis=0,
        dtype=jnp.int32,
    )
    metadata_ok = (~value.source_valid) | (
        ~value.source_literal
        & (mapped_count == 1)
        & (value.source_transition >= 0)
        & (value.source_transition < ROOT_CAPACITY)
        & (value.source_available == value.source_transition + 1)
        & (value.source_focus_card >= 0)
        & (value.source_focus_card < 50)
    )
    source_in_range = (value.source_by_transition >= 0) & (
        value.source_by_transition < SOURCE_CAPACITY
    )
    safe_source = jnp.clip(value.source_by_transition, 0, SOURCE_CAPACITY - 1)
    references_ok = jnp.all(
        (value.source_by_transition == -1)
        | (source_in_range & value.source_valid[safe_source])
    )
    safe_transition = jnp.clip(value.source_transition, 0, ROOT_CAPACITY - 1)
    reverse_ok = (
        (value.source_transition >= 0)
        & (value.source_transition < ROOT_CAPACITY)
        & (value.source_by_transition[safe_transition] == source_axis)
    )
    root_geometry_ok = jnp.all(
        ~value.root_evaluable
        | (
            (value.root_boundary == transition_axis)
            & (
                ~value.root_is_play
                | (
                    (value.played_stable_card >= 0)
                    & (value.played_stable_card < 50)
                )
            )
        )
    )
    return (
        references_ok
        & jnp.all(metadata_ok)
        & jnp.all(~value.source_valid | reverse_ok)
        & dense_mask._valid_prefix(value.source_valid)
        & dense_mask._valid_prefix(value.root_evaluable)
        & root_geometry_ok
    )


def factorized_history_status(value: FactorizedHistory):
    """Validate every cut-independent premise before expensive family joins."""

    _check_shapes(value)
    tail_ok = (value.base_words[-1] & ~jnp.uint32(LAST_WORD_MASK)) == 0
    descriptors_ok = _descriptors_are_canonical(
        value.descriptor_valid, value.descriptor_axis_masks
    )
    scalar_ok = jnp.all(~value.scalar_violation | _SCALAR_ALLOWED[None, :])
    source_ordinary_ok = jnp.all(
        ~value.descriptor_valid[:, SOURCE_ORDINARY_SLOT]
        | (value.source_by_transition >= 0)
    )
    source_metadata_ok = _source_metadata_is_valid(value)
    within_capacity = jnp.all(~value.root_evaluable | value.root_capacity_fit)
    valid = (
        value.accepted_safe
        & value.accepted_complete
        & value.shared_base_valid
        & value.primitive_ir_valid
        & tail_ok
        & descriptors_ok
        & scalar_ok
        & source_ordinary_ok
        & source_metadata_ok
        & within_capacity
    )
    return within_capacity, valid


def _subset_of(base: jax.Array, relation: jax.Array) -> jax.Array:
    """Return exact universal containment over packed words."""

    return ~jnp.any((base & ~relation) != 0, axis=-1)


def _query(
    base: jax.Array,
    scalar_violation: jax.Array,
    families: jax.Array,
    response: jax.Array,
):
    """Reduce physical and scalar channels without materializing nine masks."""

    cuts = response.shape[0]
    focus = families[:, FOCUSED_FAMILY] & ~(
        families[:, FINESSE_FAMILY] | families[:, TWO_SAVE_FAMILY]
    )
    good = families[:, GOOD_TOUCH_FAMILY]
    focus_universal = _subset_of(base[None, :], focus)
    good_universal = _subset_of(base[None, :], good)
    source_universal = _subset_of(base[None, None, :], response)
    universal = jnp.broadcast_to(
        scalar_violation[None, :, :],
        (cuts, ROOT_CAPACITY, CLASSIFIER_COUNT),
    )
    universal = universal.at[:, :, FOCUSED_CLUE].set(
        universal[:, :, FOCUSED_CLUE] | focus_universal[None, :]
    )
    universal = universal.at[:, :, PLAY_RESPONSE].set(
        universal[:, :, PLAY_RESPONSE] | source_universal
    )
    universal = universal.at[:, :, GOOD_TOUCH].set(
        universal[:, :, GOOD_TOUCH] | good_universal[None, :]
    )
    physical_union = focus[None, :, :] | good[None, :, :] | response
    final = jnp.any(scalar_violation, axis=1)[None, :] | _subset_of(
        base[None, None, :], physical_union
    )
    return universal, final


def _finish_compilation(value, families) -> CompiledFactorizedHistory:
    """Attach static validation and Source unions to precompiled families."""

    source_words = _source_words(value, families)
    within_capacity, valid = factorized_history_status(value)
    return CompiledFactorizedHistory(
        value.base_words,
        value.scalar_violation,
        value.source_by_transition,
        value.source_valid,
        value.source_literal,
        value.source_transition,
        value.source_available,
        value.source_focus_card,
        value.root_evaluable,
        value.root_is_play,
        value.root_boundary,
        value.played_stable_card,
        within_capacity,
        valid,
        families,
        source_words,
    )


def compile_factorized_history(
    value: FactorizedHistory,
) -> CompiledFactorizedHistory:
    """Compile the 42 primitives once without depending on a Source cut."""

    _check_shapes(value)
    families = jax.lax.map(
        _compile_one_root,
        (value.descriptor_valid, value.descriptor_axis_masks),
    )
    return _finish_compilation(value, families)


compile_factorized_history_jit = jax.jit(compile_factorized_history)


def compile_factorized_history_bucketed(
    value: FactorizedHistory,
) -> CompiledFactorizedHistory:
    """Compile with exact live-rank buckets while retaining rank-42 fallback."""

    _check_shapes(value)
    families = jax.lax.map(
        _compile_one_root_bucketed,
        (value.descriptor_valid, value.descriptor_axis_masks),
    )
    return _finish_compilation(value, families)


compile_factorized_history_bucketed_jit = jax.jit(
    compile_factorized_history_bucketed
)


def query_compiled_history(
    compiled: CompiledFactorizedHistory,
    disabled_by_cut: jax.Array,
) -> FactorizedPass:
    """Query one or more dynamic Source cuts without rebuilding family joins."""

    if disabled_by_cut.ndim != 2 or disabled_by_cut.shape[1] != SOURCE_CAPACITY:
        raise ValueError("disabled_by_cut has the wrong Source width")
    response, source_ok = dense_mask.chronological_source_masks(
        compiled.source_by_transition,
        compiled.source_valid,
        compiled.source_literal,
        compiled.source_transition,
        compiled.source_available,
        compiled.source_focus_card,
        compiled.source_words,
        compiled.root_evaluable,
        compiled.root_is_play,
        compiled.root_boundary,
        compiled.played_stable_card,
        disabled_by_cut,
    )
    universal, final = _query(
        compiled.base_words,
        compiled.scalar_violation,
        compiled.family_words,
        response,
    )
    valid = compiled.valid_input & source_ok
    satisfiable = compiled.root_evaluable & jnp.any(compiled.base_words != 0)
    gate = valid & satisfiable
    return FactorizedPass(
        satisfiable=jnp.where(valid, satisfiable, False),
        universal_final_violation=jnp.where(gate[None, :], final, False),
        universal_rule_violation=jnp.where(gate[None, :, None], universal, False),
        within_capacity=compiled.within_capacity,
        valid_input=valid,
        family_words=jnp.where(valid, compiled.family_words, jnp.uint32(0)),
        source_words=jnp.where(valid, compiled.source_words, jnp.uint32(0)),
    )


query_compiled_history_jit = jax.jit(query_compiled_history)


@jax.jit
def evaluate_factorized_history(value: FactorizedHistory) -> FactorizedPass:
    """Compile shared primitives and query the caller-supplied Source cuts."""

    compiled = compile_factorized_history(value)
    return query_compiled_history(compiled, value.disabled_by_cut)


@jax.jit
def evaluate_factorized_history_bucketed(value: FactorizedHistory) -> FactorizedPass:
    """Compile exact live-rank buckets and query supplied dynamic cuts."""

    compiled = compile_factorized_history_bucketed(value)
    return query_compiled_history(compiled, value.disabled_by_cut)
