"""Exact streaming historical resolver over three retained packed relations."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from obl.obl_train.conventions.h_group.history.fixed_point import (
    MistakenActionResolution,
    _disable_proven_sources,
    _mistaken_actions_from_proofs,
    _proven_historical_roots,
    empty_mistaken_actions,
)
from obl.obl_train.conventions.h_group.solver.vocabulary import LicenseKind


_HERE = Path(__file__).resolve().parent


def _load_factorized():
    """Load the frozen certificate implementation without changing its files."""

    path = _HERE.parent / "historical-factorized" / "factorized.py"
    spec = importlib.util.spec_from_file_location("streaming_factorized", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


factorized = _load_factorized()

IDENTITY_COUNT = 25
FRONTIER_COUNT = 4
PAIR_COUNT = IDENTITY_COUNT**2
ASSIGNMENT_COUNT = IDENTITY_COUNT**FRONTIER_COUNT
WORD_COUNT = (ASSIGNMENT_COUNT + 31) // 32
PADDED_ASSIGNMENT_COUNT = WORD_COUNT * 32
ROOT_CAPACITY = 72
SOURCE_CAPACITY = 72
CLASSIFIER_COUNT = 9
PRIMITIVE_RANK = 42
FAMILY_COUNT = 5
MAX_CARDS = 50
FULL_IDENTITY_MASK = (1 << IDENTITY_COUNT) - 1
LAST_WORD_MASK = (1 << (ASSIGNMENT_COUNT % 32)) - 1
AXIS_SCAN_COST_LIMIT = 512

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


def _make_axis_identity_words() -> jax.Array:
    """Prepack each axis/identity equality relation as immutable geometry."""

    assignment = np.arange(ASSIGNMENT_COUNT, dtype=np.int32)
    divisors = (IDENTITY_COUNT**3, IDENTITY_COUNT**2, IDENTITY_COUNT, 1)
    byte_width = WORD_COUNT * 4
    result = np.zeros((FRONTIER_COUNT, IDENTITY_COUNT, WORD_COUNT), np.uint32)
    for axis, divisor in enumerate(divisors):
        digit = (assignment // divisor) % IDENTITY_COUNT
        rows = np.packbits(
            digit[None, :] == np.arange(IDENTITY_COUNT)[:, None],
            axis=1,
            bitorder="little",
        )
        rows = np.pad(rows, ((0, 0), (0, byte_width - rows.shape[1])))
        result[axis] = rows.reshape(IDENTITY_COUNT, WORD_COUNT, 4).view(
            "<u4"
        )[..., 0]
    result[:, :, -1] &= np.uint32(LAST_WORD_MASK)
    return jnp.asarray(result)


_GEOMETRY_START = time.perf_counter()
_AXIS_IDENTITY_WORDS = _make_axis_identity_words()
_FULL_WORDS = jnp.full((WORD_COUNT,), jnp.uint32(0xFFFFFFFF)).at[-1].set(
    jnp.uint32(LAST_WORD_MASK)
)
jax.block_until_ready((_AXIS_IDENTITY_WORDS, _FULL_WORDS))
AXIS_GEOMETRY_BUILD_SECONDS = time.perf_counter() - _GEOMETRY_START
AXIS_GEOMETRY_BYTES = int(_AXIS_IDENTITY_WORDS.size * 4 + _FULL_WORDS.size * 4)


class StreamingPass(NamedTuple):
    """Exact fixed-cut historical arrays with no intermediate family payload."""

    satisfiable: jax.Array
    universal_final_violation: jax.Array
    universal_rule_violation: jax.Array
    within_capacity: jax.Array
    valid_input: jax.Array


class StreamingCompilation(NamedTuple):
    """Three sufficient relations plus authenticated chronological metadata."""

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
    axis_backend_selected: jax.Array
    effective_focus_words: jax.Array
    good_touch_words: jax.Array
    source_words_by_transition: jax.Array
    stage0_satisfiable: jax.Array
    stage0_universal_final: jax.Array
    stage0_universal_rule: jax.Array


class StreamingMistakenResult(NamedTuple):
    """Two-pass Mistaken result from one derived-relation compilation."""

    resolution: MistakenActionResolution
    within_capacity: jax.Array
    valid_input: jax.Array
    pass_count: jax.Array


def _pack_rows(values: jax.Array) -> jax.Array:
    """Pack a leading batch of exact assignment rows."""

    padding = PADDED_ASSIGNMENT_COUNT - ASSIGNMENT_COUNT
    padded = jnp.pad(values, ((0, 0), (0, padding)))
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(32, dtype=jnp.uint32))
    return jnp.sum(
        padded.reshape(values.shape[0], WORD_COUNT, 32).astype(jnp.uint32)
        * bits[None, None, :],
        axis=-1,
        dtype=jnp.uint32,
    )


def _compile_rank(valid, masks, family_ids, rank: int):
    """Compile one exact, statically sliced rectangle-rank bucket."""

    valid, masks, family_ids = valid[:rank], masks[:rank], family_ids[:rank]
    identities = jnp.arange(IDENTITY_COUNT, dtype=jnp.uint32)
    bits = jnp.left_shift(jnp.uint32(1), identities)
    membership = (masks[:, :, None] & bits[None, None, :]) != 0
    families = jnp.arange(FAMILY_COUNT, dtype=jnp.int32)
    active = valid[None, :] & (family_ids[None, :] == families[:, None])
    membership = membership[None, :] & active[:, :, None, None]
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


def _compact_root(valid: jax.Array, masks: jax.Array):
    """Compact live family slots while preserving their authenticated order."""

    count = jnp.sum(valid, dtype=jnp.int32)
    ids = jnp.nonzero(valid, size=PRIMITIVE_RANK, fill_value=0)[0]
    compact_valid = jnp.arange(PRIMITIVE_RANK, dtype=jnp.int32) < count
    compact_masks = jnp.where(compact_valid[:, None], masks[ids], jnp.uint32(0))
    compact_families = _FAMILY_BY_SLOT[ids]
    return count, compact_valid, compact_masks, compact_families


def _compile_compacted_pair(count, valid, masks, families) -> jax.Array:
    """Dispatch one compacted root to its exact pair-join rank bucket."""

    bucket = jnp.where(
        count <= 2, 0, jnp.where(count <= 8, 1, jnp.where(count <= 16, 2, 3))
    )
    branches = (
        lambda args: _compile_rank(*args, 2),
        lambda args: _compile_rank(*args, 8),
        lambda args: _compile_rank(*args, 16),
        lambda args: _compile_rank(*args, 42),
    )
    return jax.lax.switch(
        bucket, branches, (valid, masks, families)
    )


def _axis_allowed_words(allowed: jax.Array, axis: jax.Array) -> jax.Array:
    """Union an axis mask through its smaller allowed or excluded identity set."""

    allowed_count = jax.lax.population_count(allowed).astype(jnp.int32)
    use_complement = allowed_count > IDENTITY_COUNT // 2
    remaining = jnp.where(
        use_complement, jnp.uint32(FULL_IDENTITY_MASK) ^ allowed, allowed
    )
    initial = jnp.where(
        use_complement, _FULL_WORDS, jnp.zeros((WORD_COUNT,), dtype=jnp.uint32)
    )

    def has_bit(state):
        return state[0] != 0

    def add_bit(state):
        bits, words = state
        low_bit = bits & (jnp.uint32(0) - bits)
        identity = jnp.int32(31) - jax.lax.clz(low_bit).astype(jnp.int32)
        identity_words = _AXIS_IDENTITY_WORDS[axis, identity]
        words = jnp.where(
            use_complement, words & ~identity_words, words | identity_words
        )
        return bits & (bits - jnp.uint32(1)), words

    return jax.lax.while_loop(has_bit, add_bit, (remaining, initial))[1]


def _axis_rectangle_words(masks: jax.Array) -> jax.Array:
    """Intersect four prepacked axis unions for one exact rectangle."""

    def intersect(axis, words):
        return words & _axis_allowed_words(masks[axis], axis)

    return jax.lax.fori_loop(0, FRONTIER_COUNT, intersect, _FULL_WORDS)


def _compile_compacted_axis(valid, masks, families) -> jax.Array:
    """Compile the compact live prefix through exact axis bitsets."""

    count = jnp.sum(valid, dtype=jnp.int32)
    initial = jnp.zeros((FAMILY_COUNT, WORD_COUNT), dtype=jnp.uint32)

    def add_rectangle(index, grouped):
        group = jnp.clip(families[index], 0, FAMILY_COUNT - 1)
        words = _axis_rectangle_words(masks[index])
        return grouped.at[group].set(grouped[group] | words)

    words = jax.lax.fori_loop(0, count, add_rectangle, initial)
    return words.at[:, -1].set(words[:, -1] & jnp.uint32(LAST_WORD_MASK))


def _compile_one_root_pair(valid: jax.Array, masks: jax.Array):
    """Compile one root through the exact dense pair-join fallback."""

    compact = _compact_root(valid, masks)
    return _compile_compacted_pair(*compact), jnp.asarray(False)


def _compile_one_root_hybrid(valid: jax.Array, masks: jax.Array):
    """Route one root by bounded axis scan cost with exact pair fallback."""

    count, compact_valid, compact_masks, compact_families = _compact_root(valid, masks)
    widths = jax.lax.population_count(compact_masks).astype(jnp.int32)
    scan_cost = jnp.sum(
        jnp.where(
            compact_valid[:, None], jnp.minimum(widths, IDENTITY_COUNT - widths), 0
        ),
        dtype=jnp.int32,
    )
    use_axis = scan_cost <= AXIS_SCAN_COST_LIMIT
    words = jax.lax.cond(
        use_axis,
        lambda _: _compile_compacted_axis(
            compact_valid, compact_masks, compact_families
        ),
        lambda _: _compile_compacted_pair(
            count, compact_valid, compact_masks, compact_families
        ),
        None,
    )
    return words, use_axis


def _subset_of(base: jax.Array, relation: jax.Array) -> jax.Array:
    """Test exact packed containment, broadcasting over leading dimensions."""

    return ~jnp.any((base & ~relation) != 0, axis=-1)


def _play_response(card_acc: jax.Array, value, transition: jax.Array) -> jax.Array:
    """Query the pre-transition per-card Source accumulator."""

    played = value.played_stable_card[transition].astype(jnp.int32)
    played_ok = (played >= 0) & (played < MAX_CARDS)
    safe_played = jnp.clip(played, 0, MAX_CARDS - 1)
    root_ok = (
        value.root_evaluable[transition]
        & value.root_is_play[transition]
        & (value.root_boundary[transition] == transition)
        & played_ok
    )
    return jnp.where(root_ok, card_acc[:, safe_played], jnp.uint32(0))


def _add_source_after_query(
    card_acc: jax.Array,
    value,
    transition: jax.Array,
    source_words: jax.Array,
    disabled: jax.Array,
) -> jax.Array:
    """Add exactly the certified transition Source after its play query."""

    source = value.source_by_transition[transition].astype(jnp.int32)
    source_ok = (source >= 0) & (source < SOURCE_CAPACITY)
    safe_source = jnp.clip(source, 0, SOURCE_CAPACITY - 1)
    focus = value.source_focus_card[safe_source].astype(jnp.int32)
    focus_ok = (focus >= 0) & (focus < MAX_CARDS)
    safe_focus = jnp.clip(focus, 0, MAX_CARDS - 1)
    add_ok = (
        source_ok
        & value.source_valid[safe_source]
        & ~value.source_literal[safe_source]
        & (value.source_transition[safe_source] == transition)
        & (value.source_available[safe_source] == transition + 1)
        & focus_ok
    )
    enabled = add_ok & ~disabled[:, safe_source]
    prior = card_acc[:, safe_focus]
    updated = prior | jnp.where(enabled[:, None], source_words, jnp.uint32(0))
    return card_acc.at[:, safe_focus].set(updated)


def _evaluate_root(
    base: jax.Array,
    scalar: jax.Array,
    root_evaluable: jax.Array,
    focus: jax.Array,
    good: jax.Array,
    response: jax.Array,
):
    """Reduce one root for every cut without materializing nine word masks."""

    cuts = response.shape[0]
    focus_universal = _subset_of(base, focus)
    good_universal = _subset_of(base, good)
    response_universal = _subset_of(base[None, :], response)
    universal = jnp.broadcast_to(scalar[None, :], (cuts, CLASSIFIER_COUNT))
    universal = universal.at[:, FOCUSED_CLUE].set(
        universal[:, FOCUSED_CLUE] | focus_universal
    )
    universal = universal.at[:, PLAY_RESPONSE].set(
        universal[:, PLAY_RESPONSE] | response_universal
    )
    universal = universal.at[:, GOOD_TOUCH].set(
        universal[:, GOOD_TOUCH] | good_universal
    )
    physical = focus[None, :] | good[None, :] | response
    final = jnp.any(scalar) | _subset_of(base[None, :], physical)
    satisfiable = root_evaluable & jnp.any(base != 0)
    return (
        satisfiable,
        jnp.where(satisfiable, universal, False),
        jnp.where(satisfiable, final, False),
    )


def _metadata(value, within_capacity, valid_input):
    """Return the metadata prefix shared by valid and empty compilations."""

    return (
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
        valid_input,
    )


def _compile_valid(
    value, within_capacity, valid_input, root_compiler
) -> StreamingCompilation:
    """Fuse root compilation, reduction, empty-cut query, and Source insertion."""

    empty_cut = jnp.zeros((1, SOURCE_CAPACITY), dtype=jnp.bool_)
    initial = jnp.zeros((1, MAX_CARDS, WORD_COUNT), dtype=jnp.uint32)

    def visit(card_acc, transition):
        family, axis_selected = root_compiler(
            value.descriptor_valid[transition],
            value.descriptor_axis_masks[transition],
        )
        focus = family[FOCUSED_FAMILY] & ~(
            family[FINESSE_FAMILY] | family[TWO_SAVE_FAMILY]
        )
        good = family[GOOD_TOUCH_FAMILY]
        source_words = family[TWO_SAVE_FAMILY] | family[SOURCE_ORDINARY_FAMILY]
        response = _play_response(card_acc, value, transition)
        satisfiable, universal, final = _evaluate_root(
            value.base_words,
            value.scalar_violation[transition],
            value.root_evaluable[transition],
            focus,
            good,
            response,
        )
        card_acc = _add_source_after_query(
            card_acc, value, transition, source_words, empty_cut
        )
        return card_acc, (
            axis_selected,
            focus,
            good,
            source_words,
            satisfiable,
            universal[0],
            final[0],
        )

    _, outputs = jax.lax.scan(
        visit, initial, jnp.arange(ROOT_CAPACITY, dtype=jnp.int32)
    )
    axis_selected, focus, good, source_words, satisfiable, universal, final = outputs
    return StreamingCompilation(
        *_metadata(value, within_capacity, valid_input),
        axis_selected,
        focus,
        good,
        source_words,
        satisfiable,
        final,
        universal,
    )


def _empty_compilation(value, within_capacity, valid_input) -> StreamingCompilation:
    """Build canonical zero relations after any certificate failure."""

    words = jnp.zeros((ROOT_CAPACITY, WORD_COUNT), dtype=jnp.uint32)
    roots = jnp.zeros((ROOT_CAPACITY,), dtype=jnp.bool_)
    rules = jnp.zeros((ROOT_CAPACITY, CLASSIFIER_COUNT), dtype=jnp.bool_)
    return StreamingCompilation(
        *_metadata(value, within_capacity, valid_input),
        roots,
        words,
        words,
        words,
        roots,
        roots,
        rules,
    )


def _compile_streaming_history(value, root_compiler) -> StreamingCompilation:
    """Validate and compile through one statically selected exact backend."""

    within_capacity, valid_input = factorized.factorized_history_status(value)
    return jax.lax.cond(
        valid_input,
        lambda _: _compile_valid(
            value, within_capacity, valid_input, root_compiler
        ),
        lambda _: _empty_compilation(value, within_capacity, valid_input),
        None,
    )


def compile_streaming_history(value) -> StreamingCompilation:
    """Compile with the exact scan-cost-routed axis/pair hybrid."""

    return _compile_streaming_history(value, _compile_one_root_hybrid)


def compile_streaming_history_pair(value) -> StreamingCompilation:
    """Compile with the exact pair-only backend for controlled A/B evidence."""

    return _compile_streaming_history(value, _compile_one_root_pair)


def stage0_pass(compiled: StreamingCompilation) -> StreamingPass:
    """Expose the empty-cut result produced inside the chronological compiler."""

    valid = compiled.valid_input
    return StreamingPass(
        jnp.where(valid, compiled.stage0_satisfiable, False),
        jnp.where(valid, compiled.stage0_universal_final[None, :], False),
        jnp.where(valid, compiled.stage0_universal_rule[None, :, :], False),
        compiled.within_capacity,
        valid,
    )


def query_derived_history(
    compiled: StreamingCompilation, disabled_by_cut: jax.Array
) -> StreamingPass:
    """Run exact chronological cuts over the retained derived relations."""

    if disabled_by_cut.ndim != 2 or disabled_by_cut.shape[1] != SOURCE_CAPACITY:
        raise ValueError("disabled_by_cut has the wrong Source width")
    cuts = disabled_by_cut.shape[0]
    initial = jnp.zeros((cuts, MAX_CARDS, WORD_COUNT), dtype=jnp.uint32)

    def visit(card_acc, transition):
        response = _play_response(card_acc, compiled, transition)
        satisfiable, universal, final = _evaluate_root(
            compiled.base_words,
            compiled.scalar_violation[transition],
            compiled.root_evaluable[transition],
            compiled.effective_focus_words[transition],
            compiled.good_touch_words[transition],
            response,
        )
        card_acc = _add_source_after_query(
            card_acc,
            compiled,
            transition,
            compiled.source_words_by_transition[transition],
            disabled_by_cut,
        )
        return card_acc, (satisfiable, universal, final)

    _, (satisfiable, universal, final) = jax.lax.scan(
        visit, initial, jnp.arange(ROOT_CAPACITY, dtype=jnp.int32)
    )
    valid = compiled.valid_input
    universal = jnp.swapaxes(universal, 0, 1)
    final = jnp.swapaxes(final, 0, 1)
    return StreamingPass(
        jnp.where(valid, satisfiable, False),
        jnp.where(valid, final, False),
        jnp.where(valid, universal, False),
        compiled.within_capacity,
        valid,
    )


def evaluate_streaming_history(value) -> StreamingPass:
    """Compile derived relations and query the caller's Source cuts."""

    return query_derived_history(compile_streaming_history(value), value.disabled_by_cut)


def _finalize(request, history, result, disabled_sources):
    """Apply the protected proof and Source-disable transfer unchanged."""

    fit = result.within_capacity & result.valid_input
    proven = _proven_historical_roots(
        request,
        history,
        result.satisfiable,
        result.universal_final_violation[0],
        fit,
    )
    disabled = _disable_proven_sources(history, proven, disabled_sources)
    return proven, disabled, fit


def _has_positive_historical_violation(request, history) -> jax.Array:
    """Detect authenticated positive work before any rectangle joins."""

    licenses = history.plan.action_licenses
    return jnp.any(
        licenses.valid
        & licenses.positive
        & (licenses.kind == int(LicenseKind.VIOLATION))
        & (licenses.root_boundary >= 0)
        & (licenses.root_boundary < request.target_boundary)
    )


def _no_family_result(history, within_capacity, valid_input):
    """Return the exact no-positive or invalid resolution."""

    empty = jnp.zeros_like(history.plan.sources.valid)
    return StreamingMistakenResult(
        MistakenActionResolution(empty_mistaken_actions(), empty),
        within_capacity,
        valid_input,
        jnp.asarray(0, dtype=jnp.int32),
    )


def _resolve_positive(request, history, value) -> StreamingMistakenResult:
    """Compile once, then run the exact optional disabled-Source pass."""

    compiled = compile_streaming_history(value)
    empty = jnp.zeros_like(history.plan.sources.valid)
    first = stage0_pass(compiled)
    _, disabled1, fit0 = _finalize(request, history, first, empty)
    run_second = fit0 & jnp.any(disabled1)
    final = jax.lax.cond(
        run_second,
        lambda _: query_derived_history(compiled, disabled1[None, :]),
        lambda _: first,
        None,
    )
    proven, disabled_final, final_fit = _finalize(request, history, final, disabled1)
    stable = (
        fit0
        & final_fit
        & (final.within_capacity == first.within_capacity)
        & jnp.array_equal(disabled_final, disabled1)
    )
    mistaken = _mistaken_actions_from_proofs(
        history, proven & stable, final.universal_rule_violation[0]
    )
    return StreamingMistakenResult(
        MistakenActionResolution(mistaken, disabled1),
        first.within_capacity & final.within_capacity,
        first.valid_input & final.valid_input & stable,
        jnp.where(run_second, jnp.int32(2), jnp.int32(1)),
    )


def resolve_prepared_streaming(request, history, value) -> StreamingMistakenResult:
    """Resolve one trusted same-coordinate factorized history, failing closed."""

    within_capacity, valid_input = factorized.factorized_history_status(value)
    has_positive = _has_positive_historical_violation(request, history)
    return jax.lax.cond(
        valid_input & has_positive,
        lambda _: _resolve_positive(request, history, value),
        lambda _: _no_family_result(history, within_capacity, valid_input),
        None,
    )


compile_streaming_history_jit = jax.jit(compile_streaming_history)
compile_streaming_history_pair_jit = jax.jit(compile_streaming_history_pair)
query_derived_history_jit = jax.jit(query_derived_history)
evaluate_streaming_history_jit = jax.jit(evaluate_streaming_history)
resolve_prepared_streaming_jit = jax.jit(resolve_prepared_streaming)
