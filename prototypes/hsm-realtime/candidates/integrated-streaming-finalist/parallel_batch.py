"""Static homogeneous-bucket batch experiment for the integrated finalist.

This research-only module keeps compiler-owned chronology, accepted history,
historical factors, Source cuts, current plans, and selected folds in one call.
It replaces the serial downstream reference schedule with compact device
worklists and homogeneous axis/pair kernels.  Pair joins remain scalar to bound
peak workspace.  No caller-supplied semantic certificate enters the public
selected-action seam.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp


_HERE = Path(__file__).resolve().parent
_SERIAL_PATH = _HERE / "batch.py"
_INTEGRATED_PATH = _HERE / "integrated.py"
_EXPECTED_HASHES = {
    "serial": "5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b",
    "integrated": (
        "4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088"
    ),
}
_SUPPORTED_WIDTHS = (1, 2, 4, 8)


def _verify_inputs() -> None:
    """Reject drift at both dynamically loaded private seams."""

    paths = {"serial": _SERIAL_PATH, "integrated": _INTEGRATED_PATH}
    mismatches = []
    for name, path in paths.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != _EXPECTED_HASHES[name]:
            mismatches.append(
                f"{name}: expected {_EXPECTED_HASHES[name]}, got {actual}"
            )
    if mismatches:
        raise ImportError("parallel batch dependency drift: " + "; ".join(mismatches))


def _load(path: Path, name: str):
    """Load one frozen path without allowing same-name substitution."""

    existing = sys.modules.get(name)
    if existing is not None:
        loaded_file = getattr(existing, "__file__", None)
        if loaded_file is None or Path(loaded_file).resolve() != path.resolve():
            raise ImportError(f"module name {name} is not owned by {path}")
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load prototype dependency {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_verify_inputs()
serial = _load(_SERIAL_PATH, "integrated_streaming_finalist_serial_batch")
integrated = serial.integrated
retained = integrated.chronology_retained
streaming = integrated.historical_streaming
factorized = integrated.factorized
final_streaming = integrated.final_streaming

BatchSelectedCarry = serial.BatchSelectedCarry
BatchSelectedResult = serial.BatchSelectedResult
initialize_batch_carry = serial.initialize_batch_carry


class _RootRelations(NamedTuple):
    """Reduced exact historical relations for a compact positive lane group."""

    focus: jax.Array
    good: jax.Array
    source: jax.Array
    axis_selected: jax.Array


class _RouteCounts(NamedTuple):
    """Compact internal counters used only by schedule-focused tests."""

    history_axis_roots: jax.Array
    history_pair_roots: jax.Array
    history_second_passes: jax.Array
    current_scalar_lanes: jax.Array
    current_axis_lanes: jax.Array
    current_pair_lanes: jax.Array


class _GroupResult(NamedTuple):
    """One semantic group's compact observable and route counters."""

    semantics: object
    counts: _RouteCounts


def _tree_gather(values, ids):
    """Gather a static slot vector, mapping drop sentinels to safe lane zero."""

    size = jax.tree.leaves(values)[0].shape[0]
    safe = jnp.clip(ids, 0, size - 1)
    return jax.tree.map(lambda value: value[safe], values)


def _tree_where(mask, selected, fallback):
    """Select batched pytrees with rank-aware Boolean broadcasting."""

    return jax.tree.map(
        lambda new, old: jnp.where(
            mask.reshape(mask.shape + (1,) * (new.ndim - mask.ndim)), new, old
        ),
        selected,
        fallback,
    )


def _tree_scatter(base, targets, live, updates):
    """Scatter unique live slots and drop every padded out-of-range target."""

    size = jax.tree.leaves(base)[0].shape[0]
    destination = jnp.where(live, targets, size)
    return jax.tree.map(
        lambda old, new: old.at[destination].set(new, mode="drop"), base, updates
    )


def _broadcast_one(value, width: int):
    """Broadcast one scalar pytree into a fixed static lane width."""

    return jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (width,) + leaf.shape), value
    )


def _empty_relations(width: int) -> _RootRelations:
    """Allocate the three exact relation arrays and backend evidence."""

    roots = streaming.ROOT_CAPACITY
    words = streaming.WORD_COUNT
    empty_words = jnp.zeros((width, roots, words), dtype=jnp.uint32)
    return _RootRelations(
        empty_words,
        empty_words,
        empty_words,
        jnp.zeros((width, roots), dtype=jnp.bool_),
    )


def _reduce_families(families) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Reduce five exact families to the three query-sufficient relations."""

    focus = families[streaming.FOCUSED_FAMILY] & ~(
        families[streaming.FINESSE_FAMILY]
        | families[streaming.TWO_SAVE_FAMILY]
    )
    good = families[streaming.GOOD_TOUCH_FAMILY]
    source = (
        families[streaming.TWO_SAVE_FAMILY]
        | families[streaming.SOURCE_ORDINARY_FAMILY]
    )
    return focus, good, source


def _axis_root(valid, masks):
    """Compile one root through only the exact axis-streaming kernel."""

    compact = streaming._compact_root(valid, masks)
    families = streaming._compile_compacted_axis(*compact[1:])
    return _reduce_families(families)


def _pair_root(valid, masks, rank_capacity: int):
    """Compile one root through one statically chosen exact pair bucket."""

    _, compact_valid, compact_masks, compact_families = streaming._compact_root(
        valid, masks
    )
    families = streaming._compile_rank(
        compact_valid, compact_masks, compact_families, rank_capacity
    )
    return _reduce_families(families)


def _scatter_root_updates(relations, work_ids, live, updates):
    """Scatter compact root relations without a padded root-zero alias."""

    width = relations.focus.shape[0]
    roots = streaming.ROOT_CAPACITY
    target_lane = jnp.where(live, work_ids // roots, width)
    target_root = jnp.where(live, work_ids % roots, roots)

    def scatter(base, value):
        return base.at[target_lane, target_root].set(value, mode="drop")

    return relations._replace(
        focus=scatter(relations.focus, updates[0]),
        good=scatter(relations.good, updates[1]),
        source=scatter(relations.source, updates[2]),
    )


def _run_axis_roots(relations, values, work_mask, chunk_width: int):
    """Run compact homogeneous axis chunks with out-of-range padding."""

    work_capacity = work_mask.size
    count = jnp.sum(work_mask, dtype=jnp.int32)
    slots = jnp.nonzero(work_mask.reshape(-1), size=work_capacity, fill_value=0)[0]
    padded = jnp.pad(slots, (0, chunk_width), constant_values=work_capacity)
    flat_valid = values.descriptor_valid.reshape(
        work_capacity, streaming.PRIMITIVE_RANK
    )
    flat_masks = values.descriptor_axis_masks.reshape(
        work_capacity, streaming.PRIMITIVE_RANK, streaming.FRONTIER_COUNT
    )

    def has_chunk(state):
        return state[0] < count

    def add_chunk(state):
        offset, current = state
        ids = jax.lax.dynamic_slice(padded, (offset,), (chunk_width,))
        live = offset + jnp.arange(chunk_width, dtype=jnp.int32) < count
        safe = jnp.clip(ids, 0, work_capacity - 1)
        updates = jax.vmap(_axis_root)(flat_valid[safe], flat_masks[safe])
        current = _scatter_root_updates(current, ids, live, updates)
        return offset + chunk_width, current

    return jax.lax.while_loop(
        has_chunk, add_chunk, (jnp.asarray(0, dtype=jnp.int32), relations)
    )[1]


def _run_pair_roots(relations, values, work_mask, rank_capacity: int):
    """Visit one exact pair-rank bucket sequentially to cap dense workspace."""

    work_capacity = work_mask.size
    count = jnp.sum(work_mask, dtype=jnp.int32)
    slots = jnp.nonzero(work_mask.reshape(-1), size=work_capacity, fill_value=0)[0]
    flat_valid = values.descriptor_valid.reshape(
        work_capacity, streaming.PRIMITIVE_RANK
    )
    flat_masks = values.descriptor_axis_masks.reshape(
        work_capacity, streaming.PRIMITIVE_RANK, streaming.FRONTIER_COUNT
    )

    def has_root(state):
        return state[0] < count

    def add_root(state):
        offset, current = state
        work_id = slots[offset]
        updates = _pair_root(
            flat_valid[work_id], flat_masks[work_id], rank_capacity
        )
        current = _scatter_root_updates(
            current,
            work_id[None],
            jnp.ones((1,), dtype=jnp.bool_),
            tuple(value[None] for value in updates),
        )
        return offset + 1, current

    return jax.lax.while_loop(
        has_root, add_root, (jnp.asarray(0, dtype=jnp.int32), relations)
    )[1]


def _route_metadata(values, valid):
    """Compute exact rank, smaller-side scan cost, and disjoint work masks."""

    rank = jnp.sum(values.descriptor_valid, axis=-1, dtype=jnp.int32)
    widths = jax.lax.population_count(values.descriptor_axis_masks).astype(
        jnp.int32
    )
    scan_cost = jnp.sum(
        jnp.where(
            values.descriptor_valid[..., None],
            jnp.minimum(widths, streaming.IDENTITY_COUNT - widths),
            0,
        ),
        axis=(-2, -1),
        dtype=jnp.int32,
    )
    live = valid[:, None] & (rank > 0)
    axis = live & (scan_cost <= streaming.AXIS_SCAN_COST_LIMIT)
    pair = live & ~axis
    return rank, scan_cost, axis, pair


def _maybe_axis(relations, values, mask, chunk_width: int):
    """Skip the entire homogeneous axis bucket when its worklist is empty."""

    return jax.lax.cond(
        jnp.any(mask),
        lambda current: _run_axis_roots(current, values, mask, chunk_width),
        lambda current: current,
        relations,
    )


def _maybe_pair(relations, values, mask, rank_capacity: int):
    """Skip one fixed-rank pair bucket when its worklist is empty."""

    return jax.lax.cond(
        jnp.any(mask),
        lambda current: _run_pair_roots(
            current, values, mask, rank_capacity
        ),
        lambda current: current,
        relations,
    )


def _compile_root_relations(values, lane_live, axis_width: int):
    """Compile all exact roots through homogeneous route and rank buckets."""

    within, valid = jax.vmap(factorized.factorized_history_status)(values)
    valid &= lane_live
    rank, scan_cost, axis, pair = _route_metadata(values, valid)
    relations = _empty_relations(lane_live.size)
    relations = relations._replace(
        axis_selected=valid[:, None]
        & (scan_cost <= streaming.AXIS_SCAN_COST_LIMIT)
    )
    relations = _maybe_axis(relations, values, axis, axis_width)
    relations = _maybe_pair(relations, values, pair & (rank <= 2), 2)
    relations = _maybe_pair(
        relations, values, pair & (rank > 2) & (rank <= 8), 8
    )
    relations = _maybe_pair(
        relations, values, pair & (rank > 8) & (rank <= 16), 16
    )
    relations = _maybe_pair(relations, values, pair & (rank > 16), 42)
    counts = (
        jnp.sum(axis, dtype=jnp.int32),
        jnp.sum(pair, dtype=jnp.int32),
    )
    return relations, within, valid, counts


def _assemble_compilation(value, relations, within_capacity, valid_input):
    """Run Source query-before-add over precompiled exact root relations."""

    empty_cut = jnp.zeros((1, streaming.SOURCE_CAPACITY), dtype=jnp.bool_)
    initial = jnp.zeros(
        (1, streaming.MAX_CARDS, streaming.WORD_COUNT), dtype=jnp.uint32
    )

    def visit(card_acc, transition):
        response = streaming._play_response(card_acc, value, transition)
        satisfiable, universal, final = streaming._evaluate_root(
            value.base_words,
            value.scalar_violation[transition],
            value.root_evaluable[transition],
            relations.focus[transition],
            relations.good[transition],
            response,
        )
        card_acc = streaming._add_source_after_query(
            card_acc,
            value,
            transition,
            relations.source[transition],
            empty_cut,
        )
        return card_acc, (satisfiable, universal[0], final[0])

    _, (satisfiable, universal, final) = jax.lax.scan(
        visit,
        initial,
        jnp.arange(streaming.ROOT_CAPACITY, dtype=jnp.int32),
    )
    valid = jnp.asarray(valid_input)
    return streaming.StreamingCompilation(
        *streaming._metadata(value, within_capacity, valid),
        relations.axis_selected & valid,
        jnp.where(valid, relations.focus, jnp.uint32(0)),
        jnp.where(valid, relations.good, jnp.uint32(0)),
        jnp.where(valid, relations.source, jnp.uint32(0)),
        jnp.where(valid, satisfiable, False),
        jnp.where(valid, final, False),
        jnp.where(valid, universal, False),
    )


def _compile_historical(values, lane_live, axis_width: int):
    """Build exact reduced streaming compilations for compact positive lanes."""

    relations, within, valid, counts = _compile_root_relations(
        values, lane_live, axis_width
    )
    compiled = jax.vmap(_assemble_compilation)(
        values, relations, within, valid
    )
    return compiled, within, valid, counts


def _run_second_queries(compiled, disabled, run_second, first):
    """Run only live pass-one Source queries through a scalar device loop."""

    width = run_second.size
    count = jnp.sum(run_second, dtype=jnp.int32)
    slots = jnp.nonzero(run_second, size=width, fill_value=0)[0]

    def has_query(state):
        return state[0] < count

    def add_query(state):
        offset, current = state
        lane = slots[offset]
        compilation = jax.tree.map(lambda value: value[lane], compiled)
        value = streaming.query_derived_history(
            compilation, disabled[lane][None, :]
        )
        current = jax.tree.map(
            lambda old, new: old.at[lane].set(new), current, value
        )
        return offset + 1, current

    final = jax.lax.while_loop(
        has_query, add_query, (jnp.asarray(0, dtype=jnp.int32), first)
    )[1]
    return final, count


def _resolved_positive(requests, histories, values, lane_live, axis_width: int):
    """Resolve one compact positive group with an optional scalar second pass."""

    compiled, within, valid, route_counts = _compile_historical(
        values, lane_live, axis_width
    )
    no_family = jax.vmap(streaming._no_family_result)(histories, within, valid)
    first = jax.vmap(streaming.stage0_pass)(compiled)
    empty = jnp.zeros_like(histories.plan.sources.valid)
    _, disabled1, fit0 = jax.vmap(streaming._finalize)(
        requests, histories, first, empty
    )
    run_second = valid & fit0 & jnp.any(disabled1, axis=1)
    final, second_count = _run_second_queries(
        compiled, disabled1, run_second, first
    )
    proven, disabled_final, final_fit = jax.vmap(streaming._finalize)(
        requests, histories, final, disabled1
    )
    stable = (
        fit0
        & final_fit
        & (final.within_capacity == first.within_capacity)
        & jnp.all(disabled_final == disabled1, axis=1)
    )
    mistaken = jax.vmap(streaming._mistaken_actions_from_proofs)(
        histories,
        proven & stable[:, None],
        final.universal_rule_violation[:, 0],
    )
    resolved = streaming.StreamingMistakenResult(
        streaming.MistakenActionResolution(mistaken, disabled1),
        first.within_capacity & final.within_capacity,
        first.valid_input & final.valid_input & stable,
        jnp.where(run_second, jnp.int32(2), jnp.int32(1)),
    )
    return _tree_where(valid & lane_live, resolved, no_family), (
        route_counts[0],
        route_counts[1],
        second_count,
    )


def _positive_branch(requests, atomic, positive, axis_width: int, fallback):
    """Compact positive lanes before constructing any factorized history IR."""

    width = positive.size
    count = jnp.sum(positive, dtype=jnp.int32)
    slots = jnp.nonzero(positive, size=width, fill_value=width)[0]
    live = jnp.arange(width, dtype=jnp.int32) < count
    compact_atomic = _tree_gather(atomic, slots)
    compact_requests = _tree_gather(requests, slots)
    empty_cut = jnp.zeros(
        (streaming.SOURCE_CAPACITY,), dtype=jnp.bool_
    )
    values = jax.vmap(
        lambda item: integrated.historical_adapter._factorized_from_atomic_inputs(
            item, empty_cut[None, :]
        )
    )(compact_atomic)
    resolved, counts = _resolved_positive(
        compact_requests,
        compact_atomic.history,
        values,
        live,
        axis_width,
    )
    return _tree_scatter(fallback, slots, live, resolved), counts


def _resolve_history_batch(requests, atomic, live, axis_width: int):
    """Take the exact no-positive shortcut before optional factor compilation."""

    fallback = jax.vmap(integrated._empty_mistaken_result)(atomic)
    positive = live & jax.vmap(
        streaming._has_positive_historical_violation
    )(requests, atomic.history)
    zeros = (
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )
    return jax.lax.cond(
        jnp.any(positive),
        lambda _: _positive_branch(
            requests, atomic, positive, axis_width, fallback
        ),
        lambda _: (fallback, zeros),
        None,
    )


def _compile_private_current_program(plan, context, frame_id, action, complete):
    """Compile one current program from same-call rows and private gates."""

    classifier = integrated.historical_adapter.selected_classifier
    enabled, semantic_valid = classifier._license_semantic_gate(
        plan, frame_id, action
    )
    gates = final_streaming._LicenseGates(enabled, semantic_valid)
    program = final_streaming._compile_fast_program(plan, context, gates)
    valid = (
        context.valid_input
        & classifier._context_is_canonical(context)
        & (context.frame_id == frame_id)
        & complete
        & program.valid_input
    )
    return program, valid


def _run_current_axis(outputs, programs, contexts, route, chunk_width: int):
    """Run only compact current axis lanes in homogeneous static chunks."""

    width = route.size
    count = jnp.sum(route, dtype=jnp.int32)
    slots = jnp.nonzero(route, size=width, fill_value=0)[0]
    padded = jnp.pad(slots, (0, chunk_width), constant_values=width)

    def has_chunk(state):
        return state[0] < count

    def add_chunk(state):
        offset, current = state
        ids = jax.lax.dynamic_slice(padded, (offset,), (chunk_width,))
        live = offset + jnp.arange(chunk_width, dtype=jnp.int32) < count
        selected_programs = _tree_gather(programs, ids)
        selected_contexts = _tree_gather(contexts, ids)
        values = jax.vmap(final_streaming._axis_stream_fold)(
            selected_programs, selected_contexts, live
        )
        current = _tree_scatter(current, ids, live, values)
        return offset + chunk_width, current

    return jax.lax.while_loop(
        has_chunk, add_chunk, (jnp.asarray(0, dtype=jnp.int32), outputs)
    )[1]


def _run_current_pair(outputs, programs, contexts, route):
    """Run current pair lanes sequentially to cap the 180-rank workspace."""

    width = route.size
    count = jnp.sum(route, dtype=jnp.int32)
    slots = jnp.nonzero(route, size=width, fill_value=0)[0]

    def has_lane(state):
        return state[0] < count

    def add_lane(state):
        offset, current = state
        lane = slots[offset]
        program = jax.tree.map(lambda value: value[lane], programs)
        context = jax.tree.map(lambda value: value[lane], contexts)
        value = final_streaming._pair_fold(
            program, context, jnp.asarray(True)
        )
        current = jax.tree.map(
            lambda old, new: old.at[lane].set(new), current, value
        )
        return offset + 1, current

    return jax.lax.while_loop(
        has_lane, add_lane, (jnp.asarray(0, dtype=jnp.int32), outputs)
    )[1]


def _classify_current_batch(programs, contexts, valid, axis_width: int):
    """Classify disjoint current scalar, axis, and scalar-pair worklists."""

    scalar_route = valid & (programs.rectangle_count == 0)
    axis_route = (
        valid
        & (programs.rectangle_count > 0)
        & (programs.scan_cost <= final_streaming._AXIS_SCAN_COST_LIMIT)
    )
    pair_route = valid & (programs.rectangle_count > 0) & ~axis_route
    outputs = final_streaming._invalid_batch(valid.size)
    scalar_values = jax.vmap(final_streaming._scalar_fold)(
        programs, contexts, scalar_route
    )
    outputs = final_streaming._mask_fold(
        scalar_route, scalar_values, outputs
    )
    outputs = jax.lax.cond(
        jnp.any(axis_route),
        lambda current: _run_current_axis(
            current, programs, contexts, axis_route, axis_width
        ),
        lambda current: current,
        outputs,
    )
    outputs = jax.lax.cond(
        jnp.any(pair_route),
        lambda current: _run_current_pair(
            current, programs, contexts, pair_route
        ),
        lambda current: current,
        outputs,
    )
    counts = (
        jnp.sum(scalar_route, dtype=jnp.int32),
        jnp.sum(axis_route, dtype=jnp.int32),
        jnp.sum(pair_route, dtype=jnp.int32),
    )
    return outputs, counts


def _frame_ids(requests, boundaries):
    """Build the exact current ONTIC frame ID for every compact lane."""

    kind = integrated.KnowledgeFrameKind.ONTIC
    return jax.vmap(
        lambda request, boundary: integrated.knowledge_frame_id(
            request.target_boundary,
            request.perspective_player,
            boundary.replay.num_players,
            kind,
        )
    )(requests, boundaries)


def _current_stage(boundaries, requests, chronology, atomic, mistaken, actions, live):
    """Compile current writers and compact plans for one semantic group."""

    semantics = integrated._PreparedSemanticState(
        chronology,
        atomic.history,
        atomic.context,
        mistaken,
        atomic.accepted_complete,
    )
    current, compact, compact_fit = jax.vmap(integrated._compile_current)(
        boundaries, requests, semantics, actions
    )
    action_valid = (
        live & (actions >= 0) & (actions < requests.noop_action_id)
    )
    complete = jax.vmap(integrated._capacity_fit)(
        semantics, current, compact_fit, action_valid
    )
    programs, valid = jax.vmap(_compile_private_current_program)(
        compact,
        atomic.context,
        _frame_ids(requests, boundaries),
        actions,
        complete,
    )
    return current, compact_fit, complete, programs, valid


def _group_semantics(
    boundaries,
    requests,
    chronology,
    actions,
    live,
    history_axis_width: int,
    current_axis_width: int,
) -> _GroupResult:
    """Evaluate one static semantic group without vmapped backend branches."""

    atomic = jax.vmap(integrated._atomic_inputs)(
        boundaries, requests, chronology
    )
    mistaken, history_counts = _resolve_history_batch(
        requests, atomic, live, history_axis_width
    )
    current, compact_fit, complete, programs, current_valid = _current_stage(
        boundaries,
        requests,
        chronology,
        atomic,
        mistaken,
        actions,
        live,
    )
    fold, current_counts = _classify_current_batch(
        programs, atomic.context, current_valid, current_axis_width
    )
    valid = live & fold.valid_input
    semantics = serial._LaneSemanticResult(
        jnp.where(valid, fold.final_follow, False),
        jnp.where(valid, fold.final_violation, False),
        valid,
        live & atomic.context.valid_input,
        live & atomic.accepted_complete,
        live & mistaken.valid_input,
        live & mistaken.within_capacity & mistaken.valid_input,
        live & current.current_complete_fit,
        live & compact_fit,
        live & complete,
        valid,
        jnp.where(live, mistaken.pass_count, 0),
        jnp.where(live, fold.rectangle_count, -1),
        jnp.where(live, fold.scan_cost, -1),
        jnp.where(
            live,
            fold.backend_id,
            jnp.asarray(final_streaming.BACKEND_UNSUPPORTED, dtype=jnp.int8),
        ),
    )
    counts = _RouteCounts(
        history_counts[0],
        history_counts[1],
        history_counts[2],
        current_counts[0],
        current_counts[1],
        current_counts[2],
    )
    return _GroupResult(semantics, counts)


def _add_counts(left: _RouteCounts, right: _RouteCounts) -> _RouteCounts:
    """Add compact schedule counters across rolled semantic groups."""

    return jax.tree.map(lambda a, b: a + b, left, right)


def _zero_counts() -> _RouteCounts:
    """Return the additive identity for internal route evidence."""

    zero = jnp.asarray(0, dtype=jnp.int32)
    return _RouteCounts(zero, zero, zero, zero, zero, zero)


def _run_compacted_semantics(
    boundaries,
    requests,
    chronology,
    actions,
    selected,
    semantic_width: int,
    history_axis_width: int,
    current_axis_width: int,
):
    """Roll compact lanes through static groups and drop every padded scatter."""

    outer_width = selected.size
    count = jnp.sum(selected, dtype=jnp.int32)
    slots = jnp.nonzero(
        selected, size=outer_width, fill_value=outer_width
    )[0]
    padded = jnp.pad(slots, (0, semantic_width), constant_values=outer_width)
    baseline = _broadcast_one(serial._empty_semantic_result(), outer_width)

    def has_group(state):
        return state[0] < count

    def add_group(state):
        offset, current, totals = state
        ids = jax.lax.dynamic_slice(padded, (offset,), (semantic_width,))
        live = offset + jnp.arange(semantic_width, dtype=jnp.int32) < count
        group = _group_semantics(
            _tree_gather(boundaries, ids),
            _tree_gather(requests, ids),
            _tree_gather(chronology, ids),
            _tree_gather(actions, ids),
            live,
            history_axis_width,
            current_axis_width,
        )
        current = _tree_scatter(current, ids, live, group.semantics)
        return (
            offset + semantic_width,
            current,
            _add_counts(totals, group.counts),
        )

    _, semantics, counts = jax.lax.while_loop(
        has_group,
        add_group,
        (jnp.asarray(0, dtype=jnp.int32), baseline, _zero_counts()),
    )
    return semantics, count, counts


def _evaluate_parallel_batch(
    carry,
    selected_action_ids,
    execution_active,
    *,
    configured_width: int,
    semantic_width: int,
    history_axis_width: int,
    current_axis_width: int,
    mcvp_enabled: bool,
) -> BatchSelectedResult:
    """Evaluate one exact batch with compiler-owned homogeneous worklists."""

    actual_width = serial._validate_inputs(
        carry, selected_action_ids, execution_active
    )
    if actual_width != configured_width:
        raise ValueError(
            f"program width {configured_width} received width {actual_width}"
        )

    def prepare(lane):
        return integrated._request_and_boundary(
            lane, mcvp_enabled=mcvp_enabled
        )

    requests, boundaries = jax.vmap(prepare)(carry.lanes)
    chronology = retained.compile_chronological_knowledge_retained_batch(
        boundaries, requests, carry.retained, integrated._SHAPE
    )
    action_valid = (
        boundaries.active
        & (selected_action_ids >= 0)
        & (selected_action_ids < requests.noop_action_id)
    )
    scheduled = (
        execution_active
        & action_valid
        & chronology.validity.protocol_valid
        & chronology.validity.exact_output
    )
    semantics, slot_count, _ = _run_compacted_semantics(
        boundaries,
        requests,
        chronology,
        selected_action_ids,
        scheduled,
        semantic_width,
        history_axis_width,
        current_axis_width,
    )
    valid = scheduled & semantics.valid_input
    adopted = serial._adopt_states(valid, chronology.state, carry.retained)
    bits = serial._failure_bits(
        execution_active, action_valid, chronology, semantics, valid
    )
    return BatchSelectedResult(
        jnp.where(valid, semantics.follows, False),
        jnp.where(valid, semantics.violates, False),
        valid,
        BatchSelectedCarry(carry.lanes, adopted),
        bits,
        execution_active,
        execution_active & action_valid,
        scheduled,
        slot_count,
        execution_active & chronology.validity.protocol_valid,
        execution_active & chronology.validity.exact_output,
        semantics.direct_context_valid,
        semantics.accepted_complete,
        semantics.historical_valid,
        semantics.historical_complete,
        semantics.current_complete,
        semantics.compact_complete,
        semantics.plan_complete,
        semantics.final_complete,
        jnp.where(
            execution_active, chronology.validity.used_full_rebuild, False
        ),
        jnp.where(execution_active, chronology.validity.solved_root_count, 0),
        semantics.historical_pass_count,
        semantics.current_rectangle_count,
        semantics.current_scan_cost,
        semantics.current_backend_id,
    )


def _validate_program_configuration(
    width: int,
    semantic_width: int,
    history_axis_width: int,
    current_axis_width: int,
) -> None:
    """Validate every shape-affecting schedule parameter before JIT creation."""

    if width not in _SUPPORTED_WIDTHS:
        raise ValueError(f"width must be one of {_SUPPORTED_WIDTHS}, got {width}")
    for name, value in (
        ("semantic_width", semantic_width),
        ("history_axis_width", history_axis_width),
        ("current_axis_width", current_axis_width),
    ):
        if value not in _SUPPORTED_WIDTHS or value > width:
            raise ValueError(
                f"{name} must be a supported positive width <= {width}, got {value}"
            )
    if history_axis_width > semantic_width:
        raise ValueError("history_axis_width cannot exceed semantic_width")
    if current_axis_width > semantic_width:
        raise ValueError("current_axis_width cannot exceed semantic_width")


def make_parallel_batch_program(
    *,
    width: int,
    mcvp_enabled: bool,
    semantic_width: int | None = None,
    history_axis_width: int | None = None,
    current_axis_width: int | None = None,
):
    """Create one static MCVP/profile executable with only dynamic public inputs."""

    semantic = width if semantic_width is None else semantic_width
    history_axis = semantic if history_axis_width is None else history_axis_width
    current_axis = semantic if current_axis_width is None else current_axis_width
    _validate_program_configuration(
        width, semantic, history_axis, current_axis
    )
    if not isinstance(mcvp_enabled, bool):
        raise TypeError("mcvp_enabled must be one static Python Boolean")

    def program(carry, selected_action_ids, execution_active):
        return _evaluate_parallel_batch(
            carry,
            selected_action_ids,
            execution_active,
            configured_width=width,
            semantic_width=semantic,
            history_axis_width=history_axis,
            current_axis_width=current_axis,
            mcvp_enabled=mcvp_enabled,
        )

    return jax.jit(program)
