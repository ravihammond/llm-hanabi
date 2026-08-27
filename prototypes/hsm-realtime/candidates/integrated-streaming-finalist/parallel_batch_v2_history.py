"""Positive-only factor construction and exact historical root worklists."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from parallel_batch_v2_common import (
    ScheduleCounts,
    add_counts,
    broadcast_one,
    factorized,
    integrated,
    lane_at,
    replace_counts,
    streaming,
    tree_gather,
    tree_scatter,
    tree_where,
    zero_counts,
)


class RootRelations(NamedTuple):
    """Three exact query-sufficient relation arrays and backend metadata."""

    focus: jax.Array
    good: jax.Array
    source: jax.Array
    axis_selected: jax.Array


def _empty_relations(width: int) -> RootRelations:
    """Allocate exact reduced relation arrays at one semantic capacity."""

    words = jnp.zeros(
        (width, streaming.ROOT_CAPACITY, streaming.WORD_COUNT), dtype=jnp.uint32
    )
    axis = jnp.zeros((width, streaming.ROOT_CAPACITY), dtype=jnp.bool_)
    return RootRelations(words, words, words, axis)


def _reduce_families(families):
    """Reduce five exact families to the three relations observed by queries."""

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
    return _reduce_families(streaming._compile_compacted_axis(*compact[1:]))


def _pair_root(valid, masks, rank_capacity: int):
    """Compile one root through one Python-static exact pair-rank kernel."""

    _, compact_valid, compact_masks, compact_families = streaming._compact_root(
        valid, masks
    )
    families = streaming._compile_rank(
        compact_valid, compact_masks, compact_families, rank_capacity
    )
    return _reduce_families(families)


def _scatter_roots(relations, work_ids, live, updates):
    """Scatter unique roots while all padding targets one-past-end coordinates."""

    width = relations.focus.shape[0]
    roots = streaming.ROOT_CAPACITY
    lanes = jnp.where(live, work_ids // roots, width)
    rows = jnp.where(live, work_ids % roots, roots)

    def scatter(base, values):
        return base.at[lanes, rows].set(values, mode="drop")

    return relations._replace(
        focus=scatter(relations.focus, updates[0]),
        good=scatter(relations.good, updates[1]),
        source=scatter(relations.source, updates[2]),
    )


def _flat_descriptors(values):
    """Flatten semantic-lane/root coordinates without changing rank capacity."""

    capacity = values.descriptor_valid.shape[0] * streaming.ROOT_CAPACITY
    valid = values.descriptor_valid.reshape(capacity, streaming.PRIMITIVE_RANK)
    masks = values.descriptor_axis_masks.reshape(
        capacity, streaming.PRIMITIVE_RANK, streaming.FRONTIER_COUNT
    )
    return capacity, valid, masks


def _run_axis(relations, values, route, chunk_width: int):
    """Run dynamic live axis chunks with at most Ka-1 dropped computations."""

    capacity, flat_valid, flat_masks = _flat_descriptors(values)
    count = jnp.sum(route, dtype=jnp.int32)
    slots = jnp.nonzero(route.reshape(-1), size=capacity, fill_value=0)[0]
    padded = jnp.pad(slots, (0, chunk_width), constant_values=capacity)

    def has_chunk(state):
        return state[0] < count

    def add_chunk(state):
        offset, current, chunks = state
        ids = jax.lax.dynamic_slice(padded, (offset,), (chunk_width,))
        live = offset + jnp.arange(chunk_width, dtype=jnp.int32) < count
        safe = jnp.clip(ids, 0, capacity - 1)
        updates = jax.vmap(_axis_root)(flat_valid[safe], flat_masks[safe])
        current = _scatter_roots(current, ids, live, updates)
        return offset + chunk_width, current, chunks + 1

    zero = jnp.asarray(0, dtype=jnp.int32)
    _, result, chunks = jax.lax.while_loop(
        has_chunk, add_chunk, (zero, relations, zero)
    )
    return result, chunks


def _run_pair(relations, values, route, rank_capacity: int, chunk_width: int):
    """Run compact homogeneous pair chunks at one fixed rank capacity."""

    capacity, flat_valid, flat_masks = _flat_descriptors(values)
    count = jnp.sum(route, dtype=jnp.int32)
    slots = jnp.nonzero(route.reshape(-1), size=capacity, fill_value=0)[0]
    padded = jnp.pad(slots, (0, chunk_width), constant_values=capacity)

    def has_chunk(state):
        return state[0] < count

    def add_chunk(state):
        offset, current, chunks = state
        ids = jax.lax.dynamic_slice(padded, (offset,), (chunk_width,))
        live = offset + jnp.arange(chunk_width, dtype=jnp.int32) < count
        safe = jnp.clip(ids, 0, capacity - 1)
        compile_one = lambda valid, masks: _pair_root(
            valid, masks, rank_capacity
        )
        updates = jax.vmap(compile_one)(flat_valid[safe], flat_masks[safe])
        current = _scatter_roots(current, ids, live, updates)
        return offset + chunk_width, current, chunks + 1

    zero = jnp.asarray(0, dtype=jnp.int32)
    _, result, chunks = jax.lax.while_loop(
        has_chunk, add_chunk, (zero, relations, zero)
    )
    return result, chunks


def _route_metadata(values, valid):
    """Form disjoint/exhaustive evaluable empty, axis, and pair root masks."""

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
    evaluable = valid[:, None] & values.root_evaluable
    empty = evaluable & (rank == 0)
    axis = evaluable & (rank > 0) & (
        scan_cost <= streaming.AXIS_SCAN_COST_LIMIT
    )
    pair = evaluable & (rank > 0) & ~axis
    return rank, scan_cost, empty, axis, pair


def _maybe_axis(relations, values, route, width: int):
    """Skip the complete axis bucket when no evaluable root selects it."""

    return jax.lax.cond(
        jnp.any(route),
        lambda current: _run_axis(current, values, route, width),
        lambda current: (current, jnp.asarray(0, dtype=jnp.int32)),
        relations,
    )


def _maybe_pair(relations, values, route, rank: int, width: int):
    """Skip one fixed-rank pair bucket when its worklist is empty."""

    return jax.lax.cond(
        jnp.any(route),
        lambda current: _run_pair(current, values, route, rank, width),
        lambda current: (current, jnp.asarray(0, dtype=jnp.int32)),
        relations,
    )


def _compile_relations(values, slot_live, axis_width: int, pair_width: int):
    """Compile roots with root-evaluable scheduling and four pair buckets."""

    within, valid = jax.vmap(factorized.factorized_history_status)(values)
    valid &= slot_live
    rank, scan_cost, empty, axis, pair = _route_metadata(values, valid)
    relations = _empty_relations(slot_live.size)._replace(
        axis_selected=valid[:, None]
        & (scan_cost <= streaming.AXIS_SCAN_COST_LIMIT)
    )
    relations, axis_chunks = _maybe_axis(
        relations, values, axis, axis_width
    )
    pair2 = pair & (rank <= 2)
    pair8 = pair & (rank > 2) & (rank <= 8)
    pair16 = pair & (rank > 8) & (rank <= 16)
    pair42 = pair & (rank > 16)
    relations, chunks2 = _maybe_pair(
        relations, values, pair2, 2, pair_width
    )
    relations, chunks8 = _maybe_pair(
        relations, values, pair8, 8, pair_width
    )
    relations, chunks16 = _maybe_pair(
        relations, values, pair16, 16, pair_width
    )
    relations, chunks42 = _maybe_pair(
        relations, values, pair42, 42, pair_width
    )
    counts = replace_counts(
        zero_counts(),
        history_empty_roots=jnp.sum(empty, dtype=jnp.int32),
        history_axis_roots=jnp.sum(axis, dtype=jnp.int32),
        history_pair_rank2_roots=jnp.sum(pair2, dtype=jnp.int32),
        history_pair_rank8_roots=jnp.sum(pair8, dtype=jnp.int32),
        history_pair_rank16_roots=jnp.sum(pair16, dtype=jnp.int32),
        history_pair_rank42_roots=jnp.sum(pair42, dtype=jnp.int32),
        history_axis_chunks=axis_chunks,
        history_pair_chunks=chunks2 + chunks8 + chunks16 + chunks42,
    )
    return relations, within, valid, counts


def _assemble(value, relations, within_capacity, valid_input):
    """Run one exact query-before-add Source scan for one factor-valid lane."""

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
    return streaming.StreamingCompilation(
        *streaming._metadata(value, within_capacity, valid_input),
        relations.axis_selected & valid_input,
        jnp.where(valid_input, relations.focus, jnp.uint32(0)),
        jnp.where(valid_input, relations.good, jnp.uint32(0)),
        jnp.where(valid_input, relations.source, jnp.uint32(0)),
        jnp.where(valid_input, satisfiable, False),
        jnp.where(valid_input, final, False),
        jnp.where(valid_input, universal, False),
    )


def _compile_one(value, relations, within, valid):
    """Avoid the 72-transition assembly scan for a factor-invalid lane."""

    return jax.lax.cond(
        valid,
        lambda _: _assemble(value, relations, within, valid),
        lambda _: streaming._empty_compilation(value, within, valid),
        None,
    )


def _compile_assemblies(values, relations, within, valid, live_count):
    """Build Source assemblies for exactly the dynamic positive slot count."""

    width = valid.size
    first = _compile_one(
        lane_at(values, 0), lane_at(relations, 0), within[0], valid[0]
    )
    compiled = broadcast_one(first, width)

    def has_lane(state):
        return state[0] < live_count

    def add_lane(state):
        lane, current = state
        value = _compile_one(
            lane_at(values, lane),
            lane_at(relations, lane),
            within[lane],
            valid[lane],
        )
        return lane + 1, jax.tree.map(
            lambda old, new: old.at[lane].set(new), current, value
        )

    compiled = jax.lax.while_loop(
        has_lane,
        add_lane,
        (jnp.asarray(1, dtype=jnp.int32), compiled),
    )[1]
    return compiled, jnp.sum(
        valid & (jnp.arange(width, dtype=jnp.int32) < live_count),
        dtype=jnp.int32,
    )


def _run_second_queries(compiled, disabled, run_second, first):
    """Query exactly the dynamic compact pass-one count."""

    width = run_second.size
    count = jnp.sum(run_second, dtype=jnp.int32)
    slots = jnp.nonzero(run_second, size=width, fill_value=0)[0]

    def has_lane(state):
        return state[0] < count

    def add_lane(state):
        offset, current = state
        lane = slots[offset]
        value = streaming.query_derived_history(
            lane_at(compiled, lane), disabled[lane][None, :]
        )
        current = jax.tree.map(
            lambda old, new: old.at[lane].set(new), current, value
        )
        return offset + 1, current

    final = jax.lax.while_loop(
        has_lane,
        add_lane,
        (jnp.asarray(0, dtype=jnp.int32), first),
    )[1]
    return final, count


def _resolve_positive(requests, histories, values, slot_live, axis_width, pair_width):
    """Resolve one compact positive group with at most one second Source pass."""

    live_count = jnp.sum(slot_live, dtype=jnp.int32)
    relations, within, valid, route_counts = _compile_relations(
        values, slot_live, axis_width, pair_width
    )
    compiled, assembly_scans = _compile_assemblies(
        values, relations, within, valid, live_count
    )
    no_family = jax.vmap(streaming._no_family_result)(histories, within, valid)
    first = jax.vmap(streaming.stage0_pass)(compiled)
    empty = jnp.zeros_like(histories.plan.sources.valid)
    _, disabled1, fit0 = jax.vmap(streaming._finalize)(
        requests, histories, first, empty
    )
    run_second = slot_live & valid & fit0 & jnp.any(disabled1, axis=1)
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
    counts = replace_counts(
        route_counts,
        history_assembly_scans=assembly_scans,
        history_second_passes=second_count,
    )
    return tree_where(slot_live & valid, resolved, no_family), counts


def _factor_values(atomic, slots, count):
    """Construct factor IR exactly count times, never once per static slot."""

    width = slots.size
    compact = tree_gather(atomic, slots)
    empty_cut = jnp.zeros((1, factorized.SOURCE_CAPACITY), dtype=jnp.bool_)
    build = lambda item: integrated.historical_adapter._factorized_from_atomic_inputs(
        item, empty_cut
    )
    values = broadcast_one(build(lane_at(compact, 0)), width)

    def has_lane(state):
        return state[0] < count

    def add_lane(state):
        lane, current = state
        value = build(lane_at(compact, lane))
        return lane + 1, jax.tree.map(
            lambda old, new: old.at[lane].set(new), current, value
        )

    values = jax.lax.while_loop(
        has_lane,
        add_lane,
        (jnp.asarray(1, dtype=jnp.int32), values),
    )[1]
    return compact, values


def _positive_branch(requests, atomic, positive, axis_width, pair_width, fallback):
    """Compact positive IDs before every factor build and Source assembly."""

    width = positive.size
    count = jnp.sum(positive, dtype=jnp.int32)
    slots = jnp.nonzero(positive, size=width, fill_value=0)[0]
    slot_live = jnp.arange(width, dtype=jnp.int32) < count
    compact_atomic, values = _factor_values(atomic, slots, count)
    resolved, counts = _resolve_positive(
        tree_gather(requests, slots),
        compact_atomic.history,
        values,
        slot_live,
        axis_width,
        pair_width,
    )
    counts = replace_counts(
        counts,
        positive_lanes=count,
        factor_ir_builds=count,
    )
    return tree_scatter(fallback, slots, slot_live, resolved), counts


def _empty_results(atomic, live_count):
    """Build exact empty-history guards only for dynamic live semantic slots."""

    width = jax.tree.leaves(atomic)[0].shape[0]
    result = broadcast_one(integrated._empty_mistaken_result(lane_at(atomic, 0)), width)

    def has_lane(state):
        return state[0] < live_count

    def add_lane(state):
        lane, current = state
        value = integrated._empty_mistaken_result(lane_at(atomic, lane))
        return lane + 1, jax.tree.map(
            lambda old, new: old.at[lane].set(new), current, value
        )

    return jax.lax.while_loop(
        has_lane,
        add_lane,
        (jnp.asarray(1, dtype=jnp.int32), result),
    )[1]


def resolve_history_batch(
    requests,
    atomic,
    slot_live,
    *,
    history_axis_width: int,
    history_pair_width: int,
):
    """Take the no-positive route before any factor IR or physical-mask work."""

    live_count = jnp.sum(slot_live, dtype=jnp.int32)
    fallback = _empty_results(atomic, live_count)
    positive = slot_live & jax.vmap(
        integrated.historical_adapter._has_positive_historical_violation
    )(requests, atomic.history)
    no_positive = jnp.sum(slot_live & ~positive, dtype=jnp.int32)

    def run(_):
        result, counts = _positive_branch(
            requests,
            atomic,
            positive,
            history_axis_width,
            history_pair_width,
            fallback,
        )
        return result, replace_counts(counts, no_positive_lanes=no_positive)

    def skip(_):
        counts = replace_counts(zero_counts(), no_positive_lanes=no_positive)
        return fallback, counts

    return jax.lax.cond(jnp.any(positive), run, skip, None)
