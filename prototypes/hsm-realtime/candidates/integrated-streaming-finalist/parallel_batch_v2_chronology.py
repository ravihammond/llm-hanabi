"""Preclassified ordinary/full chronology worklists for parallel batch v2."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from parallel_batch_v2_common import (
    ScheduleCounts,
    add_counts,
    integrated,
    lane_at,
    replace_counts,
    retained,
    scatter_one,
    zero_counts,
)


class ChronologyBatch(NamedTuple):
    """Plan-free proposed retained states and exact chronology certificates."""

    state: object
    validity: object


class ChronologySchedule(NamedTuple):
    """Chronology batch, pre-semantic action mask, and route evidence."""

    chronology: ChronologyBatch
    action_valid: jax.Array
    scheduled: jax.Array
    counts: ScheduleCounts


def _cached_evidence_valid(state, observer):
    """Require every retained row for the selected observer to be certified."""

    valid = state.row_valid[observer]
    return jnp.all(
        ~valid
        | (
            state.row_input_valid[observer]
            & state.row_frontier_within_eight[observer]
        )
    )


def _full_suffix_eligible(boundary, request, state, observer, root_capacity: int):
    """Certify the complete missing suffix before any full subset-DP solve."""

    roots = jnp.arange(root_capacity, dtype=jnp.int16)
    target = request.target_boundary.astype(jnp.int16)
    selected = (roots > state.cached_through[observer]) & (roots <= target)
    sources = retained._row_sources(boundary, roots, selected)
    source_valid, frontier = retained._source_certificates(
        sources[2], sources[5], sources[3], sources[4]
    )
    return jnp.all(
        ~selected | (sources[1] & source_valid & (frontier <= 8))
    )


def _classification(boundaries, requests, states, actions, execution_active):
    """Prepare retained state and classify lanes before physical solving."""

    shape = integrated._SHAPE
    prepare = lambda boundary, request, state: retained._prepare_state(
        boundary, request, state, shape
    )
    prepared = jax.vmap(prepare)(boundaries, requests, states)
    action_valid = (
        boundaries.active
        & (actions >= 0)
        & (actions < requests.noop_action_id)
    )
    requested = execution_active & action_valid
    topology = (boundaries.replay.num_players == 5) & (
        boundaries.replay.hand_size == 4
    )
    cached = jax.vmap(_cached_evidence_valid)(
        prepared.state, prepared.observer
    )
    base_valid = (
        prepared.incoming_valid & prepared.protocol_valid & topology & cached
    )
    targets = requests.target_boundary.astype(jnp.int16)
    through = jax.vmap(lambda state, observer: state.cached_through[observer])(
        prepared.state, prepared.observer
    )
    backlog = targets - through
    rebuild = jax.vmap(
        lambda state, observer: state.requires_full_rebuild[observer]
    )(prepared.state, prepared.observer)
    force_full = prepared.generation_reset | rebuild | (backlog > 5)
    fast_source = jax.vmap(retained._fast_schedule_eligible)(
        boundaries, requests, prepared.state, prepared.observer
    )
    root_capacity = shape.history.target_bound + 1
    full_source = jax.vmap(
        lambda boundary, request, state, observer: _full_suffix_eligible(
            boundary, request, state, observer, root_capacity
        )
    )(boundaries, requests, prepared.state, prepared.observer)
    ready = requested & base_valid & ~force_full & (backlog <= 0)
    ordinary = (
        requested
        & base_valid
        & ~force_full
        & (backlog > 0)
        & fast_source
    )
    full = requested & base_valid & force_full & full_source
    scheduled = ready | ordinary | full
    return prepared, action_valid, ready, ordinary, full, scheduled


def _scatter_scheduled(base, lane, update):
    """Install one unique scheduled update in its original lane."""

    return jax.tree.map(lambda old, new: old.at[lane].set(new), base, update)


def _run_ordinary(boundaries, requests, prepared, selected, scheduled):
    """Visit compact ordinary lanes; each executes one homogeneous five-root vmap."""

    width = selected.size
    count = jnp.sum(selected, dtype=jnp.int32)
    slots = jnp.nonzero(selected, size=width, fill_value=0)[0]

    def has_lane(state):
        return state[0] < count

    def add_lane(state):
        offset, current = state
        lane = slots[offset]
        update = retained._fast_update(
            lane_at(boundaries, lane),
            lane_at(requests, lane),
            lane_at(prepared.state, lane),
            prepared.observer[lane],
            integrated._SHAPE,
        )
        return offset + 1, _scatter_scheduled(current, lane, update)

    return jax.lax.while_loop(
        has_lane,
        add_lane,
        (jnp.asarray(0, dtype=jnp.int32), scheduled),
    )[1]


def _full_chunked(boundary, request, prepared, root_width: int):
    """Solve one exact full suffix in fixed root chunks, never as 73 roots."""

    observer = prepared.observer
    target = request.target_boundary.astype(jnp.int16)
    start = prepared.state.cached_through[observer] + jnp.int16(1)
    root_count = jnp.maximum(target - start + jnp.int16(1), jnp.int16(0))
    root_offsets = jnp.arange(root_width, dtype=jnp.int16)
    initial = (
        jnp.asarray(0, dtype=jnp.int32),
        prepared.state,
        jnp.asarray(True),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )

    def has_chunk(state):
        return state[0] < root_count

    def add_chunk(state):
        offset, current, exact, solved, chunks = state
        roots = start + offset.astype(jnp.int16) + root_offsets
        selected = roots <= target
        sources = retained._row_sources(boundary, roots, selected)
        projected = retained._solve_subset_batch(
            sources[2], sources[5], sources[3], sources[4], sources[1]
        )
        chunk_exact = jnp.all(
            ~selected
            | (projected.input_valid & projected.frontier_within_bound)
        )
        current = retained._store_rows(
            current, observer, roots, selected, sources, projected
        )
        return (
            offset + root_width,
            current,
            exact & chunk_exact,
            solved + jnp.sum(selected, dtype=jnp.int32),
            chunks + 1,
        )

    _, state, exact, solved, chunks = jax.lax.while_loop(
        has_chunk, add_chunk, initial
    )
    state = state.replace(
        requires_full_rebuild=state.requires_full_rebuild.at[observer].set(False)
    )
    return retained._ScheduledUpdate(state, exact, solved), chunks


def _run_full(boundaries, requests, prepared, selected, scheduled, root_width: int):
    """Visit full lanes sequentially while each suffix rolls through Kr chunks."""

    width = selected.size
    count = jnp.sum(selected, dtype=jnp.int32)
    slots = jnp.nonzero(selected, size=width, fill_value=0)[0]
    zero = jnp.asarray(0, dtype=jnp.int32)

    def has_lane(state):
        return state[0] < count

    def add_lane(state):
        offset, current, total_chunks = state
        lane = slots[offset]
        update, chunks = _full_chunked(
            lane_at(boundaries, lane),
            lane_at(requests, lane),
            lane_at(prepared, lane),
            root_width,
        )
        current = _scatter_scheduled(current, lane, update)
        return offset + 1, current, total_chunks + chunks

    _, result, chunks = jax.lax.while_loop(
        has_lane, add_lane, (zero, scheduled, zero)
    )
    return result, chunks


def _refresh_exact(boundaries, requests, prepared, scheduled):
    """Refresh global witnesses only for lanes whose scheduled solve is exact."""

    width = scheduled.exact.size
    count = jnp.sum(scheduled.exact, dtype=jnp.int32)
    slots = jnp.nonzero(scheduled.exact, size=width, fill_value=0)[0]

    def has_lane(state):
        return state[0] < count

    def add_lane(state):
        offset, current = state
        lane = slots[offset]
        updated = retained._refresh_global_evidence(
            lane_at(current, lane),
            lane_at(boundaries, lane),
            requests.target_boundary[lane].astype(jnp.int16),
        )
        return offset + 1, scatter_one(current, lane, updated)

    return jax.lax.while_loop(
        has_lane,
        add_lane,
        (jnp.asarray(0, dtype=jnp.int32), scheduled.state),
    )[1]


def schedule_chronology(
    boundaries,
    requests,
    states,
    actions,
    execution_active,
    *,
    repair_root_width: int,
) -> ChronologySchedule:
    """Run exact chronology after inactive/invalid/ordinary/full preclassification."""

    prepared, action_valid, ready, ordinary, full, selected = _classification(
        boundaries, requests, states, actions, execution_active
    )
    zeros = jnp.zeros(selected.shape, dtype=jnp.int32)
    scheduled = retained._ScheduledUpdate(prepared.state, ready, zeros)
    scheduled = _run_ordinary(
        boundaries, requests, prepared, ordinary, scheduled
    )
    scheduled, full_chunks = _run_full(
        boundaries,
        requests,
        prepared,
        full,
        scheduled,
        repair_root_width,
    )
    refreshed = _refresh_exact(boundaries, requests, prepared, scheduled)
    complete = jax.vmap(
        lambda state, observer, target: state.cached_through[observer] >= target
    )(
        refreshed,
        prepared.observer,
        requests.target_boundary.astype(jnp.int16),
    )
    exact = selected & scheduled.exact & complete
    validity = retained.RetainedChronologyValidity(
        exact,
        prepared.incoming_valid,
        prepared.protocol_valid,
        prepared.generation_reset,
        prepared.repair_changed,
        prepared.prefix_changed,
        full,
        jnp.zeros(selected.shape, dtype=jnp.bool_),
        scheduled.solved,
        complete,
    )
    counts = replace_counts(
        zero_counts(),
        chronology_ready_lanes=jnp.sum(ready, dtype=jnp.int32),
        chronology_ordinary_lanes=jnp.sum(ordinary, dtype=jnp.int32),
        chronology_full_lanes=jnp.sum(full, dtype=jnp.int32),
        chronology_ordinary_roots=jnp.sum(
            jnp.where(ordinary, scheduled.solved, 0), dtype=jnp.int32
        ),
        chronology_full_roots=jnp.sum(
            jnp.where(full, scheduled.solved, 0), dtype=jnp.int32
        ),
        chronology_full_root_chunks=full_chunks,
    )
    return ChronologySchedule(
        ChronologyBatch(refreshed, validity), action_valid, exact, counts
    )


def materialize_lane(boundary, request, state, validity):
    """Build one large literal compilation only for one live semantic lane."""

    observer = jnp.clip(request.perspective_player, 0, 4)
    compilation = retained._compilation(
        boundary,
        request,
        integrated._SHAPE,
        state.candidate_masks[observer],
    )
    return retained.RetainedChronologicalResult(compilation, state, validity)
