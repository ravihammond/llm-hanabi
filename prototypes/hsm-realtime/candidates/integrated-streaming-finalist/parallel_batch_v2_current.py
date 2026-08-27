"""Live-only current compiler and homogeneous selected-fold worklists."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from parallel_batch_v2_common import (
    ScheduleCounts,
    broadcast_one,
    final_streaming,
    integrated,
    lane_at,
    replace_counts,
    tree_gather,
    tree_scatter,
    zero_counts,
)


class CurrentPrepared(NamedTuple):
    """Compiler-owned current program and exact per-lane stage gates."""

    current: object
    compact_fit: jax.Array
    complete: jax.Array
    program: object
    valid: jax.Array


def _frame_id(request, boundary):
    """Build one exact current ONTIC frame identifier."""

    return integrated.knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        integrated.KnowledgeFrameKind.ONTIC,
    )


def _compile_private_program(plan, context, frame_id, action, complete):
    """Compile one current fold program from same-call private values."""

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


def _prepare_one(boundary, request, chronology, atomic, mistaken, action):
    """Build current writers, compaction, and private fold program once."""

    semantics = integrated._PreparedSemanticState(
        chronology,
        atomic.history,
        atomic.context,
        mistaken,
        atomic.accepted_complete,
    )
    current, compact, compact_fit = integrated._compile_current(
        boundary, request, semantics, action
    )
    action_valid = (action >= 0) & (action < request.noop_action_id)
    complete = integrated._capacity_fit(
        semantics, current, compact_fit, action_valid
    )
    program, valid = _compile_private_program(
        compact, atomic.context, _frame_id(request, boundary), action, complete
    )
    return CurrentPrepared(current, compact_fit, complete, program, valid)


def prepare_current_batch(
    boundaries,
    requests,
    chronology,
    atomic,
    mistaken,
    actions,
    live_count,
):
    """Compile current state for exactly the dynamic live semantic count."""

    width = actions.size
    first = _prepare_one(
        lane_at(boundaries, 0),
        lane_at(requests, 0),
        lane_at(chronology, 0),
        lane_at(atomic, 0),
        lane_at(mistaken, 0),
        actions[0],
    )
    prepared = broadcast_one(first, width)

    def has_lane(state):
        return state[0] < live_count

    def add_lane(state):
        lane, current = state
        value = _prepare_one(
            lane_at(boundaries, lane),
            lane_at(requests, lane),
            lane_at(chronology, lane),
            lane_at(atomic, lane),
            lane_at(mistaken, lane),
            actions[lane],
        )
        return lane + 1, jax.tree.map(
            lambda old, new: old.at[lane].set(new), current, value
        )

    return jax.lax.while_loop(
        has_lane,
        add_lane,
        (jnp.asarray(1, dtype=jnp.int32), prepared),
    )[1]


def _run_scalar(outputs, programs, contexts, route):
    """Visit only live scalar current programs through a device loop."""

    width = route.size
    count = jnp.sum(route, dtype=jnp.int32)
    slots = jnp.nonzero(route, size=width, fill_value=0)[0]

    def has_lane(state):
        return state[0] < count

    def add_lane(state):
        offset, current = state
        lane = slots[offset]
        value = final_streaming._scalar_fold(
            lane_at(programs, lane), lane_at(contexts, lane), jnp.asarray(True)
        )
        current = jax.tree.map(
            lambda old, new: old.at[lane].set(new), current, value
        )
        return offset + 1, current

    return jax.lax.while_loop(
        has_lane,
        add_lane,
        (jnp.asarray(0, dtype=jnp.int32), outputs),
    )[1]


def _run_axis(outputs, programs, contexts, route, chunk_width: int):
    """Run compact homogeneous current-axis chunks with dropped padding."""

    width = route.size
    count = jnp.sum(route, dtype=jnp.int32)
    slots = jnp.nonzero(route, size=width, fill_value=0)[0]
    padded = jnp.pad(slots, (0, chunk_width), constant_values=width)

    def has_chunk(state):
        return state[0] < count

    def add_chunk(state):
        offset, current, chunks = state
        ids = jax.lax.dynamic_slice(padded, (offset,), (chunk_width,))
        live = offset + jnp.arange(chunk_width, dtype=jnp.int32) < count
        values = jax.vmap(final_streaming._axis_stream_fold)(
            tree_gather(programs, ids), tree_gather(contexts, ids), live
        )
        return (
            offset + chunk_width,
            tree_scatter(current, ids, live, values),
            chunks + 1,
        )

    zero = jnp.asarray(0, dtype=jnp.int32)
    _, result, chunks = jax.lax.while_loop(
        has_chunk, add_chunk, (zero, outputs, zero)
    )
    return result, chunks


def _run_pair(outputs, programs, contexts, route, chunk_width: int):
    """Run one homogeneous current-pair kernel width per dynamic chunk."""

    width = route.size
    count = jnp.sum(route, dtype=jnp.int32)
    slots = jnp.nonzero(route, size=width, fill_value=0)[0]
    padded = jnp.pad(slots, (0, chunk_width), constant_values=width)

    def has_chunk(state):
        return state[0] < count

    def add_chunk(state):
        offset, current, chunks = state
        ids = jax.lax.dynamic_slice(padded, (offset,), (chunk_width,))
        live = offset + jnp.arange(chunk_width, dtype=jnp.int32) < count
        values = jax.vmap(final_streaming._pair_fold)(
            tree_gather(programs, ids), tree_gather(contexts, ids), live
        )
        return (
            offset + chunk_width,
            tree_scatter(current, ids, live, values),
            chunks + 1,
        )

    zero = jnp.asarray(0, dtype=jnp.int32)
    _, result, chunks = jax.lax.while_loop(
        has_chunk, add_chunk, (zero, outputs, zero)
    )
    return result, chunks


def classify_current(
    prepared,
    contexts,
    slot_live,
    *,
    current_axis_width: int,
    current_pair_width: int,
):
    """Execute disjoint scalar/axis/pair worklists with no padded compiler work."""

    valid = slot_live & prepared.valid
    scalar = valid & (prepared.program.rectangle_count == 0)
    axis = (
        valid
        & (prepared.program.rectangle_count > 0)
        & (
            prepared.program.scan_cost
            <= final_streaming._AXIS_SCAN_COST_LIMIT
        )
    )
    pair = valid & (prepared.program.rectangle_count > 0) & ~axis
    outputs = final_streaming._invalid_batch(valid.size)
    outputs = jax.lax.cond(
        jnp.any(scalar),
        lambda current: _run_scalar(current, prepared.program, contexts, scalar),
        lambda current: current,
        outputs,
    )
    outputs, axis_chunks = jax.lax.cond(
        jnp.any(axis),
        lambda current: _run_axis(
            current, prepared.program, contexts, axis, current_axis_width
        ),
        lambda current: (current, jnp.asarray(0, dtype=jnp.int32)),
        outputs,
    )
    outputs, pair_chunks = jax.lax.cond(
        jnp.any(pair),
        lambda current: _run_pair(
            current, prepared.program, contexts, pair, current_pair_width
        ),
        lambda current: (current, jnp.asarray(0, dtype=jnp.int32)),
        outputs,
    )
    counts = replace_counts(
        zero_counts(),
        current_program_builds=jnp.sum(slot_live, dtype=jnp.int32),
        current_scalar_lanes=jnp.sum(scalar, dtype=jnp.int32),
        current_axis_lanes=jnp.sum(axis, dtype=jnp.int32),
        current_pair_lanes=jnp.sum(pair, dtype=jnp.int32),
        current_axis_chunks=axis_chunks,
        current_pair_chunks=pair_chunks,
    )
    return outputs, counts
