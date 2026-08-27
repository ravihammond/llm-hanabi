"""Live semantic groups for the corrected direct parallel batch prototype."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

import parallel_batch_v2_chronology as chronology_schedule
import parallel_batch_v2_current as current_schedule
import parallel_batch_v2_history as history_schedule
from parallel_batch_v2_common import (
    ScheduleCounts,
    add_counts,
    broadcast_one,
    final_streaming,
    integrated,
    lane_at,
    replace_counts,
    serial,
    tree_gather,
    tree_scatter,
    zero_counts,
)


class MaterializedInputs(NamedTuple):
    """One lane's private literal chronology and same-call atomic values."""

    chronology: object
    atomic: object


class GroupResult(NamedTuple):
    """One static semantic group's compact result and schedule evidence."""

    semantics: object
    counts: ScheduleCounts


def _materialize_one(boundary, request, state, validity):
    """Build one protected-compatible plan and its atomic private inputs."""

    chronology = chronology_schedule.materialize_lane(
        boundary, request, state, validity
    )
    atomic = integrated._atomic_inputs(boundary, request, chronology)
    return MaterializedInputs(chronology, atomic)


def _materialize_group(boundaries, requests, chronology, live_count):
    """Execute literal/atomic compilers exactly live_count times."""

    width = jax.tree.leaves(boundaries)[0].shape[0]
    first = _materialize_one(
        lane_at(boundaries, 0),
        lane_at(requests, 0),
        lane_at(chronology.state, 0),
        lane_at(chronology.validity, 0),
    )
    materialized = broadcast_one(first, width)

    def has_lane(state):
        return state[0] < live_count

    def add_lane(state):
        lane, current = state
        value = _materialize_one(
            lane_at(boundaries, lane),
            lane_at(requests, lane),
            lane_at(chronology.state, lane),
            lane_at(chronology.validity, lane),
        )
        return lane + 1, jax.tree.map(
            lambda old, new: old.at[lane].set(new), current, value
        )

    return jax.lax.while_loop(
        has_lane,
        add_lane,
        (jnp.asarray(1, dtype=jnp.int32), materialized),
    )[1]


def _semantic_result(materialized, mistaken, prepared_current, fold, slot_live):
    """Conjoin every private stage certificate into one compact lane result."""

    atomic = materialized.atomic
    valid = slot_live & fold.valid_input
    return serial._LaneSemanticResult(
        jnp.where(valid, fold.final_follow, False),
        jnp.where(valid, fold.final_violation, False),
        valid,
        slot_live & atomic.context.valid_input,
        slot_live & atomic.accepted_complete,
        slot_live & mistaken.valid_input,
        slot_live & mistaken.within_capacity & mistaken.valid_input,
        slot_live & prepared_current.current.current_complete_fit,
        slot_live & prepared_current.compact_fit,
        slot_live & prepared_current.complete,
        valid,
        jnp.where(slot_live, mistaken.pass_count, 0),
        jnp.where(slot_live, fold.rectangle_count, -1),
        jnp.where(slot_live, fold.scan_cost, -1),
        jnp.where(
            slot_live,
            fold.backend_id,
            jnp.asarray(final_streaming.BACKEND_UNSUPPORTED, dtype=jnp.int8),
        ),
    )


def group_semantics(
    boundaries,
    requests,
    chronology,
    actions,
    slot_live,
    *,
    history_axis_width: int,
    history_pair_width: int,
    current_axis_width: int,
    current_pair_width: int,
) -> GroupResult:
    """Evaluate one group without compiler work in any padded semantic slot."""

    live_count = jnp.sum(slot_live, dtype=jnp.int32)
    materialized = _materialize_group(
        boundaries, requests, chronology, live_count
    )
    mistaken, history_counts = history_schedule.resolve_history_batch(
        requests,
        materialized.atomic,
        slot_live,
        history_axis_width=history_axis_width,
        history_pair_width=history_pair_width,
    )
    prepared_current = current_schedule.prepare_current_batch(
        boundaries,
        requests,
        materialized.chronology,
        materialized.atomic,
        mistaken,
        actions,
        live_count,
    )
    fold, current_counts = current_schedule.classify_current(
        prepared_current,
        materialized.atomic.context,
        slot_live,
        current_axis_width=current_axis_width,
        current_pair_width=current_pair_width,
    )
    counts = add_counts(history_counts, current_counts)
    counts = replace_counts(
        counts,
        semantic_lanes=live_count,
        semantic_groups=jnp.asarray(1, dtype=jnp.int32),
        literal_plan_builds=live_count,
        atomic_input_builds=live_count,
    )
    return GroupResult(
        _semantic_result(
            materialized, mistaken, prepared_current, fold, slot_live
        ),
        counts,
    )


def run_compacted_semantics(
    boundaries,
    requests,
    chronology,
    actions,
    selected,
    *,
    semantic_width: int,
    history_axis_width: int,
    history_pair_width: int,
    current_axis_width: int,
    current_pair_width: int,
):
    """Roll exact lanes through S-wide groups and drop every padded scatter."""

    lane_width = selected.size
    count = jnp.sum(selected, dtype=jnp.int32)
    slots = jnp.nonzero(
        selected, size=lane_width, fill_value=lane_width
    )[0]
    padded = jnp.pad(slots, (0, semantic_width), constant_values=lane_width)
    baseline = broadcast_one(serial._empty_semantic_result(), lane_width)

    def has_group(state):
        return state[0] < count

    def add_group(state):
        offset, current, totals = state
        ids = jax.lax.dynamic_slice(padded, (offset,), (semantic_width,))
        slot_live = (
            offset + jnp.arange(semantic_width, dtype=jnp.int32) < count
        )
        group = group_semantics(
            tree_gather(boundaries, ids),
            tree_gather(requests, ids),
            chronology_schedule.ChronologyBatch(
                tree_gather(chronology.state, ids),
                tree_gather(chronology.validity, ids),
            ),
            tree_gather(actions, ids),
            slot_live,
            history_axis_width=history_axis_width,
            history_pair_width=history_pair_width,
            current_axis_width=current_axis_width,
            current_pair_width=current_pair_width,
        )
        return (
            offset + semantic_width,
            tree_scatter(current, ids, slot_live, group.semantics),
            add_counts(totals, group.counts),
        )

    _, semantics, counts = jax.lax.while_loop(
        has_group,
        add_group,
        (jnp.asarray(0, dtype=jnp.int32), baseline, zero_counts()),
    )
    return semantics, count, counts
