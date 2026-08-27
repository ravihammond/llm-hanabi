"""Synthetic bucket-edge and padding-work gates for parallel batch v2."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import parallel_batch_v2_test_support as support


history = support.parallel.history
current = support.parallel.current
streaming = support.parallel.common.streaming


def _history_schedule(values, slot_live):
    """Compile exact roots and live-count Source assemblies through v2."""

    relations, within, valid, counts = history._compile_relations(
        values, slot_live, 1, 1
    )
    compiled, scans = history._compile_assemblies(
        values,
        relations,
        within,
        valid,
        jnp.sum(slot_live, dtype=jnp.int32),
    )
    counts = counts._replace(history_assembly_scans=scans)
    return compiled, counts, valid


_history_schedule_jit = jax.jit(_history_schedule)


@pytest.mark.parametrize("rank", (1, 2, 3, 8, 9, 16, 17, 41, 42))
def test_historical_axis_rank_edges_match_scalar_streaming(rank: int) -> None:
    """Preserve rank-edge semantics on the reachable low-cost axis route."""

    value = support.edges._historical_value(rank=rank, scan_cost=None)
    actual, counts, valid = support.sync(
        _history_schedule_jit(
            support.stack((value,)), jnp.ones((1,), dtype=jnp.bool_)
        )
    )
    expected = support.sync(streaming.compile_streaming_history_jit(value))
    support.assert_tree_equal(expected, support.lane_at(actual, 0))
    assert bool(valid[0])
    assert int(counts.history_axis_roots) == 1
    assert int(counts.history_pair_rank2_roots) == 0
    assert int(counts.history_pair_rank8_roots) == 0
    assert int(counts.history_pair_rank16_roots) == 0
    assert int(counts.history_pair_rank42_roots) == 0
    assert int(counts.history_axis_chunks) == 1
    assert int(counts.history_pair_chunks) == 0
    assert int(counts.history_assembly_scans) == 1


@pytest.mark.parametrize("scan_cost", (511, 512, 513))
def test_historical_threshold_edges_match_scalar_streaming(scan_cost: int) -> None:
    """Route rank 12 at 511/512 to axis and 513 to pair-capacity 16."""

    value = support.edges._historical_value(rank=12, scan_cost=scan_cost)
    actual, counts, valid = support.sync(
        _history_schedule_jit(
            support.stack((value,)), jnp.ones((1,), dtype=jnp.bool_)
        )
    )
    expected = support.sync(streaming.compile_streaming_history_jit(value))
    support.assert_tree_equal(expected, support.lane_at(actual, 0))
    assert bool(valid[0])
    assert int(counts.history_axis_roots) == int(scan_cost <= 512)
    assert int(counts.history_pair_rank16_roots) == int(scan_cost == 513)
    assert int(counts.history_pair_rank2_roots) == 0
    assert int(counts.history_pair_rank8_roots) == 0
    assert int(counts.history_pair_rank42_roots) == 0
    assert int(counts.history_axis_chunks) == int(scan_cost <= 512)
    assert int(counts.history_pair_chunks) == int(scan_cost == 513)
    assert int(counts.history_assembly_scans) == 1


def test_historical_reachable_pair42_matches_scalar_streaming() -> None:
    """Exercise a source-shaped rank-42 root above the route threshold."""

    value = support.edges._historical_value(rank=42, scan_cost=513)
    actual, counts, valid = support.sync(
        _history_schedule_jit(
            support.stack((value,)), jnp.ones((1,), dtype=jnp.bool_)
        )
    )
    expected = support.sync(streaming.compile_streaming_history_jit(value))
    support.assert_tree_equal(expected, support.lane_at(actual, 0))
    assert bool(valid[0])
    assert int(counts.history_axis_roots) == 0
    assert int(counts.history_pair_rank2_roots) == 0
    assert int(counts.history_pair_rank8_roots) == 0
    assert int(counts.history_pair_rank16_roots) == 0
    assert int(counts.history_pair_rank42_roots) == 1
    assert int(counts.history_axis_chunks) == 0
    assert int(counts.history_pair_chunks) == 1
    assert int(counts.history_assembly_scans) == 1


def test_historical_axis_and_pair42_use_separate_routes() -> None:
    """Keep one axis root and one reachable pair-42 root in distinct worklists."""

    axis = support.edges._historical_value(rank=9, scan_cost=None)
    pair = support.edges._historical_value(rank=42, scan_cost=513)
    values = (axis, pair)
    actual, counts, valid = support.sync(
        _history_schedule_jit(
            support.stack(values), jnp.ones((2,), dtype=jnp.bool_)
        )
    )
    for lane, value in enumerate(values):
        expected = support.sync(streaming.compile_streaming_history_jit(value))
        support.assert_tree_equal(expected, support.lane_at(actual, lane))
    assert tuple(map(bool, valid)) == (True, True)
    assert int(counts.history_axis_roots) == 1
    assert int(counts.history_pair_rank2_roots) == 0
    assert int(counts.history_pair_rank8_roots) == 0
    assert int(counts.history_pair_rank16_roots) == 0
    assert int(counts.history_pair_rank42_roots) == 1
    assert int(counts.history_axis_chunks) == 1
    assert int(counts.history_pair_chunks) == 1
    assert int(counts.history_assembly_scans) == 2


def test_historical_padding_executes_one_assembly_for_one_live_slot() -> None:
    """Prove S=2 padding does not duplicate factor-valid 72-transition scans."""

    value = support.edges._historical_value(rank=9, scan_cost=511)
    values = support.stack((value, value))
    live = jnp.asarray((True, False), dtype=jnp.bool_)
    actual, counts, valid = support.sync(_history_schedule_jit(values, live))
    expected = support.sync(streaming.compile_streaming_history_jit(value))
    support.assert_tree_equal(expected, support.lane_at(actual, 0))
    assert tuple(map(bool, valid)) == (True, False)
    assert int(counts.history_assembly_scans) == 1
    assert int(counts.history_axis_roots) == 1


def test_root_evaluable_is_an_explicit_scheduler_premise() -> None:
    """Never schedule descriptors attached to a non-evaluable root."""

    value = support.edges._historical_value(rank=9, scan_cost=511)
    values = support.stack((value,))
    values = values._replace(
        root_evaluable=values.root_evaluable.at[0, 0].set(False)
    )
    rank, _, empty, axis, pair = history._route_metadata(
        values, jnp.ones((1,), dtype=jnp.bool_)
    )
    assert int(rank[0, 0]) == 9
    assert not bool(empty[0, 0])
    assert not bool(axis[0, 0])
    assert not bool(pair[0, 0])


def _current_schedule(plans, contexts, frames, actions, complete):
    """Compile private programs then run only homogeneous v2 current buckets."""

    programs, valid = jax.vmap(current._compile_private_program)(
        plans, contexts, frames, actions, complete
    )
    prepared = current.CurrentPrepared(
        jnp.zeros(complete.shape, dtype=jnp.bool_),
        complete,
        complete,
        programs,
        valid,
    )
    actual, counts = current.classify_current(
        prepared,
        contexts,
        jnp.ones(complete.shape, dtype=jnp.bool_),
        current_axis_width=min(2, complete.size),
        current_pair_width=1,
    )
    return actual, counts


_current_schedule_jit = jax.jit(_current_schedule)


@pytest.mark.parametrize(
    "role", ("scalar", "scan319", "scan320", "scan321", "pair", "rank180", "rank181")
)
def test_current_route_edges_match_frozen_private_fold(role: str) -> None:
    """Match all classifier fields at scalar, threshold, pair, and capacity edges."""

    plan, context, action, proof, _, _, _ = support.edges._current_case(role)
    actual, counts = support.sync(
        _current_schedule_jit(
            support.stack((plan,)),
            support.stack((context,)),
            jnp.asarray(proof.request.frame_id)[None],
            jnp.asarray(action)[None],
            jnp.ones((1,), dtype=jnp.bool_),
        )
    )
    expected = support.sync(
        support.integrated._classify_current(
            plan,
            context,
            proof.request.frame_id,
            action,
            jnp.asarray(True),
        )
    )
    support.assert_tree_equal(expected, support.lane_at(actual, 0))
    total = (
        counts.current_scalar_lanes
        + counts.current_axis_lanes
        + counts.current_pair_lanes
    )
    assert int(total) == int(role != "rank181")


def test_one_current_pair_lane_does_not_enter_axis_peer_vmap() -> None:
    """Keep a pair lane in a Kcp=1 worklist beside one exact axis lane."""

    axis = support.edges._current_case("scan320")
    pair = support.edges._current_case("pair")
    cases = (axis, pair)
    actual, counts = support.sync(
        _current_schedule_jit(
            support.stack(tuple(case[0] for case in cases)),
            support.stack(tuple(case[1] for case in cases)),
            jnp.stack(tuple(case[3].request.frame_id for case in cases)),
            jnp.stack(tuple(jnp.asarray(case[2]) for case in cases)),
            jnp.ones((2,), dtype=jnp.bool_),
        )
    )
    for lane, case in enumerate(cases):
        expected = support.sync(
            support.integrated._classify_current(
                case[0], case[1], case[3].request.frame_id, case[2], jnp.asarray(True)
            )
        )
        support.assert_tree_equal(expected, support.lane_at(actual, lane))
    assert int(counts.current_axis_lanes) == 1
    assert int(counts.current_pair_lanes) == 1
    assert int(counts.current_pair_chunks) == 1
