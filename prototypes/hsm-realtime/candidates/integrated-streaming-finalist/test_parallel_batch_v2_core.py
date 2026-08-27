"""Smallest exact end-to-end gates for corrected parallel batch v2."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import parallel_batch_v2_test_support as support


@pytest.mark.parametrize("width", (1, 2, 4, 8, 16, 32, 64))
@pytest.mark.parametrize("mcvp_enabled", (False, True), ids=("off", "on"))
def test_factories_cover_declared_outer_widths(width, mcvp_enabled) -> None:
    """Construct both static profiles, including rolled widths beyond eight."""

    assert callable(support.program(width, mcvp_enabled))


@pytest.mark.parametrize("mcvp_enabled", (False, True), ids=("off", "on"))
def test_width_one_b0_matches_frozen_scalar(mcvp_enabled: bool) -> None:
    """Prove the complete corrected schedule at the smallest authority case."""

    item = support.initial(0)
    batch, states = support.run_batch((item,), mcvp_enabled=mcvp_enabled)
    expected = support.sync(
        support.scalar(*item, mcvp_enabled=mcvp_enabled)
    )
    support.assert_lane_matches_scalar(batch, 0, expected, states[0])
    assert int(batch.downstream_slot_count) == 1
    assert int(batch.schedule_counts.literal_plan_builds) == 1
    assert int(batch.schedule_counts.atomic_input_builds) == 1
    assert int(batch.schedule_counts.current_program_builds) == 1


def test_inactive_repair_lane_executes_zero_chronology_or_compiler_work() -> None:
    """Keep an exceptional inactive lane out of full, ordinary, and semantic work."""

    repaired = support.repair.build_repair_coordinate(
        "q0", mcvp_enabled=False
    )
    ordinary = repaired.ordinary
    idle = (
        repaired.repaired_lane,
        ordinary.selected_action,
        ordinary.incoming_state,
    )
    live = support.initial(1)
    lanes, actions, states = zip(idle, live, strict=True)
    incoming = support.carry(lanes, states)
    active = jnp.asarray((False, True), dtype=jnp.bool_)
    actual = support.sync(
        support.program(2, False)(incoming, jnp.stack(actions), active)
    )
    support.assert_tree_equal(states[0], support.lane_at(actual.next_carry.retained, 0))
    expected = support.sync(support.scalar(*live, mcvp_enabled=False))
    support.assert_lane_matches_scalar(actual, 1, expected, states[1])
    counts = actual.schedule_counts
    assert int(counts.chronology_full_lanes) == 0
    assert int(counts.chronology_full_roots) == 0
    assert int(counts.chronology_ordinary_lanes) == 1
    assert int(counts.literal_plan_builds) == 1
    assert int(counts.atomic_input_builds) == 1
    assert int(counts.current_program_builds) == 1


def test_one_repair_among_ordinary_has_no_speculative_ordinary_work() -> None:
    """Route q46 only through one Kr chunk while its peer uses five roots."""

    repaired = support.repair.build_repair_coordinate(
        "qlate", mcvp_enabled=False
    )
    ordinary = repaired.ordinary
    items = (
        (
            repaired.repaired_lane,
            ordinary.selected_action,
            ordinary.incoming_state,
        ),
        (ordinary.lane, ordinary.selected_action, ordinary.incoming_state),
    )
    batch, states = support.run_batch(items, mcvp_enabled=False)
    for lane, item in enumerate(items):
        expected = support.sync(support.scalar(*item, mcvp_enabled=False))
        support.assert_lane_matches_scalar(batch, lane, expected, states[lane])
    counts = batch.schedule_counts
    assert int(counts.chronology_full_lanes) == 1
    assert int(counts.chronology_ordinary_lanes) == 1
    assert int(counts.chronology_full_roots) == 6
    assert int(counts.chronology_ordinary_roots) == 5
    assert int(counts.chronology_full_root_chunks) == 1
    assert int(counts.literal_plan_builds) == 2


@pytest.mark.parametrize("width", (2, 4, 8))
def test_all_live_b0_widths_match_independent_scalar_lanes(width: int) -> None:
    """Execute each initial concurrency width with exact per-lane scalar parity."""

    items = tuple(support.initial(seed) for seed in range(width))
    batch, states = support.run_batch(items, mcvp_enabled=False)
    for lane, item in enumerate(items):
        expected = support.sync(support.scalar(*item, mcvp_enabled=False))
        support.assert_lane_matches_scalar(batch, lane, expected, states[lane])
    counts = batch.schedule_counts
    assert int(counts.semantic_lanes) == width
    assert int(counts.literal_plan_builds) == width
    assert int(counts.atomic_input_builds) == width
    assert int(counts.current_program_builds) == width
    assert int(counts.factor_ir_builds) == 0


def test_width_sixteen_outer_scan_keeps_compiler_counts_equal_to_live_lanes() -> None:
    """Exercise two C=8 scan iterations without widening semantic compilers."""

    base = tuple(support.initial(seed) for seed in range(8))
    items = base + base
    lanes, actions, states = zip(*items, strict=True)
    incoming = support.carry(lanes, states)
    active = jnp.asarray((True,) * 9 + (False,) * 7, dtype=jnp.bool_)
    result = support.sync(
        support.program(16, False)(incoming, jnp.stack(actions), active)
    )
    counts = result.schedule_counts
    assert int(result.schedule_config.lane_chunk_width) == 8
    assert int(counts.lane_chunks) == 2
    assert int(counts.semantic_lanes) == 9
    assert int(counts.literal_plan_builds) == 9
    assert int(counts.atomic_input_builds) == 9
    assert int(counts.current_program_builds) == 9
    assert int(result.downstream_slot_count) == 9
    for lane in range(9, 16):
        assert not bool(result.valid_input[lane])
        assert int(result.failure_bits[lane]) == 0
        support.assert_tree_equal(
            states[lane], support.lane_at(result.next_carry.retained, lane)
        )
