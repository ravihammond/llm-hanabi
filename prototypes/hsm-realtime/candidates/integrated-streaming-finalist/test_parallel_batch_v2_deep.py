"""Deep Source, repair, lifecycle, and sequential-state gates for batch v2."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import parallel_batch_v2_test_support as support


def _authority_item(kind: str, seed: int, boundary: int, profile: bool):
    """Build one authority-owned lane/action/state triple."""

    coordinate = support.authority.build_coordinate(
        kind, seed, boundary, mcvp_enabled=profile
    )
    return (
        coordinate.lane,
        coordinate.selected_action,
        coordinate.incoming_state,
    )


def test_one_positive_lane_does_not_duplicate_factor_or_assembly_work() -> None:
    """Keep one B1 factor build/Source scan compact beside a no-positive B0 peer."""

    items = (_authority_item("preset", 0, 1, False), support.initial(1))
    batch, states = support.run_batch(items, mcvp_enabled=False)
    for lane, item in enumerate(items):
        expected = support.sync(support.scalar(*item, mcvp_enabled=False))
        support.assert_lane_matches_scalar(batch, lane, expected, states[lane])
    counts = batch.schedule_counts
    assert int(counts.positive_lanes) == 1
    assert int(counts.no_positive_lanes) == 1
    assert int(counts.factor_ir_builds) == 1
    assert int(counts.history_assembly_scans) == 1


@pytest.mark.parametrize("mcvp_enabled", (False, True), ids=("off", "on"))
def test_b51_two_pass_lane_queries_no_peer_twice(mcvp_enabled: bool) -> None:
    """Run one exact optional Source pass beside an all-no-positive peer."""

    items = (
        _authority_item("preset", 0, 51, mcvp_enabled),
        support.initial(1),
    )
    batch, states = support.run_batch(items, mcvp_enabled=mcvp_enabled)
    for lane, item in enumerate(items):
        expected = support.sync(
            support.scalar(*item, mcvp_enabled=mcvp_enabled)
        )
        support.assert_lane_matches_scalar(batch, lane, expected, states[lane])
    assert tuple(map(int, batch.historical_pass_count)) == (2, 0)
    assert int(batch.schedule_counts.history_second_passes) == 1
    assert int(batch.schedule_counts.factor_ir_builds) == 1


@pytest.mark.parametrize("mcvp_enabled", (False, True), ids=("off", "on"))
def test_b71_max_history_matches_scalar_and_stays_finite(mcvp_enabled: bool) -> None:
    """Match the maximum supported selected boundary under both static profiles."""

    item = _authority_item("max_history", 0, 71, mcvp_enabled)
    batch, states = support.run_batch((item,), mcvp_enabled=mcvp_enabled)
    expected = support.sync(
        support.scalar(*item, mcvp_enabled=mcvp_enabled)
    )
    support.assert_lane_matches_scalar(batch, 0, expected, states[0])
    counts = batch.schedule_counts
    assert int(counts.semantic_lanes) == 1
    assert int(counts.factor_ir_builds) <= 1
    assert int(counts.history_second_passes) <= 1
    assert int(batch.solved_root_count[0]) <= 5


@pytest.mark.parametrize(
    "role,roots,chunks",
    (("q0", 52, 7), ("qmid", 27, 4), ("qlate", 6, 1)),
)
def test_repairs_use_only_exact_kr_suffix_chunks(role, roots, chunks) -> None:
    """Match scalar repair semantics while exposing exact suffix/chunk counts."""

    coordinate = support.repair.build_repair_coordinate(
        role, mcvp_enabled=False
    )
    ordinary = coordinate.ordinary
    item = (
        coordinate.repaired_lane,
        ordinary.selected_action,
        ordinary.incoming_state,
    )
    batch, states = support.run_batch((item,), mcvp_enabled=False)
    expected = support.sync(support.scalar(*item, mcvp_enabled=False))
    support.assert_lane_matches_scalar(batch, 0, expected, states[0])
    counts = batch.schedule_counts
    assert int(counts.chronology_full_lanes) == 1
    assert int(counts.chronology_ordinary_lanes) == 0
    assert int(counts.chronology_full_roots) == roots
    assert int(counts.chronology_full_root_chunks) == chunks


def test_midgame_unpaired_and_rollback_lanes_do_no_physical_work() -> None:
    """Fail protocol-invalid lanes closed without speculative ordinary/full solves."""

    mid = support.authority.build_coordinate(
        "preset", 0, 18, mcvp_enabled=False
    )
    early = support.authority.build_coordinate(
        "preset", 0, 3, mcvp_enabled=False
    )
    items = (
        (mid.lane, mid.selected_action, mid.empty_state),
        (early.lane, early.selected_action, mid.incoming_state),
    )
    batch, states = support.run_batch(items, mcvp_enabled=False)
    assert not bool(jnp.any(batch.valid_input))
    assert not bool(jnp.any(batch.protocol_valid))
    assert bool(jnp.all(batch.failure_bits != 0))
    assert int(batch.schedule_counts.chronology_ordinary_lanes) == 0
    assert int(batch.schedule_counts.chronology_full_lanes) == 0
    assert int(batch.schedule_counts.semantic_lanes) == 0
    for lane, state in enumerate(states):
        support.assert_tree_equal(
            state, support.lane_at(batch.next_carry.retained, lane)
        )


def test_generation_reset_at_b0_adopts_atomically_through_full_route() -> None:
    """Replace an old-generation carry only after the complete new B0 result."""

    old = support.authority.build_coordinate(
        "preset", 0, 3, mcvp_enabled=False
    )
    new = support.authority.build_coordinate(
        "preset", 1, 0, mcvp_enabled=False
    )
    reset_item = (new.lane, new.selected_action, old.incoming_state)
    clean_item = (new.lane, new.selected_action, new.empty_state)
    reset, _ = support.run_batch((reset_item,), mcvp_enabled=False)
    clean, _ = support.run_batch((clean_item,), mcvp_enabled=False)
    assert bool(reset.valid_input[0])
    assert bool(reset.protocol_valid[0])
    assert int(reset.schedule_counts.chronology_full_lanes) == 1
    assert int(reset.schedule_counts.chronology_full_roots) == 1
    semantic_fields = (
        "follows",
        "violates",
        "valid_input",
        "direct_context_valid",
        "accepted_complete",
        "historical_valid",
        "historical_complete",
        "current_complete",
        "compact_complete",
        "plan_complete",
        "historical_pass_count",
        "current_rectangle_count",
        "current_scan_cost",
        "current_backend_id",
    )
    for name in semantic_fields:
        assert bool(jnp.array_equal(getattr(reset, name), getattr(clean, name)))
    support.assert_tree_equal(reset.next_carry.retained, clean.next_carry.retained)


def _repair_then_private_downstream_fault(lane, action, state, card_id):
    """Build authentic repair chronology, then fault one born-card domain."""

    request, boundary = support.integrated._request_and_boundary(
        lane, mcvp_enabled=False
    )
    requests = support.stack((request,))
    boundaries = support.stack((boundary,))
    chronology = support.parallel.chronology.schedule_chronology(
        boundaries,
        requests,
        support.stack((state,)),
        action[None],
        jnp.ones((1,), dtype=jnp.bool_),
        repair_root_width=8,
    )
    card = card_id.astype(jnp.int32)
    original = boundary.replay.card_identity_mask[card]
    outside_identity_bit = jnp.uint32(1 << 25)
    malformed_domain = original | outside_identity_bit
    malformed_replay = boundary.replay.replace(
        card_identity_mask=boundary.replay.card_identity_mask.at[card].set(
            malformed_domain
        )
    )
    malformed = support.stack((boundary.replace(replay=malformed_replay),))
    semantic, _, _ = support.parallel.semantics.run_compacted_semantics(
        malformed,
        requests,
        chronology.chronology,
        action[None],
        chronology.scheduled,
        semantic_width=1,
        history_axis_width=1,
        history_pair_width=1,
        current_axis_width=1,
        current_pair_width=1,
    )
    valid = chronology.scheduled & semantic.valid_input
    adopted = support.serial._adopt_states(
        valid, chronology.chronology.state, support.stack((state,))
    )
    fault_changed = (
        (original != 0)
        & ((original & outside_identity_bit) == 0)
        & (malformed_domain != original)
    )
    return chronology, semantic, adopted, fault_changed


_repair_then_private_downstream_fault_jit = jax.jit(
    _repair_then_private_downstream_fault
)


def test_repair_then_downstream_invalid_never_partially_adopts() -> None:
    """Discard every proposed repair leaf after a same-call private context fault."""

    coordinate = support.repair.build_repair_coordinate(
        "qmid", mcvp_enabled=False
    )
    ordinary = coordinate.ordinary
    chronology, semantic, adopted, fault_changed = support.sync(
        _repair_then_private_downstream_fault_jit(
            coordinate.repaired_lane,
            ordinary.selected_action,
            ordinary.incoming_state,
            coordinate.card_id,
        )
    )
    assert bool(fault_changed)
    assert bool(chronology.scheduled[0])
    assert bool(chronology.chronology.validity.exact_output[0])
    assert bool(chronology.chronology.validity.protocol_valid[0])
    assert bool(chronology.chronology.validity.repair_changed[0])
    assert bool(chronology.chronology.validity.used_full_rebuild[0])
    assert bool(semantic.accepted_complete[0])
    assert not bool(semantic.direct_context_valid[0])
    assert not bool(semantic.valid_input[0])
    assert not bool(semantic.final_complete[0])
    proposed = support.lane_at(chronology.chronology.state, 0)
    assert any(
        not bool(jnp.array_equal(left, right))
        for left, right in zip(
            jax.tree.leaves(proposed),
            jax.tree.leaves(ordinary.incoming_state),
            strict=True,
        )
    )
    support.assert_tree_equal(
        ordinary.incoming_state, support.lane_at(adopted, 0)
    )


@pytest.mark.parametrize("mcvp_enabled", (False, True), ids=("off", "on"))
def test_two_lane_fixed_seed_campaign_adopts_every_pretransition_state(
    mcvp_enabled: bool,
) -> None:
    """Advance two fixed-seed games for four calls with retained adoption each turn."""

    seeds = (0, 1)
    initial = tuple(support.trusted.lane_at_boundary(0, seed=seed) for seed in seeds)
    replays, lanes = zip(*initial, strict=True)
    games = support.trusted.load_trusted_preset_games(2)
    states = tuple(support.integrated.initialize_state(lane) for lane in lanes)
    batch_carry = support.carry(lanes, states)
    program = support.program(2, mcvp_enabled)
    for boundary in range(4):
        actions = jnp.asarray(
            tuple(game.canonical_action_ids[boundary] for game in games),
            dtype=jnp.int8,
        )
        incoming_states = tuple(
            support.lane_at(batch_carry.retained, lane) for lane in range(2)
        )
        result = support.sync(
            program(
                batch_carry, actions, jnp.ones((2,), dtype=jnp.bool_)
            )
        )
        assert bool(jnp.all(result.valid_input))
        for lane in range(2):
            item = (lanes[lane], actions[lane], incoming_states[lane])
            expected = support.sync(
                support.scalar(*item, mcvp_enabled=mcvp_enabled)
            )
            support.assert_lane_matches_scalar(
                result, lane, expected, incoming_states[lane]
            )
        lanes = tuple(
            support.sync(
                replays[lane].advance(lanes[lane], selected_action_id=actions[lane])
            )
            for lane in range(2)
        )
        batch_carry = support.serial.BatchSelectedCarry(
            support.stack(lanes), result.next_carry.retained
        )
