"""Exact scalar differentials for the direct integrated batch prototype."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.replay import GroundedRepair, HGroupLaneState

_HERE = Path(__file__).resolve().parent
_CANDIDATES = _HERE.parent


def _load(path: Path, name: str):
    """Load one prototype dependency exactly once for this test process."""

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


batch = _load(_HERE / "batch.py", "tested_integrated_retained_batch")
integrated = batch.integrated
fixture = _load(
    _CANDIDATES / "integrated-dense-engine" / "trusted_fixture.py",
    "tested_integrated_batch_fixture",
)


def _stack(values):
    """Stack equal-structure lane or retained-state pytrees."""

    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *values)


def _assert_tree_equal(expected, actual) -> None:
    """Require byte-equivalent values for every pytree leaf."""

    assert jax.tree_util.tree_all(jax.tree.map(jnp.array_equal, expected, actual))


def _sync(value):
    """Synchronize every array leaf and return the original value."""

    jax.tree.map(lambda leaf: leaf.block_until_ready(), value)
    return value


def _semantic_stage(**changes):
    """Build one synthetic scheduled-lane result for failure-gate tests."""

    values = {
        "follows": False,
        "violates": False,
        "valid_input": True,
        "accepted_complete": True,
        "historical_valid": True,
        "historical_complete": True,
        "current_complete": True,
        "compact_complete": True,
        "plan_complete": True,
        "final_complete": True,
        "historical_pass_count": 0,
    }
    values.update(changes)
    arrays = {
        name: (
            jnp.asarray((value,), dtype=jnp.int32)
            if name == "historical_pass_count"
            else jnp.asarray((value,), dtype=jnp.bool_)
        )
        for name, value in values.items()
    }
    return batch._LaneSemanticResult(**arrays)


def _assert_lane_matches_scalar(expected, actual, lane_id: int) -> None:
    """Compare every public exactness field and the atomically adopted state."""

    fields = (
        "follows",
        "violates",
        "valid_input",
        "protocol_valid",
        "chronology_exact",
        "accepted_complete",
        "historical_valid",
        "current_complete",
        "compact_complete",
        "used_full_rebuild",
        "solved_root_count",
        "historical_pass_count",
    )
    for name in fields:
        expected_value = getattr(expected, name)
        actual_value = getattr(actual, name)[lane_id]
        assert bool(jnp.array_equal(expected_value, actual_value)), name
    actual_state = jax.tree.map(lambda leaf: leaf[lane_id], actual.next_carry.retained)
    _assert_tree_equal(expected.state, actual_state)
    assert int(actual.failure_bits[lane_id]) == 0
    assert bool(actual.semantic_scheduled[lane_id])


def _boundary_zero(seed: int):
    """Return one canonical initial lane, action, and opaque state."""

    _, lane = fixture.lane_at_boundary(0, seed=seed)
    action = jnp.asarray(
        fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids[0],
        dtype=jnp.int8,
    )
    return lane, action, integrated.initialize_state(lane)


def _after_one_turn(seed: int):
    """Return a paired ordinary carry and selected action at boundary one."""

    replay, lane = fixture.lane_at_boundary(0, seed=seed)
    actions = fixture.load_trusted_preset_games(seed + 1)[seed].canonical_action_ids
    first_action = jnp.asarray(actions[0], dtype=jnp.int8)
    state = integrated.initialize_state(lane)
    first = _sync(
        integrated.evaluate_selected_action_jit(
            lane, first_action, state, mcvp_enabled=False
        )
    )
    assert bool(first.valid_input)
    lane = replay.advance(lane, selected_action_id=first_action)
    return replay, lane, jnp.asarray(actions[1], dtype=jnp.int8), first.state


@pytest.mark.parametrize("width", (1, 2, 4, 8))
def test_homogeneous_ordinary_widths_match_scalar(width: int) -> None:
    """Match one ordinary scalar result at every supported static width."""

    lane, action, state = _boundary_zero(0)
    carry = batch.BatchSelectedCarry(_stack([lane] * width), _stack([state] * width))
    actions = jnp.full((width,), action, dtype=jnp.int8)
    active = jnp.ones((width,), dtype=jnp.bool_)
    expected = integrated.evaluate_selected_action_jit(
        lane, action, state, mcvp_enabled=False
    )
    actual = batch.evaluate_selected_action_batch_jit(
        carry, actions, active, mcvp_enabled=False
    )
    _sync((expected, actual))
    for lane_id in range(width):
        _assert_lane_matches_scalar(expected, actual, lane_id)
        assert not bool(actual.used_full_rebuild[lane_id])


def test_heterogeneous_no_and_positive_history_match_scalar() -> None:
    """Serialize no-family and positive-family peers without branch batching."""

    no_lane, no_action, no_state = _boundary_zero(1)
    _, yes_lane, yes_action, yes_state = _after_one_turn(0)
    lanes = (no_lane, yes_lane)
    actions = (no_action, yes_action)
    states = (no_state, yes_state)
    carry = batch.BatchSelectedCarry(_stack(lanes), _stack(states))
    actual = batch.evaluate_selected_action_batch_jit(
        carry,
        jnp.stack(actions),
        jnp.ones((2,), dtype=jnp.bool_),
        mcvp_enabled=False,
    )
    expected = tuple(
        integrated.evaluate_selected_action_jit(lane, action, state, mcvp_enabled=False)
        for lane, action, state in zip(lanes, actions, states, strict=True)
    )
    _sync((expected, actual))
    for lane_id, scalar in enumerate(expected):
        _assert_lane_matches_scalar(scalar, actual, lane_id)
    assert tuple(map(int, actual.historical_pass_count)) == (0, 1)


def _repaired_boundary_one(seed: int = 0):
    """Create one supported same-generation repair and paired retained state."""

    replay, lane, action, state = _after_one_turn(seed)
    observed = _sync(
        integrated.evaluate_selected_action_jit(lane, action, state, mcvp_enabled=False)
    )
    assert bool(observed.valid_input)
    card_id = jnp.asarray(0, dtype=jnp.int8)
    identity = lane.archive.card_identity[card_id]
    repaired = replay.admit_grounded_repair(
        lane.archive,
        GroundedRepair(
            generation_id=lane.archive.generation_id,
            available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
            card_id=card_id,
            allowed_identity_mask=jnp.left_shift(jnp.uint32(1), identity),
            excluded_identity_mask=jnp.uint32(0),
        ),
    )
    return HGroupLaneState(archive=repaired), action, observed.state


def test_one_exceptional_full_lane_does_not_promote_ordinary_peer() -> None:
    """Match both scalars when one repair lane alone needs full chronology."""

    full_lane, full_action, full_state = _repaired_boundary_one(0)
    _, ordinary_lane, ordinary_action, ordinary_state = _after_one_turn(1)
    lanes = (full_lane, ordinary_lane)
    actions = (full_action, ordinary_action)
    states = (full_state, ordinary_state)
    carry = batch.BatchSelectedCarry(_stack(lanes), _stack(states))
    actual = batch.evaluate_selected_action_batch_jit(
        carry,
        jnp.stack(actions),
        jnp.ones((2,), dtype=jnp.bool_),
        mcvp_enabled=False,
    )
    expected = tuple(
        integrated.evaluate_selected_action_jit(lane, action, state, mcvp_enabled=False)
        for lane, action, state in zip(lanes, actions, states, strict=True)
    )
    _sync((expected, actual))
    for lane_id, scalar in enumerate(expected):
        _assert_lane_matches_scalar(scalar, actual, lane_id)
    assert bool(actual.used_full_rebuild[0])
    assert not bool(actual.used_full_rebuild[1])
    assert int(actual.solved_root_count[1]) <= 5


def test_inactive_lane_is_false_and_keeps_complete_carry() -> None:
    """Compact a sole active nonzero slot and keep its idle peer unchanged."""

    active_lane, active_action, active_state = _boundary_zero(0)
    idle_lane, idle_action, idle_state = _boundary_zero(1)
    carry = batch.BatchSelectedCarry(
        _stack((idle_lane, active_lane)), _stack((idle_state, active_state))
    )
    actual = batch.evaluate_selected_action_batch_jit(
        carry,
        jnp.stack((idle_action, active_action)),
        jnp.asarray((False, True)),
        mcvp_enabled=False,
    )
    expected = integrated.evaluate_selected_action_jit(
        active_lane, active_action, active_state, mcvp_enabled=False
    )
    _sync((expected, actual))
    _assert_lane_matches_scalar(expected, actual, 1)
    assert not bool(actual.valid_input[0])
    assert not bool(actual.follows[0])
    assert not bool(actual.violates[0])
    assert not bool(actual.semantic_scheduled[0])
    assert not bool(actual.protocol_valid[0])
    assert not bool(actual.chronology_exact[0])
    assert int(actual.failure_bits[0]) == 0
    idle_actual = jax.tree.map(lambda leaf: leaf[0], actual.next_carry.retained)
    _assert_tree_equal(idle_state, idle_actual)


def test_all_inactive_batch_is_fully_masked_and_unchanged() -> None:
    """Return no semantic answer or state update when every lane is inactive."""

    first = _boundary_zero(0)
    second = _boundary_zero(1)
    carry = batch.BatchSelectedCarry(
        _stack((first[0], second[0])), _stack((first[2], second[2]))
    )
    actual = batch.evaluate_selected_action_batch_jit(
        carry,
        jnp.stack((first[1], second[1])),
        jnp.zeros((2,), dtype=jnp.bool_),
        mcvp_enabled=False,
    )
    _sync(actual)
    assert not bool(jnp.any(actual.valid_input))
    assert not bool(jnp.any(actual.semantic_scheduled))
    assert not bool(jnp.any(actual.failure_bits))
    _assert_tree_equal(carry.retained, actual.next_carry.retained)


def test_request_action_gate_rejects_noop_and_out_of_range_exactly() -> None:
    """Reject invalid local action coordinates before semantic compaction."""

    lane, action, state = _boundary_zero(0)
    width = 4
    carry = batch.BatchSelectedCarry(_stack((lane,) * width), _stack((state,) * width))
    actions = jnp.asarray((int(action), -1, 48, 49), dtype=jnp.int8)
    actual = batch.evaluate_selected_action_batch_jit(
        carry,
        actions,
        jnp.ones((width,), dtype=jnp.bool_),
        mcvp_enabled=False,
    )
    expected = integrated.evaluate_selected_action_jit(
        lane, action, state, mcvp_enabled=False
    )
    _sync((expected, actual))
    _assert_lane_matches_scalar(expected, actual, 0)
    for lane_id in (1, 2, 3):
        assert not bool(actual.valid_input[lane_id])
        assert not bool(actual.request_action_valid[lane_id])
        assert int(actual.failure_bits[lane_id]) == int(batch.FAIL_REQUEST_ACTION)
        retained = jax.tree.map(lambda leaf: leaf[lane_id], actual.next_carry.retained)
        _assert_tree_equal(state, retained)


@pytest.mark.parametrize(
    ("field", "failure_bit"),
    (
        ("accepted_complete", batch.FAIL_ACCEPTED),
        ("historical_complete", batch.FAIL_HISTORICAL),
        ("current_complete", batch.FAIL_CURRENT),
        ("compact_complete", batch.FAIL_COMPACT),
        ("plan_complete", batch.FAIL_PLAN),
        ("final_complete", batch.FAIL_FINAL),
    ),
)
def test_failure_bits_name_only_the_first_failed_stage(field: str, failure_bit) -> None:
    """Do not mislabel upstream capacity rejection as a final-fold failure."""

    changes = {field: False}
    if field == "final_complete":
        changes["valid_input"] = False
    semantics = _semantic_stage(**changes)
    chronology = SimpleNamespace(
        validity=SimpleNamespace(
            protocol_valid=jnp.asarray((True,)),
            exact_output=jnp.asarray((True,)),
        )
    )
    bits = batch._failure_bits(
        jnp.asarray((True,)),
        jnp.asarray((True,)),
        chronology,
        semantics,
        jnp.asarray((False,)),
    )
    assert int(bits[0]) == int(failure_bit)


@pytest.mark.parametrize(
    ("protocol_valid", "chronology_exact", "failure_bit"),
    (
        (False, True, batch.FAIL_PROTOCOL),
        (True, False, batch.FAIL_CHRONOLOGY),
    ),
)
def test_chronology_failure_bits_are_stage_local(
    protocol_valid: bool, chronology_exact: bool, failure_bit
) -> None:
    """Name protocol and projection failures without downstream noise."""

    chronology = SimpleNamespace(
        validity=SimpleNamespace(
            protocol_valid=jnp.asarray((protocol_valid,)),
            exact_output=jnp.asarray((chronology_exact,)),
        )
    )
    bits = batch._failure_bits(
        jnp.asarray((True,)),
        jnp.asarray((True,)),
        chronology,
        _semantic_stage(),
        jnp.asarray((False,)),
    )
    assert int(bits[0]) == int(failure_bit)


def test_downstream_invalid_mask_does_not_adopt_proposed_state() -> None:
    """Broadcast a mixed final-validity mask across every retained-state leaf."""

    first = _boundary_zero(0)[2]
    second = _boundary_zero(1)[2]
    previous = _stack((first, second))
    proposed = previous.replace(schema_version=previous.schema_version + jnp.uint16(1))
    valid = jnp.asarray((True, False))
    semantics = jax.tree.map(
        lambda leaf: jnp.repeat(leaf, 2, axis=0), _semantic_stage()
    )._replace(historical_complete=valid)
    chronology = SimpleNamespace(
        validity=SimpleNamespace(
            protocol_valid=jnp.ones((2,), dtype=jnp.bool_),
            exact_output=jnp.ones((2,), dtype=jnp.bool_),
        )
    )
    bits = batch._failure_bits(
        jnp.ones((2,), dtype=jnp.bool_),
        jnp.ones((2,), dtype=jnp.bool_),
        chronology,
        semantics,
        valid,
    )
    adopted = batch._adopt_states(valid, proposed, previous)
    assert int(adopted.schema_version[0]) == int(proposed.schema_version[0])
    assert int(bits[0]) == 0
    assert int(bits[1]) == int(batch.FAIL_HISTORICAL)
    second_actual = jax.tree.map(lambda leaf: leaf[1], adopted)
    _assert_tree_equal(second, second_actual)


def test_inactive_full_rebuild_lane_is_masked_and_unchanged() -> None:
    """Discard an inactive repair proposal even though chronology sees the lane."""

    ordinary_lane, ordinary_action, ordinary_state = _boundary_zero(1)
    full_lane, full_action, full_state = _repaired_boundary_one(0)
    carry = batch.BatchSelectedCarry(
        _stack((ordinary_lane, full_lane)), _stack((ordinary_state, full_state))
    )
    actual = batch.evaluate_selected_action_batch_jit(
        carry,
        jnp.stack((ordinary_action, full_action)),
        jnp.asarray((True, False)),
        mcvp_enabled=False,
    )
    expected = integrated.evaluate_selected_action_jit(
        ordinary_lane, ordinary_action, ordinary_state, mcvp_enabled=False
    )
    _sync((expected, actual))
    _assert_lane_matches_scalar(expected, actual, 0)
    assert not bool(actual.used_full_rebuild[1])
    assert not bool(actual.semantic_scheduled[1])
    assert int(actual.failure_bits[1]) == 0
    full_actual = jax.tree.map(lambda leaf: leaf[1], actual.next_carry.retained)
    _assert_tree_equal(full_state, full_actual)


def test_active_invalid_lane_fails_closed_without_state_adoption() -> None:
    """Reject one malformed state without disturbing its valid batch peer."""

    valid_lane, valid_action, valid_state = _boundary_zero(0)
    bad_lane, bad_action, bad_state = _boundary_zero(1)
    malformed = bad_state.replace(
        schema_version=bad_state.schema_version + jnp.uint16(1)
    )
    carry = batch.BatchSelectedCarry(
        _stack((valid_lane, bad_lane)), _stack((valid_state, malformed))
    )
    actual = batch.evaluate_selected_action_batch_jit(
        carry,
        jnp.stack((valid_action, bad_action)),
        jnp.ones((2,), dtype=jnp.bool_),
        mcvp_enabled=False,
    )
    expected = integrated.evaluate_selected_action_jit(
        valid_lane, valid_action, valid_state, mcvp_enabled=False
    )
    _sync((expected, actual))
    _assert_lane_matches_scalar(expected, actual, 0)
    assert not bool(actual.valid_input[1])
    assert not bool(actual.semantic_scheduled[1])
    assert int(actual.failure_bits[1]) != 0
    malformed_actual = jax.tree.map(lambda leaf: leaf[1], actual.next_carry.retained)
    _assert_tree_equal(malformed, malformed_actual)


def test_static_mcvp_profiles_each_match_scalar() -> None:
    """Compile MCVP off/on as distinct exact profiles over shared state."""

    lane, _, state = _boundary_zero(0)
    action = jnp.asarray(8, dtype=jnp.int8)
    carry = batch.BatchSelectedCarry(_stack((lane,)), _stack((state,)))
    active = jnp.ones((1,), dtype=jnp.bool_)
    for enabled in (False, True):
        expected = integrated.evaluate_selected_action_jit(
            lane, action, state, mcvp_enabled=enabled
        )
        actual = batch.evaluate_selected_action_batch_jit(
            carry, action[None], active, mcvp_enabled=enabled
        )
        _sync((expected, actual))
        _assert_lane_matches_scalar(expected, actual, 0)
