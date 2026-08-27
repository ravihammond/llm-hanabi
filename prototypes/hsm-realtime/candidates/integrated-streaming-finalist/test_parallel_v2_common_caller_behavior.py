"""Behavior contracts for the isolated parallel-v2 common caller."""

from __future__ import annotations

from functools import partial
from itertools import count

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import pytest

import parallel_v2_common_caller_test_support as support


caller = support.load_caller()


def _assert_tree_equal(expected, actual) -> None:
    """Require exact equality across corresponding pytree leaves."""

    expected_leaves, expected_tree = jax.tree.flatten(expected)
    actual_leaves, actual_tree = jax.tree.flatten(actual)
    assert actual_tree == expected_tree
    for left, right in zip(expected_leaves, actual_leaves, strict=True):
        np.testing.assert_array_equal(right, left)


def _assert_result_equal(expected, actual) -> None:
    """Require exact public result parity, including callback measurements."""

    assert actual._fields == expected._fields
    for name in expected._fields:
        left = getattr(expected, name)
        right = getattr(actual, name)
        if name == "timed_turns":
            assert right == left
        else:
            _assert_tree_equal(left, right)


def _assert_timing_matches_masks(final, timings, duration_ns: int) -> None:
    """Match each whole-call measurement to the synchronized active mask."""

    assert len(timings) == int(final.turn)
    masks = np.asarray(final.active_masks)
    for turn, measurement in enumerate(timings):
        expected_lanes = tuple(int(lane) for lane in np.flatnonzero(masks[:, turn]))
        assert measurement.turn == turn
        assert measurement.duration_ns == duration_ns
        assert measurement.active_lanes == expected_lanes


def _canonical_classifications(initial, games, replay, *, mcvp_enabled: bool):
    """Evaluate all selected actions through the production semantic owner."""

    follows = np.zeros(
        (len(games), caller.production.MAX_TRANSITIONS), dtype=np.bool_
    )
    violates = np.zeros_like(follows)
    evaluate = jax.jit(
        lambda lane, action: caller.production.evaluate_selected_action(
            lane,
            selected_action_id=action,
            num_players=5,
            mcvp_enabled=mcvp_enabled,
        )
    )
    advance = jax.jit(
        lambda lane, action: replay.advance(lane, selected_action_id=action)
    )
    for lane_index, game in enumerate(games):
        lane = jax.tree.map(lambda leaf: leaf[lane_index], initial.hsm_lane)
        for turn, action_id in enumerate(game.canonical_action_ids):
            action = jnp.asarray(action_id, dtype=jnp.int32)
            classified = jax.block_until_ready(evaluate(lane, action))
            follows[lane_index, turn] = bool(classified.follows)
            violates[lane_index, turn] = bool(classified.violates)
            lane = advance(lane, action)
    return follows, violates


def _assert_peer_groups_equal(peer_ids, *trees) -> None:
    """Require repeated max-history peers to remain bitwise identical."""

    groups = np.asarray(peer_ids)
    for source in np.unique(groups):
        lanes = np.flatnonzero(groups == source)
        reference = int(lanes[0])
        for tree in trees:
            for leaf in jax.tree.leaves(tree):
                for lane in lanes[1:]:
                    np.testing.assert_array_equal(leaf[int(lane)], leaf[reference])


class _CountingExecutable:
    """Count one compiled executable invocation without changing its result."""

    def __init__(self, executable, events) -> None:
        self._executable = executable
        self._events = events

    def __call__(self, initial):
        self._events.append("invoke")
        return self._executable(initial)


class _CountingLowered:
    """Count compilation of one already-lowered rollout."""

    def __init__(self, lowered, events) -> None:
        self._lowered = lowered
        self._events = events

    def compile(self):
        self._events.append("compile")
        return _CountingExecutable(self._lowered.compile(), self._events)


class _CountingJit:
    """Count lowering while retaining the real JAX staging path."""

    def __init__(self, jitted, events) -> None:
        self._jitted = jitted
        self._events = events

    def lower(self, initial):
        self._events.append("lower")
        return _CountingLowered(self._jitted.lower(initial), self._events)


def _run_candidate_private(
    initial,
    actions,
    counts,
    environment,
    replay,
    *,
    mcvp_enabled: bool,
    padded_width: int,
    clock_ns=None,
):
    """Execute one synchronized common-caller rollout and retain private carry."""

    collector = caller.TimedTurnCollector(
        capacity=caller.production.MAX_TRANSITIONS,
        **({} if clock_ns is None else {"clock_ns": clock_ns}),
    )
    rollout = jax.jit(
        caller._make_rollout(
            environment,
            replay,
            actions,
            counts,
            collector,
            hsm_enabled=True,
            mcvp_enabled=mcvp_enabled,
            padded_width=padded_width,
        )
    )
    return caller.production.execute_compiled_rollout(rollout, initial, collector)


def _run_production_floor_private(games, *, clock_ns=None):
    """Execute the canonical authority/archive/RNG workflow without HSM work."""

    actions, counts = caller.production._rectangular_actions(games)
    environment = jaxmarl.make("hanabi", num_agents=5)
    replay = caller.CanonicalReplay()
    initial = caller.production._initialize_carry(environment, replay, len(games))
    collector = caller.TimedTurnCollector(
        capacity=caller.production.MAX_TRANSITIONS,
        **({} if clock_ns is None else {"clock_ns": clock_ns}),
    )
    rollout = jax.jit(
        caller.production._make_rollout(
            environment,
            replay,
            actions,
            counts,
            collector,
            hsm_enabled=False,
        )
    )
    final, timings = caller.production.execute_compiled_rollout(
        rollout, initial, collector
    )
    return final, timings


@pytest.mark.parametrize(
    ("game_count", "padded_width"),
    ((1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (8, 8), (9, 16), (10, 16)),
)
def test_game_count_maps_to_smallest_supported_power_of_two(
    game_count: int, padded_width: int
) -> None:
    """The caller closes over N without exposing a public schedule choice."""

    assert caller._padded_width(game_count) == padded_width


@pytest.mark.parametrize("game_count", (0, 11, True, 1.0))
def test_invalid_game_count_rejects_before_program_construction(game_count) -> None:
    """Only the declared G=1 through G=10 envelope reaches JAX."""

    with pytest.raises(ValueError, match="one through ten"):
        caller._padded_width(game_count)


@pytest.mark.jax
def test_inactive_and_pad_inputs_use_first_execution_active_donor() -> None:
    """All N preparation inputs are valid while only authentic lane one runs."""

    lanes, retained, actions, active = support.toy_inputs()
    carry, safe_actions, padded_active = caller._safe_parallel_inputs(
        lanes, retained, actions, active, padded_width=4
    )

    assert carry.lanes["a"].tolist() == [20, 20, 20, 20]
    assert carry.lanes["b"].tolist() == [[3, 4]] * 4
    assert carry.retained["x"].tolist() == [200, 200, 200, 200]
    assert carry.retained["y"].tolist() == [[True]] * 4
    assert safe_actions.tolist() == [7, 7, 7, 7]
    assert padded_active.tolist() == [False, True, False, False]


@pytest.mark.jax
def test_public_restoration_drops_inactive_and_pad_proposals() -> None:
    """Only execution-active authentic lanes may expose proposed retained state."""

    _lanes, retained, _actions, active = support.toy_inputs()
    proposed = {
        "x": jnp.asarray([101, 201, 301, 401], dtype=jnp.int32),
        "y": jnp.asarray([[True], [False], [True], [True]], dtype=jnp.bool_),
    }
    public = caller._public_prefix(proposed, game_count=3)
    restored = caller._tree_where(active, public, retained)

    assert restored["x"].tolist() == [100, 201, 300]
    assert restored["y"].tolist() == [[False], [False], [False]]


@pytest.mark.jax
def test_initialization_resets_only_authentic_games_before_private_padding() -> None:
    """The workflow owns G authority/RNG lanes; N-G donors exist only inside v2."""

    _games, _actions, _counts, _environment, _replay, initial = support.rollout_inputs(
        caller, 3
    )
    for tree in (
        initial.authority_state,
        initial.hsm_lane,
        initial.rng,
        initial.retained,
    ):
        assert {leaf.shape[0] for leaf in jax.tree.leaves(tree)} == {3}


@pytest.mark.jax
def test_completion_dependency_observes_every_proposed_retained_leaf() -> None:
    """Changing any proposed leaf changes the scalar consumed by stop."""

    base = {
        "a": jnp.asarray([[1, 2], [3, 4]], dtype=jnp.uint32),
        "b": jnp.asarray([False, True], dtype=jnp.bool_),
        "c": jnp.asarray([-2, 7], dtype=jnp.int16),
    }
    baseline = int(caller._completion_dependency(base))
    for name in base:
        changed = dict(base)
        if changed[name].dtype == jnp.bool_:
            changed[name] = changed[name].at[0].set(~changed[name][0])
        else:
            changed[name] = changed[name].at[0].add(1)
        assert int(caller._completion_dependency(changed)) != baseline


def _carry_for_commit() -> object:
    """Return a small G=2 carry whose evidence arrays match production shapes."""

    zeros = jnp.zeros((2, caller.production.MAX_TRANSITIONS), dtype=jnp.bool_)
    actions = jnp.full((2, caller.production.MAX_TRANSITIONS), -1, dtype=jnp.int32)
    owners = jnp.asarray([10, 20], dtype=jnp.int32)
    return caller._CommonCallerCarry(
        turn=jnp.asarray(0, dtype=jnp.int32),
        authority_state={"owner": owners},
        hsm_lane={"owner": owners + 10},
        rng=jnp.stack((owners, owners + 1), axis=1),
        retained={"owner": owners + 20},
        active=jnp.asarray([True, True]),
        valid=jnp.asarray([True, True]),
        terminal_turns=jnp.asarray([-1, -1], dtype=jnp.int32),
        active_masks=zeros,
        classified=zeros,
        retained_action_ids=actions,
        semantic_failure_bits=jnp.zeros_like(actions, dtype=jnp.uint16),
        inactive_carry_unchanged=jnp.asarray([True, True]),
        follows=zeros,
        violates=zeros,
    )


@pytest.mark.jax
def test_one_mask_commits_authority_archive_rng_and_retained_state() -> None:
    """A stop-invalid peer cannot partially adopt any persistent owner."""

    carry = _carry_for_commit()
    timed = caller._TimedSemantic(
        action=jnp.asarray([5, 6], dtype=jnp.int32),
        follows=jnp.asarray([True, True]),
        violates=jnp.asarray([False, False]),
        stop_valid=jnp.asarray([True, False]),
        failure_bits=jnp.zeros((2,), dtype=jnp.uint16),
        retained={"owner": jnp.asarray([130, 240], dtype=jnp.int32)},
    )
    attempted = caller._TransitionAttempt(
        authority_state={"owner": jnp.asarray([110, 220], dtype=jnp.int32)},
        hsm_lane={"owner": jnp.asarray([120, 230], dtype=jnp.int32)},
        rng=jnp.asarray([[110, 111], [220, 221]], dtype=jnp.int32),
        accepted=jnp.asarray([True, True]),
        archive_consistent=jnp.asarray([True, True]),
        terminal=jnp.asarray([False, False]),
    )
    updated = caller._updated_carry(
        carry,
        jnp.asarray([2, 2], dtype=jnp.int32),
        jnp.asarray([5, 6], dtype=jnp.int32),
        jnp.asarray([True, True]),
        timed,
        attempted,
    )

    assert updated.authority_state["owner"].tolist() == [110, 20]
    assert updated.hsm_lane["owner"].tolist() == [120, 30]
    assert updated.rng.tolist() == [[110, 111], [20, 21]]
    assert updated.retained["owner"].tolist() == [130, 40]
    assert updated.active.tolist() == [True, False]
    assert updated.valid.tolist() == [True, False]
    assert updated.classified[:, 0].tolist() == [True, False]


@pytest.mark.jax
def test_terminal_action_commits_and_classifies_before_lane_freezes() -> None:
    """The final transition is visible even though its lane becomes inactive."""

    carry = _carry_for_commit()
    timed = caller._TimedSemantic(
        action=jnp.asarray([5, 6], dtype=jnp.int32),
        follows=jnp.asarray([True, False]),
        violates=jnp.asarray([False, True]),
        stop_valid=jnp.asarray([True, True]),
        failure_bits=jnp.zeros((2,), dtype=jnp.uint16),
        retained={"owner": jnp.asarray([130, 240], dtype=jnp.int32)},
    )
    attempted = caller._TransitionAttempt(
        authority_state={"owner": jnp.asarray([110, 220], dtype=jnp.int32)},
        hsm_lane={"owner": jnp.asarray([120, 230], dtype=jnp.int32)},
        rng=jnp.asarray([[110, 111], [220, 221]], dtype=jnp.int32),
        accepted=jnp.asarray([True, True]),
        archive_consistent=jnp.asarray([True, True]),
        terminal=jnp.asarray([True, False]),
    )
    updated = caller._updated_carry(
        carry,
        jnp.asarray([1, 2], dtype=jnp.int32),
        jnp.asarray([5, 6], dtype=jnp.int32),
        jnp.asarray([True, True]),
        timed,
        attempted,
    )

    assert updated.hsm_lane["owner"].tolist() == [120, 230]
    assert updated.retained["owner"].tolist() == [130, 240]
    assert updated.active.tolist() == [False, True]
    assert updated.terminal_turns.tolist() == [0, -1]
    assert updated.classified[:, 0].tolist() == [True, True]
    assert updated.retained_action_ids[:, 0].tolist() == [5, 6]
    assert updated.valid.tolist() == [True, True]


@pytest.mark.jax
def test_changed_stop_action_cannot_commit_any_persistent_owner() -> None:
    """A callback-returned action must equal the selected corpus action."""

    carry = _carry_for_commit()
    timed = caller._TimedSemantic(
        action=jnp.asarray([7, 6], dtype=jnp.int32),
        follows=jnp.asarray([True, True]),
        violates=jnp.asarray([False, False]),
        stop_valid=jnp.asarray([True, True]),
        failure_bits=jnp.zeros((2,), dtype=jnp.uint16),
        retained={"owner": jnp.asarray([130, 240], dtype=jnp.int32)},
    )
    attempted = caller._TransitionAttempt(
        authority_state={"owner": jnp.asarray([110, 220], dtype=jnp.int32)},
        hsm_lane={"owner": jnp.asarray([120, 230], dtype=jnp.int32)},
        rng=jnp.asarray([[110, 111], [220, 221]], dtype=jnp.int32),
        accepted=jnp.asarray([True, True]),
        archive_consistent=jnp.asarray([True, True]),
        terminal=jnp.asarray([False, False]),
    )
    updated = caller._updated_carry(
        carry,
        jnp.asarray([2, 2], dtype=jnp.int32),
        jnp.asarray([5, 6], dtype=jnp.int32),
        jnp.asarray([True, True]),
        timed,
        attempted,
    )

    assert updated.authority_state["owner"].tolist() == [10, 220]
    assert updated.hsm_lane["owner"].tolist() == [20, 230]
    assert updated.rng.tolist() == [[10, 11], [220, 221]]
    assert updated.retained["owner"].tolist() == [30, 240]
    assert updated.valid.tolist() == [False, True]
    assert updated.classified[:, 0].tolist() == [False, True]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("action_counts", "terminal"),
    (([2, 2], [True, False]), ([1, 2], [False, False])),
)
def test_terminal_chronology_mismatch_preserves_all_persistent_owners(
    action_counts, terminal
) -> None:
    """Neither an early terminal nor a nonterminal final action may commit."""

    carry = _carry_for_commit()
    timed = caller._TimedSemantic(
        action=jnp.asarray([5, 6], dtype=jnp.int32),
        follows=jnp.asarray([True, True]),
        violates=jnp.asarray([False, False]),
        stop_valid=jnp.asarray([True, True]),
        failure_bits=jnp.zeros((2,), dtype=jnp.uint16),
        retained={"owner": jnp.asarray([130, 240], dtype=jnp.int32)},
    )
    attempted = caller._TransitionAttempt(
        authority_state={"owner": jnp.asarray([110, 220], dtype=jnp.int32)},
        hsm_lane={"owner": jnp.asarray([120, 230], dtype=jnp.int32)},
        rng=jnp.asarray([[110, 111], [220, 221]], dtype=jnp.int32),
        accepted=jnp.asarray([True, True]),
        archive_consistent=jnp.asarray([True, True]),
        terminal=jnp.asarray(terminal, dtype=jnp.bool_),
    )
    updated = caller._updated_carry(
        carry,
        jnp.asarray(action_counts, dtype=jnp.int32),
        jnp.asarray([5, 6], dtype=jnp.int32),
        jnp.asarray([True, True]),
        timed,
        attempted,
    )

    assert int(updated.authority_state["owner"][0]) == 10
    assert int(updated.hsm_lane["owner"][0]) == 20
    assert updated.rng[0].tolist() == [10, 11]
    assert int(updated.retained["owner"][0]) == 30
    assert not bool(updated.valid[0])
    assert not bool(updated.classified[0, 0])


@pytest.mark.jax
@pytest.mark.parametrize(
    ("accepted", "consistent"), (([False, True], [False, True]), ([True, True], [False, True]))
)
def test_transition_rejection_or_archive_divergence_is_never_partially_adopted(
    accepted, consistent
) -> None:
    """Failed post-stop transition evidence preserves every owner in that lane."""

    carry = _carry_for_commit()
    timed = caller._TimedSemantic(
        action=jnp.asarray([5, 6], dtype=jnp.int32),
        follows=jnp.asarray([True, True]),
        violates=jnp.asarray([False, False]),
        stop_valid=jnp.asarray([True, True]),
        failure_bits=jnp.zeros((2,), dtype=jnp.uint16),
        retained={"owner": jnp.asarray([130, 240], dtype=jnp.int32)},
    )
    attempted = caller._TransitionAttempt(
        authority_state={"owner": jnp.asarray([110, 220], dtype=jnp.int32)},
        hsm_lane={"owner": jnp.asarray([120, 230], dtype=jnp.int32)},
        rng=jnp.asarray([[110, 111], [220, 221]], dtype=jnp.int32),
        accepted=jnp.asarray(accepted, dtype=jnp.bool_),
        archive_consistent=jnp.asarray(consistent, dtype=jnp.bool_),
        terminal=jnp.asarray([False, False]),
    )
    updated = caller._updated_carry(
        carry,
        jnp.asarray([2, 2], dtype=jnp.int32),
        jnp.asarray([5, 6], dtype=jnp.int32),
        jnp.asarray([True, True]),
        timed,
        attempted,
    )

    assert int(updated.authority_state["owner"][0]) == 10
    assert int(updated.hsm_lane["owner"][0]) == 20
    assert updated.rng[0].tolist() == [10, 11]
    assert int(updated.retained["owner"][0]) == 30
    assert not bool(updated.valid[0])


def test_stop_callback_closes_after_dependency_and_passes_values_through() -> None:
    """The host adapter preserves semantic values and the dependency token."""

    timestamps = iter((100, 137))
    collector = caller.TimedTurnCollector(
        capacity=1, clock_ns=lambda: next(timestamps)
    )
    collector.start(0, np.asarray([True, False], dtype=np.bool_))
    result = caller._stop_after_completion(
        collector,
        np.asarray(0, dtype=np.int32),
        np.asarray([5, -1], dtype=np.int32),
        np.asarray([True, False], dtype=np.bool_),
        np.asarray([False, False], dtype=np.bool_),
        np.asarray([True, False], dtype=np.bool_),
        np.asarray([0, 0], dtype=np.uint16),
        np.asarray(29, dtype=np.uint32),
    )

    assert [value.tolist() for value in result] == [
        [5, -1],
        [True, False],
        [False, False],
        [True, False],
        [0, 0],
        29,
    ]
    assert collector.snapshot()[0].duration_ns == 37


@pytest.mark.jax
@pytest.mark.parametrize("mcvp_enabled", (False, True))
def test_rollout_closes_over_the_requested_static_mcvp_profile(
    monkeypatch, mcvp_enabled: bool
) -> None:
    """Both profiles select a distinct static v2 program at the same seam."""

    _games, actions, counts, environment, replay, _initial = support.rollout_inputs(
        caller, 1
    )
    observed = []

    def make_program(*, outer_width, mcvp_enabled):
        observed.append((outer_width, mcvp_enabled))
        return support.inert_program(caller, outer_width)

    monkeypatch.setattr(
        caller.parallel_v2, "make_parallel_batch_program", make_program
    )
    caller._make_rollout(
        environment,
        replay,
        actions,
        counts,
        caller.TimedTurnCollector(capacity=caller.production.MAX_TRANSITIONS),
        hsm_enabled=True,
        mcvp_enabled=mcvp_enabled,
        padded_width=1,
    )

    assert observed == [(1, mcvp_enabled)]


@pytest.mark.jax
def test_genuine_compiled_rollout_preserves_terminal_workflow_with_fake_v2(
    monkeypatch,
) -> None:
    """The outer caller owns callbacks, transitions, final action, and validation."""

    games = support.load_trusted_preset_games(1)
    count = len(games[0].canonical_action_ids)

    def make_program(*, outer_width, mcvp_enabled):
        assert outer_width == 1
        assert mcvp_enabled is False
        return support.inert_program(caller, outer_width)

    monkeypatch.setattr(
        caller.parallel_v2, "make_parallel_batch_program", make_program
    )
    timestamps = iter(range(2 * count))
    result = caller.execute_selected_rollout(
        games,
        hsm_enabled=True,
        clock_ns=partial(next, timestamps),
    )

    assert result.batch_width == 1
    assert len(result.timed_turns) == count
    assert result.transition_counts.tolist() == [count]
    assert result.authority_turn_counts.tolist() == [count]
    assert result.terminal_turns.tolist() == [count - 1]
    assert bool(result.classified[0, count - 1])
    assert int(result.retained_action_ids[0, count - 1]) == int(
        games[0].canonical_action_ids[-1]
    )
    assert result.inactive_carry_unchanged.tolist() == [True]


@pytest.mark.jax
@pytest.mark.parametrize("mcvp_enabled", (False, True))
def test_real_g1_complete_common_caller_matches_scalar_every_turn_and_state(
    mcvp_enabled: bool,
) -> None:
    """Real v2 preserves scalar Follow/Violation and final retained state."""

    games, actions, counts, environment, replay, initial = support.rollout_inputs(
        caller, 1
    )
    collector = caller.TimedTurnCollector(
        capacity=caller.production.MAX_TRANSITIONS
    )
    rollout = jax.jit(
        caller._make_rollout(
            environment,
            replay,
            actions,
            counts,
            collector,
            hsm_enabled=True,
            mcvp_enabled=mcvp_enabled,
            padded_width=1,
        )
    )
    final, timings = caller.production.execute_compiled_rollout(
        rollout, initial, collector
    )

    lane = jax.tree.map(lambda leaf: leaf[0], initial.hsm_lane)
    retained = jax.tree.map(lambda leaf: leaf[0], initial.retained)
    expected_follows = []
    expected_violates = []
    for action_id in games[0].canonical_action_ids:
        action = jnp.asarray(action_id, dtype=jnp.int32)
        selected = caller.parallel_v2.integrated.evaluate_selected_action_jit(
            lane, action, retained, mcvp_enabled=mcvp_enabled
        )
        selected = jax.block_until_ready(selected)
        assert bool(selected.valid_input)
        expected_follows.append(bool(selected.follows))
        expected_violates.append(bool(selected.violates))
        retained = selected.state
        lane = replay.advance(lane, selected_action_id=action)

    count = len(games[0].canonical_action_ids)
    assert len(timings) == count
    assert final.follows[0, :count].tolist() == expected_follows
    assert final.violates[0, :count].tolist() == expected_violates
    for expected, actual in zip(
        jax.tree.leaves(retained),
        jax.tree.leaves(jax.tree.map(lambda leaf: leaf[0], final.retained)),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)
    for expected, actual in zip(
        jax.tree.leaves(lane),
        jax.tree.leaves(jax.tree.map(lambda leaf: leaf[0], final.hsm_lane)),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.jax
def test_hsm_off_g10_matches_the_complete_production_workflow() -> None:
    """The instrumentation floor preserves every public field and callback."""

    games = support.load_trusted_preset_games(10)
    candidate_phases = []
    production_phases = []
    candidate_clock = count(0, 11)
    production_clock = count(0, 11)
    actual = caller.execute_selected_rollout(
        games,
        hsm_enabled=False,
        clock_ns=candidate_clock.__next__,
        phase_callback=candidate_phases.append,
    )
    expected = caller.production.execute_selected_rollout(
        games,
        hsm_enabled=False,
        clock_ns=production_clock.__next__,
        phase_callback=production_phases.append,
    )

    _assert_result_equal(expected, actual)
    assert candidate_phases == production_phases == [
        caller.BoundaryCataloguePhase.PREPARATION,
        caller.BoundaryCataloguePhase.LOWERING,
        caller.BoundaryCataloguePhase.COMPILATION,
        caller.BoundaryCataloguePhase.EXECUTION,
    ]
    for measurement in actual.timed_turns:
        assert measurement.duration_ns == 11
        expected_lanes = tuple(
            int(lane)
            for lane in np.flatnonzero(actual.active_masks[measurement.turn])
        )
        assert measurement.active_lanes == expected_lanes


@pytest.mark.jax
def test_rollout_execution_lowers_compiles_and_invokes_exactly_once() -> None:
    """One execution phase has no hidden second compile or later invocation."""

    _games, actions, counts, environment, replay, initial = support.rollout_inputs(
        caller, 1
    )
    clock = count(0, 3)
    collector = caller.TimedTurnCollector(
        capacity=caller.production.MAX_TRANSITIONS,
        clock_ns=clock.__next__,
    )
    rollout = caller._make_rollout(
        environment,
        replay,
        actions,
        counts,
        collector,
        hsm_enabled=False,
        mcvp_enabled=False,
        padded_width=1,
    )
    events = []
    wrapped = _CountingJit(jax.jit(rollout), events)

    def ready(tree):
        events.append("ready")
        return jax.block_until_ready(tree)

    def barrier():
        events.append("barrier")
        jax.effects_barrier()

    final, timings = caller.production.execute_compiled_rollout(
        wrapped,
        initial,
        collector,
        phase_callback=lambda phase: events.append(f"phase:{phase.value}"),
        block_until_ready=ready,
        effects_barrier=barrier,
    )

    assert events == [
        "phase:lowering",
        "lower",
        "phase:compilation",
        "compile",
        "phase:execution",
        "invoke",
        "ready",
        "barrier",
    ]
    assert int(final.turn) == int(counts[0])
    _assert_timing_matches_masks(final, timings, duration_ns=3)


@pytest.mark.jax
@pytest.mark.parametrize("mcvp_enabled", (False, True))
def test_real_g10_n16_matches_canonical_workflow_and_selected_semantics(
    mcvp_enabled: bool,
) -> None:
    """Heterogeneous G=10 preserves canonical owners and both HSM profiles."""

    games, actions, counts, environment, replay, initial = support.rollout_inputs(
        caller, 10
    )
    candidate_clock = count(0, 13)
    floor_clock = count(0, 13)
    final, timings = _run_candidate_private(
        initial,
        actions,
        counts,
        environment,
        replay,
        mcvp_enabled=mcvp_enabled,
        padded_width=16,
        clock_ns=candidate_clock.__next__,
    )
    floor, floor_timings = _run_production_floor_private(
        games, clock_ns=floor_clock.__next__
    )
    expected_follows, expected_violates = _canonical_classifications(
        initial, games, replay, mcvp_enabled=mcvp_enabled
    )

    for name in (
        "turn",
        "authority_state",
        "hsm_lane",
        "rng",
        "active",
        "valid",
        "terminal_turns",
        "active_masks",
        "classified",
        "retained_action_ids",
        "inactive_carry_unchanged",
    ):
        _assert_tree_equal(getattr(floor, name), getattr(final, name))
    np.testing.assert_array_equal(final.follows, expected_follows)
    np.testing.assert_array_equal(final.violates, expected_violates)
    assert np.all(np.asarray(final.semantic_failure_bits) == 0)
    assert timings == floor_timings
    _assert_timing_matches_masks(final, timings, duration_ns=13)
    assert np.unique(np.asarray(counts)).size > 1
    assert int(final.turn) == int(jnp.max(counts))
    assert np.all(np.asarray(final.classified[:, 0]))
    np.testing.assert_array_equal(final.retained_action_ids[:, 0], actions[:, 0])


@pytest.mark.jax
@pytest.mark.parametrize("mcvp_enabled", (False, True))
def test_g10_n16_max_history_peers_stop_at_b71_and_reset_state_is_clean_b0(
    mcvp_enabled: bool,
) -> None:
    """All-live peers commit B71/no B72; reset-state evidence is clean B0."""

    (
        _games,
        peer_ids,
        actions,
        counts,
        environment,
        replay,
        initial,
    ) = support.synthetic_max_inputs(caller)
    clock = count(0, 17)
    final, timings = _run_candidate_private(
        initial,
        actions,
        counts,
        environment,
        replay,
        mcvp_enabled=mcvp_enabled,
        padded_width=16,
        clock_ns=clock.__next__,
    )

    assert int(final.turn) == caller.production.MAX_TRANSITIONS == 72
    assert final.active_masks.shape == (10, 72)
    assert final.classified.shape == (10, 72)
    assert np.all(np.asarray(final.active_masks))
    assert np.all(np.asarray(final.classified))
    assert np.all(np.asarray(final.valid))
    assert not np.any(np.asarray(final.active))
    assert np.asarray(final.terminal_turns).tolist() == [71] * 10
    assert np.asarray(final.hsm_lane.archive.transition_count).tolist() == [72] * 10
    np.testing.assert_array_equal(final.retained_action_ids, actions)
    assert np.all(np.asarray(final.semantic_failure_bits) == 0)
    assert len(timings) == 72 and timings[-1].turn == 71
    _assert_timing_matches_masks(final, timings, duration_ns=17)
    assert all(measurement.active_lanes == tuple(range(10)) for measurement in timings)
    _assert_peer_groups_equal(
        peer_ids,
        final.authority_state,
        final.hsm_lane,
        final.rng,
        final.retained,
    )

    fresh = caller._initialize_carry(environment, replay, game_count=10)
    assert int(fresh.turn) == 0
    assert np.all(np.asarray(fresh.active))
    assert np.all(np.asarray(fresh.valid))
    assert np.all(np.asarray(fresh.terminal_turns) == -1)
    assert not np.any(np.asarray(fresh.active_masks))
    assert not np.any(np.asarray(fresh.classified))
    assert np.all(np.asarray(fresh.retained_action_ids) == -1)
    assert np.all(np.asarray(fresh.hsm_lane.archive.transition_count) == 0)
    assert np.all(np.asarray(fresh.retained.cached_through) == -1)
    assert not np.any(np.asarray(fresh.retained.row_valid))
