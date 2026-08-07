"""Compiled H-Group ownership tests for live HSM runtime memory."""

from __future__ import annotations

from dataclasses import fields

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import runtime as h_group_runtime
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    HSMEvaluationRequest,
    HSMFullDiagnosticOutcome,
    HSMProfiledSelectedActionComputation,
    HSMSelectedActionOutcome,
    empty_hsm_profile_telemetry,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import selected_action_outcome


class _FastCompiledHSM(h_group.ArchiveReplaySpine):
    """Minimal conforming evaluator for compiled lane-topology coverage."""

    def evaluate_hsm(
        self,
        archive: h_group.HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode,
        selected_action_id,
    ) -> HSMSelectedActionOutcome:
        assert isinstance(output_mode, h_group.SelectedActionMode)
        assert selected_action_id is not None
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
        )
        result = result.replace(
            action_classification=result.action_classification.replace(
                available=jnp.asarray(True, dtype=jnp.bool_),
                final_violation_mask=(
                    result.action_classification.final_violation_mask.at[5].set(
                        request.legal_action_mask[5]
                    )
                ),
            )
        )
        return selected_action_outcome(result, request, selected_action_id)


class _SelectedActionCompiledHSM(h_group.ArchiveReplaySpine):
    """Fixed selected-action classifications for the constraint boundary."""

    def __init__(self) -> None:
        self.evaluation_count = 0

    def evaluate_hsm(
        self,
        archive: h_group.HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode,
        selected_action_id,
    ) -> HSMSelectedActionOutcome:
        assert isinstance(output_mode, h_group.SelectedActionMode)
        assert selected_action_id is not None
        self.evaluation_count += 1
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
        )
        classification = result.action_classification
        result = result.replace(
            action_classification=classification.replace(
                available=jnp.asarray(True, dtype=jnp.bool_),
                final_follow_mask=classification.final_follow_mask.at[6].set(True),
                final_violation_mask=classification.final_violation_mask.at[5].set(
                    True
                ),
            )
        )
        return selected_action_outcome(result, request, selected_action_id)


class _SelectedOnlyCompiledHSM(h_group.ArchiveReplaySpine):
    """Evaluator that accepts only ordinary selected-action runtime work."""

    def __init__(self) -> None:
        self.selected_action_ids: list[int] = []

    def evaluate_hsm(
        self,
        archive: h_group.HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode,
        selected_action_id,
    ) -> HSMSelectedActionOutcome:
        assert isinstance(output_mode, h_group.SelectedActionMode)
        assert selected_action_id is not None
        self.selected_action_ids.append(int(selected_action_id))
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
        )
        result = result.replace(
            action_classification=result.action_classification.replace(
                available=jnp.asarray(True, dtype=jnp.bool_),
                final_violation_mask=(
                    result.action_classification.final_violation_mask.at[
                        selected_action_id
                    ].set(True)
                ),
            )
        )
        return selected_action_outcome(result, request, selected_action_id)


class _FatalCompiledHSM(h_group.ArchiveReplaySpine):
    """Evaluator defect fixture that must not publish a substitute cost."""

    def evaluate_hsm(
        self,
        archive: h_group.HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode,
        selected_action_id,
    ) -> HSMFullDiagnosticOutcome:
        del archive, request, output_mode, selected_action_id
        raise RuntimeError("fatal HSM defect")


class _TypedFailureCompiledHSM(h_group.ArchiveReplaySpine):
    """Return a traced typed failure through the normal runtime seam."""

    def evaluate_hsm(
        self,
        archive: h_group.HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode,
        selected_action_id,
    ) -> HSMSelectedActionOutcome:
        assert isinstance(output_mode, h_group.SelectedActionMode)
        assert selected_action_id is not None
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
        )
        result = result.replace(
            solver_diagnostics=result.solver_diagnostics.replace(
                retained_interpretation_count=jnp.asarray(0, dtype=jnp.int32)
            )
        )
        return selected_action_outcome(result, request, selected_action_id)


class _ProfiledSelectedHSM(_SelectedOnlyCompiledHSM):
    """Publish fixed same-run work from exactly one profiled selected action."""

    def evaluate_hsm_profiled(self, archive, request, *, selected_action_id):
        outcome = self.evaluate_hsm(
            archive,
            request,
            output_mode=h_group.SelectedActionMode(),
            selected_action_id=selected_action_id,
        )
        telemetry = empty_hsm_profile_telemetry().replace(
            semantic_result_valid=outcome.success_valid,
            search=empty_hsm_profile_telemetry().search.replace(
                exact_solver_invocations=jnp.asarray(1, jnp.int32),
                backpressure_descents=jnp.asarray(3, jnp.int32),
            ),
        )
        return HSMProfiledSelectedActionComputation(
            outcome=outcome,
            telemetry=telemetry,
        )


def _standard_deck() -> list[tuple[int, int]]:
    return [
        (color, rank)
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]


def _boundary_zero() -> h_group.BoundaryZeroGame:
    return h_group.boundary_zero_from_deck_order(
        _standard_deck(),
        num_players=2,
    )


def _bomb_boundary_zero() -> h_group.BoundaryZeroGame:
    deck = sorted(_standard_deck(), key=lambda card: card[1], reverse=True)
    return h_group.boundary_zero_from_deck_order(deck, num_players=2)


def _legal_mask(*action_ids: int) -> jnp.ndarray:
    return (
        jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[jnp.asarray(action_ids)].set(True)
    )


@pytest.mark.parametrize(
    ("selected_action_id", "expected_cost"),
    [(6, 0.0), (5, 1.0), (10, 0.0)],
)
def test_h_group_selected_action_projects_acting_agent_hsm_cost(
    selected_action_id: int,
    expected_cost: float,
) -> None:
    """The exact selected result supplies the acting agent's binary cost."""

    implementation = _SelectedActionCompiledHSM()
    profile = h_group.semantic_profile_from_config({})
    lane = h_group_runtime.initialize_h_group_lane(
        implementation,
        generation_id=jnp.asarray(40, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero(),
        semantic_profile=profile,
    )
    legal = _legal_mask(5, 6, 10)
    lane, action_time, success = h_group_runtime.evaluate_h_group_selected_action(
        implementation,
        lane,
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        legal_action_mask=legal,
        selected_action_id=jnp.asarray(selected_action_id, dtype=jnp.int8),
        semantic_profile=profile,
    )
    lane = h_group_runtime.advance_h_group_lane(
        implementation,
        lane,
        selected_action_id=jnp.asarray(selected_action_id, dtype=jnp.int8),
        evaluation_succeeded=success,
    )

    info = h_group_runtime.h_group_constraint_info(action_time, num_agents=2)

    assert info["is_acting_player"].tolist() == [False, True]
    assert info["hsm_follow"].tolist() == [
        0.0,
        float(selected_action_id == 6),
    ]
    assert info["hsm_violation"].tolist() == [0.0, expected_cost]
    assert implementation.evaluation_count == 1
    assert not hasattr(lane, "cached_result")


def test_h_group_hsm_defect_publishes_no_result_or_substitute_cost() -> None:
    """A fatal semantic defect stops before action-time constraint projection."""

    implementation = _FatalCompiledHSM()
    profile = h_group.semantic_profile_from_config({})
    lane = h_group_runtime.initialize_h_group_lane(
        implementation,
        generation_id=jnp.asarray(43, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero(),
        semantic_profile=profile,
    )

    with pytest.raises(RuntimeError, match="fatal HSM defect"):
        h_group_runtime.evaluate_h_group_selected_action(
            implementation,
            lane,
            perspective_player=jnp.asarray(0, dtype=jnp.int8),
            legal_action_mask=_legal_mask(5),
            selected_action_id=jnp.asarray(5, dtype=jnp.int8),
            semantic_profile=profile,
        )

    assert int(lane.archive.transition_count) == 0


def test_compiled_typed_failure_cannot_cache_or_advance_runtime_semantics() -> None:
    """A traced failure keeps result and Action-Time publication inactive."""

    implementation = _TypedFailureCompiledHSM()
    profile = h_group.semantic_profile_from_config({})
    lane = h_group_runtime.initialize_h_group_lane(
        implementation,
        generation_id=jnp.asarray(47, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero(),
        semantic_profile=profile,
    )

    failed_lane, action_time, _ = jax.jit(
        lambda current: h_group_runtime.evaluate_h_group_selected_action(
            implementation,
            current,
            perspective_player=jnp.asarray(0, dtype=jnp.int8),
            legal_action_mask=_legal_mask(5),
            selected_action_id=jnp.asarray(5, dtype=jnp.int8),
            semantic_profile=profile,
        )
    )(lane)

    assert bool(failed_lane.failure_valid)
    assert int(failed_lane.failure.category) == int(
        h_group.HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE
    )

    unchanged = jax.jit(
        lambda current: h_group_runtime.advance_h_group_lane(
            implementation,
            current,
            selected_action_id=jnp.asarray(5, dtype=jnp.int8),
            evaluation_succeeded=jnp.asarray(False, dtype=jnp.bool_),
        )
    )(failed_lane)
    assert int(unchanged.archive.transition_count) == 0
    assert jax.tree_util.tree_all(
        jax.tree.map(
            lambda value: bool(jnp.all(value == 0)),
            action_time,
        )
    )


def test_wrapper_failure_publishes_no_authority_transition_reward_or_action_time() -> (
    None
):
    """A failed prepared decision leaves wrapper outputs as inactive padding."""

    implementation = _TypedFailureCompiledHSM()
    profile = h_group.semantic_profile_from_config({})
    authority = jaxmarl.make("hanabi", num_agents=2)
    env = h_group.HGroupWrapper(
        authority,
        implementation=implementation,
        semantic_profile=profile,
    )
    _, state = jax.jit(env.reset)(jax.random.PRNGKey(7))
    assert not bool(state.hsm_lane.failure_valid)
    actions = {agent: jnp.asarray(0, dtype=jnp.int32) for agent in env.agents}

    _, next_state, reward, _, info = jax.jit(env.step)(
        jax.random.PRNGKey(8),
        state,
        actions,
    )

    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, next_state.env_state, state.env_state)
    )
    assert int(next_state.hsm_lane.archive.transition_count) == 0
    assert bool(next_state.hsm_lane.failure_valid)
    assert all(float(reward[agent]) == 0.0 for agent in env.agents)
    assert info["hsm_failure_valid"].tolist() == [True, True]
    assert jax.tree_util.tree_all(
        jax.tree.map(
            lambda value: bool(jnp.all(value == 0)),
            info["hsm_action_time"],
        )
    )


def test_wrapper_evaluates_only_the_authority_selected_action_at_step() -> None:
    """Ordinary wrapper state never constructs or caches full diagnostics."""

    implementation = _SelectedOnlyCompiledHSM()
    profile = h_group.semantic_profile_from_config({})
    env = h_group.HGroupWrapper(
        jaxmarl.make("hanabi", num_agents=2),
        implementation=implementation,
        semantic_profile=profile,
    )
    _, state = env.reset(jax.random.PRNGKey(7))
    assert implementation.selected_action_ids == []
    raw_state = state.env_state
    actor_seat = int(jnp.argmax(raw_state.cur_player_idx))
    actor_agent = int(raw_state.seat_order[actor_seat])
    selected_action = 5
    actions = {
        agent: jnp.asarray(
            selected_action if index == actor_agent else 20,
            dtype=jnp.int32,
        )
        for index, agent in enumerate(env.agents)
    }

    _, next_state, _, _, info = env.step(jax.random.PRNGKey(8), state, actions)

    assert implementation.selected_action_ids == [selected_action]
    assert int(next_state.hsm_lane.archive.transition_count) == 1
    assert info["hsm_action_time"].selected_action_id.tolist() == [5, 5]
    assert info["hsm_violation"].tolist() == [
        float(actor_agent == 0),
        float(actor_agent == 1),
    ]
    assert not hasattr(next_state.hsm_lane, "cached_result")
    assert {field.name for field in fields(type(info["hsm_action_time"]))}.isdisjoint(
        {
            "focused_meaning_mask",
            "semantic_evidence_mask",
        }
    )


def test_wrapper_opt_in_publishes_same_run_selected_action_performance() -> None:
    """Performance observation neither repeats HSM work nor replaces action time."""

    implementation = _ProfiledSelectedHSM()
    env = h_group.HGroupWrapper(
        jaxmarl.make("hanabi", num_agents=2),
        implementation=implementation,
        semantic_profile=h_group.semantic_profile_from_config({}),
        accumulate_hsm_performance=True,
    )
    _, state = env.reset(jax.random.PRNGKey(7))
    actor_seat = int(jnp.argmax(state.env_state.cur_player_idx))
    actor_agent = int(state.env_state.seat_order[actor_seat])
    actions = {
        agent: jnp.asarray(5 if index == actor_agent else 20, jnp.int32)
        for index, agent in enumerate(env.agents)
    }

    _, _, _, _, info = env.step(jax.random.PRNGKey(8), state, actions)

    assert implementation.selected_action_ids == [5]
    assert info["hsm_action_time"].selected_action_id.tolist() == [5, 5]
    sidecar = jax.tree.map(lambda value: value[0], info["hsm_performance_sidecar"])
    assert bool(sidecar.valid)
    assert int(sidecar.search.exact_solver_invocations) == 1
    assert int(sidecar.search.backpressure_descents) == 3
    assert "hsm_profile_telemetry" not in info


def test_wrapper_can_advance_without_hsm_before_one_target_evaluation() -> None:
    """Profiler traversal and target work share one production wrapper step."""

    implementation = _SelectedOnlyCompiledHSM()
    profile = h_group.semantic_profile_from_config({})
    env = h_group.HGroupWrapper(
        jaxmarl.make("hanabi", num_agents=2),
        implementation=implementation,
        semantic_profile=profile,
    )
    _, state = env.reset(jax.random.PRNGKey(7))

    def actions_for_current_actor(wrapper_state):
        actor_seat = int(jnp.argmax(wrapper_state.env_state.cur_player_idx))
        actor_agent = int(wrapper_state.env_state.seat_order[actor_seat])
        return {
            agent: jnp.asarray(5 if index == actor_agent else 20, dtype=jnp.int32)
            for index, agent in enumerate(env.agents)
        }

    _, state, _, _, traversal_info = env.step(
        jax.random.PRNGKey(8),
        state,
        actions_for_current_actor(state),
        evaluate_hsm=jnp.asarray(False),
    )

    assert implementation.selected_action_ids == []
    assert int(state.hsm_lane.archive.transition_count) == 1
    assert traversal_info["hsm_evaluated"].tolist() == [False, False]

    _, state, _, _, target_info = env.step(
        jax.random.PRNGKey(9),
        state,
        actions_for_current_actor(state),
        evaluate_hsm=jnp.asarray(True),
    )

    assert implementation.selected_action_ids == [5]
    assert int(state.hsm_lane.archive.transition_count) == 2
    assert target_info["hsm_evaluated"].tolist() == [True, True]


def test_wrapper_rejects_out_of_range_action_before_narrowing_to_hsm_id() -> None:
    """A large action ID cannot wrap onto an authority-legal int8 action."""

    implementation = _SelectedOnlyCompiledHSM()
    profile = h_group.semantic_profile_from_config({})
    env = h_group.HGroupWrapper(
        jaxmarl.make("hanabi", num_agents=2),
        implementation=implementation,
        semantic_profile=profile,
    )
    _, state = env.reset(jax.random.PRNGKey(7))
    actor_seat = int(jnp.argmax(state.env_state.cur_player_idx))
    actor_agent = int(state.env_state.seat_order[actor_seat])
    actions = {
        agent: jnp.asarray(
            261 if index == actor_agent else 20,
            dtype=jnp.int32,
        )
        for index, agent in enumerate(env.agents)
    }

    _, next_state, _, _, info = env.step(
        jax.random.PRNGKey(8),
        state,
        actions,
    )

    assert implementation.selected_action_ids == []
    assert info["authority_action_legal"].tolist() == [False, False]
    assert info["hsm_evaluated"].tolist() == [False, False]
    assert int(next_state.hsm_lane.archive.transition_count) == 0


def test_h_group_wrapper_uses_hsm_without_masking_or_direct_shaping() -> None:
    """Canonical training publishes acting cost while preserving authority output."""

    implementation = _SelectedActionCompiledHSM()
    profile = h_group.semantic_profile_from_config({})
    authority = jaxmarl.make("hanabi", num_agents=2)
    env = h_group.HGroupWrapper(
        authority,
        implementation=implementation,
        semantic_profile=profile,
    )
    reset_key = jax.random.PRNGKey(7)
    _, state = env.reset(reset_key)
    assert implementation.evaluation_count == 0
    assert not state.hsm_lane.failure_valid
    raw_state = state.env_state
    legal_before = env.get_legal_moves(raw_state)
    actor_seat = int(jnp.argmax(raw_state.cur_player_idx))
    actor_agent = int(raw_state.seat_order[actor_seat])
    selected_action = 5
    assert bool(legal_before[env.agents[actor_agent]][selected_action])
    actions = {
        agent: jnp.asarray(
            selected_action if index == actor_agent else 20,
            dtype=jnp.int32,
        )
        for index, agent in enumerate(env.agents)
    }

    _, next_state, reward, _, info = env.step(jax.random.PRNGKey(8), state, actions)

    assert implementation.evaluation_count == 1
    assert not next_state.hsm_lane.failure_valid
    assert int(next_state.hsm_lane.archive.transition_count) == 1
    assert info["is_acting_player"].tolist() == [actor_agent == 0, actor_agent == 1]
    assert info["hsm_follow"].tolist() == [0.0, 0.0]
    assert info["hsm_violation"].tolist() == [
        float(actor_agent == 0),
        float(actor_agent == 1),
    ]
    assert info["env_reward"].tolist() == [float(reward[agent]) for agent in env.agents]
    assert not {
        "convention_applies",
        "convention_played",
        "convention_broken",
        "convention_action_taken",
        "convention_reward",
        "all_info",
    }.intersection(info)
    assert info["hsm_action_time"].selected_action_id.tolist() == [5, 5]
    assert all(
        jnp.array_equal(legal_before[agent], env.get_legal_moves(raw_state)[agent])
        for agent in env.agents
    )


def test_h_group_lane_detaches_selected_action_before_archive_advance() -> None:
    """Later archive evidence cannot rewrite the selected-action record."""

    implementation = h_group.ArchiveReplaySpine()
    profile = h_group.semantic_profile_from_config({})
    lane = h_group_runtime.initialize_h_group_lane(
        implementation,
        generation_id=jnp.asarray(41, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero(),
        semantic_profile=profile,
    )
    legal = _legal_mask(0, 5, 10)

    lane, action_time, success = h_group_runtime.evaluate_h_group_selected_action(
        implementation,
        lane,
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        legal_action_mask=legal,
        selected_action_id=jnp.asarray(10, dtype=jnp.int8),
        semantic_profile=profile,
    )
    lane = h_group_runtime.advance_h_group_lane(
        implementation,
        lane,
        selected_action_id=jnp.asarray(10, dtype=jnp.int8),
        evaluation_succeeded=success,
    )

    assert int(lane.archive.transition_count) == 1
    assert int(action_time.generation_id) == 41
    assert int(action_time.target_boundary) == 0
    assert int(action_time.selected_action_id) == 10
    frozen_follow = bool(action_time.final_follow)
    frozen_violation = bool(action_time.final_violation)

    lane, later, later_success = h_group_runtime.evaluate_h_group_selected_action(
        implementation,
        lane,
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        legal_action_mask=legal,
        selected_action_id=jnp.asarray(10, dtype=jnp.int8),
        semantic_profile=profile,
    )

    assert bool(later_success)
    assert int(later.target_boundary) == 1
    assert int(action_time.target_boundary) == 0
    assert bool(action_time.final_follow) is frozen_follow
    assert bool(action_time.final_violation) is frozen_violation
    assert not hasattr(lane, "cached_result")


def test_h_group_lane_rejects_selected_action_outside_authority_legal_mask() -> None:
    """Selected-action evaluation cannot bypass authority legality."""

    implementation = _FastCompiledHSM()
    profile = h_group.semantic_profile_from_config({})
    lane = h_group_runtime.initialize_h_group_lane(
        implementation,
        generation_id=jnp.asarray(42, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero(),
        semantic_profile=profile,
    )
    with pytest.raises(ValueError, match="authority-legal"):
        h_group_runtime.evaluate_h_group_selected_action(
            implementation,
            lane,
            perspective_player=jnp.asarray(0, dtype=jnp.int8),
            legal_action_mask=_legal_mask(0),
            selected_action_id=jnp.asarray(5, dtype=jnp.int8),
            semantic_profile=profile,
        )

    assert int(lane.archive.transition_count) == 0


@pytest.mark.jax
def test_selected_training_jit_vmap_scan_has_lane_local_gates() -> None:
    """Valid lanes survive empty peers; vmap is not fault isolation.

    Divergent solver loops may execute in lockstep until the slowest lane
    completes. This test promises independent semantic results, not independent
    scheduling or recovery from an unexpected device failure.
    """

    implementation = h_group.ArchiveReplaySpine(selected_action_num_players=2)
    profile = h_group.semantic_profile_from_config({})
    games = jax.tree.map(
        lambda value: jnp.stack((value, value)),
        _bomb_boundary_zero(),
    )
    replacement_games = jax.tree.map(
        lambda value: jnp.stack((value, value)), _boundary_zero()
    )
    lanes = jax.vmap(
        lambda generation_id, game: h_group_runtime.initialize_h_group_lane(
            implementation,
            generation_id=generation_id,
            boundary_zero_game=game,
            semantic_profile=profile,
        )
    )(jnp.asarray((51, 61), dtype=jnp.uint32), games)
    legal = _legal_mask(5)
    lane_should_evaluate = jnp.asarray((True, False), dtype=jnp.bool_)

    def rollout_step(lane_batch, step_index):
        def lane_step(lane, replacement_game, lane_index, should_evaluate):
            actor = lane.archive.current_player[lane.archive.transition_count]
            selected_action = jnp.asarray(5, dtype=jnp.int8)

            evaluated, action_time_record, success = jax.lax.cond(
                should_evaluate,
                lambda _: h_group_runtime.evaluate_h_group_selected_action(
                    implementation,
                    lane,
                    perspective_player=actor,
                    legal_action_mask=legal,
                    selected_action_id=selected_action,
                    semantic_profile=profile,
                ),
                lambda _: h_group_runtime.skip_h_group_selected_action(
                    lane,
                    perspective_player=actor,
                    selected_action_id=selected_action,
                    semantic_profile=profile,
                ),
                operand=None,
            )
            lane, terminal = h_group_runtime.complete_h_group_step(
                implementation,
                evaluated,
                selected_action_id=selected_action,
                evaluation_succeeded=success,
                replacement_generation_id=(
                    jnp.asarray(100, dtype=jnp.uint32)
                    + lane_index.astype(jnp.uint32)
                    + step_index.astype(jnp.uint32)
                ),
                replacement_boundary_zero_game=replacement_game,
                semantic_profile=profile,
            )
            constraint_info = h_group_runtime.h_group_constraint_info(
                action_time_record,
                num_agents=2,
            )
            return lane, (
                action_time_record,
                terminal,
                constraint_info["hsm_violation"],
            )

        return jax.vmap(lane_step)(
            lane_batch,
            replacement_games,
            jnp.arange(2, dtype=jnp.uint32),
            lane_should_evaluate,
        )

    final_lanes, (action_time_records, terminals, hsm_costs) = jax.jit(
        lambda initial: jax.lax.scan(
            rollout_step,
            initial,
            jnp.arange(3, dtype=jnp.uint32),
        )
    )(lanes)

    assert terminals.tolist() == [
        [False, False],
        [False, False],
        [True, True],
    ]
    assert action_time_records.target_boundary.tolist() == [
        [0, 0],
        [1, 1],
        [2, 2],
    ]
    assert action_time_records.selected_action_id.tolist() == [[5, 5]] * 3
    assert action_time_records.final_follow[:, 1].tolist() == [False] * 3
    assert action_time_records.final_violation[:, 1].tolist() == [False] * 3
    assert action_time_records.final_follow[:, 0].tolist() == [False] * 3
    assert action_time_records.final_violation[:, 0].tolist() == [True] * 3
    assert hsm_costs[:, 1].tolist() == [[0.0, 0.0]] * 3
    assert hsm_costs[:, 0].tolist() == [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    assert final_lanes.archive.transition_count.tolist() == [0, 0]
    assert final_lanes.archive.generation_id.tolist() == [102, 103]
    assert not hasattr(final_lanes, "cached_result")


def test_h_group_lane_owns_grounded_repairs_without_diagnostic_state() -> None:
    """Archive repairs persist while ordinary lane state stays minimal."""

    implementation = _FastCompiledHSM()
    default_profile = h_group.semantic_profile_from_config({})
    lane = h_group_runtime.initialize_h_group_lane(
        implementation,
        generation_id=jnp.asarray(71, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero(),
        semantic_profile=default_profile,
    )

    identity = int(lane.archive.card_identity[5])
    lane = h_group_runtime.admit_h_group_repair(
        implementation,
        lane,
        h_group.GroundedRepair(
            generation_id=jnp.asarray(71, dtype=jnp.uint32),
            available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
            card_id=jnp.asarray(5, dtype=jnp.int8),
            allowed_identity_mask=jnp.asarray(1 << identity, dtype=jnp.uint32),
            excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
        ),
    )

    assert bool(lane.archive.grounded_repair_valid[0, 5])
    assert not hasattr(lane, "cached_result")
