"""Compiled H-Group ownership tests for live HSM runtime memory."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import runtime as h_group_runtime
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    ExactStatus,
    HSMEvaluationRequest,
    HSMFullDiagnosticOutcome,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import full_diagnostic_outcome


class _FastCompiledHSM(h_group.ArchiveReplaySpine):
    """Minimal conforming evaluator for compiled lane-topology coverage."""

    def evaluate_hsm(
        self,
        archive: h_group.HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode,
        selected_action_id,
    ) -> HSMFullDiagnosticOutcome:
        assert isinstance(output_mode, h_group.FullDiagnosticMode)
        assert selected_action_id is None
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
            exact_status=ExactStatus.EXACT_TRUSTED,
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
        return full_diagnostic_outcome(result, request)


class _SelectedActionCompiledHSM(h_group.ArchiveReplaySpine):
    """Fixed selected-action classifications for the constraint boundary."""

    def __init__(self, exact_status: ExactStatus):
        self.exact_status = exact_status
        self.evaluation_count = 0

    def evaluate_hsm(
        self,
        archive: h_group.HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode,
        selected_action_id,
    ) -> HSMFullDiagnosticOutcome:
        assert isinstance(output_mode, h_group.FullDiagnosticMode)
        assert selected_action_id is None
        self.evaluation_count += 1
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
            exact_status=self.exact_status,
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
        return full_diagnostic_outcome(result, request)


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
    ) -> HSMFullDiagnosticOutcome:
        del output_mode, selected_action_id
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
            exact_status=ExactStatus.EXACT_TRUSTED,
        )
        result = result.replace(
            solver_diagnostics=result.solver_diagnostics.replace(
                retained_interpretation_count=jnp.asarray(0, dtype=jnp.int32)
            )
        )
        return full_diagnostic_outcome(result, request)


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
    "exact_status",
    [ExactStatus.EXACT_TRUSTED, ExactStatus.EXACT_RELAXED],
)
@pytest.mark.parametrize(
    ("selected_action_id", "expected_cost"),
    [(6, 0.0), (5, 1.0), (10, 0.0)],
)
def test_h_group_selected_action_projects_acting_agent_hsm_cost(
    exact_status: ExactStatus,
    selected_action_id: int,
    expected_cost: float,
) -> None:
    """Trusted and relaxed records supply exact acting-agent binary costs."""

    implementation = _SelectedActionCompiledHSM(exact_status)
    profile = h_group.semantic_profile_from_config({})
    lane = h_group_runtime.initialize_h_group_lane(
        implementation,
        generation_id=jnp.asarray(40, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero(),
        semantic_profile=profile,
    )
    legal = _legal_mask(5, 6, 10)
    lane, _, _ = h_group_runtime.evaluate_h_group_lane(
        implementation,
        lane,
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=profile,
    )
    lane, action_time = h_group_runtime.record_h_group_action(
        implementation,
        lane,
        selected_action_id=jnp.asarray(selected_action_id, dtype=jnp.int8),
    )

    info = h_group_runtime.h_group_constraint_info(action_time, num_agents=2)

    assert int(action_time.exact_status) == exact_status
    assert info["is_acting_player"].tolist() == [False, True]
    assert info["hsm_violation"].tolist() == [0.0, expected_cost]
    assert implementation.evaluation_count == 1
    assert jnp.array_equal(lane.cache_key.legal_action_mask, legal)
    assert bool(lane.cache_key.legal_action_mask[5])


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
        h_group_runtime.evaluate_h_group_lane(
            implementation,
            lane,
            perspective_player=jnp.asarray(0, dtype=jnp.int8),
            legal_action_mask=_legal_mask(5),
            semantic_profile=profile,
        )

    assert not bool(lane.cache_valid)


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

    failed_lane, _, _ = jax.jit(
        lambda current: h_group_runtime.evaluate_h_group_lane(
            implementation,
            current,
            perspective_player=jnp.asarray(0, dtype=jnp.int8),
            legal_action_mask=_legal_mask(5),
            semantic_profile=profile,
        )
    )(lane)

    assert not bool(failed_lane.cache_valid)
    assert bool(failed_lane.failure_valid)
    assert int(failed_lane.failure.category) == int(
        h_group.HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE
    )

    unchanged, action_time = jax.jit(
        lambda current: h_group_runtime.record_h_group_action(
            implementation,
            current,
            selected_action_id=jnp.asarray(5, dtype=jnp.int8),
        )
    )(failed_lane)
    assert int(unchanged.archive.transition_count) == 0
    assert not bool(unchanged.cache_valid)
    assert jax.tree_util.tree_all(
        jax.tree.map(
            lambda value: bool(jnp.all(value == 0)),
            action_time,
        )
    )


def test_wrapper_failure_publishes_no_authority_transition_reward_or_action_time() -> None:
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
    assert bool(state.hsm_lane.failure_valid)
    actions = {
        agent: jnp.asarray(0, dtype=jnp.int32)
        for agent in env.agents
    }

    _, next_state, reward, _, info = jax.jit(env.step)(
        jax.random.PRNGKey(8),
        state,
        actions,
    )

    assert jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, next_state.env_state, state.env_state)
    )
    assert int(next_state.hsm_lane.archive.transition_count) == 0
    assert all(float(reward[agent]) == 0.0 for agent in env.agents)
    assert info["hsm_failure_valid"].tolist() == [True, True]
    assert jax.tree_util.tree_all(
        jax.tree.map(
            lambda value: bool(jnp.all(value == 0)),
            info["hsm_action_time"],
        )
    )


def test_h_group_wrapper_uses_hsm_without_masking_or_direct_shaping() -> None:
    """Canonical training publishes acting cost while preserving authority output."""

    implementation = _SelectedActionCompiledHSM(ExactStatus.EXACT_TRUSTED)
    profile = h_group.semantic_profile_from_config({})
    authority = jaxmarl.make("hanabi", num_agents=2)
    env = h_group.HGroupWrapper(
        authority,
        implementation=implementation,
        semantic_profile=profile,
    )
    reset_key = jax.random.PRNGKey(7)
    _, state = env.reset(reset_key)
    assert implementation.evaluation_count == 1
    assert bool(state.hsm_lane.cache_valid)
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

    assert implementation.evaluation_count == 2
    assert bool(next_state.hsm_lane.cache_valid)
    assert int(next_state.hsm_lane.archive.transition_count) == 1
    assert info["is_acting_player"].tolist() == [actor_agent == 0, actor_agent == 1]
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


def test_h_group_lane_reuses_one_current_result_and_detaches_selected_action() -> None:
    """One lane caches its decision result and emits an immutable projection."""

    implementation = h_group.ArchiveReplaySpine()
    profile = h_group.semantic_profile_from_config({})
    lane = h_group_runtime.initialize_h_group_lane(
        implementation,
        generation_id=jnp.asarray(41, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero(),
        semantic_profile=profile,
    )
    legal = _legal_mask(0, 5, 10)

    lane, first, first_hit = h_group_runtime.evaluate_h_group_lane(
        implementation,
        lane,
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=profile,
    )
    lane, second, second_hit = h_group_runtime.evaluate_h_group_lane(
        implementation,
        lane,
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=profile,
    )

    assert not bool(first_hit)
    assert bool(second_hit)
    h_group.assert_hsm_results_equal(first, second)
    assert int(lane.archive.transition_count) == 0
    assert int(lane.cached_result.target_boundary) == 0
    assert lane.cached_result.card_notes.play_identity_mask.dtype == jnp.uint32

    lane, action_time = h_group_runtime.record_h_group_action(
        implementation,
        lane,
        selected_action_id=jnp.asarray(10, dtype=jnp.int8),
    )

    assert not bool(lane.cache_valid)
    assert int(lane.archive.transition_count) == 1
    assert int(action_time.generation_id) == 41
    assert int(action_time.target_boundary) == 0
    assert int(action_time.selected_action_id) == 10

    lane, later, later_hit = h_group_runtime.evaluate_h_group_lane(
        implementation,
        lane,
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=profile,
    )

    assert not bool(later_hit)
    assert int(later.target_boundary) == 1
    assert int(action_time.target_boundary) == 0


def test_h_group_lane_rejects_action_outside_cached_legal_mask() -> None:
    """Action recording cannot bypass the decision's authority legal mask."""

    implementation = _FastCompiledHSM()
    profile = h_group.semantic_profile_from_config({})
    lane = h_group_runtime.initialize_h_group_lane(
        implementation,
        generation_id=jnp.asarray(42, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero(),
        semantic_profile=profile,
    )
    lane, _, _ = h_group_runtime.evaluate_h_group_lane(
        implementation,
        lane,
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        legal_action_mask=_legal_mask(0),
        semantic_profile=profile,
    )

    with pytest.raises(ValueError, match="cached environment legal mask"):
        h_group_runtime.record_h_group_action(
            implementation,
            lane,
            selected_action_id=jnp.asarray(5, dtype=jnp.int8),
        )

    assert int(lane.archive.transition_count) == 0
    assert bool(lane.cache_valid)


def test_h_group_lanes_compose_with_jit_vmap_scan_and_reset_after_terminal() -> None:
    """Compiled lane carry owns archives while outputs retain records only."""

    implementation = _FastCompiledHSM()
    profile = h_group.semantic_profile_from_config({})
    games = jax.tree.map(lambda value: jnp.stack((value, value)), _bomb_boundary_zero())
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

    def rollout_step(lane_batch, step_index):
        def lane_step(lane, replacement_game, lane_index):
            actor = lane.archive.current_player[lane.archive.transition_count]
            lane, _, first_hit = h_group_runtime.evaluate_h_group_lane(
                implementation,
                lane,
                perspective_player=actor,
                legal_action_mask=legal,
                semantic_profile=profile,
            )
            lane, action_time_record, terminal = h_group_runtime.step_h_group_lane(
                implementation,
                lane,
                selected_action_id=jnp.asarray(5, dtype=jnp.int8),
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
                first_hit,
                terminal,
                constraint_info["hsm_violation"],
            )

        return jax.vmap(lane_step)(
            lane_batch,
            replacement_games,
            jnp.arange(2, dtype=jnp.uint32),
        )

    final_lanes, (action_time_records, first_hits, terminals, hsm_costs) = jax.jit(
        lambda initial: jax.lax.scan(
            rollout_step,
            initial,
            jnp.arange(3, dtype=jnp.uint32),
        )
    )(lanes)

    assert first_hits.tolist() == [[False, False]] * 3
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
    assert hsm_costs.tolist() == [
        [[1.0, 0.0], [1.0, 0.0]],
        [[0.0, 1.0], [0.0, 1.0]],
        [[1.0, 0.0], [1.0, 0.0]],
    ]
    assert final_lanes.archive.transition_count.tolist() == [0, 0]
    assert final_lanes.archive.generation_id.tolist() == [102, 103]
    assert not bool(jnp.any(final_lanes.cache_valid))


def test_h_group_lane_cache_key_and_repair_invalidation_are_complete() -> None:
    """Every semantic coordinate and archive mutation invalidates the cache."""

    implementation = _FastCompiledHSM()
    default_profile = h_group.semantic_profile_from_config({})
    mcvp_profile = h_group.semantic_profile_from_config({"HSM_ENABLE_MCVP": True})
    lane = h_group_runtime.initialize_h_group_lane(
        implementation,
        generation_id=jnp.asarray(71, dtype=jnp.uint32),
        boundary_zero_game=_boundary_zero(),
        semantic_profile=default_profile,
    )

    lane, _, initial_hit = h_group_runtime.evaluate_h_group_lane(
        implementation,
        lane,
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        legal_action_mask=_legal_mask(0),
        semantic_profile=default_profile,
    )
    lane, _, legal_mask_hit = h_group_runtime.evaluate_h_group_lane(
        implementation,
        lane,
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        legal_action_mask=_legal_mask(5),
        semantic_profile=default_profile,
    )
    lane, _, profile_hit = h_group_runtime.evaluate_h_group_lane(
        implementation,
        lane,
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        legal_action_mask=_legal_mask(5),
        semantic_profile=mcvp_profile,
    )
    lane, _, perspective_hit = h_group_runtime.evaluate_h_group_lane(
        implementation,
        lane,
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        legal_action_mask=_legal_mask(5),
        semantic_profile=mcvp_profile,
    )

    assert not bool(initial_hit)
    assert not bool(legal_mask_hit)
    assert not bool(profile_hit)
    assert not bool(perspective_hit)
    assert int(lane.cache_key.generation_id) == 71
    assert int(lane.cache_key.target_boundary) == 0
    assert int(lane.cache_key.evidence_boundary) == 0
    assert int(lane.cache_key.perspective_player) == 1
    assert int(lane.cache_key.semantic_profile_id) == 2
    assert jnp.array_equal(lane.cache_key.legal_action_mask, _legal_mask(5))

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

    assert not bool(lane.cache_valid)
