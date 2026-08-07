"""Selected-action training behavior through the production-step seam."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxmarl
import optax
from flax.training.train_state import TrainState

TRAIN_SRC = Path(__file__).resolve().parents[3] / "src" / "obl" / "obl_train"
if str(TRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(TRAIN_SRC))

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.contract import (
    ActionKind,
    HSMEvaluationRequest,
    HSMSelectedActionOutcome,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import selected_action_outcome
from obl.obl_train.production_step import (
    ProductionStepControl,
    make_production_step,
)
from obl.obl_train.wrappers import ConventionRewardLogWrapper


class _FastSelectedHSM(h_group.ArchiveReplaySpine):
    """Trace-safe selected-action fixture for the production boundary."""

    def __init__(self) -> None:
        """Skip manifest construction for this behavior-only fixture."""

        pass

    def evaluate_hsm(
        self,
        archive: h_group.HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode,
        selected_action_id,
    ) -> HSMSelectedActionOutcome:
        """Return a deterministic Follow result for valid archive history."""

        assert isinstance(output_mode, h_group.SelectedActionMode)
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
        )
        request_matches_history = (
            (request.target_boundary == archive.transition_count)
            & (request.evidence_boundary == archive.transition_count)
            & (
                (archive.transition_count == 0)
                | (
                    archive.transition_action_kind[0]
                    == jnp.asarray(int(ActionKind.PLAY), dtype=jnp.uint8)
                )
            )
        )
        result = result.replace(
            action_classification=result.action_classification.replace(
                available=jnp.asarray(True),
                final_follow_mask=(
                    result.action_classification.final_follow_mask.at[
                        selected_action_id
                    ].set(request_matches_history)
                ),
            )
        )
        return selected_action_outcome(result, request, selected_action_id)


def _policy_apply(params, hidden_state, inputs):
    """Return deterministic masked policy logits for the production seam."""

    del params
    _, _, _, legal_actions = inputs
    logits = jnp.where(legal_actions, 0.0, -1.0e9)
    values = jnp.zeros(legal_actions.shape[:-1], dtype=jnp.float32)
    return hidden_state + 1, logits, values


def _belief_apply(params, hidden_state, observations, done, *, method=None):
    """Return deterministic encoded observations for the production seam."""

    del params, done, method
    encoded = jnp.zeros((observations.shape[0], 1), dtype=jnp.float32)
    return hidden_state + 2, encoded


def test_production_step_shares_inference_override_and_hsm_control() -> None:
    """Verify preset traversal keeps production state on one JAX path."""

    profile = h_group.semantic_profile_from_config({})
    env = ConventionRewardLogWrapper(
        h_group.HGroupWrapper(
            jaxmarl.make("hanabi", num_agents=2),
            implementation=_FastSelectedHSM(),
            semantic_profile=profile,
        )
    )
    config = {
        "NUM_ACTORS": 2,
        "NUM_ENVS": 1,
        "REWARD_SHAPING_MODE": "none",
    }
    step = make_production_step(
        env,
        config,
        h_group_route=True,
        verifier=None,
        belief_encode_method=None,
    )
    reset_key = jax.random.PRNGKey(7)
    observations, env_state = jax.vmap(env.reset)(reset_key[None])
    raw_state = env_state.env_state.env_state
    actor_seat = int(jnp.argmax(raw_state.cur_player_idx[0]))
    acting_agent = int(raw_state.seat_order[0, actor_seat])
    policy_state = TrainState.create(
        apply_fn=_policy_apply,
        params={"unused": jnp.asarray(0.0)},
        tx=optax.sgd(0.0),
    )
    belief_state = TrainState.create(
        apply_fn=_belief_apply,
        params={"unused": jnp.asarray(0.0)},
        tx=optax.sgd(0.0),
    )
    runner_state = (
        policy_state,
        belief_state,
        env_state,
        jnp.full((2,), 20, dtype=jnp.int32),
        observations,
        jnp.ones((2,), dtype=jnp.bool_),
        jnp.zeros((2, 1), dtype=jnp.float32),
        jnp.zeros((2, 1), dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
        jax.random.PRNGKey(8),
    )

    traversal_control = ProductionStepControl(
        action_override=jnp.full((2,), -1, dtype=jnp.int32),
        authority_action_override=jnp.asarray([5], dtype=jnp.int32),
        evaluate_hsm=jnp.asarray(False),
    )
    executable = jax.jit(step).lower(runner_state, traversal_control).compile()
    next_runner_state, transition = executable(
        runner_state,
        traversal_control,
    )

    assert int(transition.action[acting_agent]) == 5
    assert transition.info["hsm_evaluated"].tolist() == [False, False]
    assert next_runner_state[6].tolist() == [[1.0], [1.0]]
    assert next_runner_state[7].tolist() == [[2.0], [2.0]]
    assert int(next_runner_state[2].env_state.hsm_lane.archive.transition_count[0]) == 1
    assert int(
        next_runner_state[2].env_state.hsm_lane.archive.transition_action_kind[0, 0]
    ) == int(ActionKind.PLAY)

    _, target_transition = executable(
        next_runner_state,
        ProductionStepControl(
            action_override=jnp.full((2,), -1, dtype=jnp.int32),
            authority_action_override=jnp.asarray([-1], dtype=jnp.int32),
            evaluate_hsm=jnp.asarray(True),
        ),
    )
    assert target_transition.info["hsm_evaluated"].tolist() == [True, True]
    assert int(jnp.sum(target_transition.info["hsm_follow"])) == 1
    assert target_transition.info["hsm_action_time"].target_boundary.tolist() == [
        1,
        1,
    ]
    assert target_transition.info["hsm_action_time"].evidence_boundary.tolist() == [
        1,
        1,
    ]

    _, illegal_transition = executable(
        runner_state,
        ProductionStepControl(
            action_override=jnp.full((2,), -1, dtype=jnp.int32),
            authority_action_override=jnp.asarray([0], dtype=jnp.int32),
            evaluate_hsm=jnp.asarray(True),
        ),
    )
    assert illegal_transition.info["authority_action_legal"].tolist() == [
        False,
        False,
    ]
    assert illegal_transition.info["hsm_evaluated"].tolist() == [False, False]
    assert illegal_transition.info["hsm_failure_valid"].tolist() == [
        False,
        False,
    ]
    assert illegal_transition.info["hsm_follow"].tolist() == [0.0, 0.0]


def test_production_step_keeps_hsm_evaluation_lane_local() -> None:
    """Keep valid selected-action work active beside an inactive lane."""

    profile = h_group.semantic_profile_from_config({})
    env = ConventionRewardLogWrapper(
        h_group.HGroupWrapper(
            jaxmarl.make("hanabi", num_agents=2),
            implementation=_FastSelectedHSM(),
            semantic_profile=profile,
        )
    )
    config = {
        "NUM_ACTORS": 4,
        "NUM_ENVS": 2,
        "REWARD_SHAPING_MODE": "none",
    }
    step = make_production_step(
        env,
        config,
        h_group_route=True,
        verifier=None,
        belief_encode_method=None,
    )
    reset_keys = jax.random.split(jax.random.PRNGKey(17), 2)
    observations, env_state = jax.vmap(env.reset)(reset_keys)
    policy_state = TrainState.create(
        apply_fn=_policy_apply,
        params={"unused": jnp.asarray(0.0)},
        tx=optax.sgd(0.0),
    )
    belief_state = TrainState.create(
        apply_fn=_belief_apply,
        params={"unused": jnp.asarray(0.0)},
        tx=optax.sgd(0.0),
    )
    runner_state = (
        policy_state,
        belief_state,
        env_state,
        jnp.full((4,), 20, dtype=jnp.int32),
        observations,
        jnp.ones((4,), dtype=jnp.bool_),
        jnp.zeros((4, 1), dtype=jnp.float32),
        jnp.zeros((4, 1), dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
        jax.random.PRNGKey(18),
    )
    control = ProductionStepControl(
        action_override=jnp.full((4,), -1, dtype=jnp.int32),
        # Playing slot zero is authority-legal; discarding it is inactive while
        # the initial information-token supply is full.
        authority_action_override=jnp.asarray([5, 0], dtype=jnp.int32),
        evaluate_hsm=jnp.asarray(True),
    )

    next_runner_state, transition = jax.jit(step)(runner_state, control)

    evaluated_by_agent_and_lane = transition.info["hsm_evaluated"].reshape((2, 2))
    assert evaluated_by_agent_and_lane[:, 0].tolist() == [True, True]
    assert evaluated_by_agent_and_lane[:, 1].tolist() == [False, False]
    follow_by_agent_and_lane = transition.info["hsm_follow"].reshape((2, 2))
    assert float(jnp.sum(follow_by_agent_and_lane[:, 0])) == 1.0
    assert follow_by_agent_and_lane[:, 1].tolist() == [0.0, 0.0]
    assert next_runner_state[
        2
    ].env_state.hsm_lane.archive.transition_count.tolist() == [1, 0]
