"""Shared production-step behavior for training and profiling."""

from __future__ import annotations

import sys
import inspect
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
from obl.obl_train.conventions.h_group.pipeline import SELECTED_ACTION_HSM_SCOPE
from obl.obl_train.production_step import (
    ProductionStepControl,
    make_production_step,
)
from obl.obl_train.wrappers import ConventionRewardLogWrapper


def test_training_and_profiler_call_the_same_production_step_factory() -> None:
    """Both entry points depend on the shared policy-to-HSM abstraction."""

    from obl.obl_train import train as training
    from obl.obl_train.conventions.h_group import profile

    assert training.make_production_step is make_production_step
    assert profile.make_production_step is make_production_step
    assert "production_step = make_production_step(" in inspect.getsource(
        training.make_train
    )
    assert "production_step = make_production_step(" in inspect.getsource(
        profile._initialize_production_runner
    )


class _FastSelectedHSM(h_group.ArchiveReplaySpine):
    """Trace-safe selected-action fixture for the production boundary."""

    def __init__(self) -> None:
        pass

    def evaluate_hsm(
        self,
        archive: h_group.HSMArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode,
        selected_action_id,
    ) -> HSMSelectedActionOutcome:
        assert isinstance(output_mode, h_group.SelectedActionMode)
        with jax.named_scope(SELECTED_ACTION_HSM_SCOPE):
            selected_action_id = selected_action_id + jnp.zeros_like(selected_action_id)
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
    del params
    _, _, _, legal_actions = inputs
    logits = jnp.where(legal_actions, 0.0, -1.0e9)
    values = jnp.zeros(legal_actions.shape[:-1], dtype=jnp.float32)
    return hidden_state + 1, logits, values


def _belief_apply(params, hidden_state, observations, done, *, method=None):
    del params, done, method
    encoded = jnp.zeros((observations.shape[0], 1), dtype=jnp.float32)
    return hidden_state + 2, encoded


def test_production_step_shares_inference_override_and_hsm_control() -> None:
    """A preset traversal step keeps all production state on one JAX path."""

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

    traced = jax.make_jaxpr(step)(
        runner_state,
        ProductionStepControl(
            action_override=jnp.full((2,), -1, dtype=jnp.int32),
            authority_action_override=jnp.asarray([5], dtype=jnp.int32),
            evaluate_hsm=jnp.asarray(False),
        ),
    )
    hsm_scoped_equations = []

    def visit_jaxpr(value, *, under_cond=False):
        if isinstance(value, jax.core.ClosedJaxpr):
            visit_jaxpr(value.jaxpr, under_cond=under_cond)
        elif isinstance(value, jax.core.Jaxpr):
            for equation in value.eqns:
                nested_under_cond = under_cond or equation.primitive.name == "cond"
                if SELECTED_ACTION_HSM_SCOPE in str(equation.source_info.name_stack):
                    hsm_scoped_equations.append((equation, nested_under_cond))
                visit_jaxpr(equation.params, under_cond=nested_under_cond)
        elif isinstance(value, dict):
            for nested in value.values():
                visit_jaxpr(nested, under_cond=under_cond)
        elif isinstance(value, (tuple, list)):
            for nested in value:
                visit_jaxpr(nested, under_cond=under_cond)

    visit_jaxpr(traced)
    assert len(hsm_scoped_equations) == 1
    hsm_marker, under_cond = hsm_scoped_equations[0]
    assert under_cond
    assert hsm_marker.outvars[0].aval.shape == ()
