"""Selected-action training behavior through the production-step seam."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import optax
from flax.training.train_state import TrainState

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.contract import ActionKind
from obl.obl_train.production_step import ProductionStepControl, make_production_step
from obl.obl_train.wrappers import ConventionRewardLogWrapper


class _FastSelectedHSM(h_group.ArchiveReplaySpine):
    """Trace-safe selected-action fixture for the production boundary."""

    def __init__(self) -> None:
        """Skip heavyweight compiler setup for this production-seam fixture."""

        pass

    def evaluate_selected(
        self,
        archive: h_group.HSMArchiveState,
        selected_action_id: jnp.ndarray,
    ) -> h_group.FollowViolation:
        history_is_current = (archive.transition_count == 0) | (
            archive.transition_action_kind[0]
            == jnp.asarray(int(ActionKind.PLAY), dtype=jnp.uint8)
        )
        return h_group.FollowViolation(
            follows=history_is_current & (selected_action_id == 6),
            violates=history_is_current & (selected_action_id == 5),
        )


def _policy_apply(params, hidden_state, inputs):
    """Return deterministic policy outputs with the production actor shapes."""

    del params
    _, _, _, legal_actions = inputs
    logits = jnp.where(legal_actions, 0.0, -1.0e9)
    values = jnp.zeros(legal_actions.shape[:-1], dtype=jnp.float32)
    return hidden_state + 1, logits, values


def _belief_apply(params, hidden_state, observations, done, *, method=None):
    """Return deterministic encoded observations with the production shape."""

    del params, done, method
    encoded = jnp.zeros((observations.shape[0], 1), dtype=jnp.float32)
    return hidden_state + 2, encoded


def _runner(num_envs: int, seed: int):
    """Build one batched production-step runner around the public HSM seam."""

    env = ConventionRewardLogWrapper(
        h_group.HGroupWrapper(
            jaxmarl.make("hanabi", num_agents=2),
            implementation=_FastSelectedHSM(),
        )
    )
    config = {
        "NUM_ACTORS": 2 * num_envs,
        "NUM_ENVS": num_envs,
        "REWARD_SHAPING_MODE": "none",
    }
    step = make_production_step(
        env,
        config,
        h_group_route=True,
        verifier=None,
        belief_encode_method=None,
    )
    reset_keys = jax.random.split(jax.random.PRNGKey(seed), num_envs)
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
    num_actors = 2 * num_envs
    runner_state = (
        policy_state,
        belief_state,
        env_state,
        jnp.full((num_actors,), 20, dtype=jnp.int32),
        observations,
        jnp.ones((num_actors,), dtype=jnp.bool_),
        jnp.zeros((num_actors, 1), dtype=jnp.float32),
        jnp.zeros((num_actors, 1), dtype=jnp.float32),
        jnp.asarray(0.0, dtype=jnp.float32),
        jax.random.PRNGKey(seed + 1),
    )
    return env, step, runner_state


def test_production_step_specializes_once_for_traced_selected_actions() -> None:
    """Changing one selected action reuses the width-one executable."""

    _, step, runner_state = _runner(1, 7)
    first_control = ProductionStepControl(
        action_override=jnp.full((2,), -1, dtype=jnp.int32),
        authority_action_override=jnp.asarray([5], dtype=jnp.int32),
    )
    executable = jax.jit(step).lower(runner_state, first_control).compile()
    next_runner_state, violation = executable(runner_state, first_control)

    assert float(jnp.sum(violation.info["hsm_violation"])) == 1.0
    assert violation.info["hsm_follow"].tolist() == [0.0, 0.0]
    assert int(next_runner_state[2].env_state.hsm_lane.archive.transition_count[0]) == 1

    _, follow = executable(
        next_runner_state,
        ProductionStepControl(
            action_override=jnp.full((2,), -1, dtype=jnp.int32),
            authority_action_override=jnp.asarray([6], dtype=jnp.int32),
        ),
    )
    assert float(jnp.sum(follow.info["hsm_follow"])) == 1.0
    assert follow.info["hsm_violation"].tolist() == [0.0, 0.0]
    assert {
        "hsm_action_time",
        "hsm_failure_valid",
        "hsm_evaluated",
    }.isdisjoint(follow.info)


def test_production_step_keeps_contract_valid_lanes_independent() -> None:
    """One lane's classification cannot suppress another valid lane."""

    _, step, runner_state = _runner(2, 17)
    control = ProductionStepControl(
        action_override=jnp.full((4,), -1, dtype=jnp.int32),
        authority_action_override=jnp.asarray([5, 6], dtype=jnp.int32),
    )

    next_runner_state, transition = jax.jit(step)(runner_state, control)

    follow = transition.info["hsm_follow"].reshape((2, 2))
    violation = transition.info["hsm_violation"].reshape((2, 2))
    assert float(jnp.sum(follow[:, 0])) == 0.0
    assert float(jnp.sum(violation[:, 0])) == 1.0
    assert float(jnp.sum(follow[:, 1])) == 1.0
    assert float(jnp.sum(violation[:, 1])) == 0.0
    assert next_runner_state[
        2
    ].env_state.hsm_lane.archive.transition_count.tolist() == [1, 1]
