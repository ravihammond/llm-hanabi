from __future__ import annotations

import sys
from pathlib import Path

import jax
import jaxmarl
import jax.numpy as jnp
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

CONVENTION_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"
if str(CONVENTION_SRC) not in sys.path:
    sys.path.insert(0, str(CONVENTION_SRC))

from constraints.adaptive import (
    adaptive_constraint_config,
    build_resolved_classifier_for_config,
    compute_decision_constraint_metrics,
    controller_rollout_lambda,
    init_controller_state,
    update_controller_state,
    validate_adaptive_constraint_config,
)
from conventions.base import BaseConventionRewardWrapper
from conventions.resolved import ResolvedConventionClassifier
from conventions.utils import get_verifier
from wrappers import ConventionRewardLogWrapper


def _compose_constrained_ippo_config(**overrides):
    GlobalHydra.instance().clear()
    hydra_overrides = [f"{key}={value}" for key, value in overrides.items()]
    with initialize_config_dir(
        version_base=None,
        config_dir=str(CONVENTION_SRC / "config"),
    ):
        cfg = compose(
            config_name="ippo_maxent_adaptive_constraint",
            overrides=hydra_overrides,
        )
    return OmegaConf.to_container(cfg, resolve=True)


def _build_logged_env(config):
    verifier, _ = get_verifier(config)
    env = BaseConventionRewardWrapper(
        env=jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"]),
        verifier=verifier,
        r_mix=config["R_MIX"],
        reward_shaping_mode=config["REWARD_SHAPING_MODE"],
        resolved_classifier=build_resolved_classifier_for_config(config),
    )
    return ConventionRewardLogWrapper(env)


def test_constrained_high_entropy_ippo_config_composes_and_validates() -> None:
    config = _compose_constrained_ippo_config()

    validate_adaptive_constraint_config(config)
    adaptive_config = adaptive_constraint_config(config)

    assert config["REWARD_SHAPING_MODE"] == "adaptive_constraint"
    assert adaptive_config.controller == "fixed_lambda"
    assert isinstance(
        build_resolved_classifier_for_config(config),
        ResolvedConventionClassifier,
    )
    assert config["ENV_NAME"] == "hanabi"
    assert config["ENV_KWARGS"] == {"num_agents": 2}
    assert config["ENT_COEF"] == pytest.approx(0.05)
    assert config["GAE_LAMBDA"] == pytest.approx(0.9)
    assert "prompt" not in config["CONVENTIONS"]
    assert config["R_MIX"] is False
    assert config["CONV_PI_INJECTION"] is False
    assert config["CONV_ACTION_LOSS_MASKS"] is False
    assert config["CONV_ACTION_MASKING_COEF"] == pytest.approx(0.0)


@pytest.mark.parametrize("controller", ["fixed_lambda", "rcpo", "pi", "pid"])
def test_constrained_high_entropy_ippo_config_selects_supported_controllers(
    controller,
) -> None:
    config = _compose_constrained_ippo_config(CONSTRAINT_CONTROLLER=controller)

    validate_adaptive_constraint_config(config)

    assert adaptive_constraint_config(config).controller == controller


def test_constrained_config_fixed_lambda_smoke_steps_wrapped_hanabi_env() -> None:
    config = _compose_constrained_ippo_config(INITIAL_LAMBDA=2.0)
    env = _build_logged_env(config)
    _, state = env.reset(jax.random.PRNGKey(0))
    hanabi_state = state.env_state.env_state
    legal_moves = env.get_legal_moves(hanabi_state)
    acting_player = int(jnp.nonzero(hanabi_state.cur_player_idx, size=1)[0][0])
    action = int(jnp.argmax(legal_moves[env.agents[acting_player]]))
    actions = {
        env.agents[0]: jnp.asarray(action if acting_player == 0 else 20),
        env.agents[1]: jnp.asarray(action if acting_player == 1 else 20),
    }
    controller_state = init_controller_state(config)

    _, _, reward, _, info = env.step(
        jax.random.PRNGKey(1),
        state,
        actions,
        adaptive_constraint_lambda=controller_rollout_lambda(controller_state, config),
    )

    raw_cost = float(info["raw_explicit_violation_cost"][0])
    assert info["is_acting_player"].tolist().count(True) == 1
    assert reward[env.agents[0]] == info["env_reward"][0] - 2.0 * raw_cost
    assert reward[env.agents[1]] == info["env_reward"][1] - 2.0 * raw_cost


@pytest.mark.parametrize("controller", ["rcpo", "pid"])
def test_constrained_config_lagrangian_controller_smoke_updates_from_wrapper_metrics(
    controller,
) -> None:
    config = _compose_constrained_ippo_config(
        CONSTRAINT_CONTROLLER=controller,
        INITIAL_LAMBDA=2.0,
    )
    env = _build_logged_env(config)
    _, env_state = env.reset(jax.random.PRNGKey(0))
    state = init_controller_state(config)
    rollout_lambda = controller_rollout_lambda(state, config)
    hanabi_state = env_state.env_state.env_state
    legal_moves = env.get_legal_moves(hanabi_state)
    acting_player = int(jnp.nonzero(hanabi_state.cur_player_idx, size=1)[0][0])
    violating_action = int(
        build_resolved_classifier_for_config(config)
        .classify(
            hanabi_state,
            legal_moves[env.agents[acting_player]],
            actions=jnp.asarray([10, 20]),
        )
        .violating_actions.argmax()
    )
    actions = {
        env.agents[0]: jnp.asarray(violating_action if acting_player == 0 else 20),
        env.agents[1]: jnp.asarray(violating_action if acting_player == 1 else 20),
    }

    _, _, reward, _, info = env.step(
        jax.random.PRNGKey(1),
        env_state,
        actions,
        adaptive_constraint_lambda=rollout_lambda,
    )
    metrics = compute_decision_constraint_metrics(
        jax.tree.map(lambda value: value[jnp.newaxis, ...], info),
        jnp.zeros((1, env.num_agents), dtype=bool),
        adaptive_lambda=state.lagrange_multiplier,
        objective=adaptive_constraint_config(config).objective,
        alpha_global=adaptive_constraint_config(config).alpha_global,
        alpha_cond=adaptive_constraint_config(config).alpha_cond,
        eps=adaptive_constraint_config(config).eps,
    )

    updated_state, logs = update_controller_state(
        state,
        metrics,
        config,
    )

    assert rollout_lambda == pytest.approx(0.0)
    assert reward[env.agents[0]] == pytest.approx(info["env_reward"][0])
    assert reward[env.agents[1]] == pytest.approx(info["env_reward"][1])
    assert metrics["constraint_T"] == pytest.approx(1.0)
    assert metrics["constraint_V"] == pytest.approx(1.0)
    assert logs["controller_method"] == controller
    assert updated_state.lagrange_multiplier > state.lagrange_multiplier
    assert bool(updated_state.has_prev_j)
