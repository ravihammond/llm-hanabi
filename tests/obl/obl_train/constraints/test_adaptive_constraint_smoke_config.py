from __future__ import annotations

import sys
from pathlib import Path
import importlib

import jax
import jaxmarl
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

TRAIN_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"
if str(TRAIN_SRC) not in sys.path:
    sys.path.insert(0, str(TRAIN_SRC))

from constraints.adaptive import (
    adaptive_constraint_config,
    build_resolved_classifier_for_config,
    compute_cost_returns_and_advantages,
    compute_decision_constraint_metrics,
    controller_rollout_lambda,
    init_controller_state,
    update_controller_state,
    validate_adaptive_constraint_config,
)
from conventions.base import BaseConventionRewardWrapper
from conventions.resolved import ResolvedConventionClassifier
from conventions.utils import HGroupRuntime, get_verifier
from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.contract import empty_hsm_result
from obl.obl_train.conventions.h_group.outcomes import selected_action_outcome
from wrappers import ConventionRewardLogWrapper

train = importlib.import_module("train")


class _FastHGroup(h_group.ArchiveReplaySpine):
    """Conforming exact evaluator for the canonical training smoke test."""

    def evaluate_hsm(
        self,
        archive,
        request,
        *,
        output_mode,
        selected_action_id,
    ):
        assert isinstance(output_mode, h_group.SelectedActionMode)
        assert selected_action_id is not None
        result = empty_hsm_result(
            generation_id=archive.generation_id,
            request=request,
        )
        result = result.replace(
            action_classification=result.action_classification.replace(
                available=jnp.asarray(True, dtype=jnp.bool_),
            )
        )
        return selected_action_outcome(result, request, selected_action_id)


def _compose_constrained_ippo_config(**overrides):
    GlobalHydra.instance().clear()
    hydra_overrides = [f"{key}={value}" for key, value in overrides.items()]
    with initialize_config_dir(
        version_base=None,
        config_dir=str(TRAIN_SRC / "config"),
    ):
        cfg = compose(
            config_name="ippo_maxent_adaptive_constraint",
            overrides=hydra_overrides,
        )
    return OmegaConf.to_container(cfg, resolve=True)


def _compose_tiny_training_config(**overrides):
    config = _compose_constrained_ippo_config(
        NUM_ENVS=1,
        NUM_STEPS=3,
        TOTAL_TIMESTEPS=3,
        LOG_INTERVAL=1,
        UPDATE_EPOCHS=1,
        NUM_MINIBATCHES=1,
        LAYER_WIDTH=8,
        NUM_RNN_LAYERS=1,
        NUM_FF_LAYERS=0,
        NUM_FF_LAYERS_ENCODER=1,
        NUM_FF_LAYERS_DECODER=0,
        RNN=False,
        ANNEAL_LR=False,
        XP_LOGGING=False,
        CHECKPOINTS=False,
        WANDB_MODE="disabled",
        INITIAL_LAMBDA=0.5,
        RCPO_LR=0.25,
        PID_KP=0.25,
        PID_KI=0.1,
        PID_KD=0.5,
        SEED=0,
        **overrides,
    )
    config["SAVE_PATH"] = False
    return config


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


def _acting_agent_index(hanabi_state) -> int:
    acting_seat = int(jnp.nonzero(hanabi_state.cur_player_idx, size=1)[0][0])
    return int(hanabi_state.seat_order[acting_seat])


def _actions_for_acting_agent(env, acting_agent: int, action: int):
    return {
        agent: jnp.asarray(action if idx == acting_agent else 20)
        for idx, agent in enumerate(env.agents)
    }


def test_tiny_h_group_training_completes_one_update(monkeypatch) -> None:
    """Canonical HSM reaches rollout, RCPO update, and actor optimization."""

    config = _compose_tiny_training_config(CONSTRAINT_CONTROLLER="rcpo")
    for field in (
        "CONVENTIONS",
        "R_MIX",
        "CONV_BELIEF_INJECTION",
        "CONV_AWARE_OBS",
        "CONV_AWARE_BELIEF_MODEL",
        "CONV_WEIGHT",
        "CONV_PI_INJECTION",
        "CONV_ACTION_LOSS_MASKS",
        "CONV_ACTION_MASKING_COEF",
    ):
        config.pop(field, None)
    config.update(
        {
            "VERIFIER_TYPE": "h-group",
            "HSM_SEMANTIC_PROFILE": "level-1",
            "HSM_ENABLE_MCVP": False,
        }
    )
    runtime = HGroupRuntime(
        implementation=_FastHGroup(),
        semantic_profile=h_group.semantic_profile_from_config(config),
    )
    monkeypatch.setattr(train, "get_convention_runtime", lambda _: runtime)
    monkeypatch.setattr(train, "log_global_metrics", lambda *args: None)
    monkeypatch.setattr(train.wandb, "log", lambda *args, **kwargs: None)

    out = train.make_train(
        config,
        run_name="h-group-smoke",
        wandb_run_name="h-group-smoke",
    )(jax.random.PRNGKey(0))

    assert "update_states" in out


def test_h_group_training_runs_only_raw_score_evaluation(
    monkeypatch, capsys
) -> None:
    """HSM training schedules one raw score pass without convention metrics."""

    config = _compose_tiny_training_config(CONSTRAINT_CONTROLLER="rcpo")
    config["XP_LOGGING"] = True
    for field in (
        "CONVENTIONS",
        "R_MIX",
        "CONV_BELIEF_INJECTION",
        "CONV_AWARE_OBS",
        "CONV_AWARE_BELIEF_MODEL",
        "CONV_WEIGHT",
        "CONV_PI_INJECTION",
        "CONV_ACTION_LOSS_MASKS",
        "CONV_ACTION_MASKING_COEF",
    ):
        config.pop(field, None)
    config.update(
        {
            "VERIFIER_TYPE": "h-group",
            "HSM_SEMANTIC_PROFILE": "level-1",
            "HSM_ENABLE_MCVP": False,
            "EVAL_NUM_GAMES": 1,
        }
    )
    runtime = HGroupRuntime(
        implementation=_FastHGroup(),
        semantic_profile=h_group.semantic_profile_from_config(config),
    )
    logged: list[dict] = []
    monkeypatch.setattr(train, "get_convention_runtime", lambda _: runtime)
    monkeypatch.setattr(train, "log_global_metrics", lambda *args: None)
    monkeypatch.setattr(train, "save_model_checkpoint", lambda *args: None)
    monkeypatch.setattr(train.wandb, "log", lambda values: logged.append(values))

    train.make_train(
        config,
        run_name="h-group-eval-smoke",
        wandb_run_name="h-group-eval-smoke",
    )(jax.random.PRNGKey(0))

    output = capsys.readouterr().out
    assert output.count("[eval] Joint policies") == 1
    assert not any(
        "FracConvention" in key
        for values in logged
        for key in values
    )


def test_h_group_belief_training_does_not_schedule_belief_evaluation(
    monkeypatch,
) -> None:
    """HSM belief training omits the unsupported convention-evaluation job."""

    config = _compose_tiny_training_config(CONSTRAINT_CONTROLLER="rcpo")
    for field in (
        "CONVENTIONS",
        "R_MIX",
        "CONV_BELIEF_INJECTION",
        "CONV_AWARE_OBS",
        "CONV_AWARE_BELIEF_MODEL",
        "CONV_WEIGHT",
        "CONV_PI_INJECTION",
        "CONV_ACTION_LOSS_MASKS",
        "CONV_ACTION_MASKING_COEF",
    ):
        config.pop(field, None)
    config.update(
        {
            "VERIFIER_TYPE": "h-group",
            "HSM_SEMANTIC_PROFILE": "level-1",
            "HSM_ENABLE_MCVP": False,
            "TRAIN_POLICY": False,
            "TRAIN_BELIEF_MODEL": True,
            "BM_NUM_STEPS": 3,
            "BM_TOTAL_TIMESTEPS": 3,
            "DEBUG": True,
        }
    )
    runtime = HGroupRuntime(
        implementation=_FastHGroup(),
        semantic_profile=h_group.semantic_profile_from_config(config),
    )

    def reject_belief_evaluation(*args, **kwargs):
        raise AssertionError("HSM training scheduled belief-model evaluation")

    monkeypatch.setattr(train, "get_convention_runtime", lambda _: runtime)
    monkeypatch.setattr(train, "evaluate_belief_models", reject_belief_evaluation)
    monkeypatch.setattr(train, "save_model_checkpoint", lambda *args: None)
    monkeypatch.setattr(train.wandb, "log", lambda *args, **kwargs: None)

    result = train.make_train(
        config,
        run_name="h-group-belief-smoke",
        wandb_run_name="h-group-belief-smoke",
    )(jax.random.PRNGKey(0))

    assert "update_states" in result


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
    acting_agent = _acting_agent_index(hanabi_state)
    action = int(jnp.argmax(legal_moves[env.agents[acting_agent]]))
    actions = _actions_for_acting_agent(env, acting_agent, action)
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
    acting_agent = _acting_agent_index(hanabi_state)
    violating_action = int(
        build_resolved_classifier_for_config(config)
        .classify(
            hanabi_state,
            legal_moves[env.agents[acting_agent]],
            actions=jnp.asarray([10, 20]),
        )
        .violating_actions.argmax()
    )
    actions = _actions_for_acting_agent(env, acting_agent, violating_action)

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


@pytest.mark.parametrize("controller", ["fixed_lambda", "rcpo", "pi"])
def test_tiny_real_training_update_smokes_adaptive_rollout_to_actor_loss(
    controller,
    monkeypatch,
) -> None:
    config = _compose_tiny_training_config(CONSTRAINT_CONTROLLER=controller)
    cost_advantage_calls = []
    actor_advantage_calls = []
    logged_metrics = []

    original_cost_advantages = train.compute_training_cost_advantages
    original_actor_advantages = train.normalize_and_combine_actor_advantages

    def spy_cost_advantages(
        info, pre_transition_done, reward_advantages, config, **kwargs
    ):
        cost_advantages = original_cost_advantages(
            info, pre_transition_done, reward_advantages, config, **kwargs
        )

        def capture_cost_path(
            raw_cost,
            is_acting_player,
            resolved_opportunity,
            done_before_step,
            computed_cost_advantages,
        ):
            cost_advantage_calls.append(
                {
                    "raw_cost": np.asarray(raw_cost),
                    "is_acting_player": np.asarray(is_acting_player),
                    "resolved_opportunity": np.asarray(resolved_opportunity),
                    "pre_transition_done": np.asarray(done_before_step),
                    "cost_advantages": np.asarray(computed_cost_advantages),
                    "raw_cost_shape": raw_cost.shape,
                    "pre_transition_done_shape": done_before_step.shape,
                    "reward_advantage_shape": reward_advantages.shape,
                    "controller": config["CONSTRAINT_CONTROLLER"],
                }
            )

        jax.debug.callback(
            capture_cost_path,
            info["raw_explicit_violation_cost"],
            info["is_acting_player"],
            info["resolved_opportunity"],
            pre_transition_done,
            cost_advantages,
        )
        return cost_advantages

    def spy_actor_advantages(
        reward_advantages,
        actor_mask,
        cost_advantages,
        lagrange_multiplier,
        config,
    ):
        actor_advantages = original_actor_advantages(
            reward_advantages,
            actor_mask,
            cost_advantages,
            lagrange_multiplier,
            config,
        )

        def capture_actor_path(
            captured_reward_advantages,
            captured_actor_mask,
            captured_cost_advantages,
            captured_lagrange_multiplier,
            captured_actor_advantages,
        ):
            actor_advantage_calls.append(
                {
                    "reward_advantages": np.asarray(captured_reward_advantages),
                    "actor_mask": np.asarray(captured_actor_mask),
                    "cost_advantages": np.asarray(captured_cost_advantages),
                    "lagrange_multiplier": np.asarray(captured_lagrange_multiplier),
                    "actor_advantages": np.asarray(captured_actor_advantages),
                    "reward_advantage_shape": captured_reward_advantages.shape,
                    "actor_mask_shape": captured_actor_mask.shape,
                    "cost_advantage_shape": captured_cost_advantages.shape,
                    "controller": config["CONSTRAINT_CONTROLLER"],
                }
            )

        jax.debug.callback(
            capture_actor_path,
            reward_advantages,
            actor_mask,
            cost_advantages,
            lagrange_multiplier,
            actor_advantages,
        )
        return actor_advantages

    def capture_global_metrics(metric, *args):
        logged_metrics.append(metric)

    monkeypatch.setattr(train, "compute_training_cost_advantages", spy_cost_advantages)
    monkeypatch.setattr(
        train, "normalize_and_combine_actor_advantages", spy_actor_advantages
    )
    monkeypatch.setattr(train, "log_convention_metrics", lambda *args: None)
    monkeypatch.setattr(train, "log_global_metrics", capture_global_metrics)
    monkeypatch.setattr(train, "save_model_checkpoint", lambda *args: None)
    monkeypatch.setattr(train.wandb, "log", lambda *args, **kwargs: None)

    with jax.disable_jit(False):
        out = train.make_train(
            config,
            run_name="adaptive-smoke",
            wandb_run_name="adaptive-smoke",
        )(jax.random.PRNGKey(0))

    update_state = jax.tree.map(lambda x: x[0], out["update_states"])
    controller_state = update_state[0][8]
    metric = logged_metrics[-1]
    cost_call = cost_advantage_calls[-1]
    actor_call = actor_advantage_calls[-1]

    raw_cost = cost_call["raw_cost"]
    is_acting_player = cost_call["is_acting_player"].astype(bool)
    resolved_opportunity = cost_call["resolved_opportunity"].astype(bool)
    pre_transition_done = cost_call["pre_transition_done"].astype(bool)
    active_decision_mask = is_acting_player & ~pre_transition_done
    expected_t = float(active_decision_mask.sum())
    expected_o = float((active_decision_mask & resolved_opportunity).sum())
    expected_v = float((active_decision_mask * raw_cost).sum())
    adaptive_config = adaptive_constraint_config(config)
    expected_selected_objective = max(
        expected_v / (adaptive_config.alpha_global * expected_t + adaptive_config.eps),
        expected_v / (adaptive_config.alpha_cond * expected_o + adaptive_config.eps),
    )

    assert cost_call["raw_cost_shape"] == (3, 2)
    assert cost_call["pre_transition_done_shape"] == (3, 2)
    assert actor_call["cost_advantage_shape"] == (3, 2)
    assert expected_t < float((~pre_transition_done).sum())
    assert metric["constraint_T"] == pytest.approx(expected_t)
    assert metric["constraint_O"] == pytest.approx(expected_o)
    assert metric["constraint_V"] == pytest.approx(expected_v)
    assert bool(pre_transition_done.any())
    assert not bool((active_decision_mask & pre_transition_done).any())

    _, expected_cost_advantages = compute_cost_returns_and_advantages(
        jnp.asarray(raw_cost),
        jnp.asarray(pre_transition_done),
        gamma=config["GAMMA"],
        gae_lambda=config["GAE_LAMBDA"],
    )
    if controller == "fixed_lambda":
        assert np.allclose(cost_call["cost_advantages"], 0.0)
        assert controller_state.lagrange_multiplier == pytest.approx(0.5)
        assert not bool(controller_state.has_prev_j)
    else:
        assert np.allclose(
            cost_call["cost_advantages"],
            np.asarray(expected_cost_advantages),
        )
        assert np.any(cost_call["cost_advantages"] != 0.0)
        assert bool(controller_state.has_prev_j)
        assert metric["lambda_before_update"] == pytest.approx(0.5)
        objective_error = expected_selected_objective - 1.0
        if controller == "rcpo":
            expected_lambda_after = np.clip(
                0.5 + adaptive_config.rcpo_lr * objective_error,
                0.0,
                adaptive_config.max_lambda,
            )
        else:
            expected_lambda_after = np.clip(
                0.5
                + adaptive_config.pid_kp * objective_error
                + adaptive_config.pid_ki * objective_error,
                0.0,
                adaptive_config.max_lambda,
            )
        assert metric["lambda_clamped_after_update"] == pytest.approx(
            expected_lambda_after
        )
        assert controller_state.lagrange_multiplier == pytest.approx(
            expected_lambda_after
        )

    expected_actor_advantages = original_actor_advantages(
        jnp.asarray(actor_call["reward_advantages"]),
        jnp.asarray(actor_call["actor_mask"]),
        jnp.asarray(actor_call["cost_advantages"]),
        jnp.asarray(actor_call["lagrange_multiplier"]),
        config,
    )
    assert np.allclose(
        actor_call["actor_advantages"],
        np.asarray(expected_actor_advantages),
    )
    assert metric["constraint_selected_objective"] == pytest.approx(
        expected_selected_objective
    )
    assert "lambda_before_update" in metric
    assert "lambda_clamped_after_update" in metric
    assert jnp.isfinite(metric["loss"]["loss_actor"])
    assert jnp.isfinite(metric["loss"]["total_loss"])
