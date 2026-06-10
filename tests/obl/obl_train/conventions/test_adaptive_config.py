from __future__ import annotations

import sys
from pathlib import Path

import pytest
import jax.numpy as jnp
import yaml

CONVENTION_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"
if str(CONVENTION_SRC) not in sys.path:
    sys.path.insert(0, str(CONVENTION_SRC))

from conventions.adaptive import (
    adaptive_constraint_config,
    build_resolved_classifier_for_config,
    compute_decision_constraint_metrics,
)
from conventions.resolved import ResolvedConventionClassifier


def _adaptive_config(**overrides):
    config = {
        "REWARD_SHAPING_MODE": "adaptive_constraint",
        "ENV_KWARGS": {"num_agents": 2},
        "CONVENTIONS": ["play", "gtp", "chop"],
        "R_MIX": [(0.0, 0.0, 0.0)] * 3,
        "CONV_PI_INJECTION": ["None"] * 3,
        "CONV_ACTION_LOSS_MASKS": ["None"] * 3,
        "CONV_ACTION_MASKING_COEF": 0.0,
        "INITIAL_LAMBDA": 0.25,
        "MAX_LAMBDA": 100.0,
    }
    config.update(overrides)
    return config


def test_builds_resolved_classifier_for_valid_adaptive_config() -> None:
    classifier = build_resolved_classifier_for_config(_adaptive_config())

    assert isinstance(classifier, ResolvedConventionClassifier)


def test_adaptive_config_helper_exposes_controller_defaults() -> None:
    adaptive_config = adaptive_constraint_config(_adaptive_config())

    assert adaptive_config.controller == "fixed_lambda"
    assert adaptive_config.objective == "balanced_max"
    assert adaptive_config.initial_lambda == pytest.approx(0.25)
    assert adaptive_config.max_lambda == pytest.approx(100.0)
    assert adaptive_config.rcpo_lr == pytest.approx(0.01)
    assert adaptive_config.pid_kp == pytest.approx(0.05)
    assert adaptive_config.pid_ki == pytest.approx(0.005)
    assert adaptive_config.pid_kd == pytest.approx(0.0)


def test_base_config_defines_controller_defaults() -> None:
    base_config = yaml.safe_load((CONVENTION_SRC / "config" / "base.yaml").read_text())

    assert base_config["CONSTRAINT_CONTROLLER"] == "fixed_lambda"
    assert base_config["RCPO_LR"] == pytest.approx(0.01)
    assert base_config["PID_KP"] == pytest.approx(0.05)
    assert base_config["PID_KI"] == pytest.approx(0.005)
    assert base_config["PID_KD"] == pytest.approx(0.0)


def test_rejects_unknown_reward_shaping_mode() -> None:
    with pytest.raises(ValueError, match="REWARD_SHAPING_MODE"):
        build_resolved_classifier_for_config(_adaptive_config(REWARD_SHAPING_MODE="lagrangian"))


def test_rejects_unknown_controller_method() -> None:
    with pytest.raises(ValueError, match="CONSTRAINT_CONTROLLER"):
        build_resolved_classifier_for_config(_adaptive_config(CONSTRAINT_CONTROLLER="bang_bang"))


def test_rejects_unknown_objective() -> None:
    with pytest.raises(ValueError, match="CONSTRAINT_OBJECTIVE"):
        build_resolved_classifier_for_config(_adaptive_config(CONSTRAINT_OBJECTIVE="cost"))


def test_rejects_non_2_player_hanabi() -> None:
    with pytest.raises(ValueError, match="2-player"):
        build_resolved_classifier_for_config(_adaptive_config(ENV_KWARGS={"num_agents": 3}))


def test_rejects_prompt_for_adaptive_v1() -> None:
    with pytest.raises(ValueError, match="prompt"):
        build_resolved_classifier_for_config(_adaptive_config(CONVENTIONS=["play", "prompt"]))


def test_accepts_disabled_legacy_reward_mix_forms() -> None:
    assert build_resolved_classifier_for_config(_adaptive_config(R_MIX=False)) is not None
    assert build_resolved_classifier_for_config(_adaptive_config(R_MIX=[0.0, 0.0, 0.0])) is not None
    assert build_resolved_classifier_for_config(_adaptive_config(R_MIX=[(0.0, 0.0, 0.0)])) is not None


def test_rejects_nonzero_legacy_reward_mix() -> None:
    with pytest.raises(ValueError, match="R_MIX"):
        build_resolved_classifier_for_config(_adaptive_config(R_MIX=[(0.0, 0.2, 0.0)]))


def test_rejects_nonzero_flat_legacy_reward_mix() -> None:
    with pytest.raises(ValueError, match="R_MIX"):
        build_resolved_classifier_for_config(_adaptive_config(R_MIX=[0.0, 0.0, -0.5]))


def test_rejects_policy_convention_injection() -> None:
    with pytest.raises(ValueError, match="CONV_PI_INJECTION"):
        build_resolved_classifier_for_config(_adaptive_config(CONV_PI_INJECTION=["IF", "None", "None"]))


def test_rejects_convention_action_loss_masks() -> None:
    with pytest.raises(ValueError, match="CONV_ACTION_LOSS_MASKS"):
        build_resolved_classifier_for_config(_adaptive_config(CONV_ACTION_LOSS_MASKS=["None", "state", "None"]))


def test_rejects_legacy_action_loss_masks_alias() -> None:
    config = _adaptive_config(CONV_ACTION_LOSS_MASKS=False, ACTION_LOSS_MASKS=["state"])

    with pytest.raises(ValueError, match="CONV_ACTION_LOSS_MASKS"):
        build_resolved_classifier_for_config(config)


def test_ippo_maxent_uses_canonical_action_loss_masks_key() -> None:
    ippo_maxent_config = yaml.safe_load((CONVENTION_SRC / "config" / "ippo_maxent.yaml").read_text())

    assert "CONV_ACTION_LOSS_MASKS" in ippo_maxent_config
    assert "ACTION_LOSS_MASKS" not in ippo_maxent_config


def test_rejects_nonzero_action_masking_coefficient() -> None:
    with pytest.raises(ValueError, match="CONV_ACTION_MASKING_COEF"):
        build_resolved_classifier_for_config(_adaptive_config(CONV_ACTION_MASKING_COEF=0.1))


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"INITIAL_LAMBDA": -0.1}, "INITIAL_LAMBDA"),
        ({"INITIAL_LAMBDA": 2.0, "MAX_LAMBDA": 1.0}, "INITIAL_LAMBDA"),
        ({"MAX_LAMBDA": -1.0}, "MAX_LAMBDA"),
        ({"ALPHA_COND": 0.0}, "ALPHA_COND"),
        ({"ALPHA_GLOBAL": 0.0}, "ALPHA_GLOBAL"),
        ({"CONSTRAINT_EPS": 0.0}, "CONSTRAINT_EPS"),
        ({"RCPO_LR": -0.01}, "RCPO_LR"),
        ({"PID_KP": -0.01}, "PID_KP"),
        ({"PID_KI": -0.01}, "PID_KI"),
        ({"PID_KD": -0.01}, "PID_KD"),
    ],
)
def test_rejects_invalid_controller_numeric_config(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        build_resolved_classifier_for_config(_adaptive_config(**overrides))


def test_non_adaptive_mode_does_not_build_classifier() -> None:
    config = _adaptive_config(REWARD_SHAPING_MODE="r_mix", R_MIX=[(0.0, 0.2, 0.0)])

    assert build_resolved_classifier_for_config(config) is None


def test_decision_constraint_metrics_count_acting_rows_not_player_rewards() -> None:
    info = {
        "is_acting_player": jnp.array(
            [
                [True, False],
                [False, True],
                [True, False],
            ]
        ),
        "raw_explicit_violation_cost": jnp.array(
            [
                [1.0, 1.0],
                [0.0, 0.0],
                [1.0, 1.0],
            ]
        ),
        "resolved_opportunity": jnp.array(
            [
                [True, True],
                [False, False],
                [True, True],
            ]
        ),
        "resolved_followed": jnp.array(
            [
                [False, False],
                [False, False],
                [False, False],
            ]
        ),
        "resolved_not_followed": jnp.array(
            [
                [False, False],
                [False, False],
                [False, False],
            ]
        ),
        "resolved_explicit_violation": jnp.array(
            [
                [True, True],
                [False, False],
                [True, True],
            ]
        ),
        "resolved_convention_available": jnp.array(
            [
                [False, False],
                [False, False],
                [True, True],
            ]
        ),
        "resolved_explicit_violation_available": jnp.array(
            [
                [True, True],
                [False, False],
                [True, True],
            ]
        ),
        "resolved_main_clue_available": jnp.array(
            [
                [False, False],
                [False, False],
                [True, True],
            ]
        ),
        "resolved_known_trash_available": jnp.array(
            [
                [False, False],
                [False, False],
                [False, False],
            ]
        ),
    }
    pre_transition_done = jnp.array(
        [
            [False, False],
            [False, False],
            [True, True],
        ]
    )

    metrics = compute_decision_constraint_metrics(
        info,
        pre_transition_done,
        adaptive_lambda=jnp.array(0.25),
        objective="balanced_max",
        alpha_global=0.5,
        alpha_cond=0.25,
    )

    assert metrics["constraint_T"] == 2.0
    assert metrics["constraint_O"] == 1.0
    assert metrics["constraint_V"] == 1.0
    assert metrics["constraint_global_rate"] == pytest.approx(1.0)
    assert metrics["constraint_conditional_rate"] == pytest.approx(4.0)
    assert metrics["constraint_balanced_max"] == pytest.approx(4.0)
    assert metrics["constraint_selected_objective"] == pytest.approx(4.0)
    assert metrics["constraint_objective_error"] == pytest.approx(3.0)
    assert metrics["adaptive_lambda"] == pytest.approx(0.25)
    assert metrics["constraint_explicit_violation_count"] == 1.0


def test_decision_constraint_metrics_select_configured_objective() -> None:
    info = {
        "is_acting_player": jnp.array([[True, False]]),
        "raw_explicit_violation_cost": jnp.array([[1.0, 1.0]]),
        "resolved_opportunity": jnp.array([[True, True]]),
    }
    metrics = compute_decision_constraint_metrics(
        info,
        jnp.array([[False, False]]),
        objective="global_rate",
        alpha_global=0.25,
        alpha_cond=0.25,
    )

    assert metrics["constraint_global_rate"] == pytest.approx(4.0)
    assert metrics["constraint_conditional_rate"] == pytest.approx(4.0)
    assert metrics["constraint_selected_objective"] == pytest.approx(4.0)
