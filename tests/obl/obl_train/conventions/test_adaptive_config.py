from __future__ import annotations

import sys
from pathlib import Path

import pytest
import jax.numpy as jnp

CONVENTION_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"
if str(CONVENTION_SRC) not in sys.path:
    sys.path.insert(0, str(CONVENTION_SRC))

from conventions.adaptive import (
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


def test_rejects_prompt_for_adaptive_v1() -> None:
    with pytest.raises(ValueError, match="prompt"):
        build_resolved_classifier_for_config(_adaptive_config(CONVENTIONS=["play", "prompt"]))


def test_rejects_nonzero_legacy_reward_mix() -> None:
    with pytest.raises(ValueError, match="R_MIX"):
        build_resolved_classifier_for_config(_adaptive_config(R_MIX=[(0.0, 0.2, 0.0)]))


def test_rejects_policy_convention_injection() -> None:
    with pytest.raises(ValueError, match="CONV_PI_INJECTION"):
        build_resolved_classifier_for_config(_adaptive_config(CONV_PI_INJECTION=["IF", "None", "None"]))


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
