from __future__ import annotations

import sys
from pathlib import Path

import pytest

CONVENTION_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"
if str(CONVENTION_SRC) not in sys.path:
    sys.path.insert(0, str(CONVENTION_SRC))

from conventions.adaptive import build_resolved_classifier_for_config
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
