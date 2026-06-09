from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from conventions.resolved import ResolvedConventionClassifier


ADAPTIVE_CONSTRAINT_MODE = "adaptive_constraint"
REWARD_SHAPING_MODES = ("r_mix", ADAPTIVE_CONSTRAINT_MODE, "none")


def build_resolved_classifier_for_config(config: Any) -> ResolvedConventionClassifier | None:
    """Build the resolved classifier only when adaptive constraints are enabled."""

    if reward_shaping_mode(config) != ADAPTIVE_CONSTRAINT_MODE:
        return None
    validate_adaptive_constraint_config(config)
    return ResolvedConventionClassifier(conventions=tuple(config.get("CONVENTIONS", ())))


def reward_shaping_mode(config: Any) -> str:
    """Return the configured reward shaping mode with the legacy default."""

    mode = config.get("REWARD_SHAPING_MODE", "r_mix")
    if mode not in REWARD_SHAPING_MODES:
        raise ValueError(f"Invalid REWARD_SHAPING_MODE: {mode}")
    return mode


def validate_adaptive_constraint_config(config: Any) -> None:
    """Validate adaptive constraint shaping before the JAX training loop is built."""

    if reward_shaping_mode(config) != ADAPTIVE_CONSTRAINT_MODE:
        return

    env_kwargs = config.get("ENV_KWARGS", {})
    if env_kwargs.get("num_agents") != 2:
        raise ValueError("adaptive_constraint reward shaping is scoped to 2-player Hanabi")

    conventions = tuple(config.get("CONVENTIONS", ()))
    if "prompt" in conventions:
        raise ValueError("prompt conventions are out of scope for adaptive_constraint v1")

    r_mix = config.get("R_MIX", False)
    if _has_nonzero_r_mix(r_mix):
        raise ValueError("adaptive_constraint reward shaping cannot be combined with nonzero R_MIX")

    if not _all_disabled(config.get("CONV_PI_INJECTION", False)):
        raise ValueError("adaptive_constraint requires CONV_PI_INJECTION to be disabled")
    if not _all_disabled(config.get("CONV_ACTION_LOSS_MASKS", False)):
        raise ValueError("adaptive_constraint requires CONV_ACTION_LOSS_MASKS to be disabled")
    if float(config.get("CONV_ACTION_MASKING_COEF", 0.0)) != 0.0:
        raise ValueError("adaptive_constraint requires CONV_ACTION_MASKING_COEF to be 0")

    initial_lambda = float(config.get("INITIAL_LAMBDA", 0.0))
    max_lambda = float(config.get("MAX_LAMBDA", 100.0))
    if initial_lambda < 0.0 or initial_lambda > max_lambda:
        raise ValueError("INITIAL_LAMBDA must be in [0, MAX_LAMBDA]")


def fixed_adaptive_lambda(config: Any) -> float:
    """Return the fixed lambda used by the first adaptive constraint slice."""

    return float(config.get("INITIAL_LAMBDA", 0.0))


def _has_nonzero_r_mix(r_mix: Any) -> bool:
    if r_mix in (False, None):
        return False
    if isinstance(r_mix, Sequence) and len(r_mix) == 0:
        return False
    for triplet in r_mix:
        if triplet is False:
            continue
        if any(float(value) != 0.0 for value in triplet):
            return True
    return False


def _all_disabled(value: Any) -> bool:
    if value in (False, None, "None", "none", ""):
        return True
    if isinstance(value, Sequence) and not isinstance(value, str):
        return all(_all_disabled(item) for item in value)
    return False
