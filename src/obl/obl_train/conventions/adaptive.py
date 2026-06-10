from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from conventions.resolved import ResolvedConventionClassifier


ADAPTIVE_CONSTRAINT_MODE = "adaptive_constraint"
REWARD_SHAPING_MODES = ("r_mix", ADAPTIVE_CONSTRAINT_MODE, "none")
CONSTRAINT_CONTROLLERS = ("fixed_lambda", "rcpo", "pi", "pid")
CONSTRAINT_OBJECTIVES = ("global_rate", "conditional_rate", "balanced_max")
DEFAULT_ALPHA_COND = 0.05
DEFAULT_ALPHA_GLOBAL = 0.01
DEFAULT_EPS = 1e-8
DEFAULT_INITIAL_LAMBDA = 0.0
DEFAULT_MAX_LAMBDA = 100.0
DEFAULT_RCPO_LR = 0.01
DEFAULT_PID_KP = 0.05
DEFAULT_PID_KI = 0.005
DEFAULT_PID_KD = 0.0


@dataclass(frozen=True)
class AdaptiveConstraintConfig:
    """Normalized adaptive-constraint controller configuration.

    Attributes:
        mode: Reward shaping mode selected by config.
        controller: Constraint controller method.
        objective: Normalized metric used to drive controller updates.
        alpha_cond: Conditional violation-rate threshold.
        alpha_global: Global violation-rate threshold.
        eps: Numerical stabilizer for metric denominators.
        initial_lambda: Initial or fixed Lagrange multiplier.
        max_lambda: Maximum allowed Lagrange multiplier.
        rcpo_lr: RCPO multiplier learning rate.
        pid_kp: PID proportional gain.
        pid_ki: PID integral gain.
        pid_kd: PID derivative gain.
    """

    mode: str
    controller: str
    objective: str
    alpha_cond: float
    alpha_global: float
    eps: float
    initial_lambda: float
    max_lambda: float
    rcpo_lr: float
    pid_kp: float
    pid_ki: float
    pid_kd: float


def adaptive_constraint_config(config: Any) -> AdaptiveConstraintConfig:
    """Return the canonical adaptive-constraint config with validated enums."""

    mode = reward_shaping_mode(config)
    controller = config.get("CONSTRAINT_CONTROLLER", "fixed_lambda")
    if controller not in CONSTRAINT_CONTROLLERS:
        raise ValueError(f"Invalid CONSTRAINT_CONTROLLER: {controller}")

    objective = constraint_objective(config)
    return AdaptiveConstraintConfig(
        mode=mode,
        controller=controller,
        objective=objective,
        alpha_cond=float(config.get("ALPHA_COND", DEFAULT_ALPHA_COND)),
        alpha_global=float(config.get("ALPHA_GLOBAL", DEFAULT_ALPHA_GLOBAL)),
        eps=float(config.get("CONSTRAINT_EPS", DEFAULT_EPS)),
        initial_lambda=float(config.get("INITIAL_LAMBDA", DEFAULT_INITIAL_LAMBDA)),
        max_lambda=float(config.get("MAX_LAMBDA", DEFAULT_MAX_LAMBDA)),
        rcpo_lr=float(config.get("RCPO_LR", DEFAULT_RCPO_LR)),
        pid_kp=float(config.get("PID_KP", DEFAULT_PID_KP)),
        pid_ki=float(config.get("PID_KI", DEFAULT_PID_KI)),
        pid_kd=float(config.get("PID_KD", DEFAULT_PID_KD)),
    )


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

    adaptive_config = adaptive_constraint_config(config)
    if adaptive_config.mode != ADAPTIVE_CONSTRAINT_MODE:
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
    # Accept the legacy ACTION_LOSS_MASKS spelling only when it is disabled.
    action_loss_masks = config.get("CONV_ACTION_LOSS_MASKS", config.get("ACTION_LOSS_MASKS", False))
    if not _all_disabled(action_loss_masks) or not _all_disabled(config.get("ACTION_LOSS_MASKS", False)):
        raise ValueError("adaptive_constraint requires CONV_ACTION_LOSS_MASKS to be disabled")
    if float(config.get("CONV_ACTION_MASKING_COEF", 0.0)) != 0.0:
        raise ValueError("adaptive_constraint requires CONV_ACTION_MASKING_COEF to be 0")
    if adaptive_config.max_lambda < 0.0:
        raise ValueError("MAX_LAMBDA must be >= 0")
    if adaptive_config.initial_lambda < 0.0 or adaptive_config.initial_lambda > adaptive_config.max_lambda:
        raise ValueError("INITIAL_LAMBDA must be in [0, MAX_LAMBDA]")
    if adaptive_config.alpha_cond <= 0.0:
        raise ValueError("ALPHA_COND must be > 0")
    if adaptive_config.alpha_global <= 0.0:
        raise ValueError("ALPHA_GLOBAL must be > 0")
    if adaptive_config.eps <= 0.0:
        raise ValueError("CONSTRAINT_EPS must be > 0")
    if adaptive_config.rcpo_lr < 0.0:
        raise ValueError("RCPO_LR must be >= 0")
    if adaptive_config.pid_kp < 0.0:
        raise ValueError("PID_KP must be >= 0")
    if adaptive_config.pid_ki < 0.0:
        raise ValueError("PID_KI must be >= 0")
    if adaptive_config.pid_kd < 0.0:
        raise ValueError("PID_KD must be >= 0")


def fixed_adaptive_lambda(config: Any) -> float:
    """Return the fixed lambda used by the first adaptive constraint slice."""

    return adaptive_constraint_config(config).initial_lambda


def constraint_objective(config: Any) -> str:
    """Return the normalized objective used to drive adaptive constraints."""

    objective = config.get("CONSTRAINT_OBJECTIVE", "balanced_max")
    if objective not in CONSTRAINT_OBJECTIVES:
        raise ValueError(f"Invalid CONSTRAINT_OBJECTIVE: {objective}")
    return objective


def compute_decision_constraint_metrics(
    info: dict[str, Any],
    pre_transition_done: jnp.ndarray,
    *,
    adaptive_lambda: jnp.ndarray | float = 0.0,
    objective: str = "balanced_max",
    alpha_global: float = DEFAULT_ALPHA_GLOBAL,
    alpha_cond: float = DEFAULT_ALPHA_COND,
    eps: float = DEFAULT_EPS,
) -> dict[str, jnp.ndarray]:
    """Aggregate resolved constraint diagnostics over real acting decisions.

    Args:
        info: Rollout info pytree with leading time and actor axes.
        pre_transition_done: Done flags captured before each environment step.
        adaptive_lambda: Lambda used by the reward wrapper for this rollout.
        objective: One of ``global_rate``, ``conditional_rate``, or
            ``balanced_max``.
        alpha_global: Allowed raw violation rate over all decisions.
        alpha_cond: Allowed raw violation rate over opportunity decisions.
        eps: Numerical stabilizer for empty denominators.

    Returns:
        Scalar JAX metrics suitable for logging and controller updates.
    """

    if objective not in CONSTRAINT_OBJECTIVES:
        raise ValueError(f"Invalid constraint objective: {objective}")

    decision_mask = info["is_acting_player"].astype(jnp.float32)
    decision_mask = decision_mask * (1.0 - pre_transition_done.astype(jnp.float32))
    opportunity = info["resolved_opportunity"].astype(jnp.float32)
    raw_cost = info["raw_explicit_violation_cost"].astype(jnp.float32)

    total_decisions = decision_mask.sum()
    opportunity_decisions = (decision_mask * opportunity).sum()
    raw_violations = (decision_mask * raw_cost).sum()

    global_rate = raw_violations / (alpha_global * total_decisions + eps)
    conditional_rate = raw_violations / (alpha_cond * opportunity_decisions + eps)
    balanced_max = jnp.maximum(global_rate, conditional_rate)
    selected_objective = _select_objective(objective, global_rate, conditional_rate, balanced_max)
    objective_error = selected_objective - 1.0

    metrics = {
        "constraint_T": total_decisions,
        "constraint_O": opportunity_decisions,
        "constraint_V": raw_violations,
        "constraint_global_rate": global_rate,
        "constraint_conditional_rate": conditional_rate,
        "constraint_balanced_max": balanced_max,
        "constraint_selected_objective": selected_objective,
        "constraint_objective_error": objective_error,
        "adaptive_lambda": jnp.asarray(adaptive_lambda, dtype=jnp.float32),
    }
    metrics.update(_sum_optional_resolver_diagnostics(info, decision_mask))
    return metrics


def _has_nonzero_r_mix(r_mix: Any) -> bool:
    """Return whether any supported legacy reward-mix shape enables rewards."""

    if r_mix is False or r_mix is None:
        return False
    if not isinstance(r_mix, Sequence) or isinstance(r_mix, str):
        return float(r_mix) != 0.0
    if len(r_mix) == 0:
        return False
    if all(not isinstance(item, Sequence) or isinstance(item, str) for item in r_mix):
        return any(float(value) != 0.0 for value in r_mix)
    for triplet in r_mix:
        if triplet is False:
            continue
        if not isinstance(triplet, Sequence) or isinstance(triplet, str):
            if float(triplet) != 0.0:
                return True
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


def _select_objective(
    objective: str,
    global_rate: jnp.ndarray,
    conditional_rate: jnp.ndarray,
    balanced_max: jnp.ndarray,
) -> jnp.ndarray:
    if objective == "global_rate":
        return global_rate
    if objective == "conditional_rate":
        return conditional_rate
    return balanced_max


def _sum_optional_resolver_diagnostics(
    info: dict[str, Any],
    decision_mask: jnp.ndarray,
) -> dict[str, jnp.ndarray]:
    diagnostics = {}
    fields = {
        "resolved_followed": "constraint_followed_count",
        "resolved_not_followed": "constraint_not_followed_count",
        "resolved_explicit_violation": "constraint_explicit_violation_count",
        "resolved_convention_available": "constraint_convention_available_count",
        "resolved_explicit_violation_available": "constraint_explicit_violation_available_count",
        "resolved_main_clue_available": "constraint_main_clue_available_count",
        "resolved_known_trash_available": "constraint_known_trash_available_count",
    }
    for source_key, metric_key in fields.items():
        if source_key in info:
            diagnostics[metric_key] = (decision_mask * info[source_key].astype(jnp.float32)).sum()
    return diagnostics
