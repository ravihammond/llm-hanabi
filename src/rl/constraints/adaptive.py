from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from flax import struct

if TYPE_CHECKING:
    from rl.conventions.resolved import ResolvedConventionClassifier

ADAPTIVE_CONSTRAINT_MODE = "adaptive_constraint"
REWARD_SHAPING_MODES = ("r_mix", ADAPTIVE_CONSTRAINT_MODE, "none")
CONSTRAINT_CONTROLLERS = ("fixed_lambda", "rcpo", "pi", "pid")
CONSTRAINT_CONTROLLER_CODES = {
    controller: index for index, controller in enumerate(CONSTRAINT_CONTROLLERS)
}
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


@struct.dataclass
class AdaptiveControllerState:
    """Controller state carried outside model parameters.

    Attributes:
        lagrange_multiplier: Current lambda used by rollout or actor loss.
        previous_selected_objective: Previous normalized controller objective.
        pid_integral: Integral accumulator reserved for PI/PID controllers.
        pid_derivative: Last derivative feedback reserved for PID controllers.
        has_prev_j: Whether ``previous_selected_objective`` is a real rollout
            measurement.
    """

    lagrange_multiplier: jnp.ndarray
    previous_selected_objective: jnp.ndarray
    pid_integral: jnp.ndarray
    pid_derivative: jnp.ndarray
    has_prev_j: jnp.ndarray


def adaptive_constraint_config(config: Any) -> AdaptiveConstraintConfig:
    """Return the canonical adaptive-constraint config with validated enums.

    Args:
        config: Training configuration with controller and reward settings.

    Returns:
        The canonical adaptive-constraint config with validated enums.
    """

    # Validate the mode and controller names before reading their scalar settings.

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


def build_resolved_classifier_for_config(
    config: Any,
) -> ResolvedConventionClassifier | None:
    """Build the resolved classifier only when adaptive constraints are enabled.

    Args:
        config: Training configuration with controller and reward settings.

    Returns:
        Resolved convention classifier, or None when adaptive constraints are disabled.
    """

    # Leave ordinary rewards alone; validate adaptive settings before making providers.

    if reward_shaping_mode(config) != ADAPTIVE_CONSTRAINT_MODE:
        return None
    from rl.conventions.resolved import ResolvedConventionClassifier

    validate_adaptive_constraint_config(config)
    return ResolvedConventionClassifier(
        conventions=tuple(config.get("CONVENTIONS", ()))
    )


def reward_shaping_mode(config: Any) -> str:
    """Return the configured reward shaping mode with shaping disabled by default.

    Args:
        config: Training configuration with controller and reward settings.

    Returns:
        The configured reward shaping mode with shaping disabled by default.
    """

    # Use the training default, then reject modes the training loop cannot interpret.

    mode = config.get("REWARD_SHAPING_MODE", "none")
    if mode not in REWARD_SHAPING_MODES:
        raise ValueError(f"Invalid REWARD_SHAPING_MODE: {mode}")
    return mode


def normalize_reward_mix(
    r_mix: Any, n_verifiers: int
) -> list[tuple[float, float, float]]:
    """Return legacy reward-mix config as one triplet per verifier.

    Args:
        r_mix: Legacy ``R_MIX`` value. Supported shapes are disabled values
            (``False``, ``None``, ``[]``, ``[False]``), one flat triplet, one
            triplet inside a list, or a list of triplets.
        n_verifiers: Number of configured convention verifiers.

    Returns:
        One ``(applies, played, broken)`` coefficient triplet per verifier.
    """

    # Resolve disabled values first, then expand a shared triplet across providers.

    zero_triplets = [(0.0, 0.0, 0.0)] * n_verifiers
    if r_mix is False or r_mix is None:
        return zero_triplets
    if not isinstance(r_mix, Sequence) or isinstance(r_mix, str):
        raise TypeError(f"Unsupported R_MIX shape: {r_mix!r}")
    if len(r_mix) == 0:
        return zero_triplets
    if len(r_mix) == 1 and _is_disabled_reward_mix_entry(r_mix[0]):
        return zero_triplets
    if _is_reward_mix_triplet(r_mix):
        return [_coerce_reward_mix_triplet(r_mix)] * n_verifiers

    normalized = [_coerce_reward_mix_triplet(triplet) for triplet in r_mix]
    if len(normalized) == 1 and n_verifiers > 1:
        return normalized * n_verifiers
    return normalized


def validate_adaptive_constraint_config(config: Any) -> None:
    """Validate adaptive constraint shaping before the JAX training loop is built.

    Args:
        config: Training configuration with controller and reward settings.
    """

    # Check the supported topology and incompatible options before accepting gains.

    adaptive_config = adaptive_constraint_config(config)
    if adaptive_config.mode != ADAPTIVE_CONSTRAINT_MODE:
        return

    env_kwargs = config.get("ENV_KWARGS", {})
    if env_kwargs.get("num_agents") != 2:
        raise ValueError(
            "adaptive_constraint reward shaping is scoped to 2-player Hanabi"
        )

    conventions = tuple(config.get("CONVENTIONS", ()))
    if "prompt" in conventions:
        raise ValueError(
            "prompt conventions are out of scope for adaptive_constraint v1"
        )

    r_mix = config.get("R_MIX", False)
    if _has_nonzero_r_mix(r_mix):
        raise ValueError(
            "adaptive_constraint reward shaping cannot be combined with nonzero R_MIX"
        )

    if not _all_disabled(config.get("CONV_PI_INJECTION", False)):
        raise ValueError(
            "adaptive_constraint requires CONV_PI_INJECTION to be disabled"
        )
    # Accept the legacy ACTION_LOSS_MASKS spelling only when it is disabled.
    action_loss_masks = config.get(
        "CONV_ACTION_LOSS_MASKS", config.get("ACTION_LOSS_MASKS", False)
    )
    if not _all_disabled(action_loss_masks) or not _all_disabled(
        config.get("ACTION_LOSS_MASKS", False)
    ):
        raise ValueError(
            "adaptive_constraint requires CONV_ACTION_LOSS_MASKS to be disabled"
        )
    if float(config.get("CONV_ACTION_MASKING_COEF", 0.0)) != 0.0:
        raise ValueError(
            "adaptive_constraint requires CONV_ACTION_MASKING_COEF to be 0"
        )
    _validate_controller_gains(adaptive_config)


def validate_controller_config(config: Any) -> None:
    """Check the shared controller settings for any supported Hanabi topology.

    Args:
        config: Resolved HSM training configuration.
    """
    # The legacy classifier has a two-player restriction specific to that evaluator.
    _validate_controller_gains(adaptive_constraint_config(config))


def _validate_controller_gains(adaptive_config: AdaptiveConstraintConfig) -> None:
    """Validate multiplier bounds, rate targets, and controller gains.

    Args:
        adaptive_config: Normalized adaptive-controller configuration.
    """
    # Check bounds and denominators before accepting the feedback gains.
    if adaptive_config.max_lambda < 0.0:
        raise ValueError("MAX_LAMBDA must be >= 0")
    if (
        adaptive_config.initial_lambda < 0.0
        or adaptive_config.initial_lambda > adaptive_config.max_lambda
    ):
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
    """Return the fixed lambda used by the first adaptive constraint slice.

    Args:
        config: Training configuration with controller and reward settings.

    Returns:
        The fixed lambda used by the first adaptive constraint slice.
    """

    # Use the same normalized initial multiplier as the controller state.

    return adaptive_constraint_config(config).initial_lambda


def init_controller_state(config: Any) -> AdaptiveControllerState:
    """Initialize adaptive controller state outside Flax model parameters.

    Args:
        config: Training configuration containing adaptive-constraint keys.

    Returns:
        Initial controller state pytree carried through the runner state.
    """

    # Start the multiplier from configuration and mark feedback history as empty.

    adaptive_config = adaptive_constraint_config(config)
    return AdaptiveControllerState(
        lagrange_multiplier=jnp.asarray(
            adaptive_config.initial_lambda, dtype=jnp.float32
        ),
        previous_selected_objective=jnp.asarray(0.0, dtype=jnp.float32),
        pid_integral=jnp.asarray(0.0, dtype=jnp.float32),
        pid_derivative=jnp.asarray(0.0, dtype=jnp.float32),
        has_prev_j=jnp.asarray(False, dtype=jnp.bool_),
    )


def controller_rollout_lambda(
    controller_state: AdaptiveControllerState,
    config: Any,
) -> jnp.ndarray:
    """Return the lambda argument used for environment rollout collection.

    Fixed-lambda mode preserves the existing wrapper-shaped reward path. Future
    PPO-Lagrangian controllers should collect raw rewards and raw costs, so the
    wrapper receives zero and the actor loss uses ``controller_state`` instead.

    Args:
        controller_state: Current controller state from the runner state.
        config: Training configuration containing adaptive-constraint keys.

    Returns:
        Scalar lambda to pass into the convention reward wrapper.
    """

    # Only fixed shaping applies the multiplier during environment collection.

    adaptive_config = adaptive_constraint_config(config)
    if adaptive_config.mode != ADAPTIVE_CONSTRAINT_MODE:
        return jnp.asarray(0.0, dtype=jnp.float32)
    if adaptive_config.controller == "fixed_lambda":
        return controller_state.lagrange_multiplier
    return jnp.asarray(0.0, dtype=jnp.float32)


def ppo_lagrangian_advantages_enabled(config: Any) -> bool:
    """Return whether actor loss should use reward and cost advantages.

    Fixed-lambda mode keeps the existing wrapper-shaped reward behavior exactly.
    Adaptive controllers use raw wrapper diagnostics plus the PPO-Lagrangian
    actor advantage so the same cost is not applied twice.

    Args:
        config: Training configuration containing adaptive-constraint keys.

    Returns:
        Whether actor advantages should use the reward/cost Lagrangian form.
    """

    # Dynamic controllers apply costs in the actor objective instead of the wrapper.

    adaptive_config = adaptive_constraint_config(config)
    return (
        adaptive_config.mode == ADAPTIVE_CONSTRAINT_MODE
        and adaptive_config.controller != "fixed_lambda"
    )


def combine_reward_cost_advantages(
    reward_advantages: jnp.ndarray,
    cost_advantages: jnp.ndarray,
    lagrange_multiplier: jnp.ndarray | float,
    config: Any,
) -> jnp.ndarray:
    """Return actor advantages for fixed or PPO-Lagrangian mode.

    Args:
        reward_advantages: Reward advantages used by the PPO actor loss.
        cost_advantages: Cost advantages from resolved explicit-violation cost.
        lagrange_multiplier: Current controller lambda.
        config: Training configuration containing adaptive-constraint keys.

    Returns:
        Reward-only advantages for fixed mode, or OmniSafe-style combined
        reward/cost advantages for PPO-Lagrangian controllers.
    """

    # Keep fixed shaping untouched; otherwise subtract and scale the cost penalty.

    if not ppo_lagrangian_advantages_enabled(config):
        return reward_advantages
    lagrange_multiplier = jnp.asarray(lagrange_multiplier, dtype=jnp.float32)
    return (reward_advantages - lagrange_multiplier * cost_advantages) / (
        1.0 + lagrange_multiplier
    )


def normalize_and_combine_actor_advantages(
    reward_advantages: jnp.ndarray,
    actor_mask: jnp.ndarray,
    cost_advantages: jnp.ndarray,
    lagrange_multiplier: jnp.ndarray | float,
    config: Any,
) -> jnp.ndarray:
    """Return normalized actor advantages with optional cost penalties.

    Args:
        reward_advantages: Reward advantages used by the PPO actor loss.
        actor_mask: Mask selecting rows that participate in the actor loss.
        cost_advantages: Cost advantages from resolved explicit-violation cost.
        lagrange_multiplier: Current controller lambda.
        config: Training configuration containing adaptive-constraint keys.

    Returns:
        Reward-only normalized advantages for fixed mode, or normalized
        reward/cost advantages for PPO-Lagrangian controllers.
    """

    # A minibatch may contain only players waiting for a turn. Its masked
    # sums are zero, so use a safe divisor for both moments.
    actor_mask = actor_mask.astype(jnp.float32)
    divisor = jnp.maximum(actor_mask.sum(), 1.0)
    gae_mean = jnp.sum(actor_mask * reward_advantages) / divisor
    gae_std = jnp.sqrt(
        jnp.sum(actor_mask * (reward_advantages - gae_mean) ** 2) / divisor
    )
    normalized_reward_advantages = (reward_advantages - gae_mean) / (gae_std + 1e-10)
    return combine_reward_cost_advantages(
        normalized_reward_advantages,
        cost_advantages,
        lagrange_multiplier,
        config,
    )


def update_controller_state(
    controller_state: AdaptiveControllerState,
    metrics: dict[str, Any],
    config: Any,
) -> tuple[AdaptiveControllerState, dict[str, jnp.ndarray | str]]:
    """Update controller state from rollout metrics.

    Fixed-lambda mode intentionally preserves the wrapper-shaped reward path.
    Dynamic controllers update lambda from the selected normalized objective
    relative to the target value 1, then clamp it to the configured range.

    Args:
        controller_state: Current controller state from the runner state.
        metrics: Decision-level rollout metrics from resolved diagnostics.
        config: Training configuration containing adaptive-constraint keys.

    Returns:
        Updated controller state and controller-shaped log values.
    """

    # Read the rollout objective before choosing the configured feedback rule.
    adaptive_config = adaptive_constraint_config(config)
    lambda_before = controller_state.lagrange_multiplier
    selected_objective = jnp.asarray(
        metrics.get(
            "constraint_selected_objective",
            controller_state.previous_selected_objective,
        ),
        dtype=jnp.float32,
    )
    objective_error = selected_objective - 1.0
    lambda_raw_after = lambda_before
    lambda_clamped_after = lambda_before
    updated_state = controller_state
    if adaptive_config.controller == "rcpo":
        lambda_raw_after = lambda_before + adaptive_config.rcpo_lr * objective_error
        lambda_clamped_after = jnp.clip(
            lambda_raw_after, 0.0, adaptive_config.max_lambda
        )
        updated_state = controller_state.replace(
            lagrange_multiplier=lambda_clamped_after,
            previous_selected_objective=selected_objective,
            has_prev_j=jnp.asarray(True, dtype=jnp.bool_),
        )
    elif adaptive_config.controller in ("pi", "pid"):
        updated_state, lambda_raw_after, lambda_clamped_after = _update_pid_controller(
            controller_state, selected_objective, objective_error, adaptive_config
        )

    # Report both the unclipped proposal and the multiplier carried forward.
    logs = {
        "controller_method": adaptive_config.controller,
        "controller_method_code": jnp.asarray(
            CONSTRAINT_CONTROLLER_CODES[adaptive_config.controller],
            dtype=jnp.int32,
        ),
        "selected_objective": selected_objective,
        "objective_error": objective_error,
        "lambda_before_update": lambda_before,
        "lambda_raw_after_update": lambda_raw_after,
        "lambda_clamped_after_update": lambda_clamped_after,
        "rcpo_lr": jnp.asarray(adaptive_config.rcpo_lr, dtype=jnp.float32),
        "pid_integral": updated_state.pid_integral,
        "pid_derivative": updated_state.pid_derivative,
        "has_prev_j": updated_state.has_prev_j,
        "previous_selected_objective": updated_state.previous_selected_objective,
    }
    return updated_state, logs


def _update_pid_controller(
    controller_state: AdaptiveControllerState,
    selected_objective: jnp.ndarray,
    objective_error: jnp.ndarray,
    adaptive_config: AdaptiveConstraintConfig,
) -> tuple[AdaptiveControllerState, jnp.ndarray, jnp.ndarray]:
    """Apply proportional and integral feedback, with an optional derivative.

    Args:
        controller_state: Feedback history carried from the preceding rollout.
        selected_objective: Current normalized rollout objective.
        objective_error: Difference between the current objective and its target.
        adaptive_config: Validated controller gains and multiplier bounds.

    Returns:
        Updated feedback state, raw multiplier, and bounded multiplier.
    """
    # Accumulate the error first; a first observation has no derivative history.
    lambda_before = controller_state.lagrange_multiplier
    pid_integral = _updated_pid_integral(
        controller_state.pid_integral,
        objective_error,
        adaptive_config,
    )
    pid_derivative = (
        jnp.where(
            controller_state.has_prev_j,
            selected_objective - controller_state.previous_selected_objective,
            jnp.asarray(0.0, dtype=jnp.float32),
        )
        if adaptive_config.controller == "pid"
        else jnp.asarray(0.0, dtype=jnp.float32)
    )
    pid_kd = adaptive_config.pid_kd if adaptive_config.controller == "pid" else 0.0
    lambda_raw_after = (
        lambda_before
        + adaptive_config.pid_kp * objective_error
        + adaptive_config.pid_ki * pid_integral
        + pid_kd * pid_derivative
    )

    # Clamp the multiplier while retaining the feedback history for next time.
    lambda_clamped_after = jnp.clip(lambda_raw_after, 0.0, adaptive_config.max_lambda)
    updated_state = controller_state.replace(
        lagrange_multiplier=lambda_clamped_after,
        previous_selected_objective=selected_objective,
        pid_integral=pid_integral,
        pid_derivative=pid_derivative,
        has_prev_j=jnp.asarray(True, dtype=jnp.bool_),
    )
    return updated_state, lambda_raw_after, lambda_clamped_after


def constraint_objective(config: Any) -> str:
    """Return the normalized objective used to drive adaptive constraints.

    Args:
        config: Training configuration with controller and reward settings.

    Returns:
        The normalized objective used to drive adaptive constraints.
    """

    # Validate the selected rate before using it to drive controller feedback.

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

    # Count active acting decisions, then normalize their violations and opportunities.

    if objective not in CONSTRAINT_OBJECTIVES:
        raise ValueError(f"Invalid constraint objective: {objective}")

    decision_mask = info["is_acting_player"].astype(jnp.float32)
    decision_mask = decision_mask * (1.0 - pre_transition_done.astype(jnp.float32))
    raw_cost = _constraint_cost(info)
    opportunity = _constraint_opportunity(info, raw_cost)

    total_decisions = decision_mask.sum()
    opportunity_decisions = (decision_mask * opportunity).sum()
    raw_violations = (decision_mask * raw_cost).sum()

    opportunity_rate = opportunity_decisions / (total_decisions + eps)
    explicit_violation_rate = raw_violations / (total_decisions + eps)
    global_rate = raw_violations / (alpha_global * total_decisions + eps)
    conditional_rate = raw_violations / (alpha_cond * opportunity_decisions + eps)
    balanced_max = jnp.maximum(global_rate, conditional_rate)
    selected_objective = _select_objective(
        objective, global_rate, conditional_rate, balanced_max
    )
    objective_error = selected_objective - 1.0

    metrics = {
        "constraint_T": total_decisions,
        "constraint_O": opportunity_decisions,
        "constraint_V": raw_violations,
        "constraint_opportunity_rate": opportunity_rate,
        "constraint_explicit_violation_rate": explicit_violation_rate,
        "constraint_global_rate": global_rate,
        "constraint_conditional_rate": conditional_rate,
        "constraint_balanced_max": balanced_max,
        "constraint_selected_objective": selected_objective,
        "constraint_objective_error": objective_error,
        "adaptive_lambda": jnp.asarray(adaptive_lambda, dtype=jnp.float32),
    }
    metrics.update(
        _sum_optional_resolver_diagnostics(info, decision_mask, total_decisions, eps)
    )
    return metrics


def compute_cost_returns_and_advantages(
    raw_explicit_violation_cost: jnp.ndarray,
    pre_transition_done: jnp.ndarray,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute no-cost-critic cost returns and advantages.

    This helper accepts the existing trajectory shape ``[T, B]`` and masks
    rows whose transition was already done before the step. Canonical HSM
    costs are nonzero only for the acting agent; legacy resolved costs may be
    duplicated across cooperative player rows. Until a cost critic is added,
    the cost advantage is the masked discounted cost return.

    Args:
        raw_explicit_violation_cost: Raw binary constraint cost with shape
            ``[T, B]``.
        pre_transition_done: Done flags captured before each transition, with
            shape ``[T, B]``.
        gamma: Discount factor.
        gae_lambda: GAE-style trace parameter for discounted cost returns.

    Returns:
        A pair of cost returns and cost advantages, both shaped ``[T, B]``.
    """

    # Mask finished rows before accumulating costs backward through the trajectory.

    raw_cost = raw_explicit_violation_cost.astype(jnp.float32)
    active = 1.0 - pre_transition_done.astype(jnp.float32)
    masked_cost = raw_cost * active

    def _scan_cost_return(
        next_return: jnp.ndarray,
        cost_and_active: tuple[jnp.ndarray, jnp.ndarray],
    ):
        """Accumulate the masked discounted cost return in reverse.

        Args:
            next_return: Discounted cost return from the next time step.
            cost_and_active: Current raw cost and pre-transition activity mask.

        Returns:
            Updated discounted cost return as both scan carry and output.
        """

        # Add this step’s cost before discounting the remaining active return.
        cost_t, active_t = cost_and_active
        cost_return = cost_t + gamma * gae_lambda * active_t * next_return
        return cost_return, cost_return

    _, cost_returns = jax.lax.scan(
        _scan_cost_return,
        jnp.zeros_like(masked_cost[-1]),
        (masked_cost, active),
        reverse=True,
        unroll=16,
    )
    return cost_returns, cost_returns


def update_adaptive_constraints_from_rollout(
    controller_state: AdaptiveControllerState,
    info: dict[str, Any],
    pre_transition_done: jnp.ndarray,
    config: Any,
) -> tuple[AdaptiveControllerState, dict[str, jnp.ndarray]]:
    """Return updated controller state and log metrics for one rollout.

    Args:
        controller_state: Current adaptive controller state carried by the
            training runner.
        info: Rollout info pytree with resolved constraint diagnostics.
        pre_transition_done: Done flags captured before each transition.
        config: Training configuration containing adaptive-constraint keys.

    Returns:
        Updated controller state plus decision metrics and controller logs.
    """

    # Summarize one rollout, advance its controller, then combine numeric logs.

    adaptive_config = adaptive_constraint_config(config)
    if adaptive_config.mode != ADAPTIVE_CONSTRAINT_MODE:
        return controller_state, {}

    constraint_metrics = compute_decision_constraint_metrics(
        info,
        pre_transition_done,
        adaptive_lambda=controller_state.lagrange_multiplier,
        objective=adaptive_config.objective,
        alpha_global=adaptive_config.alpha_global,
        alpha_cond=adaptive_config.alpha_cond,
        eps=adaptive_config.eps,
    )
    updated_controller_state, controller_logs = update_controller_state(
        controller_state,
        constraint_metrics,
        config,
    )
    constraint_metrics.update(
        {
            key: value
            for key, value in controller_logs.items()
            if key != "controller_method"
        }
    )
    return updated_controller_state, constraint_metrics


def compute_training_cost_advantages(
    info: dict[str, Any],
    pre_transition_done: jnp.ndarray,
    reward_advantages: jnp.ndarray,
    config: Any,
    *,
    gamma: float,
    gae_lambda: float,
) -> jnp.ndarray | None:
    """Return actor-loss cost advantages for the configured constraint mode.

    Args:
        info: Rollout info pytree containing exactly one HSM or legacy raw
            cost field.
        pre_transition_done: Done flags captured before each transition.
        reward_advantages: Reward advantages whose shape defines the fallback
            zero cost-advantage shape.
        config: Training configuration containing adaptive-constraint keys.
        gamma: Discount factor for dynamic-controller cost returns.
        gae_lambda: GAE-style trace parameter for cost returns.

    Returns:
        None for plain training, zero costs for fixed shaping, otherwise
        discounted returns over raw selected-action violation costs.
    """

    # Return zero costs for fixed shaping and discounted raw costs for dynamic feedback.

    if reward_shaping_mode(config) == "none":
        return None
    if not ppo_lagrangian_advantages_enabled(config):
        return jnp.zeros_like(reward_advantages)

    _, cost_advantages = compute_cost_returns_and_advantages(
        _constraint_cost(info),
        pre_transition_done,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    return cost_advantages


def _constraint_cost(info: dict[str, Any]) -> jnp.ndarray:
    """Return the one configured raw cost without combining cost sources.

    Args:
        info: Rollout diagnostics for each time step and actor.

    Returns:
        The one configured raw cost without combining cost sources.
    """

    # Reject mixed sources before selecting either HSM or legacy violation costs.

    has_hsm_cost = "hsm_violation" in info
    has_legacy_cost = "raw_explicit_violation_cost" in info
    if has_hsm_cost and has_legacy_cost:
        raise ValueError(
            "rollout cannot contain both hsm_violation and "
            "raw_explicit_violation_cost"
        )
    if has_hsm_cost:
        return info["hsm_violation"].astype(jnp.float32)
    if has_legacy_cost:
        return info["raw_explicit_violation_cost"].astype(jnp.float32)
    raise KeyError("rollout contains no constraint cost")


def _constraint_opportunity(
    info: dict[str, Any],
    raw_cost: jnp.ndarray,
) -> jnp.ndarray:
    """Return external opportunity data, defaulting HSM to every decision.

    Args:
        info: Rollout diagnostics for each time step and actor.
        raw_cost: Selected-action violation costs defining the output shape.

    Returns:
        External opportunity data, defaulting HSM to every decision.
    """

    # HSM supplies a cost on every decision; legacy costs need their opportunity mask.

    if "hsm_violation" in info:
        if "resolved_opportunity" in info:
            raise ValueError(
                "HSM constraint rollout cannot contain legacy " "resolved_opportunity"
            )
        return jnp.ones_like(raw_cost, dtype=jnp.float32)
    if "resolved_opportunity" in info:
        return info["resolved_opportunity"].astype(jnp.float32)
    raise KeyError("legacy constraint rollout contains no resolved opportunity")


def _has_nonzero_r_mix(r_mix: Any) -> bool:
    """Return whether any supported legacy reward-mix shape enables rewards.

    Args:
        r_mix: Legacy reward-mix value or sequence of coefficients.

    Returns:
        Whether any supported legacy reward-mix shape enables rewards.
    """

    # Handle disabled values before checking scalar, flat, and nested coefficients.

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


def _is_disabled_reward_mix_entry(value: Any) -> bool:
    """Recognize the two disabled reward-mix sentinels.

    Args:
        value: Candidate legacy configuration value.

    Returns:
        Whether the value is False or None.
    """

    # Keep sentinel detection separate from coefficient conversion.
    return value is False or value is None


def _is_reward_mix_triplet(value: Any) -> bool:
    """Recognize a flat sequence of three reward coefficients.

    Args:
        value: Candidate legacy configuration value.

    Returns:
        Whether the value is a flat three-element reward sequence.
    """

    # Require exactly three scalar entries and exclude strings from sequence handling.
    return (
        isinstance(value, Sequence)
        and not isinstance(value, str)
        and len(value) == 3
        and all(
            not isinstance(item, Sequence) or isinstance(item, str) for item in value
        )
    )


def _coerce_reward_mix_triplet(value: Any) -> tuple[float, float, float]:
    """Convert a validated reward triplet to floating point.

    Args:
        value: Candidate legacy configuration value.

    Returns:
        Three floating-point reward coefficients, using zeros for disabled entries.
    """

    # Expand disabled entries to zeros, then validate and convert enabled coefficients.
    if _is_disabled_reward_mix_entry(value):
        return (0.0, 0.0, 0.0)
    if not _is_reward_mix_triplet(value):
        raise TypeError(f"R_MIX entries must be triplets, got {value!r}")
    return tuple(float(item) for item in value)


def _all_disabled(value: Any) -> bool:
    """Check nested configuration entries for disabled values.

    Args:
        value: Candidate legacy configuration value.

    Returns:
        Whether every nested configuration entry is disabled.
    """

    # Accept established disabled spellings and recurse through nested sequences.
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
    """Select the configured normalized violation rate.

    Args:
        objective: Configured choice of normalized constraint rate.
        global_rate: Normalized violation rate over all decisions.
        conditional_rate: Normalized violation rate over opportunity decisions.
        balanced_max: Larger of the global and conditional rates.

    Returns:
        Selected global, conditional, or balanced violation rate.
    """

    # Choose the requested rate, falling back to the already validated balanced maximum.
    if objective == "global_rate":
        return global_rate
    if objective == "conditional_rate":
        return conditional_rate
    return balanced_max


def _updated_pid_integral(
    previous_integral: jnp.ndarray,
    objective_error: jnp.ndarray,
    adaptive_config: AdaptiveConstraintConfig,
) -> jnp.ndarray:
    """Return the capped PI/PID integral accumulator.

    The v1 anti-windup rule bounds the raw integral so that the integral
    contribution cannot exceed the configured lambda range by itself. When the
    integral gain is disabled, the accumulator stays unused at zero.

    Args:
        previous_integral: Integral value stored in controller state.
        objective_error: Selected normalized objective minus the target value.
        adaptive_config: Normalized adaptive controller configuration.

    Returns:
        Updated integral accumulator after zero-gain handling and clipping.
    """

    # Leave a zero-gain integral unused; otherwise cap the accumulated error.

    if adaptive_config.pid_ki == 0.0:
        return jnp.asarray(0.0, dtype=jnp.float32)
    raw_integral = previous_integral + objective_error
    integral_cap = adaptive_config.max_lambda / (
        adaptive_config.pid_ki + adaptive_config.eps
    )
    return jnp.clip(raw_integral, -integral_cap, integral_cap)


def _sum_optional_resolver_diagnostics(
    info: dict[str, Any],
    decision_mask: jnp.ndarray,
    total_decisions: jnp.ndarray,
    eps: float,
) -> dict[str, jnp.ndarray]:
    """Aggregate available resolver flags into counts and rates.

    Args:
        info: Rollout diagnostics for each time step and actor.
        decision_mask: Mask selecting active acting-player decisions.
        total_decisions: Number of active acting-player decisions.
        eps: Stabilizer used in rate denominators.

    Returns:
        Available resolver diagnostic counts and rates.
    """

    # Count only supplied flags and use the same active-decision denominator.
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
            count = (decision_mask * info[source_key].astype(jnp.float32)).sum()
            diagnostics[metric_key] = count
            diagnostics[metric_key.removesuffix("_count") + "_rate"] = count / (
                total_decisions + eps
            )
    return diagnostics
