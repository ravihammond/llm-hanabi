from __future__ import annotations

import importlib

import jax
import jax.numpy as jnp
import pytest


from rl.constraints.adaptive import (
    compute_training_cost_advantages,
    init_controller_state,
    normalize_and_combine_actor_advantages,
    update_adaptive_constraints_from_rollout,
    update_controller_state,
)

train = importlib.import_module("rl.training.train")
ippo_hdr = importlib.import_module("rl.training.hdr.ippo_hdr")


def _adaptive_config(**overrides):
    """Build adaptive controller settings with per-scenario overrides.

    Args:
        **overrides: Configuration values replacing the fixture defaults.

    Returns:
        Adaptive controller settings with the requested overrides."""

    # Start with the controller defaults, then apply this scenario’s overrides.
    config = {
        "REWARD_SHAPING_MODE": "adaptive_constraint",
        "CONSTRAINT_CONTROLLER": "rcpo",
        "ENV_KWARGS": {"num_agents": 2},
        "CONVENTIONS": ["play", "gtp", "chop"],
        "R_MIX": [(0.0, 0.0, 0.0)] * 3,
        "CONV_PI_INJECTION": ["None"] * 3,
        "CONV_ACTION_LOSS_MASKS": ["None"] * 3,
        "CONV_ACTION_MASKING_COEF": 0.0,
        "INITIAL_LAMBDA": 0.5,
        "MAX_LAMBDA": 10.0,
        "RCPO_LR": 0.25,
    }
    config.update(overrides)
    return config


def _advance_main_obl_ippo_runner_state(runner_state, selected_objective, config):
    """Advance only the controller within the main trainer carry.

    Args:
        runner_state: Original trainer carry containing the controller state.
        selected_objective: Constraint objective supplied to this controller update.
        config: Adaptive controller settings for the scenario.

    Returns:
        Updated main carry and its controller multiplier."""

    # Unpack the main carry, update its controller, and retain every other field.
    (
        train_state,
        bm_train_state,
        env_state,
        prev_action,
        obs,
        done,
        hidden_state,
        bm_hidden_state,
        controller_state,
        rng,
    ) = runner_state
    controller_state, _ = update_controller_state(
        controller_state,
        {"constraint_selected_objective": selected_objective},
        config,
    )
    return (
        train_state,
        bm_train_state,
        env_state,
        prev_action,
        obs,
        done,
        hidden_state,
        bm_hidden_state,
        controller_state,
        rng,
    ), controller_state.lagrange_multiplier


def _advance_ippo_hdr_runner_state(runner_state, selected_objective, config):
    """Advance only the controller within the HDR trainer carry.

    Args:
        runner_state: Original trainer carry containing the controller state.
        selected_objective: Constraint objective supplied to this controller update.
        config: Adaptive controller settings for the scenario.

    Returns:
        Updated HDR carry and its controller multiplier."""

    # Unpack the HDR carry, update its controller, and retain every other field.
    (
        train_state,
        env_state,
        prev_action,
        obs,
        done,
        hidden_state,
        controller_state,
        rng,
    ) = runner_state
    controller_state, _ = update_controller_state(
        controller_state,
        {"constraint_selected_objective": selected_objective},
        config,
    )
    return (
        train_state,
        env_state,
        prev_action,
        obs,
        done,
        hidden_state,
        controller_state,
        rng,
    ), controller_state.lagrange_multiplier


def test_main_obl_ippo_runner_state_carries_rcpo_controller_state_without_training() -> (
    None
):
    """Check main obl ippo runner state carries rcpo controller state without training."""

    # Scan the fixed objective sequence through the controller carry and inspect its final state.
    config = _adaptive_config()
    initial_runner_state = (
        jnp.asarray(0),
        jnp.asarray(1),
        jnp.asarray(2),
        jnp.asarray(3),
        jnp.asarray(4),
        jnp.asarray(5),
        jnp.asarray(6),
        jnp.asarray(7),
        init_controller_state(config),
        jnp.asarray(8),
    )

    final_runner_state, lambdas = jax.lax.scan(
        lambda state, objective: _advance_main_obl_ippo_runner_state(
            state, objective, config
        ),
        initial_runner_state,
        jnp.asarray([3.0, 1.0, 0.0], dtype=jnp.float32),
    )

    assert lambdas.tolist() == pytest.approx([1.0, 1.0, 0.75])
    assert final_runner_state[8].lagrange_multiplier == pytest.approx(0.75)
    assert final_runner_state[8].previous_selected_objective == pytest.approx(0.0)
    assert bool(final_runner_state[8].has_prev_j)


def test_ippo_hdr_runner_state_carries_rcpo_controller_state_without_training() -> None:
    """Check ippo hdr runner state carries rcpo controller state without training."""

    # Scan the fixed objective sequence through the controller carry and inspect its final state.
    config = _adaptive_config()
    initial_runner_state = (
        jnp.asarray(0),
        jnp.asarray(1),
        jnp.asarray(2),
        jnp.asarray(3),
        jnp.asarray(4),
        jnp.asarray(5),
        init_controller_state(config),
        jnp.asarray(6),
    )

    final_runner_state, lambdas = jax.lax.scan(
        lambda state, objective: _advance_ippo_hdr_runner_state(
            state, objective, config
        ),
        initial_runner_state,
        jnp.asarray([0.0, 2.0, 2.0], dtype=jnp.float32),
    )

    assert lambdas.tolist() == pytest.approx([0.25, 0.5, 0.75])
    assert final_runner_state[6].lagrange_multiplier == pytest.approx(0.75)
    assert final_runner_state[6].previous_selected_objective == pytest.approx(2.0)
    assert bool(final_runner_state[6].has_prev_j)


def test_main_obl_ippo_runner_state_carries_pi_controller_state_without_training() -> (
    None
):
    """Check main obl ippo runner state carries pi controller state without training."""

    # Scan the fixed objective sequence through the controller carry and inspect its final state.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="pi",
        INITIAL_LAMBDA=0.0,
        PID_KP=0.25,
        PID_KI=0.1,
    )
    initial_runner_state = (
        jnp.asarray(0),
        jnp.asarray(1),
        jnp.asarray(2),
        jnp.asarray(3),
        jnp.asarray(4),
        jnp.asarray(5),
        jnp.asarray(6),
        jnp.asarray(7),
        init_controller_state(config),
        jnp.asarray(8),
    )

    final_runner_state, lambdas = jax.lax.scan(
        lambda state, objective: _advance_main_obl_ippo_runner_state(
            state, objective, config
        ),
        initial_runner_state,
        jnp.asarray([3.0, 1.0, 0.0], dtype=jnp.float32),
    )

    assert lambdas.tolist() == pytest.approx([0.7, 0.9, 0.75])
    assert final_runner_state[8].pid_integral == pytest.approx(1.0)
    assert final_runner_state[8].pid_derivative == pytest.approx(0.0)
    assert bool(final_runner_state[8].has_prev_j)


def test_ippo_hdr_runner_state_carries_pid_controller_state_without_training() -> None:
    """Check ippo hdr runner state carries pid controller state without training."""

    # Scan the fixed objective sequence through the controller carry and inspect its final state.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="pid",
        INITIAL_LAMBDA=0.0,
        PID_KP=0.25,
        PID_KI=0.1,
        PID_KD=0.5,
    )
    initial_runner_state = (
        jnp.asarray(0),
        jnp.asarray(1),
        jnp.asarray(2),
        jnp.asarray(3),
        jnp.asarray(4),
        jnp.asarray(5),
        init_controller_state(config),
        jnp.asarray(6),
    )

    final_runner_state, lambdas = jax.lax.scan(
        lambda state, objective: _advance_ippo_hdr_runner_state(
            state, objective, config
        ),
        initial_runner_state,
        jnp.asarray([3.0, 4.0], dtype=jnp.float32),
    )

    assert lambdas.tolist() == pytest.approx([0.7, 2.45])
    assert final_runner_state[6].pid_integral == pytest.approx(5.0)
    assert final_runner_state[6].pid_derivative == pytest.approx(1.0)
    assert final_runner_state[6].previous_selected_objective == pytest.approx(4.0)
    assert bool(final_runner_state[6].has_prev_j)


@pytest.mark.parametrize("training_module", [train, ippo_hdr])
def test_shared_rollout_constraint_update_matches_entry_point_contract(
    training_module,
) -> None:
    """Check shared rollout constraint update matches entry point contract.

    Args:
        training_module: Prepared training entry point whose shared helper is checked."""

    # Reduce the same rollout metrics, then compare each entry point’s helper and controller outputs.
    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="rcpo",
        CONSTRAINT_OBJECTIVE="global_rate",
        ALPHA_GLOBAL=0.5,
    )
    state = init_controller_state(config)
    info = {
        "is_acting_player": jnp.asarray(
            [[1, 1], [1, 0], [0, 1]], dtype=jnp.bool_
        ),
        "resolved_opportunity": jnp.asarray(
            [[1, 1], [0, 1], [1, 1]], dtype=jnp.bool_
        ),
        "raw_explicit_violation_cost": jnp.asarray(
            [[1, 0], [1, 1], [1, 0]], dtype=jnp.float32
        ),
    }
    pre_transition_done = jnp.asarray(
        [[0, 0], [1, 0], [0, 0]], dtype=jnp.bool_
    )

    updated_state, metrics = update_adaptive_constraints_from_rollout(
        state,
        info,
        pre_transition_done,
        config,
    )

    assert (
        training_module.update_adaptive_constraints_from_rollout
        is update_adaptive_constraints_from_rollout
    )
    assert metrics["constraint_T"] == pytest.approx(3.0)
    assert metrics["constraint_O"] == pytest.approx(3.0)
    assert metrics["constraint_V"] == pytest.approx(1.0)
    assert metrics["constraint_selected_objective"] == pytest.approx(2.0 / 3.0)
    assert metrics["lambda_before_update"] == pytest.approx(0.5)
    assert metrics["lambda_clamped_after_update"] == pytest.approx(5.0 / 12.0)
    assert updated_state.lagrange_multiplier == pytest.approx(5.0 / 12.0)
    assert bool(updated_state.has_prev_j)


def test_rcpo_update_consumes_acting_agent_hsm_violation() -> None:
    """The canonical HSM field drives metrics and the RCPO multiplier."""

    # Supply acting-player HSM costs, then check the decision totals and multiplier update.

    config = _adaptive_config(
        CONSTRAINT_CONTROLLER="rcpo",
        CONSTRAINT_OBJECTIVE="global_rate",
        ALPHA_GLOBAL=0.25,
        INITIAL_LAMBDA=0.5,
        RCPO_LR=0.25,
    )
    state = init_controller_state(config)
    info = {
        "is_acting_player": jnp.asarray(
            [[False, True], [True, False]], dtype=jnp.bool_
        ),
        "hsm_violation": jnp.asarray(
            [[0.0, 1.0], [0.0, 0.0]], dtype=jnp.float32
        ),
    }

    updated_state, metrics = update_adaptive_constraints_from_rollout(
        state,
        info,
        jnp.zeros((2, 2), dtype=jnp.bool_),
        config,
    )

    assert metrics["constraint_T"] == pytest.approx(2.0)
    assert metrics["constraint_O"] == pytest.approx(2.0)
    assert metrics["constraint_V"] == pytest.approx(1.0)
    assert metrics["constraint_selected_objective"] == pytest.approx(2.0)
    assert updated_state.lagrange_multiplier == pytest.approx(0.75)


def test_shared_actor_advantage_helper_normalizes_rewards_and_applies_costs() -> None:
    """Check shared actor advantage helper normalizes rewards and applies costs."""

    # Compute actor advantages and compare them with the explicit masked normalization and cost formula.
    reward_advantages = jnp.asarray([[1.0, 3.0], [5.0, 7.0]], dtype=jnp.float32)
    actor_mask = jnp.asarray([[1, 1], [1, 0]], dtype=jnp.float32)
    cost_advantages = jnp.asarray([[0.0, 1.0], [2.0, 4.0]], dtype=jnp.float32)
    config = _adaptive_config(CONSTRAINT_CONTROLLER="rcpo")

    actor_advantages = normalize_and_combine_actor_advantages(
        reward_advantages,
        actor_mask,
        cost_advantages,
        lagrange_multiplier=jnp.asarray(0.5, dtype=jnp.float32),
        config=config,
    )

    masked_mean = (actor_mask * reward_advantages).sum() / actor_mask.sum()
    masked_std = jnp.sqrt(
        (actor_mask * (reward_advantages - masked_mean) ** 2).sum()
        / actor_mask.sum()
    )
    normalized = (reward_advantages - masked_mean) / (masked_std + 1e-10)
    expected = (normalized - 0.5 * cost_advantages) / 1.5
    assert jnp.allclose(actor_advantages, expected)


def test_shared_cost_advantage_helper_keeps_fixed_lambda_on_wrapper_shaping() -> None:
    """Check shared cost advantage helper keeps fixed lambda on wrapper shaping."""

    # Keep fixed-lambda shaping in the wrapper and require zero separate cost advantages.
    reward_advantages = jnp.zeros((3, 2), dtype=jnp.float32)
    info = {
        "raw_explicit_violation_cost": jnp.asarray(
            [[1, 0], [0, 1], [1, 1]], dtype=jnp.float32
        )
    }
    pre_transition_done = jnp.asarray(
        [[0, 0], [0, 1], [0, 0]], dtype=jnp.bool_
    )

    cost_advantages = compute_training_cost_advantages(
        info,
        pre_transition_done,
        reward_advantages,
        _adaptive_config(CONSTRAINT_CONTROLLER="fixed_lambda"),
        gamma=0.9,
        gae_lambda=0.5,
    )

    assert jnp.allclose(cost_advantages, reward_advantages)


def test_shared_cost_advantage_helper_uses_raw_costs_for_dynamic_controllers() -> None:
    """Check shared cost advantage helper uses raw costs for dynamic controllers."""

    # Supply raw rollout costs to the dynamic controller and check the exact discounted values.
    reward_advantages = jnp.zeros((3, 2), dtype=jnp.float32)
    info = {
        "raw_explicit_violation_cost": jnp.asarray(
            [[1, 0], [0, 1], [1, 1]], dtype=jnp.float32
        )
    }
    pre_transition_done = jnp.asarray(
        [[0, 0], [0, 1], [0, 0]], dtype=jnp.bool_
    )

    cost_advantages = compute_training_cost_advantages(
        info,
        pre_transition_done,
        reward_advantages,
        _adaptive_config(CONSTRAINT_CONTROLLER="pid"),
        gamma=0.9,
        gae_lambda=0.5,
    )

    assert jnp.allclose(
        cost_advantages,
        jnp.asarray([[1.2025, 0.0], [0.45, 0.0], [1.0, 1.0]]),
    )


def test_shared_cost_advantage_helper_uses_detached_hsm_costs() -> None:
    """The H-Group selected-action field reaches the actor loss unchanged."""

    # Detach the selected HSM costs before checking the unchanged discounted advantages.

    info = {
        "hsm_violation": jax.lax.stop_gradient(
            jnp.asarray(
                [[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
                dtype=jnp.float32,
            )
        )
    }

    cost_advantages = compute_training_cost_advantages(
        info,
        jnp.zeros((3, 2), dtype=jnp.bool_),
        jnp.zeros((3, 2), dtype=jnp.float32),
        _adaptive_config(CONSTRAINT_CONTROLLER="rcpo"),
        gamma=0.5,
        gae_lambda=1.0,
    )

    assert jnp.allclose(
        cost_advantages,
        jnp.asarray([[0.25, 1.0], [0.5, 0.0], [1.0, 0.0]]),
    )


def test_constraint_boundary_rejects_simultaneous_hsm_and_legacy_costs() -> None:
    """A rollout cannot apply the selected violation through two sources."""

    # Provide both cost fields and require the ambiguity error before updating the controller.

    info = {
        "is_acting_player": jnp.asarray([[True, False]]),
        "resolved_opportunity": jnp.asarray([[True, True]]),
        "hsm_violation": jnp.asarray([[1.0, 0.0]]),
        "raw_explicit_violation_cost": jnp.asarray([[1.0, 1.0]]),
    }

    with pytest.raises(ValueError, match="both hsm_violation"):
        update_adaptive_constraints_from_rollout(
            init_controller_state(_adaptive_config()),
            info,
            jnp.zeros((1, 2), dtype=jnp.bool_),
            _adaptive_config(),
        )


def test_constraint_boundary_rejects_legacy_opportunity_for_hsm_costs() -> None:
    """Canonical HSM metrics cannot depend on a legacy opportunity signal."""

    # Pair an HSM cost with a legacy opportunity mask and require the existing rejection.

    info = {
        "is_acting_player": jnp.asarray([[True, False]]),
        "hsm_violation": jnp.asarray([[1.0, 0.0]]),
        "resolved_opportunity": jnp.asarray([[False, True]]),
    }

    with pytest.raises(ValueError, match="resolved_opportunity"):
        update_adaptive_constraints_from_rollout(
            init_controller_state(_adaptive_config()),
            info,
            jnp.zeros((1, 2), dtype=jnp.bool_),
            _adaptive_config(),
        )
