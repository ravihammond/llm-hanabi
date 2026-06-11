from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

CONVENTION_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"
if str(CONVENTION_SRC) not in sys.path:
    sys.path.insert(0, str(CONVENTION_SRC))

from constraints.adaptive import init_controller_state, update_controller_state


def _adaptive_config(**overrides):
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
