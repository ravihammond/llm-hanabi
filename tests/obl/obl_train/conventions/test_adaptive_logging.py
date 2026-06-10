from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp

CONVENTION_SRC = Path(__file__).resolve().parents[4] / "src" / "obl" / "obl_train"
if str(CONVENTION_SRC) not in sys.path:
    sys.path.insert(0, str(CONVENTION_SRC))

from utils import log_global_metrics


def test_global_metrics_logs_rcpo_controller_internals(monkeypatch) -> None:
    logged_payloads = []
    monkeypatch.setattr("utils.wandb.log", logged_payloads.append)

    metric = {
        "returned_episode_returns": jnp.asarray(1.0),
        "loss": {"total_loss": jnp.asarray(0.5)},
        "constraint_selected_objective": jnp.asarray(2.0),
        "constraint_objective_error": jnp.asarray(1.0),
        "adaptive_lambda": jnp.asarray(0.25),
        "controller_method_code": jnp.asarray(1),
        "lambda_before_update": jnp.asarray(0.25),
        "lambda_raw_after_update": jnp.asarray(0.5),
        "lambda_clamped_after_update": jnp.asarray(0.5),
        "rcpo_lr": jnp.asarray(0.25),
    }

    log_global_metrics(
        metric,
        update_steps=jnp.asarray(3),
        env_reward=jnp.asarray(1.5),
        conv_reward=jnp.asarray(0.0),
        process_id=0,
    )

    assert len(logged_payloads) == 1
    payload = logged_payloads[0]
    assert payload["0/controller_method"] == "rcpo"
    assert payload["0/lambda_before_update"] == jnp.asarray(0.25)
    assert payload["0/lambda_raw_after_update"] == jnp.asarray(0.5)
    assert payload["0/lambda_clamped_after_update"] == jnp.asarray(0.5)
    assert payload["0/rcpo_lr"] == jnp.asarray(0.25)


def test_global_metrics_logs_pid_controller_internals(monkeypatch) -> None:
    logged_payloads = []
    monkeypatch.setattr("utils.wandb.log", logged_payloads.append)

    metric = {
        "returned_episode_returns": jnp.asarray(1.0),
        "loss": {"total_loss": jnp.asarray(0.5)},
        "constraint_selected_objective": jnp.asarray(2.0),
        "constraint_objective_error": jnp.asarray(1.0),
        "adaptive_lambda": jnp.asarray(0.5),
        "controller_method_code": jnp.asarray(3),
        "lambda_before_update": jnp.asarray(0.25),
        "lambda_raw_after_update": jnp.asarray(0.5),
        "lambda_clamped_after_update": jnp.asarray(0.5),
        "pid_integral": jnp.asarray(4.0),
        "pid_derivative": jnp.asarray(0.25),
        "has_prev_j": jnp.asarray(True),
        "previous_selected_objective": jnp.asarray(1.75),
    }

    log_global_metrics(
        metric,
        update_steps=jnp.asarray(3),
        env_reward=jnp.asarray(1.5),
        conv_reward=jnp.asarray(0.0),
        process_id=0,
    )

    payload = logged_payloads[0]
    assert payload["0/controller_method"] == "pid"
    assert payload["0/pid_integral"] == jnp.asarray(4.0)
    assert payload["0/pid_derivative"] == jnp.asarray(0.25)
    assert payload["0/has_prev_j"] == jnp.asarray(True)
    assert payload["0/previous_selected_objective"] == jnp.asarray(1.75)
