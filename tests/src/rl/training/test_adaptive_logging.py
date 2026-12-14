from __future__ import annotations


import jax.numpy as jnp


from rl.training.training_metrics import log_global_metrics


def test_global_metrics_logs_unresolved_hsm_evidence_without_changing_costs(monkeypatch):
    """Keep unfinished HSM evidence visible beside the established violation cost.

    Args:
        monkeypatch: Fixture replacing only the external logging destination.
    """
    # The completed rollout already separates unresolved evidence from costs.
    # Publishing it must preserve that distinction for the training dashboard.
    payloads = []
    monkeypatch.setattr("rl.training.training_metrics.wandb.log", payloads.append)
    metrics = {
        "returned_episode_returns": jnp.asarray(1.0),
        "loss": {"total_loss": jnp.asarray(0.5)},
        "hsm_follow": jnp.asarray(0.25),
        "hsm_violation": jnp.asarray(0.125),
        "hsm_unresolved": jnp.asarray(0.5),
        "hsm_capacity_overflow": jnp.asarray(0.0),
        "constraint_selected_objective": jnp.asarray(0.125),
    }
    log_global_metrics(metrics, 1, 0.0, 0)

    # These are the original summaries, not a newly inferred violation rate.
    payload = payloads[0]
    assert not any("convention" in key.lower() for key in payload)
    assert payload["0/hsm_follow"] == 0.25
    assert payload["0/hsm_violation"] == 0.125
    assert payload["0/hsm_unresolved"] == 0.5
    assert payload["0/hsm_capacity_overflow"] == 0.0
    assert payload["0/constraint_selected_objective"] == 0.125


def test_global_metrics_logs_rcpo_controller_internals(monkeypatch) -> None:
    """Check global metrics logs rcpo controller internals.

    Args:
        monkeypatch: Pytest fixture that restores patched logging or module objects."""

    # Record the logging payload, submit the fixed metrics, and check the emitted names and values.
    logged_payloads = []
    monkeypatch.setattr("rl.training.training_metrics.wandb.log", logged_payloads.append)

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
    """Check global metrics logs pid controller internals.

    Args:
        monkeypatch: Pytest fixture that restores patched logging or module objects."""

    # Record the logging payload, submit the fixed metrics, and check the emitted names and values.
    logged_payloads = []
    monkeypatch.setattr("rl.training.training_metrics.wandb.log", logged_payloads.append)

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
        process_id=0,
    )

    payload = logged_payloads[0]
    assert payload["0/controller_method"] == "pid"
    assert payload["0/pid_integral"] == jnp.asarray(4.0)
    assert payload["0/pid_derivative"] == jnp.asarray(0.25)
    assert payload["0/has_prev_j"] == jnp.asarray(True)
    assert payload["0/previous_selected_objective"] == jnp.asarray(1.75)


def test_global_metrics_prefers_explicit_episode_return_metrics(monkeypatch) -> None:
    """Check global metrics prefers explicit episode return metrics.

    Args:
        monkeypatch: Pytest fixture that restores patched logging or module objects."""

    # Record the logging payload, submit the fixed metrics, and check the emitted names and values.
    logged_payloads = []
    monkeypatch.setattr("rl.training.training_metrics.wandb.log", logged_payloads.append)

    metric = {
        "returned_episode_returns": jnp.asarray(0.0),
        "episode_return_mean": jnp.asarray(17.0),
        "episodes_completed": jnp.asarray(4.0),
        "loss": {"total_loss": jnp.asarray(0.5)},
    }

    log_global_metrics(
        metric,
        update_steps=jnp.asarray(3),
        env_reward=jnp.asarray(1.5),
        process_id=0,
    )

    payload = logged_payloads[0]
    assert payload["0/episode_return_mean"] == jnp.asarray(17.0)
    assert payload["0/episodes_completed"] == jnp.asarray(4.0)
    assert "0/EP Returns" not in payload
