from __future__ import annotations


import jax.numpy as jnp


from rl.training.training_metrics import log_convention_metrics, log_global_metrics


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
    log_global_metrics(metrics, 1, 0.0, 0.0, 0)

    # These are the original summaries, not a newly inferred violation rate.
    payload = payloads[0]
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
        conv_reward=jnp.asarray(0.0),
        process_id=0,
    )

    payload = logged_payloads[0]
    assert payload["0/controller_method"] == "pid"
    assert payload["0/pid_integral"] == jnp.asarray(4.0)
    assert payload["0/pid_derivative"] == jnp.asarray(0.25)
    assert payload["0/has_prev_j"] == jnp.asarray(True)
    assert payload["0/previous_selected_objective"] == jnp.asarray(1.75)


def test_global_metrics_logs_clear_resolved_convention_rates(monkeypatch) -> None:
    """Check global metrics logs clear resolved convention rates.

    Args:
        monkeypatch: Pytest fixture that restores patched logging or module objects."""

    # Record the logging payload, submit the fixed metrics, and check the emitted names and values.
    logged_payloads = []
    monkeypatch.setattr("rl.training.training_metrics.wandb.log", logged_payloads.append)

    metric = {
        "returned_episode_returns": jnp.asarray(1.0),
        "loss": {"total_loss": jnp.asarray(0.5)},
        "constraint_followed_rate": jnp.asarray(0.25),
        "constraint_explicit_violation_rate": jnp.asarray(0.5),
        "constraint_not_followed_rate": jnp.asarray(0.125),
        "constraint_selected_objective": jnp.asarray(2.0),
        "constraint_main_clue_available_count": jnp.asarray(7.0),
    }

    log_global_metrics(
        metric,
        update_steps=jnp.asarray(3),
        env_reward=jnp.asarray(1.5),
        conv_reward=jnp.asarray(0.0),
        process_id=0,
    )

    payload = logged_payloads[0]
    assert payload["0/conventions/followed_rate"] == jnp.asarray(0.25)
    assert payload["0/conventions/violated_rate"] == jnp.asarray(0.5)
    assert payload["0/conventions/not_followed_rate"] == jnp.asarray(0.125)
    assert "0/constraint_main_clue_available_count" not in payload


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
        conv_reward=jnp.asarray(0.0),
        process_id=0,
    )

    payload = logged_payloads[0]
    assert payload["0/episode_return_mean"] == jnp.asarray(17.0)
    assert payload["0/episodes_completed"] == jnp.asarray(4.0)
    assert "0/EP Returns" not in payload


def test_convention_metrics_use_names_and_state_rates(monkeypatch) -> None:
    """Check convention metrics use names and state rates.

    Args:
        monkeypatch: Pytest fixture that restores patched logging or module objects."""

    # Record the logging payload, submit the fixed metrics, and check the emitted names and values.
    logged_payloads = []
    monkeypatch.setattr("rl.training.training_metrics.wandb.log", logged_payloads.append)

    info = {
        "convention_applies": jnp.array([[True, False], [True, False]]),
        "convention_played": jnp.array([[True, False], [False, False]]),
        "convention_broken": jnp.array([[False, True], [False, False]]),
        "convention_action_taken": jnp.array([[True, True], [False, False]]),
        "all_info": {
            "convention_applies": jnp.array(
                [
                    [[True, False], [False, True]],
                    [[True, False], [False, True]],
                ]
            ),
            "convention_played": jnp.array(
                [
                    [[True, False], [False, False]],
                    [[False, False], [False, False]],
                ]
            ),
            "convention_broken": jnp.array(
                [
                    [[False, False], [False, True]],
                    [[False, False], [False, False]],
                ]
            ),
            "convention_action_taken": jnp.array(
                [
                    [[True, False], [False, True]],
                    [[False, False], [False, False]],
                ]
            ),
        },
    }

    log_convention_metrics(info, process_id=2, conventions=("Play", "GTP"))

    payload = {key: value for logged in logged_payloads for key, value in logged.items()}
    assert "CONV_0/2_Play Rate" not in payload
    assert payload["conventions/Play/2/followed_rate"] == jnp.asarray(0.25)
    assert payload["conventions/Play/2/violated_rate"] == jnp.asarray(0.0)
    assert payload["conventions/Play/2/not_followed_rate"] == jnp.asarray(0.25)
    assert payload["conventions/GTP/2/followed_rate"] == jnp.asarray(0.0)
    assert payload["conventions/GTP/2/violated_rate"] == jnp.asarray(0.25)
    assert payload["conventions/GTP/2/not_followed_rate"] == jnp.asarray(0.25)
