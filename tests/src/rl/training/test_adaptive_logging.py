"""Check pooled measurements against numerical feedback from the controller."""

import jax.numpy as jnp
import pytest

from rl.metrics.training import TrainingMetrics


def test_controller_reports_pool_decisions_and_keep_the_latest_feedback():
    """Report pooled violations independently of the last controller objective."""
    # The short first rollout must not influence the rate as much as the second.
    metrics = TrainingMetrics(
        frozenset({"violation_rate", "constraint_objective", "constraint_multiplier"}),
        1,
    )
    first = metrics.reduce(
        {},
        {},
        {
            "constraint_T": 10,
            "constraint_V": 1,
            "constraint_selected_objective": 10.0,
            "lambda_clamped_after_update": 0.25,
        },
    )
    second = metrics.reduce(
        {},
        {},
        {
            "constraint_T": 100,
            "constraint_V": 2,
            "constraint_selected_objective": 2.0,
            "lambda_clamped_after_update": 0.5,
        },
    )
    report = metrics.report(metrics.combine(first, second))
    assert report == pytest.approx(
        {
            "violation_rate": 3 / 110,
            "constraint_objective": 2.0,
            "constraint_multiplier": 0.5,
        }
    )


def test_hsm_feedback_counts_acting_rows_without_changing_costs():
    """Keep unresolved evidence visible beside the established violation cost."""
    # In each of four turns only one of two players supplies a verdict.
    info = {
        "hsm_follow": jnp.array([[1, 0], [0, 0], [0, 0], [0, 0]]),
        "hsm_violation": jnp.array([[0, 0], [0, 1], [0, 0], [0, 0]]),
        "hsm_unresolved": jnp.array([[0, 0], [0, 0], [1, 0], [0, 1]]),
        "hsm_capacity_overflow": jnp.zeros((4, 2)),
    }
    metrics = TrainingMetrics(frozenset(info) | {"constraint_objective"}, 1)
    totals = metrics.reduce({}, info, {"constraint_selected_objective": 0.125})
    assert metrics.report(totals) == {
        "hsm_follow": 0.25,
        "hsm_violation": 0.25,
        "hsm_unresolved": 0.5,
        "hsm_capacity_overflow": 0.0,
        "constraint_objective": 0.125,
    }


@pytest.mark.parametrize(
    "method, code, details",
    [
        ("rcpo", 1, {"rcpo_lr": 0.25}),
        (
            "pid",
            3,
            {
                "pid_integral": 4.0,
                "pid_derivative": 0.25,
                "previous_selected_objective": 1.75,
                "has_prev_j": True,
            },
        ),
    ],
)
def test_selected_controller_details_report_the_actual_update(method, code, details):
    """Preserve only the chosen controller's state and method.

    Args:
        method: Name of the configured controller.
        code: Its numeric identifier in the compiled update.
        details: Fields specific to this controller.
    """
    # Expose the multiplier before and after the update without changing it.
    fields = {
        "lambda_before_update": 0.25,
        "lambda_raw_after_update": 0.5,
        "lambda_clamped_after_update": 0.5,
        **details,
    }
    metrics = TrainingMetrics(frozenset(fields) | {"controller_method"}, 1)
    source = dict(fields, controller_method_code=code, adaptive_lambda=0.25)
    report = metrics.report(metrics.reduce({}, {}, source))
    assert report == {"controller_method": method, **fields}
