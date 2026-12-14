"""Report policy performance, raw game scores and optional HSM feedback."""

import numpy as np
import wandb

from rl.training.metric_history import record_metrics

__all__ = ["log_global_metrics", "wandb"]


def _controller_method_name(method_code):
    """Decode the controller name from its existing numeric code.

    Args:
        method_code: Numeric controller method code emitted by training.

    Returns:
        Controller method label corresponding to the numeric code.
    """

    # Index the established controller order without changing the logged labels.
    method_names = ("fixed_lambda", "rcpo", "pi", "pid")
    return method_names[int(np.asarray(method_code))]


def _constraint_metrics(metric, process_id):
    """Select existing constraint, HSM status and controller fields for logging.

    Args:
        metric: Numerical metrics emitted by the completed training update.
        process_id: Process/model identifier used in metric keys and plot titles.

    Returns:
        Constraint, HSM status and controller metric mapping.
    """

    # Keep the original field sets before adding the decoded controller method when present.
    constraint_metric_keys = {
        "constraint_T",
        "constraint_O",
        "constraint_V",
        "constraint_opportunity_rate",
        "constraint_explicit_violation_rate",
        "constraint_followed_rate",
        "constraint_not_followed_rate",
        "constraint_global_rate",
        "constraint_conditional_rate",
        "constraint_balanced_max",
        "constraint_selected_objective",
        "constraint_objective_error",
        # Unfinished evidence is its own summary and never adds a penalty.
        "hsm_follow",
        "hsm_violation",
        "hsm_unresolved",
        "hsm_capacity_overflow",
    }
    controller_metric_keys = {
        "lambda_before_update",
        "lambda_raw_after_update",
        "lambda_clamped_after_update",
        "rcpo_lr",
        "pid_integral",
        "pid_derivative",
        "has_prev_j",
        "previous_selected_objective",
    }
    constraint_metric = {
        f"{process_id}/{key}": value
        for key, value in metric.items()
        if key in constraint_metric_keys
        or key == "adaptive_lambda"
        or key in controller_metric_keys
    }
    if "controller_method_code" in metric:
        constraint_metric[f"{process_id}/controller_method"] = _controller_method_name(
            metric["controller_method_code"]
        )
    return constraint_metric


def log_global_metrics(metric, update_steps, env_reward, process_id):
    """Publish the existing policy, episode, reward, and controller summary.

    Args:
        metric: Numerical metrics emitted by the completed training update.
        update_steps: Completed update count used as the logging step.
        env_reward: Environment reward statistic for the completed rollout.
        process_id: Process/model identifier used in metric keys and plot titles.
    """

    # Prefix loss keys before merging episode and controller measurements.
    metric["loss"] = {
        f"{process_id}/{key}": metric["loss"][key] for key in metric["loss"]
    }
    if "episode_return_mean" in metric:
        episode_metric = {
            f"{process_id}/episode_return_mean": metric["episode_return_mean"],
            f"{process_id}/episodes_completed": metric["episodes_completed"],
        }
    else:
        episode_metric = {
            f"{process_id}/EP Returns": metric["returned_episode_returns"],
        }
    constraint_metric = _constraint_metrics(metric, process_id)
    dict_to_log = {
        "UpdateStep": update_steps,
        f"{process_id}/Env Reward": env_reward,
        **episode_metric,
        **metric["loss"],
        **constraint_metric,
    }
    record_metrics(dict_to_log, device=process_id)
