"""Publish the existing convention, policy, and controller metrics."""

import jax
import jax.numpy as jnp
import numpy as np
import wandb


def log_convention_metrics(info_dict_TB, process_id, conventions):
    """Publish per-convention and aggregate adherence rates.

    Args:
        info_dict_TB: Time- and actor-indexed convention diagnostics.
        process_id: Process/model identifier used in metric keys and plot titles.
        conventions: Convention names in the verifier-axis order.
    """

    # Select each verifier’s metric slice before logging the aggregate convention view.
    def _log_convention_metrics(info_dict_TB, convention):
        """Publish adherence rates for one named convention.

        Args:
            info_dict_TB: Time- and actor-indexed convention diagnostics.
            convention: Name assigned to this convention’s metrics.
        """

        # Compute followed, violated, and missed-opportunity rates before logging their names.
        applies = info_dict_TB["convention_applies"].astype(jnp.bool_)
        action_taken = info_dict_TB["convention_action_taken"].astype(jnp.bool_)
        followed_rate = info_dict_TB["convention_played"].astype(jnp.float32).mean()
        violated_rate = info_dict_TB["convention_broken"].astype(jnp.float32).mean()
        not_followed_rate = (
            jnp.logical_and(
                applies,
                jnp.logical_not(action_taken),
            )
            .astype(jnp.float32)
            .mean()
        )
        wandb.log(
            {
                f"conventions/{convention}/{process_id}/followed_rate": followed_rate,
                f"conventions/{convention}/{process_id}/violated_rate": violated_rate,
                f"conventions/{convention}/{process_id}/not_followed_rate": not_followed_rate,
            }
        )

    # J = NUM_VERIFIERS
    all_info_TBJ = info_dict_TB["all_info"]
    for i, convention in enumerate(conventions):
        _all_info_TB = jax.tree_util.tree_map(
            lambda x: x.take(i, axis=-1), all_info_TBJ
        )  # take the i-th verifier's info
        _log_convention_metrics(_all_info_TB, convention)

    _log_convention_metrics(info_dict_TB, "All")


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


def log_global_metrics(metric, update_steps, env_reward, conv_reward, process_id):
    """Publish the existing policy, episode, reward, and controller summary.

    Args:
        metric: Numerical metrics emitted by the completed training update.
        update_steps: Completed update count used as the logging step.
        env_reward: Environment reward statistic for the completed rollout.
        conv_reward: Convention reward statistic for the completed rollout.
        process_id: Process/model identifier used in metric keys and plot titles.
    """

    # Prefix loss keys before merging episode, convention, and controller measurements.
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
    resolved_convention_metric_keys = {
        "constraint_followed_rate": "followed_rate",
        "constraint_explicit_violation_rate": "violated_rate",
        "constraint_not_followed_rate": "not_followed_rate",
    }
    resolved_convention_metric = {
        f"{process_id}/conventions/{target_key}": metric[source_key]
        for source_key, target_key in resolved_convention_metric_keys.items()
        if source_key in metric
    }
    constraint_metric = _constraint_metrics(metric, process_id)
    dict_to_log = {
        f"UpdateStep": update_steps,
        f"{process_id}/Env Reward": env_reward,
        f"{process_id}/Convention Reward": conv_reward,
        **episode_metric,
        **metric["loss"],
        **resolved_convention_metric,
        **constraint_metric,
    }
    wandb.log(dict_to_log)
