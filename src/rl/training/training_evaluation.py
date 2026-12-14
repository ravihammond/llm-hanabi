"""HSM-free host evaluation helpers for OBL training."""

from __future__ import annotations

import time
from typing import Any, NamedTuple

import jax
from matplotlib import pyplot as plt

from rl.training.metric_history import record_metrics

from rl.training.training_types import RunOutputs, TrainingContext
from rl.evaluation.evaluation_plots import generate_action_plots, plot_xp_matrix
from rl.evaluation.cross_play import cross_play_rosters, get_cross_play_scores


class DeviceProjection(NamedTuple):
    """Host-projected network states used for evaluation and checkpoints."""

    train_states: Any
    actor_params: list[Any]
    belief_states: Any
    update_steps: Any


def project_devices(context: RunOutputs | TrainingContext, update_states: Any) -> DeviceProjection:
    """Move pmapped state to one device and expose per-seed parameters.

    Args:
        context: Static training dependencies and normalized configuration.
        update_states: Pmapped runner states and completed update counters.

    Returns:
        Device projection exposing training states, actor parameters, and retained
        update fields.
    """

    # Leave games and trackers on their original devices. The host needs only
    # the network being trained and the completed update count.
    runner, steps = update_states
    device = jax.devices()[0]
    if context.config["TRAIN_BELIEF_MODEL"]:
        return DeviceProjection(None, [], jax.device_put(runner[1], device), steps[0])

    train_states = jax.device_put(runner[0], device)
    actor_params = [
        jax.tree.map(lambda value: value[index], train_states.params)
        for index in range(context.config["NUM_GPUS"])
    ]
    return DeviceProjection(train_states, actor_params, None, steps[0])


def _record_action_diagnostics(
    config: Any,
    scores: Any,
    xp_scores: Any,
    knowledge: Any,
    action_matrices: Any,
    document: dict[str, Any],
) -> None:
    """Record self-play score, knowledge, action, and XP diagnostics.

    Args:
        config: Resolved training and evaluation settings.
        scores: Self-play evaluation scores for each device.
        xp_scores: Cross-play evaluation score matrix.
        knowledge: Evaluation card-knowledge metrics grouped by clue information.
        action_matrices: Per-device action-count matrices used for plots.
        document: Host metric mapping extended by this evaluation.
    """

    # Record aggregate scores before per-device knowledge metrics and plots.

    document.update(
        {
            "Avg SP": scores.mean(),
            "Min SP": scores.min(),
            "Max SP": scores.max(),
            "Avg XP": xp_scores.mean() if len(xp_scores) else None,
        }
    )
    labels = ("Neither", "OnlyColor", "OnlyRank", "Both")
    for label_index, label in enumerate(labels):
        for process_id in range(config["NUM_GPUS"]):
            document[f"{process_id}_eval/{label}"] = knowledge[label_index][process_id]
    pairwise = config.get("TRAIN_PAIRWISE_XP", False)
    # The action heatmap encodes only two-player clue targets and hand sizes.
    if not pairwise or config["ENV_KWARGS"]["num_agents"] == 2:
        for process_id in range(config["NUM_GPUS"]):
            figure = generate_action_plots(action_matrices[process_id], process_id)
            record_metrics({f"{process_id}_eval/ActionMatrix/SP_{process_id}": figure})
            plt.close(figure)
    if len(xp_scores):
        figure = plot_xp_matrix(scores, xp_scores)
        if pairwise:
            axis = figure.axes[0]
            axis.set_ylabel("Focal policy (one seat)")
            axis.set_xlabel("Partner policy (all remaining seats)")
            figure.tight_layout()
            # Preserve the individual learning curves as well as the matrix image.
            for model, score in enumerate(scores):
                document[f"SelfPlay/{model}"] = score
            pairs = cross_play_rosters(len(scores), 2, pairwise=True)
            for (focal, partner), score in zip(pairs, xp_scores, strict=True):
                document[f"CrossPlay/{focal}_with_{partner}"] = score
        record_metrics({"All/XP_Matrix": figure})
        plt.close(figure)


def log_policy_scores(config, rng, actor_params, update_steps, document):
    """Evaluate the current policies on raw Hanabi scores once.

    Args:
        config: Normalized training configuration.
        rng: Host key for the next evaluation.
        actor_params: Per-device policy parameters.
        update_steps: Completed optimizer updates.
        document: Host metrics to extend.

    Returns:
        The next host key.
    """
    # Score every pairing together so scores and action plots use the same deals.
    rng, evaluation_key = jax.random.split(rng)
    started = time.time()
    results = get_cross_play_scores(
        evaluation_key,
        actor_params,
        -1,
        config,
        pairwise=config.get("TRAIN_PAIRWISE_XP", False),
    )
    scores, xp_scores, knowledge, _, actions, _, _, _, _ = results
    print("All Time for XP:", time.time() - started)
    _record_action_diagnostics(config, scores, xp_scores, knowledge, actions, document)
    document["UpdateStep"] = update_steps
    return rng


def log_eval_policy_metrics(context, rng, projection, document):
    """Report the current actor scores from the main training loop.

    Args:
        context: Static training dependencies and normalized configuration.
        rng: Host key for this evaluation.
        projection: Current per-device parameters and update counts.
        document: Host metrics to extend.

    Returns:
        The next host key.
    """
    # Use the same evaluation as HDR after extracting the main trainer's parameters.
    return log_policy_scores(
        context.config, rng, projection.actor_params, projection.update_steps, document
    )
