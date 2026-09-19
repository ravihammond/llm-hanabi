"""HSM-free host evaluation helpers for OBL training."""

from __future__ import annotations

import copy
import time
from typing import Any, NamedTuple

import jax
import wandb

from rl.training.training_types import TrainingContext
from rl.evaluation.belief_evaluation import evaluate_belief_models
from rl.evaluation.evaluation_plots import generate_action_plots, plot_xp_matrix
from rl.evaluation.cross_play import get_cross_play_scores


class DeviceProjection(NamedTuple):
    """Host-projected network states used for evaluation and checkpoints."""

    train_states: Any
    actor_params: list[Any]
    belief_states: Any
    update_steps: Any


def project_devices(context: TrainingContext, update_states: Any) -> DeviceProjection:
    """Move pmapped state to one device and expose per-seed parameters.

    Args:
        context: Static training dependencies and normalized configuration.
        update_states: Pmapped runner states and completed update counters.

    Returns:
        Device projection exposing training states, actor parameters, and retained
        update fields.
    """

    # Place the state on the selected device before selecting each policy’s parameters.

    state = jax.tree.map(
        lambda value: jax.device_put(value, jax.devices()[0]), update_states
    )
    train_states = state[0][0]
    actor_params = [
        jax.tree.map(lambda value: value[index], train_states).params
        for index in range(context.config["NUM_GPUS"])
    ]
    return DeviceProjection(train_states, actor_params, state[0][1], state[1][0])


def _record_action_diagnostics(
    context: TrainingContext,
    name: str,
    scores: Any,
    xp_scores: Any,
    knowledge: Any,
    action_matrices: Any,
    document: dict[str, Any],
) -> None:
    """Record all-convention score, knowledge, action, and XP diagnostics.

    Args:
        context: Static training dependencies and normalized configuration.
        name: Display label for this evaluation coordinate.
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
            "Avg XP": xp_scores.mean(),
        }
    )
    labels = ("Neither", "OnlyColor", "OnlyRank", "Both")
    for label_index, label in enumerate(labels):
        for process_id in range(context.config["NUM_GPUS"]):
            document[f"{process_id}_eval/{label}"] = knowledge[label_index][process_id]
    for process_id in range(context.config["NUM_GPUS"]):
        figure = generate_action_plots(action_matrices[process_id], process_id)
        wandb.log({f"{process_id}_eval/ActionMatrix/SP_{process_id}": figure})
    wandb.log({f"{name}/XP_Matrix": plot_xp_matrix(scores, xp_scores)})


def _record_policy_evaluation(
    context: TrainingContext,
    rng: jax.Array,
    convention_index: int,
    name: str,
    projection: DeviceProjection,
    document: dict[str, Any],
) -> None:
    """Evaluate one convention coordinate and add its host metrics.

    Args:
        context: Static training dependencies and normalized configuration.
        rng: Random key owned by this operation.
        convention_index: Selected legacy convention coordinate, or -1 for all actions.
        name: Display label for this evaluation coordinate.
        projection: Network states and per-device parameters prepared for host use.
        document: Host metric mapping extended by this evaluation.
    """

    # Run the existing cross-play evaluator before recording coordinate-specific results.

    started = time.time()
    results = get_cross_play_scores(
        rng,
        projection.actor_params,
        convention_index,
        context.config,
    )
    scores, xp_scores, knowledge, _, actions, _, conventions, _, _ = results
    print(f"{name} Time for XP:", time.time() - started)
    if convention_index == -1:
        _record_action_diagnostics(
            context, name, scores, xp_scores, list(knowledge), actions, document
        )
        document["UpdateStep"] = projection.update_steps
        return
    for process_id in range(context.config["NUM_GPUS"]):
        prefix = f"{name}/{process_id}_eval"
        document[f"{prefix}/FracConventionApplies"] = conventions[0][process_id]
        document[f"{prefix}/FracConventionPlayed"] = conventions[1][process_id]
        document[f"{prefix}/FracConventionBroken"] = conventions[2][process_id]
        document[f"{prefix}/CumConventionActionTaken"] = conventions[3][process_id]


def log_eval_policy_metrics(
    context: TrainingContext,
    rng: jax.Array,
    projection: DeviceProjection,
    document: dict[str, Any],
) -> jax.Array:
    """Run configured legacy coordinates and the all-action evaluation.

    Args:
        context: Static training dependencies and normalized configuration.
        rng: Random key owned by this operation.
        projection: Network states and per-device parameters prepared for host use.
        document: Host metric mapping extended by this evaluation.

    Returns:
        Random key after the configured policy evaluations.
    """

    # Split each evaluation key in order, finishing with the all-action coordinate.

    if not context.h_group_route:
        for index, name in enumerate(context.config["CONVENTIONS_STR"]):
            rng, evaluation_key = jax.random.split(rng)
            _record_policy_evaluation(
                context, evaluation_key, index, name, projection, document
            )
    rng, evaluation_key = jax.random.split(rng)
    _record_policy_evaluation(context, evaluation_key, -1, "All", projection, document)
    return rng


def log_eval_bm_metrics(
    context: TrainingContext,
    rng: jax.Array,
    projection: DeviceProjection,
) -> jax.Array:
    """Evaluate every configured legacy belief-model convention coordinate.

    Args:
        context: Static training dependencies and normalized configuration.
        rng: Random key owned by this operation.
        projection: Network states and per-device parameters prepared for host use.

    Returns:
        Random key after the configured belief evaluations.
    """

    # Preserve key progression and configuration copies before recording device results.

    for index, name in enumerate(context.config["CONVENTIONS_STR"]):
        rng, _ = jax.random.split(rng)
        started = time.time()
        config = copy.deepcopy(context.config)
        if context.config["ACTOR_CRITIC_FOLDER"] is False:
            config["CONV_PI_INJECTION"] = "IFFI"
        accuracy, played = evaluate_belief_models(
            projection.belief_states,
            projection.train_states.params,
            index,
            config,
        )
        print(f"{name} Time for BM Evaluation:", time.time() - started)
        for process_id in range(context.config["NUM_GPUS"]):
            print(f"{name} Seed {process_id} - BM Accuracy:", accuracy[process_id])
            print(f"{name} Seed {process_id} - Conv Played Mean:", played[process_id])
            wandb.log(
                {
                    f"{name}/{process_id}_eval/BM Accuracy": accuracy[process_id],
                    f"{name}/{process_id}_eval/Conv Played Mean": played[process_id],
                }
            )
    return rng
