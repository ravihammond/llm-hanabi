"""Measure a completed block of training without carrying the learner into evaluation."""

import time

import jax

from rl.metrics.reporting import publish, system_metrics


def project_devices(config, updates):
    """Gather just the trained network for deployment or export.

    Args:
        config: Resolved training settings.
        updates: Pmapped learner states and update counters.

    Returns:
        One parameter tree per independent policy, in device order.
    """
    # Optimizer moments, game state and trackers can stay on the original devices.
    runner, _ = updates
    network = runner.belief if config["TRAIN_BELIEF_MODEL"] else runner.actor
    params = jax.device_put(network.params, jax.devices()[0])
    return [
        jax.tree.map(lambda value: value[index], params)
        for index in range(config["NUM_GPUS"])
    ]


def log_policy_scores(evaluate, parameters, timings):
    """Collect deployment scores and the time spent measuring them.

    Args:
        evaluate: Bound evaluator, or None for a training-only period.
        parameters: Current deployment weights.
        timings: Selected system metrics.

    Returns:
        Selected evaluation values and the elapsed evaluation time, if timed.
    """
    # A reporting boundary does not itself require a single evaluation game.
    if evaluate is None:
        return {}, None
    measure_time = "evaluation_seconds" in timings or "remaining_hours" in timings
    started = time.monotonic() if measure_time else None
    scores = evaluate(parameters)
    return scores, time.monotonic() - started if measure_time else None


def log_eval_policy_metrics(context, state, completed, evaluate, parameters):
    """Publish a single report across all policies for a completed period.

    Args:
        context: Selected training measurements and experiment dimensions.
        state: Pending statistics, including those restored from a checkpoint.
        completed: Total completed updates per policy.
        evaluate: Compiled evaluator shared across all reporting periods.
        parameters: Parameters available for evaluation or export.
    """
    # The final block can be shorter than the configured interval.
    config = context.config
    interval = config["NUM_UPDATES_PER_INNER_LOOP"]
    steps = config["NUM_STEPS"] * config["NUM_ENVS"]
    timings = config["METRICS"].get("system", ())
    scores, duration = log_policy_scores(evaluate, parameters, timings)
    system = system_metrics(
        timings,
        updates=(completed - 1) % interval + 1,
        remaining=config["NUM_UPDATES"] - completed,
        steps_per_update=steps,
        training_seconds=state["training_seconds"],
        evaluation_seconds=duration,
    )
    train = context.metrics.report(state["totals"])
    publish(
        {"train": train, "eval": scores, "system": system},
        completed,
        steps_per_update=steps,
    )
