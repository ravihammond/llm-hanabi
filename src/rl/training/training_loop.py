"""Host-side outer loop, evaluation, and checkpointing for OBL training."""

from __future__ import annotations

import time
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

from rl.game.game_seed import keys_from_game_seed_range
from rl.metrics.selection import policy_evaluation_names
from rl.models.checkpoint_storage import save_model_checkpoint
from rl.training.recovery import run_chunks
from rl.training.training_evaluation import (
    log_eval_policy_metrics,
    project_devices,
)
from rl.training.training_metrics import advance_updates
from rl.training.training_setup import initialize_update_state
from rl.training.training_types import TrainingContext
from rl.training.training_update import train_iteration


def _report_period(context: TrainingContext, state, index, evaluate):
    """Finish one report and any scheduled exports before clearing pending work.

    Args:
        context: Model names and resolved evaluation settings.
        state: Learner state and accumulated measurements.
        index: Zero-based period completed by the optimizer.
        evaluate: Reusable deployment evaluator, if selected.
    """
    # Avoid even gathering model weights for a diagnostics-only period.
    config = context.config
    completed = min(
        (index + 1) * config["NUM_UPDATES_PER_INNER_LOOP"], config["NUM_UPDATES"]
    )
    export = config["CHECKPOINTS"] or completed == config["NUM_UPDATES"]
    parameters = project_devices(config, state["updates"]) if export or evaluate else []
    log_eval_policy_metrics(context, state, completed, evaluate, parameters)
    if export:
        for policy, params in enumerate(parameters):
            save_model_checkpoint(params, context.run_name, policy, config)

    # A restart sees the whole period until both reporting and export succeed.
    state["totals"] = context.metrics.empty(config["NUM_GPUS"])
    state["training_seconds"] = 0.0
    state["evaluation_due"] = False


def run_training(
    context: TrainingContext, rng: jax.Array, *, session=None
) -> dict[str, Any]:
    """Initialize and execute the complete pmapped host training loop.

    Args:
        context: Static training dependencies and normalized configuration.
        rng: Random key owned by this operation.
        session: Optional host recovery owner for this run.

    Returns:
        Mapping containing the final update states.
    """

    # Split initialization keys before binding and running the configured update sequence.

    _, init_key = jax.random.split(rng)
    init_keys = jax.random.split(init_key, context.config["NUM_GPUS"])
    initialize = jax.pmap(
        partial(initialize_update_state, context), axis_name="devices"
    )
    # Choose games on the host; compiled initialization receives only dynamic keys.
    game_keys = keys_from_game_seed_range(
        context.config["SEED"], context.config["NUM_ENVS"]
    )
    device_game_keys = jnp.broadcast_to(
        game_keys, (context.config["NUM_GPUS"], context.config["NUM_ENVS"])
    )
    update_states = initialize(
        init_keys,
        context.actor_critic_params,
        context.belief_model_params,
        device_game_keys,
    )
    state = {"updates": update_states, "evaluation_due": False}
    if context.frozen_policy is not None:
        state["frozen"] = context.frozen_policy
    return run_update_chunks(context, state, partial(train_iteration, context), session)


def run_update_chunks(context, state, step, session):
    """Advance policy or HDR training, yielding before expensive evaluation on timeout.

    Args:
        context: Model names and resolved training settings.
        state: Complete learning state, pending measurements and evaluation progress.
        step: Pure learning iteration bound to these static settings.
        session: Optional recovery owner for the current allocation.

    Returns:
        The final training state on every device for this allocation.
    """
    # Share one executable across all chunks, including the short final chunk.
    config = context.config
    outer = config["NUM_OUTER_UPDATES"]
    inner = config["NUM_UPDATES_PER_INNER_LOOP"]
    state["totals"] = context.metrics.empty(config["NUM_GPUS"])
    state["training_seconds"] = 0.0
    if session is not None:
        state = session.restore(state, target=config["NUM_UPDATES"])
    # A debug launch only exercises initialization. No update has happened.
    if config["DEBUG"]:
        return {"update_states": state["updates"]}

    block = partial(advance_updates, step, context.metrics)
    update = jax.pmap(block, axis_name="devices", in_axes=(0, None))
    completed = int(state["updates"][1][0])
    print(f"Starting at update {completed} on {jax.devices()}", flush=True)
    evaluate = None
    pending = state["evaluation_due"] or completed < config["NUM_UPDATES"]
    if pending and policy_evaluation_names(config, config["NUM_GPUS"]):
        from rl.evaluation.cross_play import make_policy_evaluator

        evaluate = make_policy_evaluator(config, config["NUM_GPUS"])
    timed = {"steps_per_second", "remaining_hours"}.intersection(
        config["METRICS"].get("system", ())
    )

    # A warning can arrive after the optimizer but before evaluation. Finish that
    # evaluation exactly once before consuming another rollout key.
    if state["evaluation_due"]:
        index = (completed - 1) // inner
        _report_period(context, state, index, evaluate)
        # A second warning during evaluation leaves no time for another chunk.
        final = index + 1 == outer
        if final or session.stopping:
            session.save(state, final=final)
            return {"update_states": state["updates"]}
    chunks = run_chunks(completed, outer, inner, total_updates=config["NUM_UPDATES"])
    for index, count, end_outer in chunks:
        started = time.monotonic() if timed else None
        state["updates"], totals = update(state["updates"], count)
        jax.block_until_ready(state["updates"])
        state["totals"] = context.metrics.combine(
            state["totals"], jax.device_get(totals)
        )
        if timed:
            state["training_seconds"] += time.monotonic() - started
        if end_outer:
            if session is not None and session.stopping:
                state["evaluation_due"] = True
                session.save(state)
                break
            _report_period(context, state, index, evaluate)
        final = end_outer and index + 1 == outer
        if session is not None and session.save(state, final=final):
            break
    return {"update_states": state["updates"]}
