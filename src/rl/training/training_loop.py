"""Host-side outer loop, evaluation, and checkpointing for OBL training."""

from __future__ import annotations

import time
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from rl.training.recovery import record_metrics, run_chunks

from rl.game.game_seed import keys_from_game_seed_range
from rl.training.training_setup import initialize_update_state
from rl.training.training_evaluation import (
    DeviceProjection,
    log_eval_policy_metrics,
    project_devices,
)
from rl.training.training_types import RunOutputs, TrainingContext
from rl.training.training_update import update_agents
from rl.models.checkpoint_storage import save_model_checkpoint


def _save_checkpoints(
    context: RunOutputs, index: int, projection: DeviceProjection
) -> None:
    """Save policy and/or belief state at configured outer-loop boundaries.

    Args:
        context: Static training dependencies and normalized configuration.
        index: Zero-based outer-update index.
        projection: Network states and per-device parameters prepared for host use.
    """

    # Check the save boundary before projecting and writing each device’s state.

    final = index == context.config["NUM_OUTER_UPDATES"] - 1
    if context.config["CHECKPOINTS"] is False and not final:
        return
    if context.config["TRAIN_POLICY"]:
        print("Save ActorCritic Weights")
        states = [
            jax.tree.map(lambda value: value[item], projection.train_states)
            for item in range(context.config["NUM_GPUS"])
        ]
        for process_id, state in enumerate(states):
            save_model_checkpoint(
                state,
                context.run_name,
                context.wandb_run_name,
                process_id,
                context.config,
            )
    if context.config["TRAIN_BELIEF_MODEL"]:
        print("Save BeliefModel Weights")
        states = [
            jax.tree.map(lambda value: value[item], projection.belief_states)
            for item in range(context.config["NUM_GPUS"])
        ]
        for process_id, state in enumerate(states):
            save_model_checkpoint(
                state,
                context.run_name,
                context.wandb_run_name,
                process_id,
                context.config,
            )


def _finish_outer_update(context, index, rng, update_states, last_call_time):
    """Keep the original evaluation and weight export boundaries across restarts.

    Args:
        context: Model names and resolved evaluation settings.
        index: Zero-based period completed by the optimizer.
        rng: Key for the next scheduled evaluation.
        update_states: Current per-device carry and update counters.
        last_call_time: Time of the preceding evaluation boundary.

    Returns:
        The following evaluation key and the new period start time.
    """
    # Advance the host key exactly once for each scheduled evaluation.
    now = time.time()
    projection = project_devices(context, update_states)
    document: dict[str, Any] = {}
    if context.config["XP_LOGGING"] and not context.config["TRAIN_BELIEF_MODEL"]:
        rng = log_eval_policy_metrics(context, rng, projection, document)
    _save_checkpoints(context, index, projection)
    elapsed = now - last_call_time
    remaining = (
        elapsed * (context.config["NUM_OUTER_UPDATES"] - index + 1) / 3600
        if index >= 2
        else 0
    )
    document["Time remaining in hours"] = remaining
    record_metrics(document)
    return rng, time.time()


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

    rng, init_key = jax.random.split(rng)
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
    outputs = RunOutputs(context.config, context.run_name, context.wandb_run_name)
    state = {"updates": update_states, "rng": rng, "evaluation_due": False}
    if session is not None:
        state = session.restore(state)
    return run_update_chunks(outputs, state, partial(update_agents, context), session)


def run_update_chunks(outputs, state, step, session):
    """Advance policy or HDR training, yielding before expensive evaluation on timeout.

    Args:
        outputs: Model names and resolved training settings.
        state: Complete training carry, evaluation key and evaluation progress.
        step: Existing per-device implementation accepting an update count.
        session: Optional recovery owner for the current allocation.

    Returns:
        The final training state on every device for this allocation.
    """
    # Share one executable across all chunks, including the short final chunk.
    config = outputs.config
    outer = config["NUM_OUTER_UPDATES"]
    inner = config["NUM_UPDATES_PER_INNER_LOOP"]
    devices = jnp.arange(config["NUM_GPUS"])
    update = jax.pmap(step, axis_name="devices", in_axes=(0, 0, None))
    completed = int(state["updates"][1][0])
    print(f"Starting at update {completed} on {jax.devices()}", flush=True)
    started = time.time()

    # A warning can arrive after the optimizer but before evaluation. Finish that
    # evaluation exactly once before consuming another rollout key.
    if state["evaluation_due"]:
        index = (completed - 1) // inner
        started = _report_period(outputs, state, index, started)
        if index + 1 == outer:
            session.save(state, final=True)
    chunks = run_chunks(completed, outer, inner, total_updates=config["NUM_UPDATES"])
    for index, count, end_outer in chunks:
        if not config["DEBUG"]:
            state["updates"] = update(state["updates"], devices, count)
        jax.block_until_ready(state["updates"])
        if end_outer:
            if session is not None and session.stopping:
                state["evaluation_due"] = True
                session.save(state)
                break
            started = _report_period(outputs, state, index, started)
        final = end_outer and index + 1 == outer
        if session is not None and session.save(state, final=final):
            break
    return {"update_states": state["updates"]}


def _report_period(outputs, state, index, started):
    """Complete a scheduled evaluation before resetting the saved progress flag.

    Args:
        outputs: Model names and evaluation settings.
        state: Mutable training and evaluation state.
        index: Completed outer period.
        started: Time of the previous evaluation boundary.

    Returns:
        Start time for the next evaluation period.
    """
    # Order all device callback records before the evaluation rows on the host.
    jax.effects_barrier()
    state["rng"], now = _finish_outer_update(
        outputs, index, state["rng"], state["updates"], started
    )
    state["evaluation_due"] = False
    return now
