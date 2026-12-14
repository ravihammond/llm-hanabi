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
from rl.training.training_types import TrainingContext
from rl.training.training_update import update_agents
from rl.models.checkpoint_storage import save_model_checkpoint


def _save_checkpoints(
    context: TrainingContext, index: int, projection: DeviceProjection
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
    """Keep the original evaluation and weight export boundaries across restarts."""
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
    if session is not None:
        update_states, rng = session.restore((update_states, rng))
    return _run_updates(context, update_states, rng, session)


def _run_updates(context, update_states, rng, session):
    """Run bounded device scans without changing the original training horizon."""
    # Compile only the normal chunk size and, when needed, a short tail.
    config = context.config
    devices = jnp.arange(config["NUM_GPUS"])
    outer = config["NUM_OUTER_UPDATES"]
    inner = config["NUM_UPDATES_PER_INNER_LOOP"]
    compiled = {}
    completed = int(update_states[1][0])
    print(f"Starting at update {completed} on {jax.devices()}", flush=True)
    last_call_time = time.time()
    for index, count, end_outer in run_chunks(completed, outer, inner):
        if not config["DEBUG"]:
            if count not in compiled:
                update = partial(update_agents, context, count=count)
                compiled[count] = jax.pmap(update, axis_name="devices")
            update_states = compiled[count](update_states, devices)
        jax.block_until_ready(update_states)

        # An intermediate save must never run an extra evaluation or export.
        if end_outer:
            rng, last_call_time = _finish_outer_update(
                context, index, rng, update_states, last_call_time
            )
        final = end_outer and index + 1 == outer
        if session is not None and session.save((update_states, rng), final=final):
            break
    return {"update_states": update_states}
