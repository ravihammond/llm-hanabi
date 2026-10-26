"""Host-side outer loop, evaluation, and checkpointing for OBL training."""

from __future__ import annotations

import time
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import wandb

from rl.game.game_seed import keys_from_game_seed_range
from rl.training.training_setup import initialize_update_state
from rl.training.training_evaluation import (
    DeviceProjection,
    log_eval_bm_metrics,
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


def _outer_update(
    context: TrainingContext,
    index: int,
    rng: jax.Array,
    update_states: Any,
    pmapped_update: Any,
    last_call_time: float,
) -> tuple[jax.Array, Any, float]:
    """Run one host outer update, evaluation, checkpoint, and progress report.

    Args:
        context: Static training dependencies and normalized configuration.
        index: Zero-based outer-update index.
        rng: Random key owned by this operation.
        update_states: Pmapped runner states and completed update counters.
        pmapped_update: Existing device-mapped inner update function.
        last_call_time: Time recorded after the previous outer update.

    Returns:
        Next random key, updated training states, and completion timestamp.
    """

    # Finish device updates before projecting state and recording host-side outputs.

    print("\nOuter Update Step:", index + 1)
    started = time.time()
    if not context.config["DEBUG"]:
        update_states = pmapped_update(
            update_states, jnp.arange(context.config["NUM_GPUS"])
        )
    jax.block_until_ready(update_states)
    now = time.time()
    print("Time for Update:", now - started)
    projection = project_devices(context, update_states)
    document: dict[str, Any] = {}
    if context.config["XP_LOGGING"] and not context.config["TRAIN_BELIEF_MODEL"]:
        rng = log_eval_policy_metrics(context, rng, projection, document)
    if context.config["TRAIN_BELIEF_MODEL"] and not context.h_group_route:
        rng = log_eval_bm_metrics(context, rng, projection)
    _save_checkpoints(context, index, projection)
    elapsed = now - last_call_time
    remaining = (
        elapsed * (context.config["NUM_OUTER_UPDATES"] - index + 1) / 3600
        if index >= 2
        else 0
    )
    document["Time remaining in hours"] = remaining
    wandb.log(document)
    return rng, update_states, time.time()


def run_training(context: TrainingContext, rng: jax.Array) -> dict[str, Any]:
    """Initialize and execute the complete pmapped host training loop.

    Args:
        context: Static training dependencies and normalized configuration.
        rng: Random key owned by this operation.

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
        init_keys, context.actor_critic_params, context.belief_model_params,
        device_game_keys,
    )
    pmapped_update = jax.pmap(partial(update_agents, context), axis_name="devices")
    if context.config["XP_LOGGING"] and not context.config["TRAIN_BELIEF_MODEL"]:
        wandb.log({"Avg SP": 0, "Min SP": 0, "Max SP": 0, "Avg XP": 0, "UpdateStep": 0})
    print("Number of GPUs:", context.config["NUM_GPUS"])
    print("Visible CUDA devices:", jax.devices())
    print("Number of outer updates:", context.config["NUM_OUTER_UPDATES"])
    last_call_time = time.time()
    for index in range(context.config["NUM_OUTER_UPDATES"]):
        rng, update_states, last_call_time = _outer_update(
            context,
            index,
            rng,
            update_states,
            pmapped_update,
            last_call_time,
        )
    return {"update_states": update_states}
