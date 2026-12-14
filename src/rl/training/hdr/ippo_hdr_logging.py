"""Host evaluation and checkpoint logging for HDR training."""

import time

import jax
import jax.numpy as jnp

from rl.game.game_seed import keys_from_game_seed_range
from rl.models.checkpoint_storage import save_model_checkpoint
from rl.training.hdr.ippo_hdr_update import build_update_agents
from rl.training.metric_history import record_metrics
from rl.training.recovery import run_chunks
from rl.training.training_evaluation import log_policy_scores


def _finish_outer(config, index, run_name, wandb_run_name, state, started):
    """Evaluate and export a policy on the original outer-update schedule.

    Args:
        config: Resolved experiment and logging settings.
        index: Zero-based outer-update index.
        run_name: Inference export filename prefix.
        wandb_run_name: Tracking label associated with the exported model.
        state: Recovery state containing device updates and the host RNG.
        started: Time when this allocation started the current outer update.
    """
    # Only evaluation needs to bring all actors together on one device.
    runner, updates = state["updates"]
    actors = runner[0]
    document = {}
    if config["XP_LOGGING"]:
        weights = jax.device_put(actors.params, jax.devices()[0])
        parameters = [
            jax.tree.map(lambda value: value[device], weights)
            for device in range(config["NUM_GPUS"])
        ]
        state["rng"] = log_policy_scores(
            config, state["rng"], parameters, updates[0], document
        )

    # Inference exports remain independent of the allocation recovery schedule.
    if config["CHECKPOINTS"] or index == config["NUM_OUTER_UPDATES"] - 1:
        for device in range(config["NUM_GPUS"]):
            actor = jax.tree.map(lambda value: value[device], actors)
            save_model_checkpoint(actor, run_name, wandb_run_name, device, config)

    elapsed = time.time() - started
    remaining = config["NUM_OUTER_UPDATES"] - index + 1
    document["Time remaining in hours"] = (
        elapsed * remaining / 3600 if index >= 2 else 0
    )
    record_metrics(document)


def run_outer_updates(config, run_name, wandb_run_name, state, update, session):
    """Run bounded update scans while preserving evaluation and export timing.

    Args:
        config: Resolved training dimensions and experiment settings.
        run_name: Inference export filename prefix.
        wandb_run_name: Tracking label associated with the exported model.
        state: Initialized or restored recovery state.
        update: Device-mapped PPO update accepting a static scan length.
        session: Active recovery session, if requested.

    Returns:
        Final per-device states at the allocation boundary.
    """
    # Keep both the host evaluation key and device RNGs at the same boundary.
    outer = config["NUM_OUTER_UPDATES"]
    completed = int(state["updates"][1][0])
    devices = jnp.arange(config["NUM_GPUS"])
    started = time.time()
    for index, count, end_outer in run_chunks(
        completed, outer, config["NUM_UPDATES_PER_INNER_LOOP"]
    ):
        if not config["DEBUG"]:
            state["updates"] = update(state["updates"], devices, count)
        jax.block_until_ready(state["updates"])

        # Inner boundaries can save unfinished work without advancing the host RNG.
        if end_outer:
            print("Outer Update Step:", index + 1)
            _finish_outer(config, index, run_name, wandb_run_name, state, started)
            started = time.time()
        final = end_outer and index + 1 == outer
        if session is not None and session.save(state, final=final):
            break
    return {"update_states": state["updates"]}


def build_training_loop(
    initialize,
    actor_params,
    config,
    run_name,
    wandb_run_name,
    env,
    runtime,
    frozen,
    session,
):
    """Bind the policy and frozen partner to the host training loop.

    Args:
        initialize: Per-device initialization callback.
        actor_params: Initial actor parameters stacked along the device axis.
        config: Resolved experiment settings.
        run_name: Inference export filename prefix.
        wandb_run_name: Tracking label associated with the exported model.
        env: Logged Hanabi environment.
        runtime: Optional convention tracker.
        frozen: Frozen behavioral cloning policy used for KL regularization.
        session: Active recovery session, if requested.

    Returns:
        The callable running one allocation from its initial key.
    """

    # Use the same template for a fresh run and for restoring optimizer functions.
    def train(rng):
        """Restore the device carry and continue the remaining updates.

        Args:
            rng: Network and host initialization key.

        Returns:
            Final per-device states at the allocation boundary.
        """
        # Select the same dynamic seed batch on every device.
        rng, init_key = jax.random.split(rng)
        init_keys = jax.random.split(init_key, config["NUM_GPUS"])
        game_keys = keys_from_game_seed_range(config["SEED"], config["NUM_ENVS"])
        games = jnp.broadcast_to(game_keys, (config["NUM_GPUS"], config["NUM_ENVS"]))
        initialize_devices = jax.pmap(initialize, axis_name="devices")
        state = {
            "updates": initialize_devices(init_keys, actor_params, games),
            "rng": rng,
            "frozen": frozen,
        }
        if session is not None:
            state = session.restore(state)

        # The KL reference is fixed for all updates in this allocation.
        update = jax.pmap(
            build_update_agents(state["frozen"], config, env, runtime),
            axis_name="devices",
            static_broadcasted_argnums=(2,),
        )
        return run_outer_updates(
            config, run_name, wandb_run_name, state, update, session
        )

    return train
