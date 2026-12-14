"""Host evaluation and checkpoint logging for HDR training."""

import time

import jax
import jax.numpy as jnp
import wandb

from rl.game.game_seed import keys_from_game_seed_range
from rl.models.checkpoint_storage import save_model_checkpoint
from rl.training.training_evaluation import log_policy_scores


def save_training_checkpoints(config, i, run_name, train_states, wandb_run_name):
    """Save the configured outer-update checkpoints.

    Args:
        config: Mutable training and network configuration.
        i: Zero-based outer-update index.
        run_name: Checkpoint filename prefix.
        train_states: Actor train states for each device.
        wandb_run_name: External run label used for checkpoint integration.

    Returns:
        None.
    """
    # Keep the final-update checkpoint even when intermediate checkpoints are disabled.
    if not config["CHECKPOINTS"] and i != config["NUM_OUTER_UPDATES"] - 1:
        return
    print("Save ActorCritic Weights")
    for process_id in range(config["NUM_GPUS"]):
        state = jax.tree.map(lambda value: value[process_id], train_states)
        save_model_checkpoint(state, run_name, wandb_run_name, process_id, config)


def run_outer_updates(
    config, last_call_time, pmapped_update, rng, run_name, update_states, wandb_run_name
):
    """Run host-controlled update, evaluation, and checkpoint phases.

    Args:
        config: Mutable training and network configuration.
        last_call_time: Wall-clock time recorded after the previous outer update.
        pmapped_update: Existing device-mapped inner update callable.
        rng: JAX random key at the current phase boundary.
        run_name: Checkpoint filename prefix.
        update_states: Per-device runner states and update counts.
        wandb_run_name: External run label used for checkpoint integration.

    Returns:
        The final per-device update states.
    """
    # Synchronize each update before transferring its parameters for host-side reporting.

    # Keep evaluation and checkpoint side effects in the original outer-loop order.
    for i in range(config["NUM_OUTER_UPDATES"]):
        print("\n")
        print("Outer Update Step:", i + 1)
        before_update = time.time()
        if not config["DEBUG"]:
            update_states = pmapped_update(
                update_states, jnp.arange(config["NUM_GPUS"])
            )
        jax.block_until_ready(update_states)
        now = time.time()
        print("Time for Update:", now - before_update)
        # Project only policy weights for scoring, keeping game state on each device.
        train_states = update_states[0][0]
        dict_to_log = {}
        if config["XP_LOGGING"]:
            weights = jax.device_put(train_states.params, jax.devices()[0])
            actor_params = [
                jax.tree.map(lambda value: value[index], weights)
                for index in range(config["NUM_GPUS"])
            ]
            rng = log_policy_scores(
                config, rng, actor_params, update_states[1][0], dict_to_log
            )
        save_training_checkpoints(config, i, run_name, train_states, wandb_run_name)
        elapsed = now - last_call_time
        if i >= 2:
            remaining = elapsed * (config["NUM_OUTER_UPDATES"] - i + 1) / 3600
        else:
            remaining = 0
        dict_to_log["Time remaining in hours"] = remaining
        last_call_time = time.time()
        wandb.log(dict_to_log)

    return update_states


def build_training_loop(
    _get_init_update_state,
    actor_critic_params_stacked,
    config,
    run_name,
    update_agents,
    wandb_run_name,
):
    """Bind initialized parameters and callbacks for the host training loop.

    Args:
        _get_init_update_state: Existing per-device initialization callback.
        actor_critic_params_stacked: Actor parameter trees stacked along the device axis.
        config: Mutable training and network configuration.
        run_name: Checkpoint filename prefix.
        update_agents: Existing JIT-compiled per-device inner update callable.
        wandb_run_name: External run label used for checkpoint integration.

    Returns:
        The existing RNG-to-training-result callable.
    """

    # Retain the original pmap boundaries while moving host orchestration out of the command.
    def train(rng):
        """Initialize device states and execute the configured outer updates.

        Args:
            rng: JAX random key at the current phase boundary.

        Returns:
            A dictionary containing the final update states.
        """
        # Split initialization keys before constructing the two original device mappings.
        rng, _rng = jax.random.split(rng)
        _rng = jax.random.split(_rng, config["NUM_GPUS"])
        # Select game identities on the host, outside the compiled initializer.
        game_keys = keys_from_game_seed_range(config["SEED"], config["NUM_ENVS"])
        device_game_keys = jnp.broadcast_to(
            game_keys, (config["NUM_GPUS"], config["NUM_ENVS"])
        )
        update_states = jax.pmap(_get_init_update_state, axis_name="devices")(
            _rng, actor_critic_params_stacked, device_game_keys
        )
        pmapped_update = jax.pmap(update_agents, axis_name="devices")
        if config["XP_LOGGING"]:
            wandb.log(
                {"Avg SP": 0, "Min SP": 0, "Max SP": 0, "Avg XP": 0, "UpdateStep": 0}
            )
        last_call_time = time.time()
        print("Number of GPUs: ", config["NUM_GPUS"])
        print("Visible CUDA devices:", jax.devices())
        print("Number of outer updates: ", config["NUM_OUTER_UPDATES"])
        update_states = run_outer_updates(
            config,
            last_call_time,
            pmapped_update,
            rng,
            run_name,
            update_states,
            wandb_run_name,
        )

        return {"update_states": update_states}

    return train
