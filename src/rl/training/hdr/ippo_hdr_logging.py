"""Host evaluation and checkpoint logging for HDR training."""

import jax
import jax.numpy as jnp

from rl.game.game_seed import keys_from_game_seed_range
from rl.training.hdr.ippo_hdr_update import build_update_agents
from rl.training.training_loop import run_update_chunks
from rl.training.training_types import RunOutputs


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
            "evaluation_due": False,
        }
        if session is not None:
            state = session.restore(state, target=config["NUM_UPDATES"])

        # The KL reference is fixed for all updates in this allocation.
        step = build_update_agents(state["frozen"], config, env, runtime)
        outputs = RunOutputs(config, run_name, wandb_run_name)
        return run_update_chunks(outputs, state, step, session)

    return train
