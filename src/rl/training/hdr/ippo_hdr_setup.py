"""Initialize the HDR actor, frozen partner and batched games."""

from pathlib import Path

import jax.numpy as jnp

from rl.constraints.adaptive import init_controller_state
from rl.game.game_seed import runtime_key_from_game_seed_key
from rl.models.checkpoint_storage import load_model_parameters
from rl.models.networks import ActorCritic
from rl.training.environment import reset_environment
from rl.training.training_setup import (
    build_learning_rate_schedule,
    initialize_actor,
    stack_checkpoints,
)


def load_training_parameters(config):
    """Load the optional initial actor and required frozen policy.

    Args:
        config: Resolved training settings with checkpoint directories.

    Returns:
        Per-device actor parameters and the first frozen cloning checkpoint.

    Raises:
        ValueError: The frozen policy directory has no checkpoint.
    """
    # A fresh actor still needs a frozen policy to supply the KL target.
    folder = config.get("BEHAVIORAL_CLONING_FOLDER")
    if not folder:
        raise ValueError("Set BEHAVIORAL_CLONING_FOLDER for HDR training.")
    checkpoint = min(Path(folder).glob("*.safetensors"), default=None)
    if checkpoint is None:
        raise ValueError(
            f"No .safetensors files in BEHAVIORAL_CLONING_FOLDER {folder}."
        )

    # The original cloning checkpoints sometimes omit Flax's outer collection.
    frozen = load_model_parameters(checkpoint)
    if "params" not in frozen:
        frozen = {"params": frozen}
    print("Loaded BC weights from:", checkpoint.name)
    actor = stack_checkpoints(
        config["ACTOR_CRITIC_FOLDER"], config["NUM_GPUS"], actor=True
    )
    return actor, frozen


def build_initial_update_state(config, env, linear_schedule, runtime=None):
    """Bind the HDR model and game settings for each device.

    Args:
        config: Resolved training and network settings.
        env: Logged Hanabi environment.
        linear_schedule: Learning-rate schedule for the actor.
        runtime: Selected-action tracker for explicit HSM training.

    Returns:
        A callable that initializes the runner and its update count.
    """

    # Keep the game identities as dynamic inputs to the compiled initializer.
    def initialize(rng, actor_critic_params, game_seed_keys):
        """Initialize one actor and the games it will play.

        Args:
            rng: Network initialization key.
            actor_critic_params: Initial weights when loading a policy.
            game_seed_keys: Dynamic reset keys for the game batch.

        Returns:
            Initial runner state and update count.
        """
        # Start the policy and games with independent random streams.
        actor, _ = initialize_actor(
            config, env, rng, actor_critic_params, linear_schedule
        )
        observations, state = reset_environment(env, runtime, game_seed_keys)
        hidden = ActorCritic.initialize_hidden_state(
            config["RNN"],
            config["NUM_RNN_LAYERS"],
            config["NUM_ACTORS"],
            config["LAYER_WIDTH"],
        )
        runner = (
            actor,
            state,
            jnp.full((config["NUM_ACTORS"],), env.num_moves - 1, dtype=int),
            observations,
            jnp.ones(config["NUM_ACTORS"], dtype=bool),
            hidden,
            init_controller_state(config),
            runtime_key_from_game_seed_key(game_seed_keys[0]),
        )
        return runner, 0

    return initialize
