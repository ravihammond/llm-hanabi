"""Environment, network, and initial-state setup for OBL training."""

from __future__ import annotations

import os
from typing import Any, Callable

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from flax.traverse_util import unflatten_dict
from safetensors.flax import load_file

from rl.game.game_seed import runtime_key_from_game_seed_key

from rl.constraints.adaptive import init_controller_state
from rl.training.configuration import normalized_training_config
from rl.training.environment import build_environment, reset_environment
from rl.models.networks import ActorCritic, BeliefModel, LSTMEncoder
from rl.training.production_step import make_production_step
from rl.training.training_types import TrainingContext


def configure_training_flags(config: Any, env: Any) -> None:
    """Resolve model-mode flags and derived static training dimensions.

    Args:
        config: Mutable training configuration normalized during setup.
        env: Configured environment exposing player and action dimensions.

    Raises:
        ValueError: The horizon or reporting interval cannot fit one update.
    """

    # Resolve model mode first, then derive rollout and update dimensions.

    if config["TRAIN_BELIEF_MODEL"]:
        if config["TRAIN_POLICY"] is not False:
            raise ValueError("belief-model-only training requires TRAIN_POLICY=False")
        if config["ACTOR_CRITIC_FOLDER"] is False:
            config["OBL"] = True
        config["ACTING_PLAYER_ONLY"] = False
        config["BELIEF_MODEL_FOLDER"] = False
        config["NUM_STEPS"] = config["BM_NUM_STEPS"]
        config["TOTAL_TIMESTEPS"] = config["BM_TOTAL_TIMESTEPS"]
    if config["OBL"]:
        config["PUBLIC_RNN"] = True
        if config["ACTING_PLAYER_ONLY"]:
            if config["k"] % env.num_agents:
                raise ValueError("OBL acting-player steps must align with players")
            config["GAMMA"] = 1
            config["GAE_LAMBDA"] = 1
    else:
        config["ACTING_PLAYER_ONLY"] = False
    if config["PUBLIC_RNN"]:
        config["ACTOR_FF_STREAM"] = True
        config["CRITIC_FF_STREAM"] = True
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]

    # Count full rollouts first. Reporting only sets the spacing between evaluations.
    rollout = config["NUM_STEPS"] * config["NUM_ENVS"]
    updates = int(float(config["TOTAL_TIMESTEPS"])) // rollout
    interval = config["LOG_INTERVAL"]
    if updates < 1 or interval < 1:
        raise ValueError(
            "TOTAL_TIMESTEPS and LOG_INTERVAL must allow at least one update"
        )
    config["NUM_UPDATES"] = updates
    config["NUM_OUTER_UPDATES"] = (updates + interval - 1) // interval
    config["NUM_UPDATES_PER_INNER_LOOP"] = min(interval, updates)
    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    config["NUM_GPUS"] = jax.device_count()


def stack_checkpoints(folder: str | bool, num_devices: int, *, actor: bool) -> Any:
    """Load and stack one model checkpoint per device, or return dummy zeros.

    Args:
        folder: Checkpoint directory, or False to initialize model parameters.
        num_devices: Number of device-specific checkpoints to stack.
        actor: Whether actor parameters need the outer Flax params collection.

    Returns:
        Stacked checkpoint parameter tree, or a dummy zero array when no checkpoints
        apply.
    """

    # Read checkpoint files in sorted order and stack only the requested device count.

    if folder is False:
        return jnp.zeros(num_devices)
    filenames = sorted(
        name for name in os.listdir(folder) if name.endswith(".safetensors")
    )
    parameters = []
    for filename in filenames:
        raw = unflatten_dict(load_file(os.path.join(folder, filename)), sep=",")
        parameters.append({"params": raw} if actor and "params" not in raw else raw)
    label = "ActorCritic" if actor else "BeliefModel"
    print(f"Loaded {label} Weights from:")
    for filename in filenames:
        print(os.path.join(folder, filename) if not actor else filename)
    return jax.tree.map(lambda *items: jnp.stack(items), *parameters[:num_devices])


def build_training_context(
    config: Any, run_name: str, wandb_run_name: str, *, restoring: bool = False
) -> TrainingContext:
    """Build the static owner shared by initialization, updates, and host loop.

    Args:
        config: Mutable training configuration normalized during setup.
        run_name: Stable experiment name used for output paths.
        wandb_run_name: Tracking-service run name associated with this context.
        restoring: Build network templates without reloading warm-start weights.

    Returns:
        Static training context shared by initialization, updates, and the host loop.
    """

    # Configure the environment before binding its production step and checkpoint inputs.

    config = normalized_training_config(config)
    env, runtime = build_environment(config)
    configure_training_flags(config, env)
    production_step = make_production_step(
        env,
        config,
        h_group_runtime=runtime,
        belief_encode_method=BeliefModel.encode,
    )
    # Only real games own trackers. OBL replays the chosen move on sampled hands.
    fictitious_step = None
    if config["TRAIN_POLICY"] and config["OBL"]:
        fictitious_step = make_production_step(
            env, config, h_group_runtime=None, belief_encode_method=None
        )
    actor_params = (
        None
        if restoring
        else stack_checkpoints(
            config["ACTOR_CRITIC_FOLDER"], config["NUM_GPUS"], actor=True
        )
    )
    belief_params = (
        None
        if restoring
        else stack_checkpoints(
            config["BELIEF_MODEL_FOLDER"], config["NUM_GPUS"], actor=False
        )
    )
    return TrainingContext(
        config,
        env,
        runtime,
        production_step,
        fictitious_step,
        actor_params,
        belief_params,
        run_name,
        wandb_run_name,
    )


def build_learning_rate_schedule(config):
    """Bind a learning rate schedule to the experiment's update counts.

    Args:
        config: Resolved optimizer settings and training dimensions.

    Returns:
        A function mapping optimizer steps to the current learning rate.
    """
    # Every minibatch advances the optimizer, while decay follows whole updates.
    steps = config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]

    def schedule(count):
        """Return the learning rate after the completed optimizer steps."""
        # Hold the rate constant through each collection of training epochs.
        return config["LR"] * (1.0 - (count // steps) / config["NUM_UPDATES"])

    return schedule


def initialize_actor(config, env, rng, loaded_params, linear_schedule):
    """Initialize one actor-critic network and optimizer.

    Args:
        config: Training settings and derived dimensions.
        env: The logged environment.
        rng: Random key used for network initialization.
        loaded_params: Checkpoint parameters for this device when loading is enabled.
        linear_schedule: Decay function for the configured learning rate.

    Returns:
        Initialized actor-critic training state and next random key.
    """

    # Build the policy, initialize or load parameters, then attach its optimizer.

    network = ActorCritic(env.action_space(env.agents[0]).n, config=config)
    obs_shape = env.observation_space(env.agents[0]).shape
    obs_shape = obs_shape if isinstance(obs_shape, tuple) else (int(obs_shape),)
    print("Obs shape:", obs_shape)
    if loaded_params is None or config["ACTOR_CRITIC_FOLDER"] is False:
        rng, init_key = jax.random.split(rng)
        inputs = (
            jnp.zeros((1, config["NUM_ACTORS"], *obs_shape)),
            jnp.zeros(
                (
                    1,
                    config["NUM_ACTORS"],
                    env.hand_size * env.num_colors * env.num_ranks,
                )
            ),
            jnp.zeros((1, config["NUM_ACTORS"])),
            jnp.zeros((1, config["NUM_ACTORS"], env.action_space(env.agents[0]).n)),
        )
        hidden = ActorCritic.initialize_hidden_state(
            config["RNN"],
            config["NUM_RNN_LAYERS"],
            config["NUM_ACTORS"],
            config["LAYER_WIDTH"],
        )
        params = network.init(init_key, hidden, inputs)
    else:
        params = loaded_params
    learning_rate: float | Callable[..., Any] = config["LR"]
    if config["ANNEAL_LR"]:
        learning_rate = linear_schedule
    optimizer = optax.chain(
        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
        optax.adam(learning_rate=learning_rate, eps=1e-5),
    )
    return TrainState.create(apply_fn=network.apply, params=params, tx=optimizer), rng


def _belief_state(
    context: TrainingContext, rng: jax.Array, loaded_params: Any
) -> tuple[TrainState, jax.Array]:
    """Initialize one belief model and optimizer.

    Args:
        context: Static environment, networks, and normalized training configuration.
        rng: Random key used for network initialization.
        loaded_params: Checkpoint parameters for this device when loading is enabled.

    Returns:
        Initialized belief-model training state and next random key.
    """

    # Build the belief model, initialize or load parameters, then attach its optimizer.

    config, env = context.config, context.env
    model = BeliefModel(
        hidden_size=config["LAYER_WIDTH"],
        num_colors=env.num_colors,
        num_ranks=env.num_ranks,
        hand_size=env.hand_size,
        num_rnn_layers=config["NUM_RNN_LAYERS"],
        num_ff_layers_encoder=config["NUM_FF_LAYERS_ENCODER"],
        num_ff_layers_decoder=config["NUM_FF_LAYERS_DECODER"],
        count_based=config["TRAIN_POLICY"] and not config["BELIEF_MODEL_FOLDER"],
    )
    if loaded_params is None or config["BELIEF_MODEL_FOLDER"] is False:
        shape = env.observation_space(env.agents[0]).shape
        shape = shape if isinstance(shape, tuple) else (int(shape),)
        inputs = (
            jnp.zeros((1, config["NUM_ACTORS"], *shape)),
            jnp.zeros((1, config["NUM_ACTORS"])),
            jnp.zeros(
                (
                    1,
                    config["NUM_ACTORS"],
                    env.hand_size * env.num_colors * env.num_ranks,
                )
            ),
            jnp.zeros((1, config["NUM_ACTORS"], env.num_colors * env.num_ranks)),
            jnp.zeros(
                (1, config["NUM_ACTORS"], env.hand_size, env.num_colors * env.num_ranks)
            ),
        )
        hidden = LSTMEncoder.initialize_hidden_state(
            config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
        )
        rng, init_key = jax.random.split(rng)
        params = model.init(init_key, (init_key, hidden), inputs)
    else:
        params = loaded_params
    learning_rate: float | Callable[..., Any] = config["BM_LR"]
    if config["ANNEAL_LR"]:
        learning_rate = build_learning_rate_schedule(config)
    optimizer = optax.chain(
        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
        optax.adam(learning_rate=learning_rate, eps=1e-5),
    )
    return TrainState.create(apply_fn=model.apply, params=params, tx=optimizer), rng


def initialize_update_state(
    context: TrainingContext,
    rng: jax.Array,
    actor_critic_params: Any,
    belief_model_params: Any,
    game_seed_keys: jax.Array,
) -> tuple[Any, int]:
    """Initialize network, authority, HSM, controller, and recurrent state.

    Args:
        context: Static environment, networks, and normalized training configuration.
        rng: Random key used for network initialization.
        actor_critic_params: Actor-critic checkpoint parameters for this device.
        belief_model_params: Belief-model checkpoint parameters for this device.
        game_seed_keys: Dynamic reset keys for this device's game batch, shaped
            [NUM_ENVS]. Seed values never belong to the compiled configuration.

    Returns:
        Initial runner state and zero update count.
    """

    # Initialize networks before seeded authority reset and the recurrent runner carry.

    config, env = context.config, context.env
    train_state, rng = initialize_actor(
        config, env, rng, actor_critic_params, build_learning_rate_schedule(config)
    )
    belief_state, _ = _belief_state(context, rng, belief_model_params)
    # Both the initial deals and the later runtime stream depend on input keys.
    rng = runtime_key_from_game_seed_key(game_seed_keys[0])
    observations, env_state = reset_environment(
        env, context.h_group_runtime, game_seed_keys
    )
    actor_hidden = ActorCritic.initialize_hidden_state(
        config["RNN"],
        config["NUM_RNN_LAYERS"],
        config["NUM_ACTORS"],
        config["LAYER_WIDTH"],
    )
    belief_hidden = LSTMEncoder.initialize_hidden_state(
        config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
    )
    runner_state = (
        train_state,
        belief_state,
        env_state,
        jnp.full((config["NUM_ACTORS"],), 20, dtype=int),
        observations,
        jnp.ones((config["NUM_ACTORS"]), dtype=bool),
        actor_hidden,
        belief_hidden,
        init_controller_state(config),
        rng,
    )
    return runner_state, 0
