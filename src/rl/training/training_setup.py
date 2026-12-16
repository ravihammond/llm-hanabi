"""Environment, network, and initial-state setup for OBL training."""

from __future__ import annotations

import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from rl.constraints.adaptive import init_controller_state
from rl.game.game_seed import runtime_key_from_game_seed_key
from rl.metrics.training import TrainingMetrics
from rl.models.agent import configure_policy_inputs
from rl.models.checkpoint_storage import load_model_parameters, load_policy_parameters
from rl.models.networks import ActorCritic, BeliefModel, LSTMEncoder
from rl.training.configuration import normalized_policy_config
from rl.training.environment import build_environment, reset_environment
from rl.training.production_step import make_production_step
from rl.training.training_types import RunnerState, TrainingContext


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
        if config["ACTOR_CRITIC_FOLDER"] is False:
            config["OBL"] = True
        config["ACTING_PLAYER_ONLY"] = False
        config["BELIEF_MODEL_FOLDER"] = False
        config["NUM_STEPS"] = config["BM_NUM_STEPS"]
        config["TOTAL_TIMESTEPS"] = config["BM_TOTAL_TIMESTEPS"]
    configure_policy_inputs(config)
    if config["ACTING_PLAYER_ONLY"]:
        if config["k"] % env.num_agents:
            raise ValueError("OBL acting-player steps must align with players")
        config["GAMMA"] = 1
        config["GAE_LAMBDA"] = 1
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


def checkpoint_level(filename: str) -> int | None:
    """Read a numbered model's level without relying on its parent directory.

    Args:
        filename: Checkpoint basename in the order used to load devices.

    Returns:
        The saved level, or None for an external policy without a level tag.
    """
    # OBL and belief exports both include an L followed by the level number.
    match = re.search(r"L(\d+)", filename)
    return int(match[1]) if match else None


def stack_checkpoints(
    folder: str | bool, num_devices: int, *, actor: bool, train_belief: bool = False
) -> Any:
    """Load and stack one model checkpoint per device, or return dummy zeros.

    Args:
        folder: Checkpoint directory, or False to initialize model parameters.
        num_devices: Number of device-specific checkpoints to stack.
        actor: Whether actor parameters need the outer Flax params collection.
        train_belief: Whether this actor is fixed while training a belief model.

    Returns:
        Stacked checkpoint parameter tree, or a dummy zero array when no checkpoints
        apply.

    Raises:
        ValueError: There are too few checkpoints to initialise every device.
    """

    # Read checkpoint files in sorted order and stack only the requested device count.
    if folder is False:
        return jnp.zeros(num_devices)
    filenames = sorted(
        name for name in os.listdir(folder) if name.endswith(".safetensors")
    )[:num_devices]

    # Independent belief models can observe the same external level-zero actor.
    shared_actor = (
        actor
        and train_belief
        and len(filenames) == 1
        and checkpoint_level(filenames[0]) is None
    )
    if len(filenames) < num_devices and not shared_actor:
        raise ValueError(
            f"Found {len(filenames)} checkpoints for {num_devices} devices in {folder}."
        )

    load = load_policy_parameters if actor else load_model_parameters
    parameters = [load(os.path.join(folder, name)) for name in filenames]
    if shared_actor:
        parameters *= num_devices
    label = "ActorCritic" if actor else "BeliefModel"
    print(f"Loaded {label} Weights from:")
    for filename in filenames:
        print(os.path.join(folder, filename) if not actor else filename)
    return jax.tree.map(lambda *items: jnp.stack(items), *parameters)


def _load_reference_policy(folder):
    """Load the original cloning policy once for a new HDR run.

    Args:
        folder: Directory containing the frozen reference weights.

    Returns:
        The first checkpoint in the original filename order.

    Raises:
        ValueError: The directory has no usable policy checkpoint.
    """
    # Resume supplies the original weights directly from the training checkpoint.
    checkpoint = min(Path(folder).glob("*.safetensors"), default=None)
    if checkpoint is None:
        raise ValueError(
            f"No .safetensors files in BEHAVIORAL_CLONING_FOLDER {folder}."
        )
    return load_policy_parameters(checkpoint)


def _load_training_parameters(config, frozen_policy):
    """Load the device-specific networks for a fresh experiment.

    Args:
        config: Resolved trainer settings and number of devices.
        frozen_policy: Reference actor for HDR, which uses no belief model.

    Returns:
        The actor and optional belief parameters for initialisation.
    """
    # Belief learners can share an external policy. PPO actors stay independent.
    devices = config["NUM_GPUS"]
    actor = stack_checkpoints(
        config["ACTOR_CRITIC_FOLDER"],
        devices,
        actor=True,
        train_belief=config["TRAIN_BELIEF_MODEL"],
    )
    belief = None
    if frozen_policy is None:
        belief = stack_checkpoints(config["BELIEF_MODEL_FOLDER"], devices, actor=False)
    return actor, belief


def build_training_context(
    config: Any,
    run_name: str,
    *,
    require_hdr: bool = False,
    restoring: bool = False,
    frozen_policy=None,
) -> TrainingContext:
    """Build the static owner shared by initialization, updates, and host loop.

    Args:
        config: Mutable training configuration normalized during setup.
        run_name: Stable experiment name used for output paths.
        require_hdr: Whether this command requires a frozen reference actor.
        restoring: Build network templates without reloading warm-start weights.
        frozen_policy: Fixed cloning network for the optional HDR objective.

    Returns:
        Static training context shared by initialization, updates, and the host loop.
    """

    # Configure the environment before binding its production step and checkpoint inputs.

    config = normalized_policy_config(config, require_hdr=require_hdr)
    if "KL_COEF" in config and frozen_policy is None:
        frozen_policy = _load_reference_policy(config["BEHAVIORAL_CLONING_FOLDER"])
    env, runtime = build_environment(config)
    configure_training_flags(config, env)
    diagnostics = frozenset(config["METRICS"].get("train", ()))
    metrics = TrainingMetrics(diagnostics, config["NUM_ENVS"])
    production_step = make_production_step(
        env,
        config,
        h_group_runtime=runtime,
        metrics=metrics,
        belief_encode_method=BeliefModel.encode,
    )
    # Only real games own trackers. OBL replays the chosen move on sampled hands.
    fictitious_step = None
    if config["TRAIN_POLICY"] and config["OBL"]:
        fictitious_step = make_production_step(
            env, config, h_group_runtime=None, belief_encode_method=None
        )
    # A recovery template needs the network shapes but no warm-start files.
    actor_params = belief_params = None
    if not restoring:
        actor_params, belief_params = _load_training_parameters(config, frozen_policy)
    # Launchers can reuse their mutable settings. Bind this run's choices now.
    return TrainingContext(
        deepcopy(dict(config)),
        env,
        runtime,
        production_step,
        fictitious_step,
        actor_params,
        belief_params,
        run_name,
        metrics,
        frozen_policy,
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
        """Return the learning rate after the completed optimizer steps.

        Args:
            count: Optimizer steps completed across all epochs so far.

        Returns:
            The learning rate for this update.
        """
        # Hold the rate constant through each collection of training epochs.
        return config["LR"] * (1.0 - (count // steps) / config["NUM_UPDATES"])

    return schedule


def initialize_actor(config, env, rng, loaded_params, linear_schedule):
    """Initialize one actor-critic network and optimizer.

    Args:
        config: Training settings and derived dimensions.
        env: The Hanabi environment.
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
    train_state, belief_key = initialize_actor(
        config, env, rng, actor_critic_params, build_learning_rate_schedule(config)
    )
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
    # HDR only needs its fixed partner and the learning actor.
    belief_state = belief_hidden = None
    if context.frozen_policy is None:
        belief_state, _ = _belief_state(context, belief_key, belief_model_params)
        belief_hidden = LSTMEncoder.initialize_hidden_state(
            config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
        )
    runner_state = RunnerState(
        train_state,
        belief_state,
        env_state,
        jnp.full((config["NUM_ACTORS"],), env.num_moves - 1, dtype=int),
        observations,
        jnp.ones((config["NUM_ACTORS"]), dtype=bool),
        actor_hidden,
        belief_hidden,
        init_controller_state(config),
        rng,
    )
    return runner_state, 0
