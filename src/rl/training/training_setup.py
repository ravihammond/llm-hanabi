"""Environment, network, and initial-state setup for OBL training."""

from __future__ import annotations

import os
from functools import partial
from typing import Any, Callable

import jax
import jax.numpy as jnp
import jaxmarl
import optax
from flax.training.train_state import TrainState
from flax.traverse_util import unflatten_dict
from safetensors.flax import load_file

from rl.game.game_seed import runtime_key_from_game_seed_key
from rl.game.authority_state import normalize_authority

from rl.constraints.adaptive import (
    build_resolved_classifier_for_config,
    controller_rollout_lambda,
    init_controller_state,
    normalize_reward_mix,
    reward_shaping_mode,
)
from rl.conventions.base import BaseConventionRewardWrapper
from rl.conventions.utils import get_verifier
from rl.models.networks import ActorCritic, BeliefModel, LSTMEncoder
from rl.training.production_step import make_production_step
from rl.training.training_types import TrainingContext
from rl.envs.wrappers import ConventionRewardLogWrapper


def _configure_environment(
    config: Any,
) -> tuple[Any, bool, Any, Any, str, tuple[str, ...]]:
    """Create one raw or legacy-wrapped environment and its semantic owner.

    Args:
        config: Mutable training configuration normalized during setup.

    Returns:
        Environment, HSM route and runtime, verifier, shaping mode, and legacy
        convention names.
    """

    # Choose the semantic owner before wrapping environment rewards and logging.

    h_group_route = config.get("VERIFIER_TYPE") == "h-group"
    shaping_mode = reward_shaping_mode(config)
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    if h_group_route:
        from rl.conventions.h_group import HGroupRuntime

        runtime = HGroupRuntime.from_environment(env)
        verifier = None
        config["CONVENTIONS_STR"] = list(runtime.labels)
    else:
        runtime = None
        count = len(config["CONVENTIONS"])
        config["R_MIX"] = normalize_reward_mix(config["R_MIX"], count)
        _expand_legacy_masks(config, count)
        classifier = build_resolved_classifier_for_config(config)
        verifier, labels = get_verifier(config)
        config["CONVENTIONS_STR"] = labels
        env = BaseConventionRewardWrapper(
            env=env,
            verifier=verifier,
            r_mix=config["R_MIX"],
            reward_shaping_mode=shaping_mode,
            resolved_classifier=classifier,
        )
    legacy_names = () if h_group_route else tuple(config["CONVENTIONS_STR"])
    env = ConventionRewardLogWrapper(
        env, forward_adaptive_constraint_lambda=not h_group_route
    )
    return env, h_group_route, runtime, verifier, shaping_mode, legacy_names


def _expand_legacy_masks(config: Any, count: int) -> None:
    """Normalize scalar legacy action-mask configuration to convention width.

    Args:
        config: Mutable training configuration normalized during setup.
        count: Number of configured convention providers.
    """

    # Expand disabled or shared settings to match the configured convention count.

    for field in ("CONV_ACTION_LOSS_MASKS", "CONV_PI_INJECTION"):
        value = config[field]
        if value is False:
            config[field] = ["None"] * count
        elif isinstance(value, list) and len(value) == 1 and count > 1:
            config[field] = value * count


def _configure_training_flags(config: Any, env: Any) -> None:
    """Resolve model-mode flags and derived static training dimensions.

    Args:
        config: Mutable training configuration normalized during setup.
        env: Configured environment exposing player and action dimensions.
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
    updates = int(float(config["TOTAL_TIMESTEPS"])) // config["NUM_STEPS"]
    config["NUM_UPDATES"] = updates // config["NUM_ENVS"]
    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    config["NUM_OUTER_UPDATES"] = config["NUM_UPDATES"] // config["LOG_INTERVAL"]
    config["NUM_UPDATES_PER_INNER_LOOP"] = (
        config["NUM_UPDATES"] // config["NUM_OUTER_UPDATES"]
    )
    config["NUM_GPUS"] = jax.device_count()


def _stack_checkpoints(folder: str | bool, num_devices: int, *, actor: bool) -> Any:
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
    config: Any, run_name: str, wandb_run_name: str
) -> TrainingContext:
    """Build the static owner shared by initialization, updates, and host loop.

    Args:
        config: Mutable training configuration normalized during setup.
        run_name: Stable experiment name used for output paths.
        wandb_run_name: Tracking-service run name associated with this context.

    Returns:
        Static training context shared by initialization, updates, and the host loop.
    """

    # Configure the environment before binding its production step and checkpoint inputs.

    env, route, runtime, verifier, shaping, legacy = _configure_environment(config)
    _configure_training_flags(config, env)
    production_step = make_production_step(
        env,
        config,
        h_group_runtime=runtime,
        verifier=verifier,
        belief_encode_method=BeliefModel.encode,
        rollout_lambda_fn=partial(controller_rollout_lambda, config=config),
    )
    actor_params = _stack_checkpoints(
        config["ACTOR_CRITIC_FOLDER"], config["NUM_GPUS"], actor=True
    )
    belief_params = _stack_checkpoints(
        config["BELIEF_MODEL_FOLDER"], config["NUM_GPUS"], actor=False
    )
    return TrainingContext(
        config,
        env,
        route,
        runtime,
        verifier,
        shaping,
        production_step,
        actor_params,
        belief_params,
        legacy,
        run_name,
        wandb_run_name,
    )


def _linear_schedule(context: TrainingContext, count: jax.Array) -> jax.Array:
    """Return the configured linearly decayed learning rate.

    Args:
        context: Static environment, networks, and normalized training configuration.
        count: Number of optimizer steps completed.

    Returns:
        Linearly decayed learning rate at the requested optimizer count.
    """

    # Convert optimizer steps to completed epochs before applying linear decay.

    config = context.config
    steps = config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]
    return config["LR"] * (1.0 - (count // steps) / config["NUM_UPDATES"])


def _actor_state(
    context: TrainingContext, rng: jax.Array, loaded_params: Any
) -> tuple[TrainState, jax.Array]:
    """Initialize one actor-critic network and optimizer.

    Args:
        context: Static environment, networks, and normalized training configuration.
        rng: Random key used for network initialization.
        loaded_params: Checkpoint parameters for this device when loading is enabled.

    Returns:
        Initialized actor-critic training state and next random key.
    """

    # Build the policy, initialize or load parameters, then attach its optimizer.

    config, env = context.config, context.env
    network = ActorCritic(env.action_space(env.agents[0]).n, config=config)
    obs_shape = env.observation_space(env.agents[0]).shape
    obs_shape = obs_shape if isinstance(obs_shape, tuple) else (int(obs_shape),)
    print("Obs shape:", obs_shape)
    if config["ACTOR_CRITIC_FOLDER"] is False:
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
        learning_rate = partial(_linear_schedule, context)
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
    if config["BELIEF_MODEL_FOLDER"] is False:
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
        learning_rate = partial(_linear_schedule, context)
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
    train_state, rng = _actor_state(context, rng, actor_critic_params)
    belief_state, _ = _belief_state(context, rng, belief_model_params)
    # Both the initial deals and the later runtime stream depend on input keys.
    rng = runtime_key_from_game_seed_key(game_seed_keys[0])
    observations, env_state = jax.vmap(env.reset)(game_seed_keys)
    if context.h_group_route:
        from rl.conventions.h_group import HGroupTrainingState

        # Store the strong reset signature before either HSM initialization or
        # the compiled rollout receives this logging state's raw authority.
        env_state = env_state.replace(env_state=normalize_authority(env_state.env_state))
        env_state = HGroupTrainingState(
            env_state=env_state,
            hsm_state=context.h_group_runtime.initialize(env_state.env_state),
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
