"""Legacy HDR configuration and initialization."""

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
import jaxmarl
import os
from rl.models.networks import ActorCritic
from safetensors.flax import load_file
from flax.traverse_util import unflatten_dict
from rl.conventions.base import BaseConventionRewardWrapper
from rl.envs.wrappers import ConventionRewardLogWrapper
from rl.constraints.adaptive import (
    build_resolved_classifier_for_config,
    init_controller_state,
    normalize_reward_mix,
    reward_shaping_mode,
)
from rl.game.game_seed import (
    key_from_game_seed,
    keys_from_game_seed_range,
    runtime_key_from_game_seed_key,
)
from rl.conventions.utils import get_verifier


def load_training_parameters(config):
    """Load actor and frozen cloning parameters in the established order.

    Args:
        config: Mutable training and network configuration.

    Returns:
        Stacked actor parameters and the first cloning checkpoint parameters.
    """
    # Keep the checkpoint loader local to the actor-folder branch, including its legacy failure path.
    if config["ACTOR_CRITIC_FOLDER"] == False:
        actor_critic_params_stacked = jnp.zeros(config["NUM_GPUS"])
    else:
        actor_critic_filenames = sorted(
            [f for f in os.listdir(config["ACTOR_CRITIC_FOLDER"]) if f.endswith(".safetensors")]
        )

        def _load_ac_params(path):
            """Load flattened checkpoint parameters with their established root.

            Args:
                path: Path to the existing safetensors checkpoint.

            Returns:
                The unflattened parameter tree, wrapped in params when necessary.
            """
            # Restore comma-separated parameter paths before checking the root collection.
            raw = unflatten_dict(load_file(path), sep=",")

            if "params" not in raw:
                return {"params": raw}

            return raw

        actor_critic_params_list = [
            _load_ac_params(os.path.join(config["ACTOR_CRITIC_FOLDER"], f))
            for f in actor_critic_filenames
        ]
        actor_critic_params_stacked = jax.tree.map(
            lambda *xs: jnp.stack(xs), *actor_critic_params_list[: config["NUM_GPUS"]]
        )
        print("Loaded ActorCritic Weights from: ")
        for f in actor_critic_filenames:
            print(f)
    assert config.get("BEHAVIORAL_CLONING_FOLDER", False), "BEHAVIORAL_CLONING_FOLDER must be set"
    bc_filenames = sorted(
        [f for f in os.listdir(config["BEHAVIORAL_CLONING_FOLDER"]) if f.endswith(".safetensors")]
    )
    bc_params = _load_ac_params(os.path.join(config["BEHAVIORAL_CLONING_FOLDER"], bc_filenames[0]))
    print("Loaded BC weights from:", bc_filenames[0])

    return (actor_critic_params_stacked, bc_params)


def build_learning_rate_schedule(config):
    """Bind the original linear learning-rate schedule.

    Args:
        config: Mutable training and network configuration.

    Returns:
        A callable from optimizer count to learning rate.
    """
    # Read the shared configuration when the optimizer evaluates the schedule.
    def linear_schedule(count):
        """Evaluate the original update-based learning-rate decay.

        Args:
            count: Optimizer minibatch-update count.

        Returns:
            The configured learning rate scaled by remaining updates.
        """
        # Convert minibatch counts to completed policy updates before computing decay.
        frac = (
            1.0
            - count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]) / config["NUM_UPDATES"]
        )

        return config["LR"] * frac

    return linear_schedule


def initialize_actor_parameters(ac_network, actor_critic_params, config, env, obs_shape, rng):
    """Initialize actor parameters or reuse the supplied checkpoint.

    Args:
        ac_network: The existing ActorCritic module instance.
        actor_critic_params: Actor parameters supplied for this device or evaluation roster.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        obs_shape: The authority observation-space shape.
        rng: JAX random key at the current phase boundary.

    Returns:
        The resulting RNG key and actor parameter tree.
    """
    # Only the original initialization branch consumes a new random key.
    if config["ACTOR_CRITIC_FOLDER"] == False:
        rng, _rng = jax.random.split(rng)
        init_x = (
            jnp.zeros((1, config["NUM_ACTORS"], *obs_shape)),
            jnp.zeros((1, config["NUM_ACTORS"], env.hand_size * env.num_colors * env.num_ranks)),
            jnp.zeros((1, config["NUM_ACTORS"])),
            jnp.zeros((1, config["NUM_ACTORS"], env.action_space(env.agents[0]).n)),
        )
        init_hidden_state = ActorCritic.initialize_hidden_state(
            config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
        )
        ac_network_params = ac_network.init(_rng, init_hidden_state, init_x)
    else:
        ac_network_params = actor_critic_params

    return (rng, ac_network_params)


def create_train_state(ac_network, ac_network_params, config, linear_schedule):
    """Construct the configured clipped Adam optimizer and train state.

    Args:
        ac_network: The existing ActorCritic module instance.
        ac_network_params: Initialized or loaded actor parameters.
        config: Mutable training and network configuration.
        linear_schedule: The original optimizer-count learning-rate function.

    Returns:
        The actor train state with the existing apply function and parameters.
    """
    # Choose the original scheduled or fixed learning rate before creating Adam.
    if config["ANNEAL_LR"]:
        ac_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=linear_schedule, eps=1e-05),
        )
    else:
        ac_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(config["LR"], eps=1e-05)
        )
    train_state = TrainState.create(apply_fn=ac_network.apply, params=ac_network_params, tx=ac_tx)

    return train_state


def build_initial_update_state(config, env, linear_schedule):
    """Bind environment setup for each device initialization.

    Args:
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        linear_schedule: The original optimizer-count learning-rate function.

    Returns:
        A callable returning the initial runner state and zero update count.
    """
    # Keep initialization inside the same pmap callback used by the training loop.
    def _get_init_update_state(rng, actor_critic_params):
        """Initialize one device network, seeded games, and recurrent carries.

        Args:
            rng: JAX random key at the current phase boundary.
            actor_critic_params: Actor parameters supplied for this device or evaluation roster.

        Returns:
            The original runner-state tuple and initial update count.
        """
        # Construct the actor with its existing Flax class before resetting seeded games.
        ac_network = ActorCritic(env.action_space(env.agents[0]).n, config=config)
        obs_shape = env.observation_space(env.agents[0]).shape

        if not isinstance(obs_shape, tuple):
            obs_shape = (int(obs_shape),)
        print("Obs shape:", obs_shape)
        rng, ac_network_params = initialize_actor_parameters(
            ac_network, actor_critic_params, config, env, obs_shape, rng
        )
        train_state = create_train_state(ac_network, ac_network_params, config, linear_schedule)

        # Reset games from public game seeds, then initialize the original controller and carry.
        reset_seed_key = key_from_game_seed(config["SEED"])
        rng = runtime_key_from_game_seed_key(reset_seed_key)
        rng_E_ = keys_from_game_seed_range(config["SEED"], config["NUM_ENVS"])
        obs_EO_, env_state_E_ = jax.vmap(env.reset)(rng_E_)
        done_B = jnp.ones(config["NUM_ACTORS"], dtype=bool)
        init_hidden_state_LBW_ = ActorCritic.initialize_hidden_state(
            config["RNN"], config["NUM_RNN_LAYERS"], config["NUM_ACTORS"], config["LAYER_WIDTH"]
        )
        prev_action_B = jnp.full((config["NUM_ACTORS"],), 20, dtype=int)
        controller_state = init_controller_state(config)
        runner_state = (
            train_state,
            env_state_E_,
            prev_action_B,
            obs_EO_,
            done_B,
            init_hidden_state_LBW_,
            controller_state,
            rng,
        )

        return (runner_state, 0)

    return _get_init_update_state


def configure_training(config):
    """Configure convention wrappers and derived training dimensions.

    Args:
        config: Mutable training and network configuration.

    Returns:
        The wrapped environment and convention verifier.
    """
    # Expand per-convention settings before constructing the original wrapper stack.
    num_convs = len(config["CONVENTIONS"])
    config["R_MIX"] = normalize_reward_mix(config["R_MIX"], num_convs)

    if config["CONV_ACTION_LOSS_MASKS"] is False:
        config["CONV_ACTION_LOSS_MASKS"] = ["None"] * num_convs
    elif (
        isinstance(config["CONV_ACTION_LOSS_MASKS"], list)
        and len(config["CONV_ACTION_LOSS_MASKS"]) == 1
        and (num_convs > 1)
    ):
        config["CONV_ACTION_LOSS_MASKS"] = config["CONV_ACTION_LOSS_MASKS"] * num_convs

    if config["CONV_PI_INJECTION"] is False:
        config["CONV_PI_INJECTION"] = ["None"] * num_convs
    elif (
        isinstance(config["CONV_PI_INJECTION"], list)
        and len(config["CONV_PI_INJECTION"]) == 1
        and (num_convs > 1)
    ):
        config["CONV_PI_INJECTION"] = config["CONV_PI_INJECTION"] * num_convs

    # Construct the same convention and logging wrappers before deriving batch sizes.
    shaping_mode = reward_shaping_mode(config)
    resolved_classifier = build_resolved_classifier_for_config(config)
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    verifier, convention_strs = get_verifier(config)
    config["CONVENTIONS_STR"] = convention_strs
    env = BaseConventionRewardWrapper(
        env=env,
        verifier=verifier,
        r_mix=config["R_MIX"],
        reward_shaping_mode=shaping_mode,
        resolved_classifier=resolved_classifier,
    )
    env = ConventionRewardLogWrapper(env)

    # Derive all update counts from the configured environment and rollout widths.
    config["ACTING_PLAYER_ONLY"] = False
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
    config["NUM_UPDATES"] = (
        int(float(config["TOTAL_TIMESTEPS"])) // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    config["NUM_OUTER_UPDATES"] = config["NUM_UPDATES"] // config["LOG_INTERVAL"]
    config["NUM_UPDATES_PER_INNER_LOOP"] = config["NUM_UPDATES"] // config["NUM_OUTER_UPDATES"]
    config["NUM_GPUS"] = jax.device_count()

    return (env, verifier)
