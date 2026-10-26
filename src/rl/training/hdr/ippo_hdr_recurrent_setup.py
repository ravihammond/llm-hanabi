"""Legacy recurrent HDR configuration and initialization."""

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from jaxmarl.wrappers.baselines import load_params
from rl.game.game_seed import runtime_key_from_game_seed_key
from rl.training.hdr.ippo_hdr_recurrent_rollout import collect_greedy_returns
from rl.training.hdr.ippo_hdr_recurrent_update import build_update_step


def initialize_network(ActorCriticRNN, ActorLstm, config, env, rng):
    """Load the actor and initialize the trainable and frozen networks.

    Args:
        ActorCriticRNN: The unchanged actor-critic Flax class.
        ActorLstm: The unchanged recurrent actor Flax class.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        rng: JAX random key at the current phase boundary.

    Returns:
        Network, resulting keys, trainable parameters, and frozen cloning parameters.
    """
    # Keep both network initializations on the same split key and load cloning weights twice.
    actor_params = load_params(config.network.weights_checkpoint_path)
    actor_module = ActorLstm(
        preprocessing_features=config.network.preprocessing_features,
        lstm_features=config.network.lstm_features,
        postprocessing_features=config.network.postprocessing_features,
        action_dim=config.network.action_dim,
        dropout_rate=config.network.dropout,
        activation_fn_name=config.network.act_fn,
    )
    network = ActorCriticRNN(actor=actor_module, critic_features=config.network.critic_features)
    obs_shape = env.observation_space(env.agents[0]).shape

    if not isinstance(obs_shape, tuple):
        obs_shape = (int(obs_shape),)
    init_x = (
        jnp.zeros((1, config.num_envs, *obs_shape)),
        jnp.zeros((1, config.num_envs)),
        jnp.zeros((1, config.num_envs, env.action_space(env.agents[0]).n)),
    )
    init_hstate = network.initialize_carry(batch_size=config.num_envs)
    rng, _rng = jax.random.split(rng)
    network_params = network.init(_rng, init_hstate, init_x)
    network_params["params"]["actor"] = actor_params
    # Reinitialize with the same key before reloading the frozen actor checkpoint.
    behavioral_cloning_params = network.init(_rng, init_hstate, init_x)
    behavioral_cloning_params["params"]["actor"] = load_params(
        config.network.weights_checkpoint_path
    )

    return (network, rng, _rng, network_params, behavioral_cloning_params)


def create_train_state(config, linear_schedule, network, network_params):
    """Create the original clipped Adam optimizer and train state.

    Args:
        config: Mutable training and network configuration.
        linear_schedule: The original optimizer-count learning-rate callback.
        network: The initialized actor-critic module.
        network_params: Initial trainable actor-critic parameter tree.

    Returns:
        The initialized actor-critic train state.
    """
    # Select the existing fixed or scheduled learning rate before constructing Adam.
    lr = config.lr if not config.lr_linear_schedule else linear_schedule
    tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm), optax.adam(learning_rate=lr, eps=1e-05)
    )
    train_state = TrainState.create(apply_fn=network.apply, params=network_params, tx=tx)

    return train_state


def initialize_environment(config, env, network, game_seed_keys):
    """Reset seeded environments and initialize training actor carries.

    Args:
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        network: The initialized actor-critic module.
        game_seed_keys: Dynamic reset keys for the training game batch.

    Returns:
        Runtime key, observations, environment state, and initial recurrent carry.
    """
    # The chosen game identities arrive as inputs to the compiled training program.
    rng = runtime_key_from_game_seed_key(game_seed_keys[0])
    obsv, env_state = jax.vmap(env.reset, in_axes=0)(game_seed_keys)
    init_hstate = network.initialize_carry(config.num_actors)

    return (rng, obsv, env_state, init_hstate)


def build_learning_rate_schedule(config):
    """Bind configuration for the original linear learning-rate schedule.

    Args:
        config: Mutable training and network configuration.

    Returns:
        The optimizer-count schedule callback.
    """

    # Read configuration from the shared object when the optimizer calls the schedule.
    def linear_schedule(count):
        """Compute the remaining-update learning-rate fraction.

        Args:
            count: Optimizer minibatch-update count.

        Returns:
            The scaled learning rate.
        """
        # Convert minibatch counts to completed updates before applying linear decay.
        frac = 1.0 - count // (config.num_minibatches * config.update_epochs) / config.num_updates

        return config.lr * frac

    return linear_schedule


def build_training_loop(
    ActorCriticRNN, ActorLstm, Transition, batchify, config, env, linear_schedule, unbatchify
):
    """Bind dependencies for the original recurrent training loop.

    Args:
        ActorCriticRNN: The unchanged actor-critic Flax class.
        ActorLstm: The unchanged recurrent actor Flax class.
        Transition: The original rollout record class.
        batchify: The original agent-dictionary stacking function.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        linear_schedule: The original optimizer-count learning-rate callback.
        unbatchify: The original actor-array unpacking function.

    Returns:
        A callable accepting the network key and training/evaluation game keys.
    """

    # Keep network construction inside the original training function boundary.
    def train(rng, game_seed_keys, evaluation_game_seed_keys):
        """Initialize recurrent training and scan the configured updates.

        Args:
            rng: JAX random key at the current phase boundary.
            game_seed_keys: Dynamic keys selecting the initial training games.
            evaluation_game_seed_keys: Dynamic keys selecting greedy evaluation games.

        Returns:
            The original dictionary containing the initial runner state.
        """
        # The greedy wrapper must read the final reassignment of _rng from this closure.
        train_start_time = [None]
        network, rng, _rng, network_params, behavioral_cloning_params = initialize_network(
            ActorCriticRNN, ActorLstm, config, env, rng
        )
        train_state = create_train_state(config, linear_schedule, network, network_params)
        rng, obsv, env_state, init_hstate = initialize_environment(
            config, env, network, game_seed_keys
        )

        def get_greedy_metrics(rng, train_state):
            """Evaluate and summarize the original greedy rollout.

            Args:
                rng: JAX random key at the current phase boundary.
                train_state: Current parameters, optimizer state, and apply function.

            Returns:
                Mean, extrema, spread, perfect-game count, and zero-score count.
            """
            # Preserve the established runtime stream while passing evaluation deals as inputs.
            del rng
            first_returns = collect_greedy_returns(
                _rng, batchify, config, env, network,
                evaluation_game_seed_keys, train_state, unbatchify,
            )

            return {
                "mean": jnp.nanmean(first_returns),
                "max": jnp.nanmax(first_returns),
                "min": jnp.nanmin(first_returns),
                "std": jnp.nanstd(first_returns),
                "perfect": jnp.nansum(first_returns == 25),
                "zero": jnp.nansum(first_returns == 0),
            }

        _update_step = build_update_step(
            Transition,
            batchify,
            behavioral_cloning_params,
            config,
            env,
            get_greedy_metrics,
            network,
            train_start_time,
            unbatchify,
        )
        rng, _rng = jax.random.split(rng)
        runner_state = (
            train_state,
            env_state,
            obsv,
            jnp.zeros(config.num_actors, dtype=bool),
            init_hstate,
            _rng,
        )
        jax.lax.scan(_update_step, (runner_state, (0, 0.0)), None, config.num_updates)

        return {"runner_state": runner_state}

    return train
