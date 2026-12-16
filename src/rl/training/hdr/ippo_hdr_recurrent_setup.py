"""Recurrent HDR configuration, initialization and allocation boundaries."""

import time

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from jaxmarl.wrappers.baselines import load_params

from rl.game.game_seed import runtime_key_from_game_seed_key
from rl.training.hdr.ippo_hdr_recurrent_logging import record_update
from rl.training.hdr.ippo_hdr_recurrent_update import build_update_step


def initialize_network(ActorCriticRNN, ActorLstm, config, env, rng, frozen):
    """Load the actor and initialize the trainable and frozen networks.

    Args:
        ActorCriticRNN: The unchanged actor-critic Flax class.
        ActorLstm: The unchanged recurrent actor Flax class.
        config: Mutable training and network configuration.
        env: Wrapped batched-training environment.
        rng: JAX random key at the current phase boundary.
        frozen: Complete reference model from a previous allocation, if available.

    Returns:
        Network and the original parameters shared by the two policies at startup.
    """
    # Rebuild the policy functions before binding the optimizer to the saved weights.
    actor_module = ActorLstm(
        preprocessing_features=config.network.preprocessing_features,
        lstm_features=config.network.lstm_features,
        postprocessing_features=config.network.postprocessing_features,
        action_dim=config.network.action_dim,
        dropout_rate=config.network.dropout,
        activation_fn_name=config.network.act_fn,
    )
    network = ActorCriticRNN(
        actor=actor_module, critic_features=config.network.critic_features
    )
    if frozen is not None:
        return network, jax.tree.map(jnp.asarray, frozen)

    # The actor and its KL reference start with exactly the same parameters.
    actor_params = load_params(config.network.weights_checkpoint_path)
    obs_shape = env.observation_space(env.agents[0]).shape

    if not isinstance(obs_shape, tuple):
        obs_shape = (int(obs_shape),)
    init_x = (
        jnp.zeros((1, config.num_envs, *obs_shape)),
        jnp.zeros((1, config.num_envs)),
        jnp.zeros((1, config.num_envs, env.action_space(env.agents[0]).n)),
    )
    init_hstate = network.initialize_carry(batch_size=config.num_envs)
    _, init_key = jax.random.split(rng)
    network_params = jax.jit(network.init)(init_key, init_hstate, init_x)
    network_params["params"]["actor"] = actor_params
    return network, network_params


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
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(learning_rate=lr, eps=1e-05),
    )
    train_state = TrainState.create(
        apply_fn=network.apply, params=network_params, tx=tx
    )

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
        frac = (
            1.0
            - count
            // (config.num_minibatches * config.update_epochs)
            / config.num_updates
        )

        return config.lr * frac

    return linear_schedule


def _run_updates(config, state, update, session):
    """Save the post-optimizer state after every scheduled evaluation boundary.

    Args:
        config: Recurrent training settings.
        state: Complete initial or restored state.
        update: Compiled rollout, evaluation and optimization.
        session: Allocation recovery owner, if requested.

    Returns:
        Final runner, completed update count and best greedy score.
    """
    # Account only for time spent in active allocations.
    started = time.monotonic()
    prior = float(state["elapsed"])
    completed = int(state["updates"][1][0])
    for index in range(completed, config.num_updates):
        previous = state["updates"]
        updates, metrics = update(previous, state["frozen"], *state["evaluation"])
        jax.block_until_ready(updates)

        # Greedy scores describe the incoming policy. Recovery continues with
        # the outgoing one, including its updated optimizer and recurrent memory.
        elapsed = prior + time.monotonic() - started
        record_update(config, previous, metrics, index, elapsed)
        state["elapsed"] = elapsed
        state["updates"] = updates
        final = index + 1 == config.num_updates
        if session is not None and session.save(state, final=final):
            break

    runner, (steps, best) = state["updates"]
    return {"runner_state": runner, "update_steps": steps, "best_greedy_score": best}


def build_training_loop(
    ActorCriticRNN,
    ActorLstm,
    Transition,
    batchify,
    config,
    env,
    linear_schedule,
    unbatchify,
    session,
):
    """Bind the recurrent policy, training environment and allocation boundary.

    Args:
        ActorCriticRNN: Actor-critic network class.
        ActorLstm: Recurrent actor class.
        Transition: Rollout record class.
        batchify: Agent dictionary stacking function.
        config: Resolved experiment settings.
        env: Logged game environment.
        linear_schedule: Learning-rate schedule for the full run.
        unbatchify: Actor array unpacking function.
        session: Allocation recovery owner, if requested.

    Returns:
        A callable accepting network, training game and evaluation game keys.
    """

    # Both policies start from the frozen model. Only one receives PPO updates.
    def train(rng, game_seed_keys, evaluation_game_seed_keys):
        """Initialize or restore this allocation and run its remaining updates.

        Args:
            rng: Network initialization key.
            game_seed_keys: Initial training deals.
            evaluation_game_seed_keys: Fixed evaluation deals.

        Returns:
            The completed runner state and greedy evaluation record.
        """
        # The original greedy evaluator always used the first runtime split.
        frozen = (
            session.read_frozen() if session is not None and session.resume else None
        )
        network, params = initialize_network(
            ActorCriticRNN, ActorLstm, config, env, rng, frozen
        )
        actor = create_train_state(config, linear_schedule, network, params)
        rng, observations, games, hidden = initialize_environment(
            config, env, network, game_seed_keys
        )
        _, first_key = jax.random.split(rng)
        dones = jnp.zeros(config.num_actors, dtype=bool)
        runner = (actor, games, observations, dones, hidden, first_key)
        state = {
            "updates": (runner, (jnp.int32(0), jnp.float32(0))),
            "evaluation": (first_key, evaluation_game_seed_keys),
            "frozen": params,
            "elapsed": 0.0,
        }
        if session is not None:
            state = session.restore(state, target=config.num_updates)

        # Release the template's large game and optimizer arrays before the first
        # rollout. Only the active state needs to stay on the accelerator.
        del actor, runner, observations, games, hidden, params, frozen

        # One compiled update ends at the existing greedy evaluation interval.
        step = build_update_step(Transition, batchify, config, env, network, unbatchify)
        return _run_updates(config, state, jax.jit(step), session)

    return train
