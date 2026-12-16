"""Recurrent HDR configuration, initialization and allocation boundaries."""

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
from jaxmarl.wrappers.baselines import load_params

from rl.game.game_seed import runtime_key_from_game_seed_key
from rl.metrics.reporting import system_metrics
from rl.metrics.training import TrainingMetrics
from rl.training.environment import reset_environment
from rl.training.hdr.ippo_hdr_recurrent_logging import build_evaluator, record_update
from rl.training.hdr.ippo_hdr_recurrent_rollout import RecurrentState
from rl.training.hdr.ippo_hdr_recurrent_update import build_update_step
from rl.training.training_setup import build_learning_rate_schedule


def initialize_parameters(network, config, env, rng, frozen):
    """Load a reference actor and initialize the matching critic.

    Args:
        network: Recurrent actor and critic.
        config: Experiment settings and reference checkpoint location.
        env: Training environment.
        rng: Network initialization key.
        frozen: Complete saved reference from a previous allocation, if available.

    Returns:
        Parameters shared by both policies at the start of training.
    """
    # Restoring a run must never require the original external actor checkpoint.
    if frozen is not None:
        return jax.tree.map(jnp.asarray, frozen)

    # The trainable actor starts at its own frozen KL reference.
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
    return network_params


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
        env: Raw training games.
        network: The initialized actor-critic module.
        game_seed_keys: Dynamic reset keys for the training game batch.

    Returns:
        Runtime key, observations, environment state, and initial recurrent carry.
    """
    # The chosen game identities arrive as inputs to the compiled training program.
    rng = runtime_key_from_game_seed_key(game_seed_keys[0])
    obsv, env_state = reset_environment(env, None, game_seed_keys)
    init_hstate = network.initialize_carry(config.num_actors)

    return (rng, obsv, env_state, init_hstate)


def _run_updates(config, state, update, evaluate, metrics, session):
    """Save the post-optimizer state after every scheduled evaluation boundary.

    Args:
        config: Recurrent training settings.
        state: Complete initial or restored state.
        update: Compiled rollout and optimization.
        evaluate: Greedy deployment policy evaluator.
        metrics: Selected training diagnostics.
        session: Allocation recovery owner, if requested.

    Returns:
        Final runner, completed update count and best greedy score.
    """
    # Keep both the timing and the counters for a period across allocations.
    interval = config.get("LOG_INTERVAL", 1)
    system = config.get("METRICS", {}).get("system", ())
    timing = state["timing"]
    completed = int(state["updates"][1][0])
    for index in range(completed, config.num_updates):
        completed = index + 1
        final = completed == config.num_updates
        report = final or completed % interval == 0
        previous = state["updates"]
        incoming, (_, best) = previous

        # Score the incoming policy and continue from its optimized successor.
        if timing:
            started = time.monotonic()
        summary = evaluate(state["evaluation"], incoming.actor.params, report)
        if timing:
            jax.block_until_ready(summary)
            training_start = time.monotonic()
            timing["evaluation_seconds"] += training_start - started

        outgoing, values = update(incoming, state["frozen"])
        jax.block_until_ready(outgoing)
        if timing:
            timing["training_seconds"] += time.monotonic() - training_start
        summary, values = jax.device_get((summary, values))
        state["totals"] = metrics.combine(state["totals"], values)

        # Compare against the previous record before advancing the recovery state.
        measurements = None
        if report:
            measurements = {"train": metrics.report(state["totals"])}
            if timing:
                measurements["system"] = system_metrics(
                    system,
                    updates=index % interval + 1,
                    remaining=config.num_updates - completed,
                    steps_per_update=config.num_envs * config.num_steps,
                    **timing,
                )
                timing.update(training_seconds=0.0, evaluation_seconds=0.0)
            state["totals"] = metrics.empty(1)
        record_update(config, previous, summary, completed, measurements)
        best = np.maximum(best, summary["score"])
        state["updates"] = (outgoing, (np.int32(completed), best))
        if session is not None and session.save(state, final=final):
            break

    runner, (steps, best) = state["updates"]
    return {"runner_state": runner, "update_steps": steps, "best_greedy_score": best}


def build_training_loop(config, env, network, session):
    """Bind the recurrent policy, optimizer and deployment evaluator once.

    Args:
        config: Resolved experiment settings.
        env: Raw training environment.
        network: Recurrent policy and critic.
        session: Allocation recovery owner, if requested.

    Returns:
        A callable accepting network, training game and evaluation game keys.
    """
    # The saved recurrent preset uses lower-case names. Translate only the
    # existing fields needed by shared optimization and target construction.
    fields = (
        "num_actors",
        "num_minibatches",
        "update_epochs",
        "num_updates",
        "lr",
        "gamma",
        "gae_lambda",
    )
    ppo = {name.upper(): config[name] for name in fields}
    linear_schedule = build_learning_rate_schedule(ppo)

    # Resolve the compact report structure once, before tracing the optimizer.
    metrics = TrainingMetrics(
        frozenset(config.get("METRICS", {}).get("train", ())), config.num_envs
    )

    update = jax.jit(build_update_step(config, env, network, metrics, ppo))
    evaluate = build_evaluator(config, env, network)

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
        # Preserve the training stream and derive evaluation keys from its own deals.
        frozen = (
            session.read_frozen() if session is not None and session.resume else None
        )
        params = initialize_parameters(network, config, env, rng, frozen)
        actor = create_train_state(config, linear_schedule, network, params)
        rng, observations, games, hidden = initialize_environment(
            config, env, network, game_seed_keys
        )
        _, first_key = jax.random.split(rng)
        dones = jnp.zeros(config.num_actors, dtype=bool)
        runner = RecurrentState(actor, games, observations, dones, hidden, first_key)
        state = {
            "updates": (runner, (np.int32(0), np.float32(0))),
            "evaluation": evaluation_game_seed_keys,
            "frozen": params,
            "timing": {},
            "totals": metrics.empty(1),
        }
        if config.get("METRICS", {}).get("system"):
            state["timing"] = dict(training_seconds=0.0, evaluation_seconds=0.0)
        if session is not None:
            state = session.restore(state, target=config.num_updates)

        # Release the template's large game and optimizer arrays before the first
        # rollout. Only the active state needs to stay on the accelerator.
        del actor, runner, observations, games, hidden, params, frozen

        return _run_updates(config, state, update, evaluate, metrics, session)

    return train
