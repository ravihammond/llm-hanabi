"""Self-play evaluation using the modular metric system.

This module defines a JAX-based self-play evaluation pipeline that integrates
with the metric plugin system defined in :mod:`metrics`.

The design follows these principles:

* All core functions are defined at module level (no nested function
  definitions), to keep the file easy to read and navigate.
* A single JAX-jitted core function, :func:`_eval_core`, performs the heavy
  computation (batched self-play and metric accumulation).
* A lightweight public wrapper, :func:`evaluate_self_play`, handles device
  transfer and conversion of aggregated metric state into a flat dictionary
  of Python scalars.
"""

from functools import partial
from typing import Any, Dict, Sequence, Tuple

import jax
import jax.numpy as jnp
import jaxmarl
import os

from agent import Agent
from metrics import MetricData, make_metric_suite
from verifiers import UnitConventionRewardWrapper

from utils import (
    batchify,
    unbatchify,
    load_json_list,
    to_hashable,
    save_model_checkpoint,
)


def _episode_cond_fn(
    carry: Tuple[
        jax.Array,  # rng
        Any,        # env_state
        Any,        # obs
        jax.Array,  # done
        Any,        # metric_state
        jax.Array,  # step_index
        Tuple[Any, ...],  # hidden_states
        Any,        # params
    ],
) -> jax.Array:
    """Loop condition for a single self-play episode.

    Args:
        carry: Tuple containing the episode loop state. Only the ``done``
            flag is inspected.

    Returns:
        Boolean scalar JAX array indicating whether the loop should continue.
    """
    _, _, _, done, _, _, _, _ = carry
    return jnp.logical_not(done)


def _episode_body_fn(
    carry: Tuple[
        jax.Array,       # rng
        Any,             # env_state
        Any,             # obs
        jax.Array,       # done
        Any,             # metric_state
        jax.Array,       # step_index
        Tuple[Any, ...], # hidden_states
        Any,             # params
    ],
    env: Any,
    agent: Agent,
    update_all,
) -> Tuple[
    jax.Array,
    Any,
    Any,
    jax.Array,
    Any,
    jax.Array,
    Tuple[Any, ...],
    Any,
]:
    """Single environment step and metric update for one episode.

    This function is used as the body of :func:`jax.lax.while_loop`. Static
    objects such as ``env``, ``agent`` and the metric update function
    ``update_all`` are closed over via :func:`functools.partial`.

    Args:
        carry: Tuple containing the current loop state:
            ``(rng, env_state, obs, done, metric_state, step_index,
            hidden_states, params)``.
        env: JaxMARL environment instance.
        agent: Agent wrapper around the ActorCritic network.
        update_all: Metric update function produced by
            :func:`metrics.make_metric_suite`.

    Returns:
        Updated loop state with environment, metric and hidden states advanced
        by one step.
    """
    (
        rng,
        env_state,
        obs,
        done,
        metric_state,
        step_index,
        hidden_states,
        params,
    ) = carry

    # Compute available actions for each agent.
    avail_actions = env.get_legal_moves(env_state.env_state)

    # Sample actions from the policy for each agent.
    rng, _rng = jax.random.split(rng)
    rngs_agents = jax.random.split(_rng, env.num_agents)

    actions: Dict[str, jax.Array] = {}
    actions_array = jnp.zeros((env.num_agents,), dtype=jnp.int32)
    new_hidden_states_list = []

    for i, agent_id in enumerate(env.agents):
        h_state, action = agent.act(
            params,
            obs[agent_id][None],
            jnp.array([done]),
            avail_actions[agent_id][None],
            hidden_states[i],
            rngs_agents[i],
        )
        act_val = action[0]
        actions[agent_id] = act_val
        actions_array = actions_array.at[i].set(act_val)
        new_hidden_states_list.append(h_state)

    new_hidden_states = tuple(new_hidden_states_list)

    # Step the environment forward.
    rng, _rng = jax.random.split(rng)
    next_obs, next_env_state, reward, dones, info = env.step(_rng, env_state, actions)
    next_done = dones["__all__"]

    # Build the metric data packet for this step.
    data = MetricData(
        env_state=env_state,
        next_env_state=next_env_state,
        obs=obs,
        actions=actions_array,
        reward=reward["__all__"],
        done=next_done,
        info=info,
        step_index=step_index,
    )

    new_metric_state = update_all(metric_state, data)

    return (
        rng,
        next_env_state,
        next_obs,
        next_done,
        new_metric_state,
        step_index + 1,
        new_hidden_states,
        params,
    )


def _play_single_episode(
    seed: jax.Array,
    params: Any,
    env: Any,
    agent: Agent,
    init_all,
    update_all,
    final_all,
    config: Dict[str, Any],
):
    """Runs a single self-play episode and returns per-metric summaries.

    This function sets up the initial episode state, runs a while loop until
    termination, and then converts per-metric state into per-episode summaries.

    Args:
        seed: JAX PRNGKey to seed the environment and policy sampling.
        params: Actor-critic parameters used by the :class:`Agent`.
        env: JaxMARL environment instance wrapped by
            :class:`UnitConventionRewardWrapper`.
        agent: Agent wrapper used for action selection.
        init_all: Function returned by :func:`make_metric_suite` that
            initialises all metric states for a single episode.
        update_all: Function returned by :func:`make_metric_suite` that
            updates all metric states for a single step.
        final_all: Function returned by :func:`make_metric_suite` that
            converts final per-metric states into per-episode summaries.
        config: Experiment configuration; used here to configure the RNN
            hidden state shapes.

    Returns:
        Per-episode metric summary state (a tuple with one entry per metric).
        This structure is later aggregated across episodes.
    """
    rng, _rng = jax.random.split(seed)
    obs, env_state = env.reset(_rng)

    # One hidden state tensor per agent.
    hidden_states = tuple(
        agent.initialize_hidden_state(
            config["RNN"],
            config["NUM_RNN_LAYERS"],
            1,
            config["LAYER_WIDTH"],
        )
        for _ in range(env.num_agents)
    )

    metric_state = init_all()
    done = jnp.array(False)
    step_index = jnp.array(0, dtype=jnp.int32)

    carry = (
        rng,
        env_state,
        obs,
        done,
        metric_state,
        step_index,
        hidden_states,
        params,
    )

    body_fn = partial(
        _episode_body_fn,
        env=env,
        agent=agent,
        update_all=update_all,
    )

    final_carry = jax.lax.while_loop(
        _episode_cond_fn,
        body_fn,
        carry,
    )

    (
        _rng_out,
        _env_state_out,
        _obs_out,
        _done_out,
        final_metric_state,
        _step_index_out,
        _hidden_states_out,
        _params_out,
    ) = final_carry

    per_episode_summaries = final_all(final_metric_state)
    return per_episode_summaries


def _eval_core(
    rng: jax.Array,
    params: Any,
    env: Any,
    agent: Agent,
    init_all,
    update_all,
    final_all,
    aggregate_all,
    config: Dict[str, Any],
    num_episodes: int,
):
    """
    Core evaluation that assumes env/agent/metrics are already constructed.
    This function is JIT-ed from evaluate_self_play; we do NOT construct
    the env inside jit to avoid TracerBoolConversionError.
    """
    # Run many episodes in parallel via vmap.
    seeds = jax.random.split(rng, num_episodes)

    play_fn = partial(
        _play_single_episode,
        env=env,
        agent=agent,
        init_all=init_all,
        update_all=update_all,
        final_all=final_all,
        config=config,
    )
    # in_axes: seed is batched (axis 0), params is shared (None)
    batched_states = jax.vmap(play_fn, in_axes=(0, None))(seeds, params)

    # Aggregate per-episode summaries across episodes for each metric.
    aggregated_states = aggregate_all(batched_states)
    return aggregated_states


def evaluate_selfplay(
    rng: jax.Array,
    params: Any,
    config: Dict[str, Any],
    metric_names: Sequence[str],
    num_episodes: int = 1000,
) -> Dict[str, float]:
    """Runs self-play evaluation for a single parameter set.

    This is the public entry point you call from your training loop.
    It builds env/agent/metrics outside JIT, then JIT-compiles the
    pure JAX core that runs episodes.
    """

    # Build metric suite once per call.
    metrics, init_all, update_all, final_all, aggregate_all = make_metric_suite(
        metric_names, config
    )

    # Recreate environment and wrapper for evaluation (outside jit).
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    conventions = load_json_list(os.path.join("conventions",config["CONVENTION"]))
    convention_rewards = (0.0, 0.0, 0.0)
    env = UnitConventionRewardWrapper(env, conventions, convention_rewards)

    # Actor-critic agent wrapper.
    agent = Agent(config, env)

    # JIT the core; env/agent/metric functions/config are static Python args.
    eval_core_jit = jax.jit(
        _eval_core,
        static_argnames=(
            "env",
            "agent",
            "init_all",
            "update_all",
            "final_all",
            "aggregate_all",
            "config",
            "num_episodes",
        ),
    )

    aggregated_states = eval_core_jit(
        rng,
        params,
        env=env,
        agent=agent,
        init_all=init_all,
        update_all=update_all,
        final_all=final_all,
        aggregate_all=aggregate_all,
        config=config,
        num_episodes=num_episodes,
    )

    # Move results to host and convert to scalar dict.
    aggregated_states = jax.device_get(aggregated_states)

    result: Dict[str, float] = {}
    for metric, agg_state in zip(metrics, aggregated_states):
        metric_dict = metric.compute_dict(agg_state)
        result.update(metric_dict)

    return result
