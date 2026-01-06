"""Self-play evaluation using the modular metric system.

Refactored to match the training architecture:
1. Batched environment execution (E axis).
2. Training-style hidden state management (L, B, W).
3. Input construction (obs/hand/done/avail) matching train.py.
4. Active masking/freezing so auto-resetting envs do not pollute metrics.
"""

import contextlib
from flax.training.train_state import TrainState
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
import jaxmarl
from typing import Any, Dict, Sequence

from agent import Agent
from metrics import MetricsData, MetricsSuite
from verifiers import UnitConventionRewardWrapper
from networks import BeliefModel, LSTMEncoder, sample_hand_from_belief_learned
from utils import batchify, unbatchify


def evaluate_selfplay(
    rng: jax.Array,
    agent_params: Any,
    belief_state: TrainState,
    config: Dict[str, Any],
    metric_names: Sequence[str],
) -> Dict[str, float]:
    """Public entry point for self-play evaluation.

    Builds env/agent/metrics outside JIT, then JITs the batched core that
    runs many episodes in parallel as a single batched environment.
    """
    # Build environment and wrapper (no LogWrapper in eval, by design).
    env_kwargs = dict(config["ENV_KWARGS"])
    env_kwargs["num_cards_of_rank"] = np.array(env_kwargs["num_cards_of_rank"])
    env = jaxmarl.make(config["ENV_NAME"], **env_kwargs)
    env = UnitConventionRewardWrapper(
        config,
        env,
        config["CONVENTIONS"],
        (0.0, 0.0, 0.0)
    )

    # Agent wrapper (only needed for shapes / config sanity).
    agent = Agent(config, env, agent_params)

    # Initialise hidden states
    num_actors = config["NUM_EVAL_EPISODES"] * env.num_agents
    policy_hidden_LBW = agent.init_hidden_state(num_actors)
    belief_hidden_LBW = LSTMEncoder.initialize_hidden_state(
        config["NUM_RNN_LAYERS"],
        num_actors,
        config["LAYER_WIDTH"],
    )

    # Metrics suite.
    metrics = MetricsSuite(metric_names, config)

    # Disable JIT in debug mode.
    if config["EVAL_DEBUG"]:
        context = jax.disable_jit()
        run_episodes = _run_episodes
    else:
        context = contextlib.nullcontext()
        run_episodes = jax.jit(
            _run_episodes,
            static_argnames=("env", "metrics", "config", "agent"),
        )

    with context:
        # Get metrics after running batched episodes.
        aggregated_states = jax.device_get(
            run_episodes(
                rng,
                env=env,
                agent=agent,
                belief_state=belief_state,
                policy_hidden_LBW=policy_hidden_LBW,
                belief_hidden_LBW=belief_hidden_LBW,
                metrics=metrics,
                config=config,
            )
        )

    result: Dict[str, float] = {}
    for metric, agg_state in zip(metrics.metrics, aggregated_states):
        metric_dict = metric.compute_dict(agg_state)
        result.update(metric_dict)

    return result


def _run_episodes(
    rng: jax.Array,
    env: Any,
    agent: Agent,
    belief_state: Any,
    policy_hidden_LBW: jax.Array,
    belief_hidden_LBW: jax.Array,
    metrics: MetricsSuite,
    config: Dict[str, Any],
):
    # Dimensions
    num_envs = config["NUM_EVAL_EPISODES"]

    # Batched reset
    rng, reset_rng = jax.random.split(rng)
    rng_E = jax.random.split(reset_rng, num_envs)
    obs_EO, env_state_E = jax.vmap(env.reset, in_axes=(0,))(rng_E)

    # Metrics: broadcast per-metric state to have a leading env axis.
    metric_state_single = metrics.init()
    metric_state_E = jax.tree_map(
        lambda s: jnp.broadcast_to(s, (num_envs,) + s.shape),
        metric_state_single,
    )

    # 4. Done flags.
    done_E = jnp.zeros((num_envs,), dtype=jnp.bool_)

    # Per-env step index (optional; some metrics may use it).
    step_index_E = jnp.zeros((num_envs,), dtype=jnp.int32)

    carry = (
        rng,
        env_state_E,
        obs_EO,
        done_E,
        metric_state_E,
        step_index_E,
        policy_hidden_LBW,
        belief_hidden_LBW,
    )

    run_step = partial(
        _run_step,
        env=env,
        agent=agent,
        belief_state=belief_state,
        metrics_update=metrics.update,
        config=config,
    )

    final_carry = jax.lax.while_loop(_batch_not_done_condition, run_step, carry)
    final_metric_state_E = final_carry[4]

    # final_metric_state_E has env axis; finalise per episode then aggregate.
    per_episode_summaries = jax.vmap(metrics.finalise, in_axes=0)(final_metric_state_E)
    aggregated_states = metrics.aggregate(per_episode_summaries)
    return aggregated_states


def _batch_not_done_condition(carry) -> jax.Array:
    """Loop until all envs have finished their episode."""
    # carry = (rng, env_state_E, obs_EO, done_E, metric_state_E, step_index_E, ...)
    done_E = carry[3]
    return jnp.logical_not(jnp.all(done_E))


def _run_step(
    carry,
    *,
    env,
    agent,
    belief_state,
    metrics_update,
    config: Dict[str, Any],
):
    """One batched environment step inside the while loop."""

    # Unpack carry from last step
    (
        rng,
        env_state_E,
        obs_EO,
        done_E,
        metric_state_E,
        step_index_E,
        policy_hidden_LBW,
        belief_hidden_LBW,
    ) = carry

    if config["EVAL_DEBUG"]:
        # jax.debug.print("Turn: {}", step_index_E[0], ordered=True)
        env_state0 = jax.tree_map(lambda x: x[0], env_state_E)
        def print_callback(state):
            env.render(state)
        jax.debug.callback(print_callback, env_state0.env_state, ordered=True)

    # Dimensions
    num_envs = config["NUM_EVAL_EPISODES"]
    num_actors = num_envs * env.num_agents

    # Get state and observations
    hanabi_state_E = env_state_E.env_state
    obs_BO = batchify(obs_EO, env.agents, num_actors)

    # Convert done_E to done_B
    done_B =jnp.repeat(done_E[:, None], env.num_agents, axis=1).reshape(-1)

    # Run belief model
    if config["EVAL_BELIEF_MODEL"]:
        (
            rng, next_belief_hidden_LBW, belief_info, fict_env_state_E
        ) = compute_belief_diagnostics(
            rng,
            belief_state,
            belief_hidden_LBW,
            obs_BO,
            done_B,
            env_state_E,
            env,
            num_envs,
        )
    else:
        belief_info = {}
        next_belief_hidden_LBW = belief_hidden_LBW
        fict_env_state_E = env_state_E.env_state

    # Get legal moves
    legal_moves_EA = jax.vmap(env.get_legal_moves)(hanabi_state_E)
    legal_moves_BA = batchify(legal_moves_EA, env.agents, num_actors)
    legal_moves_BA = jax.lax.stop_gradient(legal_moves_BA)

    # Get agent action
    rng, next_policy_hidden_LBW, action_B = agent.act(
        rng,
        hanabi_state_E,
        obs_BO,
        policy_hidden_LBW,
        done_B,
        legal_moves_BA,
    )

    # Unbatch actions back to env dict form (E×P), then squeeze the last dim
    # to get scalar actions per env/agent
    env_act_E1 = unbatchify(action_B, env.agents, num_envs, env.num_agents)
    env_act_E = jax.tree_map(lambda x: x.squeeze(-1), env_act_E1)

    # Step all envs in parallel
    rng, step_rng = jax.random.split(rng)
    step_rng_E = jax.random.split(step_rng, num_envs)
    next_obs_EO, next_env_state_E, reward_E, next_done_E_dict, info_EP = jax.vmap(
        env.step, in_axes=(0, 0, 0)
    )(step_rng_E, env_state_E, env_act_E)

    # Episode termination per env
    env_done_E = next_done_E_dict["__all__"]

    # Freeze env state and obs for envs already done before this step
    frozen_next_env_state_E = freeze_with_done(done_E, env_state_E, next_env_state_E)
    frozen_next_obs_EO = freeze_with_done(done_E, obs_EO, next_obs_EO)

    reward_all_E = reward_E["__all__"]
    reward_all_E = jnp.where(done_E, 0.0, reward_all_E)

    # Stack actions per env into (E, P)
    actions_EP = jnp.stack([env_act_E[a] for a in env.agents], axis=-1)

    # Merge belief info into step info
    if config["EVAL_BELIEF_MODEL"]:
        info_EP = dict(info_EP)
        info_EP.update(belief_info)

    if config["EVAL_DEBUG"]:
        jax.debug.print("\nAction: {}", actions_EP[0], ordered=True)

    # Create data to send to metrics
    data_E = MetricsData(
        env_state=env_state_E,
        fict_env_state=fict_env_state_E,
        next_env_state=frozen_next_env_state_E,
        obs=obs_EO,
        actions=actions_EP,
        reward=reward_all_E,
        done=env_done_E,
        info=info_EP,
        step_index=step_index_E,
    )

    # Update all metrics
    next_metric_state_E = jax.vmap(
        metrics_update, in_axes=(0, 0)
    )(metric_state_E, data_E)

    # Freeze metrics for envs already done
    frozen_next_metric_state_E = freeze_with_done(
        done_E, metric_state_E, next_metric_state_E
    )

    # Update done flags and step indices
    next_done_E = jnp.logical_or(done_E, env_done_E)
    next_step_index_E = step_index_E + 1

    # Pack carry for next step
    next_carry = (
        rng,
        frozen_next_env_state_E,
        frozen_next_obs_EO,
        next_done_E,
        frozen_next_metric_state_E,
        next_step_index_E,
        next_policy_hidden_LBW,
        next_belief_hidden_LBW,
    )

    if config["EVAL_DEBUG"]:
        jax.debug.print("\n" + "-" * 50 + "\n", ordered=True)

    return next_carry


def freeze_with_done(done_E, old_tree, new_tree):
    num_envs = done_E.shape[0]

    def freeze_leaf(old_leaf, new_leaf):
        mask = done_E.reshape((num_envs,) + (1,) * (new_leaf.ndim - 1))
        return jnp.where(mask, old_leaf, new_leaf)

    return jax.tree_map(freeze_leaf, old_tree, new_tree)


def compute_belief_diagnostics(
    rng: jax.Array,
    belief_state: Any,
    belief_hidden_states: Any,
    obs_BO: jax.Array,
    done_B: jax.Array,
    env_state_E: Any,
    env: Any,
    num_envs: int,
):
    """Batched belief-model diagnostics aligned with training.

    This mirrors the shapes used in `utils.evaluate_belief_models` but works
    over a batch of environments and actors.
    """
    hanabi_state_E = env_state_E.env_state
    convention_index_E = env_state_E.convention_index

    # Expand convention index to B axis, matching `batchify` ordering.
    convention_index_B = jnp.tile(convention_index_E, env.num_agents)

    # Encode with belief model.
    next_belief_hidden_states, encoded_state_BW = belief_state.apply_fn(
        belief_state.params,
        belief_hidden_states,
        obs_BO,
        done_B,
        convention_index_B,
        method=BeliefModel.encode,
    )

    # Acting player index per env from one-hot.
    acting_player_idx_E = jax.vmap(lambda x: jnp.nonzero(x, size=1)[0][0])(
        hanabi_state_E.cur_player_idx
    )

    # sample_hand_from_belief_learned expects:
    #   (TrainState, rng, hanabi_state_E, encoded_state_BW, obs_BO, acting_player_idx_E)
    fict_env_state_E, bm_metrics_E = sample_hand_from_belief_learned(
        belief_state,
        rng,
        hanabi_state_E,
        encoded_state_BW,
        obs_BO,
        acting_player_idx_E,
    )

    # bm_metrics_E fields are scalars aggregated over E in the helper.
    # To feed them into metrics as per-env values, broadcast back to (E,).
    valid_percentage_hands = jnp.full(
        (num_envs,), bm_metrics_E["valid_percentage_hands"]
    )
    entropy_learned_BM = jnp.full(
        (num_envs,), bm_metrics_E["entropy_legal"]
    )

    info_update = {
        "valid_percentage_hands": valid_percentage_hands,
        "entropy_learned_BM": entropy_learned_BM,
    }
    return rng, next_belief_hidden_states, info_update, fict_env_state_E


