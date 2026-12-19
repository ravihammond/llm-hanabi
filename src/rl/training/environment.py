"""Run batched Hanabi with optional feedback from the selected-action tracker."""

from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl

from rl.envs.rollout import batchify, unbatchify
from rl.game.authority_state import normalize_authority


def build_environment(config: Any):
    """Build the game and select its optional tracker before tracing.

    Args:
        config: Validated training settings.

    Returns:
        Raw environment and the selected-action runtime, if requested.
    """
    # Keep ordinary runs independent of both convention implementations.
    game = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    runtime = None
    if config["VERIFIER_TYPE"] == "h-group":
        from rl.conventions.h_group import HGroupRuntime

        runtime = HGroupRuntime.from_environment(game)
    return game, runtime


def fixed_penalty(config):
    """Read the shared HSM penalty once when binding a training step.

    Args:
        config: Validated training settings.

    Returns:
        The fixed multiplier, or None when rewards should stay raw.
    """
    # Adaptive controllers use a cost advantage instead of changing rewards.
    if config["REWARD_SHAPING_MODE"] != "adaptive_constraint":
        return None
    if config.get("CONSTRAINT_CONTROLLER", "fixed_lambda") == "fixed_lambda":
        return float(config.get("INITIAL_LAMBDA", 0.0))
    return None


def game_state(state):
    """Return the physical Hanabi state carried by either training mode.

    Args:
        state: A game or its HSM training record.

    Returns:
        The underlying JAXMARL game.
    """
    # The state structure is fixed at trace time, including for imagined games.
    return state.env_state if hasattr(type(state), "hsm_state") or hasattr(state, "hsm_state") else state


def reset_environment(env, runtime, game_seed_keys):
    """Deal the initial games and optionally initialize their trackers.

    Args:
        env: Raw Hanabi environment.
        runtime: Selected-action runtime or None.
        game_seed_keys: One dynamic reset key per game.

    Returns:
        Observations and initial runner environment state.
    """
    # Give reset and subsequent turns the same counter types. Otherwise JAX
    # recompiles the whole training block after the first update.
    observations, state = jax.vmap(env.reset)(game_seed_keys)
    state = normalize_authority(state)
    if runtime is not None:
        from rl.conventions.h_group import HGroupTrainingState

        state = HGroupTrainingState.initialize(runtime, state)
    return observations, state


def acting_players(authority):
    """Locate the acting roster player and actor row for each game.

    Args:
        authority: Batched physical Hanabi states.

    Returns:
        Roster indices and corresponding flattened policy rows.
    """
    # A shuffled seat order maps physical seats back to policy rows.
    seat = jnp.argmax(authority.cur_player_idx, axis=-1)
    games = jnp.arange(seat.shape[0], dtype=jnp.int32)
    roster = authority.seat_order[games, seat].astype(jnp.int32)
    return roster, roster * games.size + games


def _read_boundary(state, observations):
    """Order the observation producer before the packed training read.

    Args:
        state: Physical state with an optional packed tracker.
        observations: Observations computed by this environment step.

    Returns:
        Unchanged values paired at the same compilation boundary.
    """
    # Only the packed training path has a ledger to read at this point.
    if hasattr(state, "carry"):
        carry, observations = jax.lax.optimization_barrier((state.carry, observations))
        state = state.replace(carry=carry)
    return state, observations


def step_environment(
    env,
    runtime,
    state,
    actions,
    available_actions,
    rng,
    fixed_lambda,
    acting=None,
    *,
    metrics=None,
):
    """Advance real games and project the selected feedback into actor order.

    Args:
        env: Raw Hanabi environment.
        runtime: Selected-action runtime or None.
        state: Current game state with optional tracker.
        actions: Selected actions in flattened actor order.
        available_actions: Legal action masks in flattened actor order.
        rng: Runtime key after policy sampling.
        fixed_lambda: Optional fixed training penalty.
        acting: Roster and actor indices already computed for policy overrides.
        metrics: Selected game measurements for real training turns only.

    Returns:
        Observations, state, actor rewards, done flags, feedback and next key.
    """
    # Split once per batch and let the game own legal transitions and auto-reset.
    before = game_state(state)
    actors = available_actions.shape[0]
    games = actors // env.num_agents
    rng, step_key = jax.random.split(rng)
    keys = jax.random.split(step_key, games)
    moves = unbatchify(actions, env.agents, games, env.num_agents)
    moves = jax.tree.map(lambda lane: lane.squeeze(-1), moves)
    observations, after, rewards, dones, _ = jax.vmap(env.step)(keys, before, moves)
    reward = batchify(rewards, env.agents, actors).reshape(actors)
    done = batchify(dones, env.agents, actors).reshape(actors)
    info = (
        {}
        if metrics is None
        else metrics.episode_facts(before.score, rewards["__all__"], dones["__all__"])
    )
    next_state = after
    if runtime is not None:
        # Preserve the selected verdict on terminal turns before starting a new game.
        after = normalize_authority(after)
        roster, rows = acting if acting is not None else acting_players(before)
        selected = actions[rows].astype(jnp.int32)
        # Finish producing the physical boundary before reading the clue ledger.
        state, observations = _read_boundary(state, observations)
        next_state, update = state.advance(
            runtime,
            after,
            selected,
            available_actions[rows, selected].astype(jnp.bool_),
            dones["__all__"],
        )
        feedback = runtime.project_acting_metrics(update, roster)
        info.update(
            jax.tree.map(lambda value: value.swapaxes(0, 1).reshape(actors), feedback)
        )

    if runtime is not None and fixed_lambda is not None:
        # OBL needs the raw reward to apply this penalty exactly once on replay.
        info["env_reward"] = reward
        penalty = fixed_lambda * update.violations.astype(reward.dtype)
        reward = (reward.reshape(env.num_agents, games) - penalty).reshape(actors)
    return observations, next_state, reward, done, info, rng
