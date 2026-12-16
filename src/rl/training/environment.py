"""Run batched Hanabi with optional feedback from the selected-action tracker."""

from typing import Any

import jax
import jax.numpy as jnp
import jaxmarl
from jaxmarl.wrappers.baselines import LogWrapper

from rl.envs.rollout import batchify, unbatchify
from rl.game.authority_state import normalize_authority


def build_environment(config: Any):
    """Build the game and select its optional tracker before tracing.

    Args:
        config: Validated training settings.

    Returns:
        Logged environment and the selected-action runtime, if requested.
    """
    # Keep ordinary runs independent of both convention implementations.
    game = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    runtime = None
    if config["VERIFIER_TYPE"] == "h-group":
        from rl.conventions.h_group import HGroupRuntime

        runtime = HGroupRuntime.from_environment(game)
    return LogWrapper(game), runtime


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


def logged_state(state):
    """Return the logged Hanabi state carried by either training mode.

    Args:
        state: A logged state or its HSM training record.

    Returns:
        The existing JAXMARL logging record.
    """
    # The state structure is fixed at trace time, including for imagined games.
    return state.env_state if hasattr(state, "hsm_state") else state


def reset_environment(env, runtime, game_seed_keys):
    """Deal the initial games and optionally initialize their trackers.

    Args:
        env: Logged Hanabi environment.
        runtime: Selected-action runtime or None.
        game_seed_keys: One dynamic reset key per game.

    Returns:
        Observations and initial runner environment state.
    """
    # Normalize authority counters before binding them to the tracker.
    observations, state = jax.vmap(env.reset)(game_seed_keys)
    if runtime is not None:
        from rl.conventions.h_group import HGroupTrainingState

        state = state.replace(env_state=normalize_authority(state.env_state))
        state = HGroupTrainingState(state, runtime.initialize(state.env_state))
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


def step_environment(
    env, runtime, state, actions, available_actions, rng, fixed_lambda, acting=None
):
    """Advance real games and project the selected feedback into actor order.

    Args:
        env: Logged Hanabi environment.
        runtime: Selected-action runtime or None.
        state: Current logged state with optional tracker.
        actions: Selected actions in flattened actor order.
        available_actions: Legal action masks in flattened actor order.
        rng: Runtime key after policy sampling.
        fixed_lambda: Optional fixed training penalty.
        acting: Roster and actor indices already computed for policy overrides.

    Returns:
        Observations, state, actor rewards, done flags, feedback and next key.
    """
    # Split once per batch and let the game own legal transitions and auto-reset.
    logged = logged_state(state)
    actors = available_actions.shape[0]
    games = actors // env.num_agents
    rng, step_key = jax.random.split(rng)
    keys = jax.random.split(step_key, games)
    moves = unbatchify(actions, env.agents, games, env.num_agents)
    moves = jax.tree.map(lambda lane: lane.squeeze(-1), moves)
    observations, after, rewards, dones, info = jax.vmap(env.step)(keys, logged, moves)
    reward = batchify(rewards, env.agents, actors).reshape(actors)
    done = batchify(dones, env.agents, actors).reshape(actors)
    next_state = after
    if runtime is not None:
        # Preserve the selected verdict on terminal turns before starting a new game.
        before = logged.env_state
        after = after.replace(env_state=normalize_authority(after.env_state))
        roster, rows = acting if acting is not None else acting_players(before)
        selected = actions[rows].astype(jnp.int32)
        update = runtime.step_selected(
            state.hsm_state,
            before,
            after.env_state,
            selected,
            available_actions[rows, selected].astype(jnp.bool_),
            dones["__all__"],
        )
        next_state = state.replace(env_state=after, hsm_state=update.next_state)
        info.update(runtime.project_acting_metrics(update, roster))

    # Keep the game's score available independently of any training objective.
    metrics = jax.tree.map(lambda value: value.swapaxes(0, 1).reshape(actors), info)
    metrics["env_reward"] = reward
    if runtime is not None and fixed_lambda is not None:
        # One game verdict applies equally to all roster rows for that game.
        penalty = fixed_lambda * update.violations.astype(reward.dtype)
        reward = (reward.reshape(env.num_agents, games) - penalty).reshape(actors)
    return observations, next_state, reward, done, metrics, rng
