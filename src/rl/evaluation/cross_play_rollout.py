"""Play complete games with the deployment actor and static metric choices."""

from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from rl.game.game_seed import runtime_key_from_game_seed_key
from rl.metrics.episodes import completed_game, reduce_games
from rl.metrics.selection import BEHAVIOUR


class CrossPlayContext(NamedTuple):
    """Static environment, policy, and measurement choices shared across games."""

    env: Any
    agent: Any
    verifier: Any
    config: Any
    conv_idx: int
    measurements: frozenset[str] | None = None


class Game(NamedTuple):
    """Current game and the measurements needed after its final turn."""

    key: Any
    done: Any
    state: Any
    observations: Any
    hidden: Any
    counts: dict


def _actions(context, parameters, game):
    """Advance each agent's memory in roster order.

    Args:
        context: Static deployment policy and environment.
        parameters: One policy parameter tree per player.
        game: Current observations and recurrent memory.

    Returns:
        Remaining random key, actions and updated memory.
    """
    # Only historical checkpoints impose additional restrictions on legal moves.
    env = context.env
    state = game.state if context.verifier is None else game.state.env_state
    legal = env.get_legal_moves(state)
    if context.verifier is not None:
        legal = context.verifier.get_available_actions(
            env.agents, state, legal, context.config["CONV_PI_INJECTION"]
        )

    # Preserve the original key order even when several seats share weights.
    key = game.key
    actions, hidden = {}, []
    for index, player in enumerate(env.agents):
        key, action_key = jax.random.split(key)
        memory, action = context.agent.act(
            parameters[index],
            game.observations[player][None],
            jnp.array([game.done]),
            legal[player][None],
            game.hidden[index],
            action_key,
        )
        actions[player] = action[0]
        hidden.append(memory)
    return key, actions, hidden


def _legacy_totals(context, counts, reward, info):
    """Preserve archived reward and convention measurements.

    Args:
        context: Historical evaluation settings.
        counts: Current episode statistics.
        reward: Recorded reward dictionary from the wrapper.
        info: Archived convention evidence.

    Returns:
        Statistics including the selected historical action.
    """
    # Some archived reports requested just one verifier column.
    if context.conv_idx > -1:
        info = jax.tree.map(lambda value: value[:, context.conv_idx], info["all_info"])
    updated = dict(counts, reward=counts["reward"] + reward["__all__"])
    if context.conv_idx < 0:
        return updated
    updated["steps"] += 1
    for name in ("applies", "played", "broken", "action_taken"):
        updated[name] += info[f"convention_{name}"].mean()
    return updated


def _rollout_step(context, parameters, game):
    """Choose one move, update enabled counters and advance Hanabi.

    Args:
        context: Static game dependencies.
        parameters: Per-player policy parameters.
        game: State before the current action.

    Returns:
        State ready for the next turn or terminal reduction.
    """
    # Behaviour uses the player's information before any cards are revealed.
    key, actions, hidden = _actions(context, parameters, game)
    counts = game.counts
    if "plays" in counts or "previous" in counts:
        from rl.metrics.behaviour import observe_action

        counts = observe_action(counts, game.state, jnp.stack(list(actions.values())))

    key, step_key = jax.random.split(key)
    if context.verifier is None:
        # A single game stops before auto-reset. Read the actual terminal score
        # and final life count without constructing a replacement deal.
        move_key, _ = jax.random.split(step_key)
        obs, state, _, done, _ = context.env.step_env(move_key, game.state, actions)
    else:
        obs, state, rewards, done, info = context.env.step(
            step_key, game.state, actions
        )
        counts = _legacy_totals(context, counts, rewards, info)
    return Game(key, done["__all__"], state, obs, hidden, counts)


def _offline_results(game):
    """Read a requested historical column or just the raw terminal score.

    Args:
        game: Completed game with any archived verifier totals.

    Returns:
        Score and the selected historical verdict frequencies, when available.
    """
    # Plain and HSM checkpoints share the same physical game authority.
    counts = game.counts
    if "reward" not in counts:
        return {"score": game.state.score.astype(jnp.float32)}
    results = {"score": counts["reward"]}
    if "steps" in counts:
        taken = counts["action_taken"] + 1e-10
        results.update(
            applies=counts["applies"] / counts["steps"],
            played=counts["played"] / taken,
            broken=counts["broken"] / taken,
            action_taken=taken,
        )
    return results


def _play_game(context, key, parameters):
    """Play one seeded deal with fresh recurrent memory.

    Args:
        context: Static environment and policy.
        key: Public Game Seed key.
        parameters: Policy weights in roster order.

    Returns:
        Requested terminal facts, or the archived standalone result.
    """
    # A reset key determines the deck and seating. Runtime keys never change it.
    env = context.env
    observations, state = env.reset(key)
    memory = [context.agent.initialize_carry(1) for _ in parameters]
    names = context.measurements
    counts = {}
    if names and names & BEHAVIOUR:
        from rl.metrics.behaviour import initial_counts

        counts = initial_counts(names, env)
    if context.verifier is not None:
        counts["reward"] = 0.0
        if context.conv_idx >= 0:
            counts.update(
                steps=0, applies=0.0, played=0.0, broken=0.0, action_taken=0.0
            )

    initial = Game(
        runtime_key_from_game_seed_key(key), False, state, observations, memory, counts
    )
    step = partial(_rollout_step, context, parameters)
    game = jax.lax.while_loop(lambda current: ~current.done, step, initial)
    if context.measurements is None:
        return _offline_results(game)

    # The final action has no successor and needs no space in the report.
    facts = completed_game(names, game.state)
    facts.update(
        {key: value for key, value in game.counts.items() if key != "previous"}
    )
    return facts


def make_joint_policy_evaluator(context):
    """Bind static rollout dependencies once before vectorising games.

    Args:
        context: Environment, agent and chosen measurements.

    Returns:
        JIT evaluator taking dynamic Game Seed keys and current parameters.
    """
    # A roster shares its parameters across the entire batch of independent deals.
    play = jax.vmap(partial(_play_game, context), (0, None))
    if context.measurements is None:
        return jax.jit(jax.vmap(play, (0, 0)))

    @jax.jit
    def evaluate(keys, parameters):
        """Return a compact summary from all games for one roster.

        Args:
            keys: Batch of public Game Seed keys.
            parameters: Current parameters for each player.

        Returns:
            Requested aggregates and their shared counts.
        """
        # Reduce before returning to Python, including any large action matrices.
        games = play(keys, parameters)
        perfect = context.env.num_colors * context.env.num_ranks
        return reduce_games(context.measurements, games, perfect)

    return evaluate
