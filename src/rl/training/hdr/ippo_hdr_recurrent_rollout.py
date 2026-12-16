"""Collect recurrent HDR trajectories and bootstrap the final critic value."""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState

from rl.envs.rollout import batchify
from rl.training.environment import step_environment


class RecurrentState(NamedTuple):
    """All learning state that continues across rollouts and allocations."""

    actor: TrainState
    games: Any
    observations: dict[str, jax.Array]
    done: jax.Array
    hidden: tuple[jax.Array, jax.Array]
    rng: jax.Array


class Transition(NamedTuple):
    """Experience for one time step, with the reset flags before the action."""

    done: jax.Array
    action: jax.Array
    value: jax.Array
    reward: jax.Array
    log_prob: jax.Array
    obs: jax.Array
    info: dict[str, jax.Array]
    avail_actions: jax.Array


def build_environment_step(config, env, metrics):
    """Bind the recurrent actor's rollout geometry.

    Args:
        config: Numbers of games and actor lanes.
        env: Raw Hanabi authority for training.
        metrics: Selected game measurements for each real turn.

    Returns:
        A scan body advancing all training games at once.
    """
    # Keep lanes in roster order regardless of each game's shuffled seats.
    agents, actors = env.agents, config.num_actors

    def step(state, unused):
        """Sample actions and advance the game and its recurrent memory.

        Args:
            state: Current learner, games, actor memory and key.
            unused: The rollout has no input sequence.

        Returns:
            The next state and one aligned transition for PPO.
        """
        # Sample with the same key split and legal moves as the original actor.
        del unused
        rng, action_key = jax.random.split(state.rng)
        legal = jax.vmap(env.get_legal_moves)(state.games)
        legal = jax.lax.stop_gradient(batchify(legal, agents, actors))
        observations = batchify(state.observations, agents, actors)
        inputs = (observations[None], state.done[None], legal[None])
        hidden, policy, value = state.actor.apply_fn(
            state.actor.params, state.hidden, inputs
        )
        actions = policy.sample(seed=action_key)

        # The same game step handles seating, raw scores and resets in both PPO trainers.
        obs, games, reward, done, info, rng = step_environment(
            env, None, state.games, actions[0], legal, rng, None, metrics=metrics
        )
        transition = Transition(
            done=state.done,
            action=actions[0],
            value=value[0],
            reward=reward,
            log_prob=policy.log_prob(actions)[0],
            obs=observations,
            info=info,
            avail_actions=legal,
        )
        return RecurrentState(state.actor, games, obs, done, hidden, rng), transition

    return step


def bootstrap_value(config, env, state):
    """Predict the critic value after the last sampled action.

    Args:
        config: Recurrent training dimensions.
        env: Hanabi action and observation spaces.
        state: Last rollout state including recurrent memory.

    Returns:
        One bootstrap value per recurrent actor lane.
    """
    # This forward pass only needs the critic, so keep the original all-ones mask.
    obs = batchify(state.observations, env.agents, config.num_actors)
    legal = jnp.ones((config.num_actors, env.action_space(env.agents[0]).n))
    inputs = (obs[None], state.done[None], legal)
    _, _, value = state.actor.apply_fn(state.actor.params, state.hidden, inputs)
    return value[0]
