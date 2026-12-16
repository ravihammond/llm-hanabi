"""Collect game-legal HDR actions and feedback from real Hanabi turns."""

from typing import NamedTuple

import distrax
import jax

from rl.envs.rollout import batchify
from rl.training.environment import fixed_penalty, logged_state, step_environment


class Transition(NamedTuple):
    """Per-actor learning data and feedback for one turn."""

    done: jax.Array
    action: jax.Array
    value: jax.Array
    reward: jax.Array
    log_prob: jax.Array
    obs: jax.Array
    hand: jax.Array
    avail_actions: jax.Array
    info: dict | None


def build_environment_step(config, env, runtime):
    """Bind the game and optional tracker for one HDR rollout.

    Args:
        config: Training dimensions and constraint settings.
        env: Logged Hanabi environment.
        runtime: Selected-action tracker for explicit HSM training.

    Returns:
        Scan body for collecting a real trajectory.
    """
    # Resolve the penalty once for all turns in this rollout.
    actors = config["NUM_ACTORS"]
    penalty = fixed_penalty(config)

    def collect_turn(runner, unused):
        """Sample a legal policy action and advance each real game once.

        Args:
            runner: Actor, game state, recurrent carry, controller and random key.
            unused: Empty scan input.

        Returns:
            Updated runner and the training data observed on this turn.
        """
        # Use only the game's legal actions when evaluating the actor.
        actor, state, _, observations, done, hidden, controller, rng = runner
        game = logged_state(state).env_state
        legal = jax.vmap(env.get_legal_moves)(game)
        available = jax.lax.stop_gradient(batchify(legal, env.agents, actors))
        obs = batchify(observations, env.agents, actors)
        hand = game.player_hands.swapaxes(0, 1).reshape((actors, -1))
        inputs = (obs[None], hand[None], done[None], available[None])
        next_hidden, logits, value = actor.apply_fn(actor.params, hidden, inputs)
        policy = distrax.Categorical(logits[0])

        # Restore agent order before advancing the game and recording feedback.
        rng, sample_key = jax.random.split(rng)
        action = policy.sample(seed=sample_key)
        next_obs, next_state, reward, next_done, info, rng = step_environment(
            env, runtime, state, action, available, rng, penalty
        )

        # Keep game and tracker state in the carry, outside the optimization batch.
        transition = Transition(
            done,
            action,
            value[0],
            reward,
            policy.log_prob(action),
            obs,
            hand,
            available,
            info,
        )
        runner = (
            actor,
            next_state,
            action,
            next_obs,
            next_done,
            next_hidden,
            controller,
            rng,
        )
        return runner, transition

    return collect_turn
