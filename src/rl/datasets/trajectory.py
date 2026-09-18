"""Replay recorded decks and actions into player-major training trajectories."""

from typing import NamedTuple

import chex
import jax
import jax.numpy as jnp
from jaxmarl import make
from jaxmarl.environments.hanabi import hanabi_game
from jaxmarl.environments.hanabi.hanabi import HanabiEnv


def batchify(x, agent_list):
    """Stack agent values in the environment's existing player order.

    Args:
        x: Mapping from agent names to array values.
        agent_list: Ordered names identifying the player axis.

    Returns:
        Array with a leading player axis and flattened remaining features.
    """

    # Stack agents in their established order before flattening the batch dimensions.
    x = jnp.stack([x[a] for a in agent_list])
    return x.reshape((len(agent_list), -1))


def unbatchify(x, agent_list):
    """Restore agent names to an array whose leading axis contains players.

    Args:
        x: Array in player order.
        agent_list: Ordered names identifying the player axis.

    Returns:
        Mapping from each agent name to its corresponding array slice.
    """

    # Restore the agent dimension before rebuilding the per-agent mapping.
    return {a: x[i] for i, a in enumerate(agent_list)}


class StepCarry(NamedTuple):
    """RNG and previous authority observation/state carried through replay."""

    rng: chex.PRNGKey  # Random number generator.
    prev_obs: dict  # Observation at previous timestep.
    prev_env_state: hanabi_game.State  # Current state of the environment.


class Transition(NamedTuple):
    """Player observations, recorded actions, and pre-action legal masks."""

    observations: chex.Array
    actions: chex.Array
    legal_actions: chex.Array


def make_trajectory_batcher(num_players: int):
    """Build a recorded-game replay callable for one fixed player topology.

    Args:
        num_players: Number of players in the recorded games.

    Returns:
        Callable mapping a random key, deck, and recorded actions to transitions.
    """

    # Construct the recorded-game environment once for this fixed player topology.
    hand_size = 5 if num_players <= 3 else 4
    env: HanabiEnv = make("hanabi", hand_size=hand_size, num_agents=num_players)

    def get_trajectory_batch(
        rng: chex.PRNGKey,
        deck: chex.Array,
        actions: chex.Array,
    ):
        """Replay one recorded game while preserving terminal observations.

        Args:
            rng: Random key used for environment stepping.
            deck: Complete deck of color/rank pairs before dealing.
            actions: Recorded actions with time and player axes.

        Returns:
            Transition arrays with time, player, and feature axes.
        """
        def _step(carry: StepCarry, step_actions: chex.Array):
            """Advance one recorded action and emit its pre-action inputs.

            Args:
                carry: Previous RNG, observation, and authority state.
                step_actions: Recorded actions for each player at this time.

            Returns:
                Updated replay carry and the recorded transition.
            """
            step_rng, _step_rng = jax.random.split(carry.rng)

            # Step env with selected actions.
            env_act = unbatchify(step_actions, env.agents)
            obs, env_state, reward, dones, infos = env.step_env(
                _step_rng, carry.prev_env_state, env_act
            )

            # Stay in terminal state if one is reached.
            reached_terminal = carry.prev_env_state.terminal
            env_state = jax.lax.cond(
                reached_terminal, lambda: carry.prev_env_state, lambda: env_state
            )
            obs = jax.lax.cond(reached_terminal, lambda: carry.prev_obs, lambda: obs)

            # Batchify observations, actions and legal actions.
            legal_moves = env.get_legal_moves(carry.prev_env_state)
            legal_moves_batched = batchify(legal_moves, env.agents)
            prev_obs_batched = batchify(carry.prev_obs, env.agents)
            act_batched = batchify(env_act, env.agents)

            # Create the carry/transition.
            new_carry = StepCarry(prev_obs=obs, prev_env_state=env_state, rng=step_rng)
            new_transition = Transition(
                observations=prev_obs_batched,  # (num_agents, obs_dim)
                actions=act_batched,  # (num_agents, 1)
                legal_actions=legal_moves_batched,  # (num_agents, num_moves)
            )
            return new_carry, new_transition

        # Seed one replay carry, then scan the recorded actions in time order.
        rng, _rng = jax.random.split(rng)
        init_obs, init_env_state = env.reset_from_deck_of_pairs(deck)
        init_carry = StepCarry(prev_obs=init_obs, prev_env_state=init_env_state, rng=_rng)
        _, trajectory_batch = jax.lax.scan(_step, init_carry, actions)
        return trajectory_batch  # (num_steps, num_players, -1)

    return get_trajectory_batch


@jax.jit
def transform_trajectory_batch(trajectory_batch, game_len_mask):
    """Arrange recorded trajectories and masks as batches of player sequences.

    Arrays change from ``(batch_size, max_game_len, num_players, features)``
    to ``(batch_size * num_players, max_game_len, features)``. The game-length
    mask changes from ``(batch_size, max_game_len)`` to
    ``(batch_size * num_players, max_game_len)`` in the same player order.

    Args:
        trajectory_batch: Batched transition arrays with game/time/player axes.
        game_len_mask: Boolean game/time mask excluding padded actions.

    Returns:
        Observations, actions, legal masks, and repeated game-length masks.
    """
    # Transform the trajectory batch data.
    obs_batch, act_batch, legal_moves_batch = jax.tree.map(
        lambda x: jnp.swapaxes(
            x,
            1,
            2,  # Swap max_game_len and num_players axes.
        ).reshape(-1, x.shape[1], x.shape[-1]),
        trajectory_batch,
    )

    # Repeat each game mask in the same player order as its trajectories.
    game_len_mask_batch = jnp.repeat(game_len_mask, trajectory_batch[0].shape[2], axis=0)
    return obs_batch, act_batch, legal_moves_batch, game_len_mask_batch
