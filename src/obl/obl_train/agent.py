from __future__ import annotations

from typing import Any, Tuple

import distrax
import jax
import jax.numpy as jnp

from networks import ActorCritic


class Agent:
    """Batched policy wrapper for the ActorCritic network.

    The Agent is designed for batched evaluation, where we have
    B = num_envs * num_agents actors in parallel.

    Shapes:
        hidden_state_LBW_: (L, B, W)
        obs_BO:            (B, O)
        hand_BY:           (B, Y)
        done_B:            (B,)
        legal_moves_BA:  (B, A)
    """

    def __init__(self, config: dict, env: Any, params) -> None:
        self._env = env
        self._config = config
        action_dim = self._env.action_space(env.agents[0]).n
        self._network = ActorCritic(action_dim, config=config)
        self._params = params
        self._num_envs = config["NUM_EVAL_EPISODES"]
        self._num_agents = self._env.num_agents
        self._num_actors = self._num_envs * self._num_agents

    def act(
        self,
        rng: jax.Array,
        hanabi_state_E: jnp.ndarray,
        obs_BO: jnp.ndarray,
        hidden_state_LBW_: jnp.ndarray,
        done_B: jnp.ndarray,
        legal_moves_BA: jnp.ndarray,
    ) -> Tuple[jax.Array, jnp.ndarray, jnp.ndarray]:
        # Hand encoding (minus deck/knowledge usage)
        # Hands: (E, P, H, C, R)
        hand_EPHCR = hanabi_state_E.player_hands
        hand_BHX = hand_EPHCR.swapaxes(0, 1).reshape(
            (self._num_actors, hand_EPHCR.shape[2], -1)
        )
        hand_BY = hand_BHX.reshape((self._num_actors, -1))

        ac_in_1B_ = (
            obs_BO[None],
            hand_BY[None],
            done_B[None],
            legal_moves_BA[None]
        )

        rng, act_rng = jax.random.split(rng)

        # (params, hidden_state_LBW_, (obs_1BO, hand_1BY, done_1B, avail_1BA))
        next_hidden_state_LBW_, action_logits_1BA, _ = self._network.apply(
            self._params,
            hidden_state_LBW_,
            ac_in_1B_,
        )

        # Drop the time dimension: (1, B, A) -> (B, A)
        action_logits_BA = action_logits_1BA.squeeze(0)

        # Greedy vs stochastic selection.
        if self._config["TRAIN_POLICY"] and self._config["GREEDY_EVAL"]:
            action_B = jnp.argmax(action_logits_BA, axis=-1)
        else:
            pi_B = distrax.Categorical(logits=action_logits_BA)
            action_B = pi_B.sample(seed=act_rng)

        return rng, next_hidden_state_LBW_, action_B

    def init_hidden_state(self, num_actors) -> jnp.ndarray:
        """Initialise ActorCritic hidden state in (L, B, W) format."""
        return ActorCritic.initialize_hidden_state(
            self._config["RNN"],
            self._config["NUM_RNN_LAYERS"],
            num_actors,
            self._config["LAYER_WIDTH"],
        )
