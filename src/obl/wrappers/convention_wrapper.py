from __future__ import annotations

from functools import partial
from typing import Any, Dict, Tuple
import chex
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jaxmarl.environments.spaces import Box

from .base_wrapper import BaseEnvWrapper, DelegatingEnvStateMixin

@struct.dataclass
class ConventionEnvState(DelegatingEnvStateMixin):
    env_state: Any
    convention_index: jnp.ndarray  # int32 scalar (), or batched if vmapped


class ConventionEnvWrapper(BaseEnvWrapper):
    """
    Adds convention-based reward shaping + (optionally) appends a convention-id onehot
    to each agent observation.

    Key detail:
      - We MUST override observation_space(agent) to reflect the augmented obs size,
        because your code initialises networks using env.observation_space(...).shape.
    """

    def __init__(
        self,
        env,
        num_conventions: int = 1,
        onehot_id_in_obs: bool = True,
        *,
        verifier: Any | None = None,
        r_mix: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        super().__init__(env)
        self.num_conventions = int(num_conventions)
        self.verifier = verifier
        self.r_mix = tuple(float(x) for x in r_mix)

        # Only makes sense to append onehot if there is >1 convention.
        self._add_onehot = bool(onehot_id_in_obs) and (self.num_conventions > 1)

        # Build and expose augmented observation spaces.
        self.observation_spaces = self._build_observation_spaces()

    # -----------------------------
    # Observation space plumbing
    # -----------------------------
    def observation_space(self, agent: str):
        """Return the (possibly augmented) observation space for this agent."""
        return self.observation_spaces[agent]

    def _build_observation_spaces(self) -> Dict[str, Any]:
        if not self._add_onehot:
            return dict(self._env.observation_spaces)

        base_shape = self._env.observation_spaces[self._env.agents[0]].shape
        if isinstance(base_shape, tuple):
            if len(base_shape) != 1:
                raise ValueError(f"Expected 1D obs, got shape={base_shape}")
            base_dim = int(base_shape[0])
        else:
            base_dim = int(base_shape)

        new_dim = base_dim + self.num_conventions
        new_space = Box(low=0, high=1, shape=(new_dim,))

        return {agent: new_space for agent in self._env.agents}

    # -----------------------------
    # Obs augmentation
    # -----------------------------
    def _augment_obs(self, obs: Dict[str, jnp.ndarray], conv_idx: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        if not self._add_onehot:
            return obs

        conv_idx = jnp.asarray(conv_idx, dtype=jnp.int32)
        oh = jax.nn.one_hot(conv_idx, self.num_conventions, dtype=jnp.float32)

        out = {}
        for a in self._env.agents:
            obs_a = jnp.asarray(obs[a], dtype=jnp.float32)
            target_shape = obs_a.shape[:-1] + (self.num_conventions,)
            oh_a = jnp.broadcast_to(oh, target_shape)
            out[a] = jnp.concatenate([obs_a, oh_a], axis=-1)

        return out

    # -----------------------------
    # Convention index sampling / broadcast helpers
    # -----------------------------
    def _sample_conv_idx(self, key: chex.PRNGKey, shape=()) -> jnp.ndarray:
        if self.num_conventions <= 1:
            return jnp.zeros(shape, dtype=jnp.int32)
        return jax.random.randint(key, shape=shape, minval=0, maxval=self.num_conventions, dtype=jnp.int32)

    def _broadcast_to_agents(self, x: jnp.ndarray) -> jnp.ndarray:
        x = jnp.asarray(x)
        return jnp.broadcast_to(x, (self._env.num_agents,) + x.shape)

    def _unwrap_hanabi_state(self, wrapped_state: Any):
        s = wrapped_state
        for _ in range(8):
            if hasattr(s, "env_state"):
                s = s.env_state
            else:
                break
        return s

    # -----------------------------
    # JaxMARL API
    # -----------------------------
    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey, convention_index: jnp.ndarray = jnp.int32(-1), **kwargs: Any):
        key_env, key_conv = jax.random.split(key, 2)
        obs, env_state = self._env.reset(key_env, **kwargs)

        convention_index = jnp.asarray(convention_index, dtype=jnp.int32)
        sampled = self._sample_conv_idx(key_conv, shape=convention_index.shape)
        conv_idx = jax.lax.select(convention_index >= 0, convention_index, sampled)

        obs = self._augment_obs(obs, conv_idx)
        state = ConventionEnvState(env_state=env_state, convention_index=conv_idx)
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(self, key: chex.PRNGKey, state: ConventionEnvState, action, **kwargs: Any):
        key_env, key_conv = jax.random.split(key, 2)

        # --- verifier on pre-step state ---
        actions_array = jnp.stack([action[a] for a in self._env.agents], axis=0)

        if self.verifier is None:
            applies = jnp.asarray(0.0, dtype=jnp.float32)
            played  = jnp.asarray(0.0, dtype=jnp.float32)
            broken  = jnp.asarray(0.0, dtype=jnp.float32)
            taken   = jnp.asarray(0.0, dtype=jnp.float32)
            all_info = {}
        else:
            hanabi_state = self._unwrap_hanabi_state(state.env_state)
            applies, played, broken, taken, all_info = self.verifier.verify(
                hanabi_state,
                actions_array,
                convention_index=state.convention_index,
                **kwargs,
            )
            applies = jnp.asarray(applies, dtype=jnp.float32)
            played  = jnp.asarray(played,  dtype=jnp.float32)
            broken  = jnp.asarray(broken,  dtype=jnp.float32)
            taken   = jnp.asarray(taken,   dtype=jnp.float32)

        convention_reward = (
            self.r_mix[0] * applies
            + self.r_mix[1] * played
            + self.r_mix[2] * broken
        ).astype(jnp.float32)

        # --- step env ---
        obs, env_state, reward, done, info = self._env.step(key_env, state.env_state, action, **kwargs)

        env_done = jnp.asarray(done["__all__"], dtype=bool)
        env_done = jnp.broadcast_to(env_done, state.convention_index.shape)

        new_idx = self._sample_conv_idx(key_conv, shape=state.convention_index.shape)
        next_idx = jnp.where(env_done, new_idx, state.convention_index)

        # obs corresponds to next_state
        obs = self._augment_obs(obs, next_idx)

        next_state = ConventionEnvState(env_state=env_state, convention_index=next_idx)

        # --- info ---
        info = dict(info)
        info.update(
            {
                "env_reward": self._batchify_floats(reward),
                "convention_reward": self._broadcast_to_agents(convention_reward),
                "convention_applies": self._broadcast_to_agents(applies),
                "convention_played": self._broadcast_to_agents(played),
                "convention_broken": self._broadcast_to_agents(broken),
                "convention_action_taken": self._broadcast_to_agents(taken),

                "convention_index": self._broadcast_to_agents(state.convention_index),
                "next_convention_index": self._broadcast_to_agents(next_idx),
                "convention_resampled": self._broadcast_to_agents(env_done),

                "all_info": {k: self._broadcast_to_agents(v) for k, v in all_info.items()},
            }
        )

        # --- shaped reward ---
        shaped_reward = {agent: reward[agent] + convention_reward for agent in self._env.agents}
        shaped_reward["__all__"] = reward["__all__"] + convention_reward

        return obs, next_state, shaped_reward, done, info

