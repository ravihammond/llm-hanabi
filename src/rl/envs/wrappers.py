from functools import partial
from flax import struct
import chex
import jax
import jax.numpy as jnp
from jaxmarl.wrappers.baselines import JaxMARLWrapper, LogEnvState
from jaxmarl.environments.multi_agent_env import MultiAgentEnv, State
from typing import Any, Tuple, Union


class ConvLogWrapper(JaxMARLWrapper):
    """Log the episode returns and lengths.
    NOTE for now for envs where agents terminate at the same time.
    """

    def __init__(self, env: MultiAgentEnv, replace_info: bool = False):
        """Configure episode logging around the supplied environment.

        Args:
            env: Environment supplying agent and action dimensions.
            replace_info: Whether to replace underlying diagnostics with episode metrics.
        """

        # Retain the existing information and argument-forwarding settings.
        super().__init__(env)
        self.replace_info = replace_info

    @partial(jax.jit, static_argnums=(0,))
    def reset(
        self, key: chex.PRNGKey, convention: jnp.ndarray
    ) -> Tuple[chex.Array, State]:
        """Reset authority and initialize the existing episode accumulators.

        Args:
            key: Random key forwarded to the environment operation.
            convention: Convention encoding passed through the legacy reset interface.

        Returns:
            Initial observations and wrapped logging state.
        """

        # Forward reset inputs before creating zeroed return and length arrays.
        obs, env_state = self._env.reset(key, convention)
        state = LogEnvState(
            env_state,
            jnp.zeros((self._env.num_agents,)),
            jnp.zeros((self._env.num_agents,)),
            jnp.zeros((self._env.num_agents,)),
            jnp.zeros((self._env.num_agents,)),
        )
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: LogEnvState,
        action: Union[int, float],
    ) -> Tuple[chex.Array, LogEnvState, float, bool, dict]:
        """Advance authority and update completed-episode logging fields.

        Args:
            key: Random key forwarded to the environment operation.
            state: Current logging state containing authority and episode accumulators.
            action: Action input forwarded to the wrapped environment.

        Returns:
            Next observations, logging state, rewards, done flags, and info.
        """

        # Accumulate rewards and lengths before resetting finished lanes and publishing metrics.
        obs, env_state, reward, done, info = self._env.step(
            key, state.env_state, action
        )
        ep_done = done["__all__"]
        new_episode_return = state.episode_returns + self._batchify_floats(reward)
        new_episode_length = state.episode_lengths + 1
        state = LogEnvState(
            env_state=env_state,
            episode_returns=new_episode_return * (1 - ep_done),
            episode_lengths=new_episode_length * (1 - ep_done),
            returned_episode_returns=state.returned_episode_returns * (1 - ep_done)
            + new_episode_return * ep_done,
            returned_episode_lengths=state.returned_episode_lengths * (1 - ep_done)
            + new_episode_length * ep_done,
        )
        if self.replace_info:
            info = {}
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["returned_episode"] = jnp.full((self._env.num_agents,), ep_done)
        return obs, state, reward, done, info


class ConventionRewardLogWrapper(JaxMARLWrapper):
    """Log returns while forwarding convention reward-shaping step arguments."""

    def __init__(
        self,
        env: MultiAgentEnv,
        replace_info: bool = False,
        *,
        forward_adaptive_constraint_lambda: bool = True,
    ):
        """Configure episode logging around the supplied environment.

        Args:
            env: Environment supplying agent and action dimensions.
            replace_info: Whether to replace underlying diagnostics with episode metrics.
            forward_adaptive_constraint_lambda: Whether the wrapped step accepts the adaptive multiplier.
        """

        # Retain the existing information and argument-forwarding settings.
        super().__init__(env)
        self.replace_info = replace_info
        self.forward_adaptive_constraint_lambda = forward_adaptive_constraint_lambda

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey, **kwargs) -> Tuple[chex.Array, State]:
        """Reset authority and initialize the existing episode accumulators.

        Args:
            key: Random key forwarded to the environment operation.
            **kwargs: Additional arguments passed to the wrapped reset method.

        Returns:
            Initial observations and wrapped logging state.
        """

        # Forward reset inputs before creating zeroed return and length arrays.
        obs, env_state = self._env.reset(key, **kwargs)
        state = LogEnvState(
            env_state,
            jnp.zeros((self._env.num_agents,)),
            jnp.zeros((self._env.num_agents,)),
            jnp.zeros((self._env.num_agents,)),
            jnp.zeros((self._env.num_agents,)),
        )
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: LogEnvState,
        action: Union[int, float],
        adaptive_constraint_lambda: Any = jnp.array(0.0),
    ) -> Tuple[chex.Array, LogEnvState, float, bool, dict]:
        """Advance authority and update completed-episode logging fields.

        Args:
            key: Random key forwarded to the environment operation.
            state: Current logging state containing authority and episode accumulators.
            action: Action input forwarded to the wrapped environment.
            adaptive_constraint_lambda: Current multiplier forwarded when configured.

        Returns:
            Next observations, logging state, rewards, done flags, and info.
        """

        # Accumulate rewards and lengths before resetting finished lanes and publishing metrics.
        if self.forward_adaptive_constraint_lambda:
            obs, env_state, reward, done, info = self._env.step(
                key,
                state.env_state,
                action,
                adaptive_constraint_lambda=adaptive_constraint_lambda,
            )
        else:
            obs, env_state, reward, done, info = self._env.step(
                key, state.env_state, action
            )
        ep_done = done["__all__"]
        new_episode_return = state.episode_returns + self._batchify_floats(reward)
        new_episode_length = state.episode_lengths + 1
        state = LogEnvState(
            env_state=env_state,
            episode_returns=new_episode_return * (1 - ep_done),
            episode_lengths=new_episode_length * (1 - ep_done),
            returned_episode_returns=state.returned_episode_returns * (1 - ep_done)
            + new_episode_return * ep_done,
            returned_episode_lengths=state.returned_episode_lengths * (1 - ep_done)
            + new_episode_length * ep_done,
        )
        if self.replace_info:
            info = {}
        info["returned_episode_returns"] = state.returned_episode_returns
        info["returned_episode_lengths"] = state.returned_episode_lengths
        info["returned_episode"] = jnp.full((self._env.num_agents,), ep_done)
        return obs, state, reward, done, info
