import jax
import jaxmarl
import jax.numpy as jnp
from typing import Tuple
from abc import ABC, abstractmethod
from jaxmarl.wrappers.baselines import JaxMARLWrapper
from functools import partial
import chex
from typing import List
from flax import struct

class BaseConventionVerifier(ABC):
 
    @staticmethod
    @abstractmethod
    def check_convention_applies(state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_conv_action_idxs(state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def check_own_hand_sampled_correctly(state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        raise NotImplementedError

    @classmethod
    def convention_action_taken(cls, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        conv_action_mask = cls.get_conv_action_idxs(state, **kwargs)
        return conv_action_mask[actions[cur_player_idx]]

    @classmethod
    def verify(
        cls,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs
    ) -> Tuple[bool, bool, bool, bool]:
        # check if convention applies
        convention_applies = cls.check_convention_applies(state, **kwargs)

        # check if convention action is taken
        convention_action_taken = cls.convention_action_taken(state, actions, **kwargs)

        # calculate convention stats
        convention_broken = jnp.logical_and(jnp.logical_not(convention_applies), convention_action_taken)
        convention_played = jnp.logical_and(convention_applies, convention_action_taken)
            
        return convention_applies, convention_played, convention_broken, convention_action_taken


@struct.dataclass
class BaseConventionEnvState:
    env_state: jaxmarl.environments.hanabi.hanabi_game.State

class BaseConventionRewardWrapper(JaxMARLWrapper):
    def __init__(self, env: jaxmarl.environments.hanabi.hanabi.HanabiEnv, r_mix: Tuple[float, float, float] = [0.0, 0.0, 0.0], verifiers: List[BaseConventionVerifier] = None, **kwargs):
        super().__init__(env)
        self.r_mix = r_mix
        self.verifiers = tuple(verifiers) if verifiers is not None else tuple()
        self.num_verifiers = len(self.verifiers)

    @partial(jax.jit, static_argnums=0)
    def reset(self, key: chex.PRNGKey, **kwargs) -> Tuple[chex.Array, BaseConventionEnvState]:
        obs, env_state = self._env.reset(key)
        state = BaseConventionEnvState(env_state)
        return obs, state

    @partial(jax.jit, static_argnums=0)
    def step(self, key: chex.PRNGKey, state: BaseConventionEnvState, action: jnp.ndarray, **kwargs) -> Tuple[chex.Array, BaseConventionEnvState, float, bool, dict]:
        actions_array = jnp.array([action[agent] for agent in self._env.agents])

        # Take union of all verifiers' convention stats
        convention_applies = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        convention_played = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        convention_broken = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        convention_action_taken = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        for i, verifier in enumerate(self.verifiers):
            ca, cp, cb, cat = verifier.verify(state.env_state, actions_array, **kwargs)
            convention_applies = convention_applies.at[i].set(ca)
            convention_played = convention_played.at[i].set(cp)
            convention_broken = convention_broken.at[i].set(cb)
            convention_action_taken = convention_action_taken.at[i].set(cat)
        convention_applies = jnp.any(convention_applies, axis=0)
        convention_played = jnp.any(convention_played, axis=0)
        convention_broken = jnp.any(convention_broken, axis=0)
        convention_action_taken = jnp.any(convention_action_taken, axis=0)

        convention_reward = (self.r_mix[0] * convention_applies + self.r_mix[1] * convention_played + self.r_mix[2] * convention_broken).squeeze()
        obs, env_state, reward, done, info = self._env.step(key, state.env_state, action)
        
        info["env_reward"] = self._batchify_floats(reward)
        info["convention_reward"] = convention_reward.repeat(self._env.num_agents)
        info["convention_applies"] = convention_applies.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_played"] = convention_played.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_broken"] = convention_broken.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_action_taken"] = convention_action_taken.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        shaped_reward = {agent: reward[agent] + convention_reward for agent in self._env.agents}
        shaped_reward["__all__"] = convention_reward + reward["__all__"]

        state = state.replace(env_state=env_state)
        
        return obs, state, shaped_reward, done, info

