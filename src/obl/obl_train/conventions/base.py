import jax
import jaxmarl
import jax.numpy as jnp
from typing import Tuple
from abc import ABC, abstractmethod
from jaxmarl.wrappers.baselines import JaxMARLWrapper
from functools import partial
import chex
from typing import List, Union
from flax import struct

N_ACTIONS = 21

class BaseConventionVerifier(ABC):
 
    @abstractmethod
    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        raise NotImplementedError

    @abstractmethod
    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        raise NotImplementedError

    # @abstractmethod
    # def check_own_hand_sampled_correctly(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
    #     raise NotImplementedError

    def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        conv_action_mask = self.get_conv_action_idxs(state, **kwargs)
        return conv_action_mask[actions[cur_player_idx]]
 
    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs
    ) -> Tuple[bool, bool, bool, bool]:
        # check if convention applies
        convention_applies = self.check_convention_applies(state, **kwargs)

        # check if convention action is taken
        convention_action_taken = self.convention_action_taken(state, actions, **kwargs)

        # calculate convention stats
        convention_broken = jnp.logical_and(jnp.logical_not(convention_applies), convention_action_taken)
        convention_played = jnp.logical_and(convention_applies, convention_action_taken)
            
        return convention_applies, convention_played, convention_broken, convention_action_taken, {}

    def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
        def _unset_conv_action(avail_actions):
            conv_action_idxs = self.get_conv_action_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.logical_and(avail_actions[agent], jnp.logical_not(conv_action_idxs)).astype(jnp.float32)
            return new_avail_actions
        def _set_hint_action_only_if_conv_applies(avail_actions):
            conv_action_idxs = self.get_conv_action_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.zeros_like(avail_actions[agent], dtype=jnp.float32) # set all actions to False
                new_avail_actions[agent] = jnp.logical_or(new_avail_actions[agent], conv_action_idxs).astype(jnp.float32)
            return new_avail_actions

        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: avail_actions, lambda: _unset_conv_action(avail_actions))
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_hint_action_only_if_conv_applies(avail_actions), lambda: avail_actions)
        
        return avail_actions

    def get_conv_action_idxs_for_loss(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        actions_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        convention_applies = self.check_convention_applies(state, **kwargs)
        conv_action_idxs = self.get_conv_action_idxs(state, **kwargs)
        actions_idxs = jax.lax.cond(convention_applies, lambda: conv_action_idxs, lambda: actions_idxs)
        return actions_idxs

    # def hand_sampled_correctly(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
    #     return self.check_own_hand_sampled_correctly(state, **kwargs)

class UnionConventionVerifier:
    def __init__(self, verifiers: List[BaseConventionVerifier]):
        self.verifiers = tuple(verifiers)
        self.num_verifiers = len(self.verifiers)

    def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions_array: jnp.ndarray, **kwargs) -> Tuple[bool, bool, bool, bool]:
        convention_applies = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        convention_played = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        convention_broken = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        convention_action_taken = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        for i, verifier in enumerate(self.verifiers):
            ca, cp, cb, cat, _ = verifier.verify(state, actions_array, **kwargs)
            convention_applies = convention_applies.at[i].set(ca)
            convention_played = convention_played.at[i].set(cp)
            convention_broken = convention_broken.at[i].set(cb)
            convention_action_taken = convention_action_taken.at[i].set(cat)
        convention_applies_any = jnp.any(convention_applies, axis=0)
        convention_played_any = jnp.any(convention_played, axis=0)
        convention_broken_any = jnp.any(convention_broken, axis=0)
        convention_action_taken_any = jnp.any(convention_action_taken, axis=0)
        all_info = {
            "convention_applies": convention_applies,
            "convention_played": convention_played,
            "convention_broken": convention_broken,
            "convention_action_taken": convention_action_taken,
        }
        return convention_applies_any, convention_played_any, convention_broken_any, convention_action_taken_any, all_info

    # return the action indexes of conventions that apply
    def get_conv_action_idxs_for_loss(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        for verifier in self.verifiers:
            action_idxs = jnp.logical_or(action_idxs, verifier.get_conv_action_idxs_for_loss(state, **kwargs))
        return action_idxs

    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        for verifier in self.verifiers:
            action_idxs = jnp.logical_or(action_idxs, verifier.get_conv_action_idxs(state, **kwargs))
        return action_idxs

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        convention_applies_all = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        for i, verifier in enumerate(self.verifiers):
            convention_applies_i = verifier.check_convention_applies(state, **kwargs)
            convention_applies_all = convention_applies_all.at[i].set(convention_applies_i)
        return jnp.any(convention_applies_all, axis=0)

    def check_convention_applies_all(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        convention_applies_all = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        for i, verifier in enumerate(self.verifiers):
            convention_applies_i = verifier.check_convention_applies(state, **kwargs)
            convention_applies_all = convention_applies_all.at[i].set(convention_applies_i)
        return convention_applies_all

    # not applicable? -- and not used in training
    def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> jnp.ndarray:
        convention_action_taken_all = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        for i, verifier in enumerate(self.verifiers):
            convention_action_taken_i = verifier.convention_action_taken(state, actions, **kwargs)
            convention_action_taken_all = convention_action_taken_all.at[i].set(convention_action_taken_i)
        return convention_action_taken_all

    def get_available_actions(self, agents, state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: jnp.ndarray, mask_type: str, **kwargs) -> jnp.ndarray:
        
        if "IF" in mask_type:
            for verifier in self.verifiers:
                avail_actions = verifier.get_available_actions(agents, state, avail_actions, mask_type="IF", **kwargs)
        
        if "FI" in mask_type:
            # Preserve the incoming legal mask (possibly already IF-masked)
            base_avail = avail_actions

            # Build union of FI masks for only the conventions that apply
            union_mask = {agent: jnp.zeros_like(base_avail[agent], dtype=jnp.bool_) for agent in agents}
            any_applies = jnp.array(False)

            for verifier in self.verifiers:
                applies_i = verifier.check_convention_applies(state, **kwargs)
                any_applies = jnp.logical_or(any_applies, applies_i)

                # This returns either "conv-only" (if applies) or base_avail (if not applies),
                # so we MUST gate it by applies_i to avoid accidentally OR-ing in base_avail.
                fi_out = verifier.get_available_actions(agents, state, base_avail, mask_type="FI", **kwargs)

                for agent in agents:
                    fi_mask_i = fi_out[agent].astype(jnp.bool_)
                    union_mask[agent] = jnp.logical_or(union_mask[agent], jnp.logical_and(applies_i, fi_mask_i))

            # If none apply: return base_avail unchanged. If any apply: restrict to union_mask (and keep legality).
            out = {}
            for agent in agents:
                base_bool = base_avail[agent].astype(jnp.bool_)
                out_bool = jax.lax.cond(
                    any_applies,
                    lambda: jnp.logical_and(base_bool, union_mask[agent]),
                    lambda: base_bool,
                )
                out[agent] = out_bool.astype(jnp.float32)

        

            # agent0 = agents[0]
            # jax.debug.print(
            #     "FI any_applies={} union_count={} union_idxs={} out={}",
            #     any_applies,
            #     union_mask[agent0].sum(),
            #     jnp.nonzero(union_mask[agent0], size=N_ACTIONS, fill_value=-1)[0],
            #     out[agent0],
            # )

            avail_actions = out

        
        return avail_actions # NOTE: if avail_actions is empty set, what to do??

    # def hand_sampled_correctly(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> jnp.ndarray:
    #     hand_sampled_correctly_all = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
    #     for i, verifier in enumerate(self.verifiers):
    #         hand_sampled_correctly_i = verifier.hand_sampled_correctly(state, actions, **kwargs)
    #         hand_sampled_correctly_all = hand_sampled_correctly_all.at[i].set(hand_sampled_correctly_i)
    #     return hand_sampled_correctly_all
    # def check_own_hand_sampled_correctly(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
    #     check_own_hand_sampled_correctly_all = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
    #     for i, verifier in enumerate(self.verifiers):
    #         check_own_hand_sampled_correctly_i = verifier.check_own_hand_sampled_correctly(state, **kwargs)
    #         check_own_hand_sampled_correctly_all = check_own_hand_sampled_correctly_all.at[i].set(check_own_hand_sampled_correctly_i)
    #     return check_own_hand_sampled_correctly_all

@struct.dataclass
class BaseConventionEnvState:
    env_state: jaxmarl.environments.hanabi.hanabi_game.State

class BaseConventionRewardWrapper(JaxMARLWrapper):
    def __init__(self, env: jaxmarl.environments.hanabi.hanabi.HanabiEnv, r_mix: Tuple[float, float, float] = [0.0, 0.0, 0.0], verifier: Union[BaseConventionVerifier, UnionConventionVerifier] = None, **kwargs):
        super().__init__(env)
        self.r_mix = r_mix
        self.verifier = verifier

    @partial(jax.jit, static_argnums=0)
    def reset(self, key: chex.PRNGKey, **kwargs) -> Tuple[chex.Array, BaseConventionEnvState]:
        obs, env_state = self._env.reset(key)
        state = BaseConventionEnvState(env_state)
        return obs, state

    @partial(jax.jit, static_argnums=0)
    def step(self, key: chex.PRNGKey, state: BaseConventionEnvState, action: jnp.ndarray, **kwargs) -> Tuple[chex.Array, BaseConventionEnvState, float, bool, dict]:
        actions_array = jnp.array([action[agent] for agent in self._env.agents])

        convention_applies, convention_played, convention_broken, convention_action_taken, all_info = self.verifier.verify(state.env_state, actions_array, **kwargs)
        convention_reward = (self.r_mix[0] * convention_applies + self.r_mix[1] * convention_played + self.r_mix[2] * convention_broken).squeeze()
        obs, env_state, reward, done, info = self._env.step(key, state.env_state, action)
        
        info["env_reward"] = self._batchify_floats(reward)
        info["convention_reward"] = convention_reward.repeat(self._env.num_agents)
        info["convention_applies"] = convention_applies.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_played"] = convention_played.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_broken"] = convention_broken.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_action_taken"] = convention_action_taken.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        # Expose per-verifier (unreduced) convention stats without overwriting the reduced scalars above.
        # Shape note: if `value` is (num_verifiers,), repeating for `num_agents` yields (num_verifiers * num_agents,).
        info["all_info"] = {k: v[jnp.newaxis, ...].repeat(self._env.num_agents, axis=0) for k, v in all_info.items()}
        shaped_reward = {agent: reward[agent] + convention_reward for agent in self._env.agents}
        shaped_reward["__all__"] = convention_reward + reward["__all__"]

        state = state.replace(env_state=env_state)
        
        return obs, state, shaped_reward, done, info

