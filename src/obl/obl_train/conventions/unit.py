import jax
import jaxmarl
import jax.numpy as jnp
from typing import Tuple
import chex
from functools import partial
from typing import Union
from jaxmarl.wrappers.baselines import JaxMARLWrapper
from flax import struct
from jaxmarl.environments.spaces import Box
from conventions.base import BaseConventionVerifier


action_encoding = {0: 'D0',
 1: 'D1',
 2: 'D2',
 3: 'D3',
 4: 'D4',
 5: 'P0',
 6: 'P1',
 7: 'P2',
 8: 'P3',
 9: 'P4',
 10: 'HR to P1 relative',
 11: 'HY to P1 relative',
 12: 'HG to P1 relative',
 13: 'HW to P1 relative',
 14: 'HB to P1 relative',
 15: 'H1 to P1 relative',
 16: 'H2 to P1 relative',
 17: 'H3 to P1 relative',
 18: 'H4 to P1 relative',
 19: 'H5 to P1 relative',
 20: 'N'}

discard_action_range = (0, 4)
play_action_range = (5, 9)

# cards per rank
num_cards_of_rank=jnp.array([3, 2, 2, 2, 1])
num_colors = 5
num_ranks = 5
hand_size = 5

def encode_convention(convention: Tuple[str, int, str, int]) -> int:
    encoding = jnp.zeros(4, dtype=jnp.int32)
    if convention[0] == "C":
        encoding = encoding.at[0].set(0)
    elif convention[0] == "R":
        encoding = encoding.at[0].set(1)
    else:
        raise ValueError(f"Invalid hint type: {convention[0]}")
    
    encoding = encoding.at[1].set(convention[1])

    if convention[2] == "P":
        encoding = encoding.at[2].set(0)
    elif convention[2] == "D":
        encoding = encoding.at[2].set(1)
    else:
        raise ValueError(f"Invalid action type: {convention[2]}")

    encoding = encoding.at[3].set(convention[3])

    return encoding

def decode_convention(encoding: jnp.ndarray) -> Tuple[str, int, str, int]:
    hint_type = "C" if encoding[0] == 0 else "R"
    hint_slot = encoding[1].item()
    action_type = "P" if encoding[2] == 0 else "D"
    action_slot = encoding[3].item()
    return [hint_type, hint_slot, action_type, action_slot]

class UnitConventionVerifier(BaseConventionVerifier): # NOTE: for 2P Hanabi only

    @staticmethod
    def get_conv_action_idxs(state: jaxmarl.environments.hanabi.hanabi_game.State, convention: jnp.ndarray) -> int:
        
        return jax.lax.cond(
            convention[0] == 0, # color
            lambda: 10 + convention[1],
            lambda: 15 + convention[1],
        )

    # @staticmethod
    # def convention_action_taken(state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, convention: jnp.ndarray) -> bool:
    #     cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
    #     hint_action_idx = UnitConventionVerifier.get_hint_action_idx(convention)
    #     return jnp.equal(actions[cur_player_idx], hint_action_idx)

    # @staticmethod
    # def verify(state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, convention: jnp.ndarray) -> Tuple[bool, bool, bool]:
    #     # check if convention applies
    #     convention_applies = UnitConventionVerifier.check_convention_applies(state, convention) # NOTE: using class method to avoid passing self

    #     # check if convention action is taken
    #     convention_action_taken = UnitConventionVerifier.convention_action_taken(state, actions, convention)

    #     # calculate convention stats
    #     convention_broken = jnp.logical_and(jnp.logical_not(convention_applies), convention_action_taken)
    #     convention_played = jnp.logical_and(convention_applies, convention_action_taken)
            
    #     return convention_applies, convention_played, convention_broken, convention_action_taken

    @staticmethod
    def check_convention_applies(state: jaxmarl.environments.hanabi.hanabi_game.State, convention: jnp.ndarray) -> bool:
        hint_type = convention[0]
        hint_slot = convention[1]
        action_type = convention[2]
        action_slot = convention[3]

        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]

        coplayer = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer].get()

        def hint_applies_check() -> bool:
            # check if color/rank is hintable
            def is_hintable_color(color) -> bool:
                color_hintable = jnp.sum(player_hand.at[:, color, :].get()) > 0
                return color_hintable
            def is_hintable_rank(rank) -> bool:
                rank_hintable = jnp.sum(player_hand.at[:, :, rank].get()) > 0
                return rank_hintable

            def hint_tokens_available_check() -> bool:
                hint_tokens_available = jnp.sum(state.info_tokens) > 0
                return hint_tokens_available
            
            hintable = jax.lax.cond(
                hint_type == 0, # color
                lambda: is_hintable_color(hint_slot),
                lambda: is_hintable_rank(hint_slot),
            )
            return jnp.logical_and(hintable, hint_tokens_available_check())

        # check if hint applies
        hint_applies = hint_applies_check()

        # check if slot is playable
        def play_convention_applies_check() -> bool:
            # check if the card at slot action_slot is playable
            card = player_hand.at[action_slot].get()
            color, rank = jnp.nonzero(card, size=1)
            color_fireworks = state.fireworks.at[color].get()
            is_playable = rank == jnp.sum(color_fireworks)

            return is_playable

        # check if discard convention applies
        def discard_convention_applies_check() -> bool:
            # check if card at slot action_slot is discardable
            card = player_hand.at[action_slot].get()
            color, rank = jnp.nonzero(card, size=1)
            color_fireworks = state.fireworks.at[color].get()

            # card has already been played
            is_already_played = rank < jnp.sum(color_fireworks)

            # there is a card of lesser rank for which all cards have been discarded
            def is_card_unplayable(color, rank) -> bool:
                def get_discard_sums(color, rank) -> int:
                    discard_sums = jnp.sum(state.discard_pile.at[:, color, rank].get())
                    return discard_sums

                # get sums for all ranks
                discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, jnp.arange(5)) # for all ranks (0-4)
                
                # check if cards of ranks have been discarded
                ranks_discarded = jnp.equal(discard_sums, num_cards_of_rank)
                
                rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0   # rank-1? both work imo
                return rank_unplayable
            
            is_card_discardable = jnp.logical_or(is_card_unplayable(color, rank), is_already_played)
            return is_card_discardable

        convention_applies = jax.lax.cond(
            action_type == 0, # play
            lambda: jnp.logical_and(hint_applies, play_convention_applies_check()),
            lambda: jnp.logical_and(hint_applies, discard_convention_applies_check()),
        )

        return convention_applies


    @staticmethod
    def check_own_hand_sampled_correctly(state: jaxmarl.environments.hanabi.hanabi_game.State, convention: jnp.ndarray) -> bool:

        action_type = convention[2]
        action_slot = convention[3]

        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        player_hand = state.player_hands.at[cur_player_idx].get()
        
        def play_convention_applies_check() -> bool:
            # check if the card at slot action_slot is playable
            card = player_hand.at[action_slot].get()
            color, rank = jnp.nonzero(card, size=1)
            color_fireworks = state.fireworks.at[color].get()
            is_playable = rank == jnp.sum(color_fireworks)

            return is_playable

        # check if discard convention applies
        def discard_convention_applies_check() -> bool:
            # check if card at slot action_slot is discardable
            card = player_hand.at[action_slot].get()
            color, rank = jnp.nonzero(card, size=1)
            color_fireworks = state.fireworks.at[color].get()

            # card has already been played
            is_already_played = rank < jnp.sum(color_fireworks)

            # there is a card of lesser rank for which all cards have been discarded
            def is_card_unplayable(color, rank) -> bool:
                def get_discard_sums(color, rank) -> int:
                    discard_sums = jnp.sum(state.discard_pile.at[:, color, rank].get())
                    return discard_sums

                # get sums for all ranks
                discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, jnp.arange(5)) # for all ranks (0-4)
                
                # check if cards of ranks have been discarded
                ranks_discarded = jnp.equal(discard_sums, num_cards_of_rank)
                
                rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0   # rank-1? both work imo
                return rank_unplayable
            
            is_card_discardable = jnp.logical_or(is_card_unplayable(color, rank), is_already_played)
            return is_card_discardable

        sampled_correctly = jax.lax.cond(
            action_type == 0, # play
            lambda: play_convention_applies_check(),
            lambda: discard_convention_applies_check(),
        )

        return sampled_correctly


@struct.dataclass
class ConventionEnvState:
    env_state: jaxmarl.environments.hanabi.hanabi_game.State
    conv_hint_knowledge: jnp.ndarray # (num_agents, hand_size)
    convention: jnp.ndarray

# Reward wrapper based on verifiers
class UnitConventionRewardWrapper(JaxMARLWrapper):
    def __init__(self, env, r_mix: Tuple[float, float, float] = [0.0, 0.0, 0.0], conv_aware_obs: bool = False, include_discard: bool = False):
        super().__init__(env)
        self.r_mix = r_mix
        self.conv_aware_obs = conv_aware_obs
        self.include_discard = include_discard
        if self.conv_aware_obs:
            if self.include_discard:
                self._env.obs_size = self._env.obs_size + 100
            else:
                self._env.obs_size = self._env.obs_size + 50
            
            self._env.observation_spaces = {i: Box(low=0, high=1, shape=(self._env.obs_size,)) for i in env.agents}
    
    @partial(jax.jit, static_argnums=0)
    def get_conv_features(self, convention: jnp.ndarray) -> jnp.ndarray:
        if self.include_discard:
            feats = jnp.zeros((2,5,2,5), dtype=jnp.float32)
            feats = feats.at[convention[0], convention[1], convention[2], convention[3]].set(1.0) 
        else:
            feats = jnp.zeros((2,5,5), dtype=jnp.float32)
            feats = feats.at[convention[0], convention[1], convention[3]].set(1.0)  # convention[2] is play or discard
        return feats.flatten()

    @partial(jax.jit, static_argnums=0)
    def reset(self, key: chex.PRNGKey, convention: jnp.ndarray) -> Tuple[chex.Array, ConventionEnvState]:
        
        obs, env_state = self._env.reset(key)
        state = ConventionEnvState(env_state, jnp.zeros((self._env.num_agents, self._env.hand_size), dtype=jnp.bool_), convention)

        if self.conv_aware_obs:
            conv_features = self.get_conv_features(convention)
            obs = {i: jnp.concatenate([obs[i], conv_features], axis=0) for i in self._env.agents}
        return obs, state

    @partial(jax.jit, static_argnums=0)
    def step(
        self,
        key: chex.PRNGKey,
        state: ConventionEnvState,
        action: Union[int, float],
    ) -> Tuple[chex.Array, ConventionEnvState, float, bool, dict]:
        # calculate convention rewards first
        actions_array = jnp.array([action[agent] for agent in self._env.agents])
        convention_applies, convention_played, convention_broken, convention_action_taken = UnitConventionVerifier.verify(state.env_state, actions_array, state.convention)

        # update conv hint knowledge
        conv_hint_knowledge = self.update_conv_hint_knowledge(state, actions_array, convention_action_taken)
    
        # reward shaping
        convention_reward = (self.r_mix[0] * convention_applies + self.r_mix[1] * convention_played + self.r_mix[2] * convention_broken).squeeze()
        
        obs, env_state, reward, done, info = self._env.step(key, state.env_state, action)

        if self.conv_aware_obs:
            conv_features = self.get_conv_features(state.convention)
            obs = {i: jnp.concatenate([obs[i], conv_features], axis=0) for i in self._env.agents}
        
        info["env_reward"] = self._batchify_floats(reward)
        info["convention_reward"] = convention_reward.repeat(self._env.num_agents)
        info["convention_applies"] = convention_applies.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_played"] = convention_played.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_broken"] = convention_broken.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_action_taken"] = convention_action_taken.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
        shaped_reward = {agent: reward[agent] + convention_reward for agent in self._env.agents}
        shaped_reward["__all__"] = convention_reward + reward["__all__"]

        state = state.replace(conv_hint_knowledge=conv_hint_knowledge, env_state=env_state)
        
        return obs, state, shaped_reward, done, info

    
    @partial(jax.jit, static_argnums=0)
    def update_conv_hint_knowledge(self, state: ConventionEnvState, actions: jnp.ndarray, convention_action_taken: bool) -> jnp.ndarray:
        
        action_slot = state.convention[3]

        cur_player_idx = jnp.nonzero(state.env_state.cur_player_idx, size=1)[0][0] # current player idx (who took the action)
        belief_player_idx = (cur_player_idx + 1) % 2 # player know's hint knowledge must be update
        action = actions[cur_player_idx]

        conv_hint_knowledge = state.conv_hint_knowledge

        def _update_conv_hint_convention_action_taken(conv_hint_knowledge: jnp.ndarray) -> jnp.ndarray:
            conv_hint_knowledge = conv_hint_knowledge.at[belief_player_idx, action_slot].set(True)
            return conv_hint_knowledge

        def _update_conv_hint_play_or_discard_action(conv_hint_knowledge: jnp.ndarray, action_slot: int) -> jnp.ndarray:
            cur_player_conv_hint_knowledge = conv_hint_knowledge.at[cur_player_idx].get()
            left_rolled_conv_hint_knowledge = jnp.roll(cur_player_conv_hint_knowledge, axis=0, shift=-1)

            mask = jnp.arange(hand_size) < action_slot
            updated_values = jnp.where(mask, cur_player_conv_hint_knowledge, left_rolled_conv_hint_knowledge)
            updated_values = updated_values.at[4].set(False)  # new card
            cur_player_conv_hint_knowledge = updated_values

            conv_hint_knowledge = conv_hint_knowledge.at[cur_player_idx].set(cur_player_conv_hint_knowledge)
            return conv_hint_knowledge

        # update hand hint knowledge if convention action was taken
        conv_hint_knowledge = jax.lax.cond(convention_action_taken, _update_conv_hint_convention_action_taken, lambda x: x, conv_hint_knowledge)

        # update hand hint knowledge if play or discard action was taken
        def _is_discard_action(action: int) -> Tuple[bool, int]:
            return jnp.logical_and(
                action >= 0,
                action <= 4,
            ), action

        def _is_play_action(action: int) -> Tuple[bool, int]:
            return jnp.logical_and(
                action >= 5,
                action <= 9,
            ), action-5

        is_discard_action, discard_action_slot = _is_discard_action(action)
        is_play_action, play_action_slot = _is_play_action(action)

        # update conv hint knowledge if discard action was taken
        conv_hint_knowledge = jax.lax.cond(is_discard_action, _update_conv_hint_play_or_discard_action, lambda x,y: x, conv_hint_knowledge, discard_action_slot)
        conv_hint_knowledge = jax.lax.cond(is_play_action, _update_conv_hint_play_or_discard_action, lambda x,y: x, conv_hint_knowledge, play_action_slot)
        
        return conv_hint_knowledge
           
class UnitConventionBeliefMarginalizer:

    @staticmethod
    def marginalize(state: ConventionEnvState, belief_player_idx: int) -> jnp.ndarray:

        _, _, action_type, _ = state.convention

        def is_card_playable(color, rank) -> bool:
            # check if card is playable
            color_fireworks = state.env_state.fireworks.at[color].get()
            is_playable = rank == jnp.sum(color_fireworks)
            return is_playable

        def is_card_discardable(color, rank) -> bool:
            # check if card is discardable
            color_fireworks = state.env_state.fireworks.at[color].get()

            # card has already been played
            is_already_played = rank < jnp.sum(color_fireworks)

            def is_card_unplayable(color, rank) -> bool:
                def get_discard_sums(color, rank) -> int:
                    discard_sums = jnp.sum(state.env_state.discard_pile.at[:, color, rank].get())
                    return discard_sums

                # get sums for all ranks
                discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, jnp.arange(5)) # for all ranks (0-4)
                
                # check if cards of ranks have been discarded
                ranks_discarded = jnp.equal(discard_sums, num_cards_of_rank)
                
                rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0   # rank-1? both work imo
                return rank_unplayable
            
            can_discard = jnp.logical_or(is_card_unplayable(color, rank), is_already_played)
            return can_discard
        
        card_knowledge = state.env_state.card_knowledge
        
        def _marginalize(single_card_knowledge: jnp.ndarray) -> jnp.ndarray:

            # generate all possible cards that agree with the convention
            rr, cc = jnp.meshgrid(jnp.arange(5), jnp.arange(5))
            cc_flat = cc.flatten()
            rr_flat = rr.flatten()
            
            all_valid_cards = jax.lax.cond(
                action_type == 0, # play
                lambda cc, rr: jax.vmap(is_card_playable, in_axes=(0, 0))(cc, rr),
                lambda cc, rr: jax.vmap(is_card_discardable, in_axes=(0, 0))(cc, rr),
                cc_flat, rr_flat
            )

            # filter to ones that agree with existing card knowledge
            single_card_knowledge = jnp.logical_and(single_card_knowledge, all_valid_cards)
            
            return single_card_knowledge

        belief_player_marginalized_card_knowledge = jax.vmap(_marginalize, in_axes=(0))(card_knowledge.at[belief_player_idx].get()) # shape (hand_size, num_colors*num_ranks)
        belief_player_card_knowledge = jnp.where(state.conv_hint_knowledge.at[belief_player_idx].get()[...,jnp.newaxis], belief_player_marginalized_card_knowledge, card_knowledge.at[belief_player_idx].get())
        card_knowledge = card_knowledge.at[belief_player_idx].set(belief_player_card_knowledge) # shape (num_agents, hand_size, num_colors*num_ranks)

        return card_knowledge
    
        
if __name__ == "__main__":
    ENV_NAME = "hanabi"
    ENV_KWARGS = {'num_agents': 2}
    env = jaxmarl.make(ENV_NAME, **ENV_KWARGS)
    convention = ("R", 4, "D", 4)
    convention = encode_convention(convention)
    print('Convention:', convention)
    env = UnitConventionRewardWrapper(env, conv_aware_obs=True)
    obs, state = env.reset(jax.random.key(0), convention)
    print('Obs shape:', obs[env.agents[0]].shape)
    print('Conv features:', obs[env.agents[0]][-100:])
    