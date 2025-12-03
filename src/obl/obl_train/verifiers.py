import jax
import jaxmarl
import jax.numpy as jnp
from typing import Tuple, List, Union
import chex
from functools import partial
from jaxmarl.wrappers.baselines import JaxMARLWrapper
from flax import struct

# --- Constants ---
# Mapping for parsing config strings to integers
HINT_TYPE_MAP = {"C": 0, "R": 1}
ACTION_TYPE_MAP = {"P": 0, "D": 1}

# Cards per rank
num_cards_of_rank = jnp.array([3, 2, 2, 2, 1])
hand_size = 5


@struct.dataclass
class ConventionEnvState:
    env_state: jaxmarl.environments.hanabi.hanabi_game.State
    conv_hint_knowledge: jnp.ndarray  # (num_agents, hand_size)
    convention_index: jnp.ndarray = jnp.int32(0)  # Index into the convention list


class UnitConventionVerifier:
    def __init__(self, conventions: List[Tuple[str, int, str, int]]):
        # Convert list of conventions into JAX arrays for lookup
        # Arrays will be of shape (Num_Conventions,)

        self.num_conventions = len(conventions)

        h_types, h_slots, a_types, a_slots, h_action_idxs = [], [], [], [], []

        for conv in conventions:
            ht, hs, at, as_ = conv
            h_types.append(HINT_TYPE_MAP[ht])
            h_slots.append(hs)
            a_types.append(ACTION_TYPE_MAP[at])
            a_slots.append(as_)

            # Precompute hint action index
            if ht == "C":
                h_action_idxs.append(10 + hs)
            else:
                h_action_idxs.append(15 + hs)

        self.hint_types = jnp.array(h_types, dtype=jnp.int32)
        self.hint_slots = jnp.array(h_slots, dtype=jnp.int32)
        self.action_types = jnp.array(a_types, dtype=jnp.int32)
        self.action_slots = jnp.array(a_slots, dtype=jnp.int32)
        self.hint_action_indices = jnp.array(h_action_idxs, dtype=jnp.int32)

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        convention_idx: int,
    ) -> Tuple[bool, bool, bool, bool]:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]

        # Check if convention applies using the dynamic index
        convention_applies = self.check_convention_applies(state, convention_idx)

        # Check if convention action is taken
        target_hint_action = self.hint_action_indices[convention_idx]
        convention_action_taken_ = jnp.equal(
            actions[cur_player_idx], target_hint_action
        )

        convention_broken = jnp.logical_and(
            jnp.logical_not(convention_applies), convention_action_taken_
        )
        convention_played = jnp.logical_and(
            convention_applies, convention_action_taken_
        )

        return (
            convention_applies,
            convention_played,
            convention_broken,
            convention_action_taken_,
        )

    def check_convention_applies(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, convention_idx: int
    ) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer].get()

        # Retrieve convention params for this specific episode
        c_hint_type = self.hint_types[convention_idx]
        c_hint_slot = self.hint_slots[convention_idx]
        c_action_type = self.action_types[convention_idx]
        c_action_slot = self.action_slots[convention_idx]

        # --- 1. Check Hint Logic ---
        # If Color (0): check if hand has that color
        has_color = jnp.sum(player_hand.at[:, c_hint_slot, :].get()) > 0
        # If Rank (1): check if hand has that rank
        has_rank = jnp.sum(player_hand.at[:, :, c_hint_slot].get()) > 0

        hint_applies = jnp.where(c_hint_type == 0, has_color, has_rank)

        # --- 2. Check Play/Discard Logic ---
        # Common logic for play/discard checks regarding the specific card slot
        card = state.player_hands.at[cur_player_idx, c_action_slot].get()
        color, rank = jnp.nonzero(card, size=1)
        color_fireworks = state.fireworks.at[color].get()

        # Play Check
        is_playable = rank == jnp.sum(color_fireworks)

        # Discard Check
        is_already_played = rank < jnp.sum(color_fireworks)

        def get_discard_sums(c, r):
            return jnp.sum(state.discard_pile.at[:, c, r].get())

        # Sum discards for all ranks of this color
        all_ranks = jnp.arange(5)
        discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, all_ranks)
        ranks_discarded = jnp.equal(discard_sums, num_cards_of_rank)
        rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0
        is_card_discardable = jnp.logical_or(rank_unplayable, is_already_played)

        # Combine based on action type (Play=0, Discard=1)
        action_condition_met = jnp.where(
            c_action_type == 0, is_playable, is_card_discardable
        )

        return jnp.logical_and(hint_applies, action_condition_met)


class UnitConventionBeliefMarginalizer:
    def __init__(self, conventions: List[Tuple[str, int, str, int]]):
        # Similar init logic as Verifier
        h_types, h_slots, a_types, a_slots = [], [], [], []
        for conv in conventions:
            ht, hs, at, as_ = conv
            h_types.append(HINT_TYPE_MAP[ht])
            h_slots.append(hs)
            a_types.append(ACTION_TYPE_MAP[at])
            a_slots.append(as_)

        self.action_types = jnp.array(a_types, dtype=jnp.int32)
        self.action_slots = jnp.array(a_slots, dtype=jnp.int32)

    def marginalize(
        self, state: ConventionEnvState, belief_player_idx: int, convention_idx: int
    ) -> jnp.ndarray:
        c_action_type = self.action_types[convention_idx]

        # Logic Helpers
        def is_card_playable(color, rank):
            color_fireworks = state.env_state.fireworks.at[color].get()
            return rank == jnp.sum(color_fireworks)

        def is_card_discardable(color, rank):
            color_fireworks = state.env_state.fireworks.at[color].get()
            is_already_played = rank < jnp.sum(color_fireworks)

            def get_discard_sums(c, r):
                return jnp.sum(state.env_state.discard_pile.at[:, c, r].get())

            discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(
                color, jnp.arange(5)
            )
            ranks_discarded = jnp.equal(discard_sums, num_cards_of_rank)
            rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0
            return jnp.logical_or(rank_unplayable, is_already_played)

        card_knowledge = state.env_state.card_knowledge

        def _marginalize(single_card_knowledge: jnp.ndarray) -> jnp.ndarray:
            rr, cc = jnp.meshgrid(jnp.arange(5), jnp.arange(5))
            cc_flat, rr_flat = cc.flatten(), rr.flatten()

            # Vectorized conditional: Evaluate both, select based on action type
            valid_play = jax.vmap(is_card_playable)(cc_flat, rr_flat)
            valid_discard = jax.vmap(is_card_discardable)(cc_flat, rr_flat)

            all_valid_cards = jnp.where(c_action_type == 0, valid_play, valid_discard)

            return jnp.logical_and(single_card_knowledge, all_valid_cards)

        belief_player_marginalized_card_knowledge = jax.vmap(_marginalize)(
            card_knowledge.at[belief_player_idx].get()
        )

        # Only apply marginalization if hint knowledge says so
        should_marginalize = state.conv_hint_knowledge.at[belief_player_idx].get()[
            ..., jnp.newaxis
        ]
        belief_player_card_knowledge = jnp.where(
            should_marginalize,
            belief_player_marginalized_card_knowledge,
            card_knowledge.at[belief_player_idx].get(),
        )
        return card_knowledge.at[belief_player_idx].set(belief_player_card_knowledge)


class UnitConventionRewardWrapper(JaxMARLWrapper):
    def __init__(
        self,
        env,
        conventions: List[Tuple[str, int, str, int]],
        r_mix: Tuple[float, float, float] = [0.0, 0.0, -1.0],
    ):
        super().__init__(env)
        self.r_mix = r_mix
        # Initialize verifier with the LIST of conventions
        self.verifier = UnitConventionVerifier(conventions)

    @partial(jax.jit, static_argnums=0)
    def reset(self, key: chex.PRNGKey) -> Tuple[chex.Array, ConventionEnvState]:
        obs, env_state = self._env.reset(key)
        # Initialize convention_index to 0 (will be overwritten in train.py immediately)
        state = ConventionEnvState(
            env_state,
            jnp.zeros((self._env.num_agents, self._env.hand_size), dtype=jnp.bool_),
            convention_index=jnp.int32(0),
        )
        return obs, state

    @partial(jax.jit, static_argnums=0)
    def step(
        self,
        key: chex.PRNGKey,
        state: ConventionEnvState,
        action: Union[int, float],
    ) -> Tuple[chex.Array, ConventionEnvState, float, bool, dict]:
        actions_array = jnp.array([action[agent] for agent in self._env.agents])

        # EXTRACT CONVENTION INDEX FROM STATE
        current_conv_idx = state.convention_index

        (
            convention_applies,
            convention_played,
            convention_broken,
            convention_action_taken,
        ) = self.verifier.verify(state.env_state, actions_array, current_conv_idx)

        conv_hint_knowledge = self.update_conv_hint_knowledge(
            state, actions_array, convention_action_taken, current_conv_idx
        )

        convention_reward = (
            self.r_mix[0] * convention_applies
            + self.r_mix[1] * convention_played
            + self.r_mix[2] * convention_broken
        ).squeeze()

        obs, env_state, reward, done, info = self._env.step(
            key, state.env_state, action
        )

        info["env_reward"] = self._batchify_floats(reward)
        info["convention_reward"] = convention_reward.repeat(self._env.num_agents)
        info["convention_applies"] = convention_applies.repeat(self._env.num_agents)
        info["convention_played"] = convention_played.repeat(self._env.num_agents)
        info["convention_broken"] = convention_broken.repeat(self._env.num_agents)
        info["convention_action_taken"] = convention_action_taken.repeat(
            self._env.num_agents
        )
        shaped_reward = {
            agent: reward[agent] + convention_reward for agent in self._env.agents
        }
        shaped_reward["__all__"] = convention_reward + reward["__all__"]

        # Preserve the convention index
        state = state.replace(
            conv_hint_knowledge=conv_hint_knowledge, env_state=env_state
        )

        return obs, state, shaped_reward, done, info

    @partial(jax.jit, static_argnums=0)
    def update_conv_hint_knowledge(
        self,
        state: ConventionEnvState,
        actions: jnp.ndarray,
        convention_action_taken: bool,
        convention_idx: int,
    ) -> jnp.ndarray:
        cur_player_idx = jnp.nonzero(state.env_state.cur_player_idx, size=1)[0][0]
        belief_player_idx = (cur_player_idx + 1) % 2
        action = actions[cur_player_idx]

        conv_hint_knowledge = state.conv_hint_knowledge

        # Dynamic action slot based on convention index
        target_action_slot = self.verifier.action_slots[convention_idx]

        def _update_conv_hint_convention_action_taken(chk):
            return chk.at[belief_player_idx, target_action_slot].set(True)

        def _update_conv_hint_play_or_discard_action(chk, action_slot):
            cur_player_chk = chk.at[cur_player_idx].get()
            left_rolled = jnp.roll(cur_player_chk, axis=0, shift=-1)
            mask = jnp.arange(hand_size) < action_slot
            updated = jnp.where(mask, cur_player_chk, left_rolled)
            updated = updated.at[4].set(False)
            return chk.at[cur_player_idx].set(updated)

        conv_hint_knowledge = jax.lax.cond(
            convention_action_taken,
            _update_conv_hint_convention_action_taken,
            lambda x: x,
            conv_hint_knowledge,
        )

        is_discard = jnp.logical_and(action >= 0, action <= 4)
        is_play = jnp.logical_and(action >= 5, action <= 9)

        # Discard is 0..4, so slot is action
        discard_slot = action
        # Play is 5..9, so slot is action - 5
        play_slot = action - 5

        conv_hint_knowledge = jax.lax.cond(
            is_discard,
            _update_conv_hint_play_or_discard_action,
            lambda x, y: x,
            conv_hint_knowledge,
            discard_slot,
        )
        conv_hint_knowledge = jax.lax.cond(
            is_play,
            _update_conv_hint_play_or_discard_action,
            lambda x, y: x,
            conv_hint_knowledge,
            play_slot,
        )

        return conv_hint_knowledge


# import jax
# import jaxmarl
# import jax.numpy as jnp
# from typing import Tuple
# import chex
# from functools import partial
# from typing import Union
# from jaxmarl.wrappers.baselines import JaxMARLWrapper
# from typing import NamedTuple
# from flax import struct
# action_encoding = {0: 'D0',
#  1: 'D1',
#  2: 'D2',
#  3: 'D3',
#  4: 'D4',
#  5: 'P0',
#  6: 'P1',
#  7: 'P2',
#  8: 'P3',
#  9: 'P4',
#  10: 'HR to P1 relative',
#  11: 'HY to P1 relative',
#  12: 'HG to P1 relative',
#  13: 'HW to P1 relative',
#  14: 'HB to P1 relative',
#  15: 'H1 to P1 relative',
#  16: 'H2 to P1 relative',
#  17: 'H3 to P1 relative',
#  18: 'H4 to P1 relative',
#  19: 'H5 to P1 relative',
#  20: 'N'}
#
# discard_action_range = (0,4)
# play_action_range = (5, 9)
#
# # cards per rank
# num_cards_of_rank=jnp.array([3, 2, 2, 2, 1])
# num_colors = 5
# num_ranks = 5
# hand_size = 5
#
# class UnitConventionVerifier: # NOTE: for 2P Hanabi only
#     def __init__(self, convention: Tuple[str, int, str, int]):
#         self.hint_type = convention[0]   # "C" for color, "R" for rank
#         self.hint_slot = convention[1]   # slot to hint (R = 0, Y = 1, G = 2, W = 3, B = 4), ranks: (0, 1, 2, 3, 4)
#         self.action_type = convention[2]   # "P" for play, "D" for discard
#         self.action_slot = convention[3]   # slot to play/discard
#
#
#         if self.hint_type == "C":
#             self.hint_action_idx = 10 + self.hint_slot
#         elif self.hint_type == "R":
#             self.hint_action_idx = 15 + self.hint_slot
#         else:
#             raise ValueError(f"Invalid hint type: {self.hint_type}")
#
#     def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray) -> Tuple[bool, bool, bool]:
#
#         cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
#         # check if convention applies
#         convention_applies = self.check_convention_applies(state)
#
#         # check if convention action is taken
#         def convention_action_taken() -> bool:
#             played = jnp.equal(actions[cur_player_idx], self.hint_action_idx)
#             return played
#
#         convention_action_taken_ = convention_action_taken()
#         convention_broken = jnp.logical_and(jnp.logical_not(convention_applies), convention_action_taken_)
#         convention_played = jnp.logical_and(convention_applies, convention_action_taken_)
#
#         return convention_applies, convention_played, convention_broken, convention_action_taken_
#
#     def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State) -> bool:
#
#         cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
#
#         coplayer = (cur_player_idx + 1) % 2
#         player_hand = state.player_hands.at[coplayer].get()
#
#         def hint_applies_check() -> bool:
#             # check if color/rank is hintable
#             def is_hintable_color(color) -> bool:
#                 color_hintable = jnp.sum(player_hand.at[:, color, :].get()) > 0
#                 return color_hintable
#             def is_hintable_rank(rank) -> bool:
#                 rank_hintable = jnp.sum(player_hand.at[:, :, rank].get()) > 0
#                 return rank_hintable
#
#             if self.hint_type == "C":
#                 hintable = is_hintable_color(self.hint_slot)
#             elif self.hint_type == "R":
#                 hintable = is_hintable_rank(self.hint_slot)
#             else:
#                 raise ValueError(f"Invalid hint type: {self.hint_type}")
#             return hintable
#
#         # TODO: check if hint token available
#
#         # check if hint applies
#         hint_applies = hint_applies_check()
#
#         # check if slot is playable
#         def play_convention_applies_check() -> bool:
#             # check if the card at slot self.action_slot is playable
#             card = player_hand.at[self.action_slot].get()
#             color, rank = jnp.nonzero(card, size=1)
#             color_fireworks = state.fireworks.at[color].get()
#             is_playable = rank == jnp.sum(color_fireworks)
#
#             return is_playable
#
#         # check if discard convention applies
#         def discard_convention_applies_check() -> bool:
#             # check if card at slot self.action_slot is discardable
#             card = player_hand.at[self.action_slot].get()
#             color, rank = jnp.nonzero(card, size=1)
#             color_fireworks = state.fireworks.at[color].get()
#
#             # card has already been played
#             is_already_played = rank < jnp.sum(color_fireworks)
#
#             # there is a card of lesser rank for which all cards have been discarded
#             def is_card_unplayable(color, rank) -> bool:
#                 def get_discard_sums(color, rank) -> int:
#                     discard_sums = jnp.sum(state.discard_pile.at[:, color, rank].get())
#                     return discard_sums
#
#                 # get sums for all ranks
#                 discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, jnp.arange(5)) # for all ranks (0-4)
#
#                 # check if cards of ranks have been discarded
#                 ranks_discarded = jnp.equal(discard_sums, num_cards_of_rank)
#
#                 rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0   # rank-1? both work imo
#                 return rank_unplayable
#
#             is_card_discardable = jnp.logical_or(is_card_unplayable(color, rank), is_already_played)
#             return is_card_discardable
#
#         if self.action_type == "P":
#             convention_applies = jnp.logical_and(hint_applies, play_convention_applies_check())
#         elif self.action_type == "D":
#             convention_applies = jnp.logical_and(hint_applies, discard_convention_applies_check())
#         else:
#             raise ValueError(f"Invalid action type: {self.action_type}")
#
#         return convention_applies
#
#
#     def check_own_hand_sampled_correctly(self, state: jaxmarl.environments.hanabi.hanabi_game.State) -> bool:
#         cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
#         player_hand = state.player_hands.at[cur_player_idx].get()
#
#         def play_convention_applies_check() -> bool:
#             # check if the card at slot self.action_slot is playable
#             card = player_hand.at[self.action_slot].get()
#             color, rank = jnp.nonzero(card, size=1)
#             color_fireworks = state.fireworks.at[color].get()
#             is_playable = rank == jnp.sum(color_fireworks)
#
#             return is_playable
#
#         # check if discard convention applies
#         def discard_convention_applies_check() -> bool:
#             # check if card at slot self.action_slot is discardable
#             card = player_hand.at[self.action_slot].get()
#             color, rank = jnp.nonzero(card, size=1)
#             color_fireworks = state.fireworks.at[color].get()
#
#             # card has already been played
#             is_already_played = rank < jnp.sum(color_fireworks)
#
#             # there is a card of lesser rank for which all cards have been discarded
#             def is_card_unplayable(color, rank) -> bool:
#                 def get_discard_sums(color, rank) -> int:
#                     discard_sums = jnp.sum(state.discard_pile.at[:, color, rank].get())
#                     return discard_sums
#
#                 # get sums for all ranks
#                 discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, jnp.arange(5)) # for all ranks (0-4)
#
#                 # check if cards of ranks have been discarded
#                 ranks_discarded = jnp.equal(discard_sums, num_cards_of_rank)
#
#                 rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0   # rank-1? both work imo
#                 return rank_unplayable
#
#             is_card_discardable = jnp.logical_or(is_card_unplayable(color, rank), is_already_played)
#             return is_card_discardable
#
#         if self.action_type == "P":
#             sampled_correctly = play_convention_applies_check()
#         elif self.action_type == "D":
#             sampled_correctly = discard_convention_applies_check()
#         else:
#             raise ValueError(f"Invalid action type: {self.action_type}")
#
#         return sampled_correctly
#
#
# @struct.dataclass
# class ConventionEnvState:
#     env_state: jaxmarl.environments.hanabi.hanabi_game.State
#     conv_hint_knowledge: jnp.ndarray # (num_agents, hand_size)
#
# # Reward wrapper based on verifiers
# class UnitConventionRewardWrapper(JaxMARLWrapper):
#     def __init__(self, env, convention: Tuple[str, int, str, int], r_mix: Tuple[float, float, float] = [0.0, 0.0, -1.0]):
#         super().__init__(env)
#         self.r_mix = r_mix
#         self.convention = convention
#         self.verifier = UnitConventionVerifier(convention)
#
#     @partial(jax.jit, static_argnums=0)
#     def reset(self, key: chex.PRNGKey) -> Tuple[chex.Array, ConventionEnvState]:
#         obs, env_state = self._env.reset(key)
#         state = ConventionEnvState(env_state, jnp.zeros((self._env.num_agents, self._env.hand_size), dtype=jnp.bool_))
#         return obs, state
#
#     @partial(jax.jit, static_argnums=0)
#     def step(
#         self,
#         key: chex.PRNGKey,
#         state: ConventionEnvState,
#         action: Union[int, float],
#     ) -> Tuple[chex.Array, ConventionEnvState, float, bool, dict]:
#         # calculate convention rewards first
#         actions_array = jnp.array([action[agent] for agent in self._env.agents])
#         convention_applies, convention_played, convention_broken, convention_action_taken = self.verifier.verify(state.env_state, actions_array)
#
#         # update conv hint knowledge
#         conv_hint_knowledge = self.update_conv_hint_knowledge(state, actions_array, convention_action_taken)
#
#         # reward shaping
#         convention_reward = (self.r_mix[0] * convention_applies + self.r_mix[1] * convention_played + self.r_mix[2] * convention_broken).squeeze()
#
#         obs, env_state, reward, done, info = self._env.step(key, state.env_state, action)
#
#         info["env_reward"] = self._batchify_floats(reward)
#         info["convention_reward"] = convention_reward.repeat(self._env.num_agents)
#         info["convention_applies"] = convention_applies.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
#         info["convention_played"] = convention_played.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
#         info["convention_broken"] = convention_broken.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
#         info["convention_action_taken"] = convention_action_taken.repeat(self._env.num_agents)  # NOTE: playing agent's convention info is repeated for all agents
#         shaped_reward = {agent: reward[agent] + convention_reward for agent in self._env.agents}
#         shaped_reward["__all__"] = convention_reward + reward["__all__"]
#
#         state = state.replace(conv_hint_knowledge=conv_hint_knowledge, env_state=env_state)
#
#         return obs, state, shaped_reward, done, info
#
#
#     @partial(jax.jit, static_argnums=0)
#     def update_conv_hint_knowledge(self, state: ConventionEnvState, actions: jnp.ndarray, convention_action_taken: bool) -> jnp.ndarray:
#
#
#         cur_player_idx = jnp.nonzero(state.env_state.cur_player_idx, size=1)[0][0] # current player idx (who took the action)
#         belief_player_idx = (cur_player_idx + 1) % 2 # player know's hint knowledge must be update
#         action = actions[cur_player_idx]
#
#         conv_hint_knowledge = state.conv_hint_knowledge
#
#         def _update_conv_hint_convention_action_taken(conv_hint_knowledge: jnp.ndarray) -> jnp.ndarray:
#             conv_hint_knowledge = conv_hint_knowledge.at[belief_player_idx, self.verifier.action_slot].set(True)
#             return conv_hint_knowledge
#
#         def _update_conv_hint_play_or_discard_action(conv_hint_knowledge: jnp.ndarray, action_slot: int) -> jnp.ndarray:
#             cur_player_conv_hint_knowledge = conv_hint_knowledge.at[cur_player_idx].get()
#             left_rolled_conv_hint_knowledge = jnp.roll(cur_player_conv_hint_knowledge, axis=0, shift=-1)
#
#             mask = jnp.arange(hand_size) < action_slot
#             updated_values = jnp.where(mask, cur_player_conv_hint_knowledge, left_rolled_conv_hint_knowledge)
#             updated_values = updated_values.at[4].set(False)  # new card
#             cur_player_conv_hint_knowledge = updated_values
#
#             conv_hint_knowledge = conv_hint_knowledge.at[cur_player_idx].set(cur_player_conv_hint_knowledge)
#             return conv_hint_knowledge
#
#         # update hand hint knowledge if convention action was taken
#         conv_hint_knowledge = jax.lax.cond(convention_action_taken, _update_conv_hint_convention_action_taken, lambda x: x, conv_hint_knowledge)
#
#         # update hand hint knowledge if play or discard action was taken
#         def _is_discard_action(action: int) -> Tuple[bool, int]:
#             return jnp.logical_and(
#                 action >= 0,
#                 action <= 4,
#             ), action
#
#         def _is_play_action(action: int) -> Tuple[bool, int]:
#             return jnp.logical_and(
#                 action >= 5,
#                 action <= 9,
#             ), action-5
#
#         is_discard_action, discard_action_slot = _is_discard_action(action)
#         is_play_action, play_action_slot = _is_play_action(action)
#
#         # update conv hint knowledge if discard action was taken
#         conv_hint_knowledge = jax.lax.cond(is_discard_action, _update_conv_hint_play_or_discard_action, lambda x,y: x, conv_hint_knowledge, discard_action_slot)
#         conv_hint_knowledge = jax.lax.cond(is_play_action, _update_conv_hint_play_or_discard_action, lambda x,y: x, conv_hint_knowledge, play_action_slot)
#
#         return conv_hint_knowledge
#
#
# class UnitConventionBeliefMarginalizer:
#     def __init__(self, convention: Tuple[str, int, str, int]):
#         self.hint_type = convention[0]   # "C" for color, "R" for rank
#         self.hint_slot = convention[1]   # slot to hint (R = 0, Y = 1, G = 2, W = 3, B = 4), ranks: (0, 1, 2, 3, 4)
#         self.action_type = convention[2]   # "P" for play, "D" for discard
#         self.action_slot = convention[3]   # slot to play/discard
#
#         if self.hint_type == "C":
#             self.hint_action_idx = 10 + self.hint_slot
#         elif self.hint_type == "R":
#             self.hint_action_idx = 15 + self.hint_slot
#         else:
#             raise ValueError(f"Invalid hint type: {self.hint_type}")
#
#     def marginalize(self, state: ConventionEnvState, belief_player_idx: int) -> jnp.ndarray:
#
#         def is_card_playable(color, rank) -> bool:
#             # check if card is playable
#             color_fireworks = state.env_state.fireworks.at[color].get()
#             is_playable = rank == jnp.sum(color_fireworks)
#             return is_playable
#
#         def is_card_discardable(color, rank) -> bool:
#             # check if card is discardable
#             color_fireworks = state.env_state.fireworks.at[color].get()
#
#             # card has already been played
#             is_already_played = rank < jnp.sum(color_fireworks)
#
#             def is_card_unplayable(color, rank) -> bool:
#                 def get_discard_sums(color, rank) -> int:
#                     discard_sums = jnp.sum(state.env_state.discard_pile.at[:, color, rank].get())
#                     return discard_sums
#
#                 # get sums for all ranks
#                 discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, jnp.arange(5)) # for all ranks (0-4)
#
#                 # check if cards of ranks have been discarded
#                 ranks_discarded = jnp.equal(discard_sums, num_cards_of_rank)
#
#                 rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0   # rank-1? both work imo
#                 return rank_unplayable
#
#             can_discard = jnp.logical_or(is_card_unplayable(color, rank), is_already_played)
#             return can_discard
#
#         card_knowledge = state.env_state.card_knowledge
#
#         def _marginalize(single_card_knowledge: jnp.ndarray) -> jnp.ndarray:
#
#             # generate all possible cards that agree with the convention
#             rr, cc = jnp.meshgrid(jnp.arange(5), jnp.arange(5))
#             cc_flat = cc.flatten()
#             rr_flat = rr.flatten()
#
#             all_valid_cards = jax.lax.cond(
#                 self.action_type == "P",
#                 lambda cc, rr: jax.vmap(is_card_playable, in_axes=(0, 0))(cc, rr),
#                 lambda cc, rr: jax.vmap(is_card_discardable, in_axes=(0, 0))(cc, rr),
#                 cc_flat, rr_flat
#             )
#
#             # filter to ones that agree with existing card knowledge
#             single_card_knowledge = jnp.logical_and(single_card_knowledge, all_valid_cards)
#
#             return single_card_knowledge
#
#         belief_player_marginalized_card_knowledge = jax.vmap(_marginalize, in_axes=(0))(card_knowledge.at[belief_player_idx].get()) # shape (hand_size, num_colors*num_ranks)
#         belief_player_card_knowledge = jnp.where(state.conv_hint_knowledge.at[belief_player_idx].get()[...,jnp.newaxis], belief_player_marginalized_card_knowledge, card_knowledge.at[belief_player_idx].get())
#         card_knowledge = card_knowledge.at[belief_player_idx].set(belief_player_card_knowledge) # shape (num_agents, hand_size, num_colors*num_ranks)
#
#         return card_knowledge
#
#
#
#
