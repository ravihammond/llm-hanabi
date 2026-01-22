import jax
import jaxmarl
import jax.numpy as jnp
from typing import Tuple, Any, Sequence

from conventions.base import BaseConventionVerifier
from constants import (
    COLOUR_TO_INDEX,
    INDEX_TO_COLOUR,
    HINT_TYPE_MAP,
    ACTION_TYPE_MAP,
)

# cards per rank
NUM_CARDS_OF_RANK=jnp.array([3, 2, 2, 2, 1])
N_ACTIONS = 21


def encode_convention(convention: Sequence[Any]) -> jnp.ndarray:
    hint_type = HINT_TYPE_MAP[convention[0]]
    hint_slot = COLOUR_TO_INDEX[convention[1]] if hint_type == 0 else convention[1]
    action_type = ACTION_TYPE_MAP[convention[2]]
    action_slot = convention[3]

    encoding = jnp.zeros(4, dtype=jnp.int32)
    encoding = encoding.at[0].set(hint_type)
    encoding = encoding.at[1].set(hint_slot)
    encoding = encoding.at[2].set(action_type)
    encoding = encoding.at[3].set(action_slot)
    return encoding


def decode_convention(encoding: jnp.ndarray) -> Tuple[str, Any, str, int]:
    ht = int(encoding[0])
    hint_type = "C" if ht == 0 else "R"
    hint_slot_idx = int(encoding[1])
    hint_slot = INDEX_TO_COLOUR[hint_slot_idx] if ht == 0 else hint_slot_idx
    action_type = "P" if int(encoding[2]) == 0 else "D"
    action_slot = int(encoding[3])
    return [hint_type, hint_slot, action_type, action_slot]


class UnitConventionVerifier(BaseConventionVerifier):
    def __init__(self, convention: Sequence[Any]):
        self.convention = encode_convention(convention)

    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State) -> jnp.ndarray:

        conv_action_idx = jax.lax.cond(
            self.convention[0] == 0,  # color
            lambda: 10 + self.convention[1],
            lambda: 15 + self.convention[1],
        )

        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[conv_action_idx].set(True)
        return conv_action_idxs

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State) -> bool:
        hint_type = self.convention[0]
        hint_slot = self.convention[1]
        action_type = self.convention[2]
        action_slot = self.convention[3]

        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]

        coplayer = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer].get()

        def hint_applies_check() -> bool:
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
                hint_type == 0,  # color
                lambda: is_hintable_color(hint_slot),
                lambda: is_hintable_rank(hint_slot),
            )
            return jnp.logical_and(hintable, hint_tokens_available_check())

        hint_applies = hint_applies_check()

        def play_convention_applies_check() -> bool:
            card = player_hand.at[action_slot].get()
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()
            is_playable = rank == jnp.sum(color_fireworks)
            return is_playable

        def discard_convention_applies_check() -> bool:
            card = player_hand.at[action_slot].get()
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()

            is_already_played = rank < jnp.sum(color_fireworks)

            def is_card_unplayable(color, rank) -> bool:
                def get_discard_sums(color, rank) -> int:
                    discard_sums = jnp.sum(state.discard_pile.at[:, color, rank].get())
                    return discard_sums

                discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, jnp.arange(5))
                ranks_discarded = jnp.equal(discard_sums, NUM_CARDS_OF_RANK)
                rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0
                return rank_unplayable

            is_card_discardable = jnp.logical_or(is_card_unplayable(color, rank), is_already_played)
            return is_card_discardable

        convention_applies = jax.lax.cond(
            action_type == 0,  # play
            lambda: jnp.logical_and(hint_applies, play_convention_applies_check()),
            lambda: jnp.logical_and(hint_applies, discard_convention_applies_check()),
        )

        return convention_applies

# def encode_convention(convention: Tuple[str, int, str, int]) -> int:
#     encoding = jnp.zeros(4, dtype=jnp.int32)
#     if convention[0] == "C":
#         encoding = encoding.at[0].set(0)
#     elif convention[0] == "R":
#         encoding = encoding.at[0].set(1)
#     else:
#         raise ValueError(f"Invalid hint type: {convention[0]}")
#
#     encoding = encoding.at[1].set(convention[1])
#
#     if convention[2] == "P":
#         encoding = encoding.at[2].set(0)
#     elif convention[2] == "D":
#         encoding = encoding.at[2].set(1)
#     else:
#         raise ValueError(f"Invalid action type: {convention[2]}")
#
#     encoding = encoding.at[3].set(convention[3])
#
#     return encoding
#
# def decode_convention(encoding: jnp.ndarray) -> Tuple[str, int, str, int]:
#     hint_type = "C" if encoding[0] == 0 else "R"
#     hint_slot = encoding[1].item()
#     action_type = "P" if encoding[2] == 0 else "D"
#     action_slot = encoding[3].item()
#     return [hint_type, hint_slot, action_type, action_slot]
#
# class UnitConventionVerifier(BaseConventionVerifier): # NOTE: for 2P Hanabi only
#
#     def __init__(self, convention: Tuple[str, int, str, int]):
#         self.convention = encode_convention(convention)
#
#     def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State) -> jnp.ndarray:
#
#         conv_action_idx = jax.lax.cond(
#             self.convention[0] == 0, # color
#             lambda: 10 + self.convention[1],
#             lambda: 15 + self.convention[1],
#         )
#
#         conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
#         conv_action_idxs = conv_action_idxs.at[conv_action_idx].set(True)
#         return conv_action_idxs
#
#     def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State) -> bool:
#         hint_type = self.convention[0]
#         hint_slot = self.convention[1]
#         action_type = self.convention[2]
#         action_slot = self.convention[3]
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
#             def hint_tokens_available_check() -> bool:
#                 hint_tokens_available = jnp.sum(state.info_tokens) > 0
#                 return hint_tokens_available
#
#             hintable = jax.lax.cond(
#                 hint_type == 0, # color
#                 lambda: is_hintable_color(hint_slot),
#                 lambda: is_hintable_rank(hint_slot),
#             )
#             return jnp.logical_and(hintable, hint_tokens_available_check())
#
#         # check if hint applies
#         hint_applies = hint_applies_check()
#
#         # check if slot is playable
#         def play_convention_applies_check() -> bool:
#             # check if the card at slot action_slot is playable
#             card = player_hand.at[action_slot].get()
#             color, rank = jnp.nonzero(card, size=1)
#             color = color[0]
#             rank = rank[0]
#             color_fireworks = state.fireworks.at[color].get()
#             is_playable = rank == jnp.sum(color_fireworks)
#
#             return is_playable
#
#         # check if discard convention applies
#         def discard_convention_applies_check() -> bool:
#             # check if card at slot action_slot is discardable
#             card = player_hand.at[action_slot].get()
#             color, rank = jnp.nonzero(card, size=1)
#             color = color[0]
#             rank = rank[0]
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
#                 ranks_discarded = jnp.equal(discard_sums, NUM_CARDS_OF_RANK)
#
#                 rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0   # rank-1? both work imo
#                 return rank_unplayable
#
#             is_card_discardable = jnp.logical_or(is_card_unplayable(color, rank), is_already_played)
#             return is_card_discardable
#
#         convention_applies = jax.lax.cond(
#             action_type == 0, # play
#             lambda: jnp.logical_and(hint_applies, play_convention_applies_check()),
#             lambda: jnp.logical_and(hint_applies, discard_convention_applies_check()),
#         )
#
#         return convention_applies
#
#
