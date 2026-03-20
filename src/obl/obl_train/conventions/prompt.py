from conventions.base import BaseConventionVerifier
from conventions.gtp import GTPConventionVerifier
import jax
import jaxmarl
import jax.numpy as jnp
from typing import List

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

N_ACTIONS = 21
HAND_SIZE = 5
NUM_COLORS = 5
NUM_RANKS = 5

class PromptConventionVerifier(BaseConventionVerifier):

    # @staticmethod
    # def update_card_knowledge_color_hint(coplayer_hand, coplayer_card_knowledge, color):
    #     # coplayer_hand: (HAND_SIZE, NUM_COLORS, NUM_RANKS)
    #     # coplayer_card_knowledge: (HAND_SIZE, NUM_COLORS, NUM_RANKS)
    #     # color: int — the hinted color index

    #     color_one_hot = jnp.arange(NUM_COLORS) == color  # (NUM_COLORS,)
    #     color_mask = jnp.sum(coplayer_hand[:, color, :], axis=-1)  # (HAND_SIZE,)

    #     # For matching cards: keep only the hinted color column
    #     # For non-matching cards: zero out the hinted color column
    #     keep = jnp.where(
    #         color_mask[:, None, None],           # (HAND_SIZE, 1, 1)
    #         color_one_hot[None, :, None],        # matching: keep only hinted color
    #         ~color_one_hot[None, :, None],       # non-matching: keep all except hinted color
    #     )  # (HAND_SIZE, NUM_COLORS, NUM_RANKS)
    #     return coplayer_card_knowledge * keep

    
    # @staticmethod
    # def update_card_knowledge_rank_hint(coplayer_hand, coplayer_card_knowledge, rank):
    #     # coplayer_hand: (HAND_SIZE, NUM_COLORS, NUM_RANKS)
    #     # coplayer_card_knowledge: (HAND_SIZE, NUM_COLORS, NUM_RANKS)
    #     # rank: int — the hinted rank index

    #     rank_one_hot = jnp.arange(NUM_RANKS) == rank  # (NUM_RANKS,)
    #     rank_mask = jnp.sum(coplayer_hand[:, :, rank], axis=-1)  # (HAND_SIZE,)

    #     # For matching cards: keep only the hinted rank column
    #     # For non-matching cards: zero out the hinted rank column
    #     keep = jnp.where(
    #         rank_mask[:, None, None],            # (HAND_SIZE, 1, 1)
    #         rank_one_hot[None, None, :],         # matching: keep only hinted rank
    #         ~rank_one_hot[None, None, :],        # non-matching: keep all except hinted rank
    #     )  # (HAND_SIZE, NUM_COLORS, NUM_RANKS)
    #     return coplayer_card_knowledge * keep

    def get_prompt_clues(self, state, **kwargs):
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % state.num_players

        coplayer_hand = state.player_hands.at[coplayer_idx].get()  # (HAND_SIZE, NUM_COLORS, NUM_RANKS)
        # card_knowledge from state is (HAND_SIZE, NUM_COLORS * NUM_RANKS); reshape to (HAND_SIZE, NUM_COLORS, NUM_RANKS)
        # coplayer_card_knowledge = state.card_knowledge.at[coplayer_idx].get().reshape(HAND_SIZE, NUM_COLORS, NUM_RANKS)

        # get hint information
        colors_hint_received = state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)

        # chop information
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        def is_card_one_step_playable(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()
            return rank == color_fireworks + 1  # one step playable if rank is exactly one above current fireworks
        
        def card_present(color: int, rank: int) -> tuple:                                                                                                                        
            card_pos = jnp.argmax(coplayer_hand[:, color, rank])                                                                                                                 
            present = coplayer_hand[card_pos, color, rank].astype(jnp.bool_)                                                                                                     
            return present, jnp.where(present, card_pos, -1)
        
        def get_color_hint_focus(color: int) -> tuple[bool, int]:
            # has any cards with this color
            color_mask = coplayer_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE,)
            has_any = jnp.any(color_mask)

            # has unhinted cards with this color
            unhinted_color_mask = jnp.logical_and(color_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(has_chop, lambda: unhinted_color_mask.at[chop_index].get(), lambda: False)
            has_unhinted = jnp.any(unhinted_color_mask)
            
            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_color_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(color_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus
        
        # def get_prompt_search_focus():
        #     # return leftmost hinted card?
        #     hinted_mask = jnp.logical_and(hint_received, ~unhinted) # (HAND_SIZE,)
        #     has_hinted = jnp.any(hinted_mask)
        #     focus = (HAND_SIZE - 1) - jnp.argmax(hinted_mask[::-1]) # rightmost hinted card
        #     return has_hinted, focus

        def get_rank_hint_focus(rank: int) -> tuple[bool, int]:
            rank_mask = coplayer_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_)  # (HAND_SIZE,)
            has_any = jnp.any(rank_mask)

            unhinted_rank_mask = jnp.logical_and(rank_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(has_chop, lambda: unhinted_rank_mask.at[chop_index].get(), lambda: False)
            has_unhinted = jnp.any(unhinted_rank_mask)

            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_rank_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(rank_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus

        def can_give_color_hint(color):
            has_any, focus = get_color_hint_focus(color) # get the focus card index for this color hint

            one_step_playable = is_card_one_step_playable(coplayer_hand.at[focus].get()) # check if the focus card is one-step playable
            # check if connecting card is also present in the hand
            focus_colors, focus_ranks = jnp.nonzero(coplayer_hand.at[focus].get(), size=1)
            focus_color = focus_colors[0]
            focus_rank = focus_ranks[0]
            focus_rank_valid = focus_rank > 0  # rank 0 cards can't have a connecting card
            safe_connecting_rank = jnp.maximum(focus_rank - 1, 0)
            connecting_card_present, card_pos = card_present(focus_color, safe_connecting_rank)
            connecting_card_present = jnp.logical_and(connecting_card_present, focus_rank_valid)

            # check if connecting card is already hinted
            safe_card_pos = jnp.maximum(card_pos, 0)
            connecting_card_hinted = jnp.where(connecting_card_present, hint_received[safe_card_pos], False)

            return jax.lax.cond(
                has_any,
                lambda: jnp.logical_and(one_step_playable, jnp.logical_and(connecting_card_present, connecting_card_hinted)),
                lambda: False
            )

        def can_give_rank_hint(rank):
            has_any, focus = get_rank_hint_focus(rank)

            one_step_playable = is_card_one_step_playable(coplayer_hand.at[focus].get())
            focus_colors, focus_ranks = jnp.nonzero(coplayer_hand.at[focus].get(), size=1)
            focus_color = focus_colors[0]
            focus_rank = focus_ranks[0]
            focus_rank_valid = focus_rank > 0
            safe_connecting_rank = jnp.maximum(focus_rank - 1, 0)
            connecting_card_present, card_pos = card_present(focus_color, safe_connecting_rank)
            connecting_card_present = jnp.logical_and(connecting_card_present, focus_rank_valid)

            safe_card_pos = jnp.maximum(card_pos, 0)
            connecting_card_hinted = jnp.where(connecting_card_present, hint_received[safe_card_pos], False)

            return jax.lax.cond(
                has_any,
                lambda: jnp.logical_and(one_step_playable, jnp.logical_and(connecting_card_present, connecting_card_hinted)),
                lambda: False
            )

        valid_color_clues = jax.vmap(can_give_color_hint)(jnp.arange(NUM_COLORS)) # (NUM_COLORS,)
        valid_rank_clues = jax.vmap(can_give_rank_hint)(jnp.arange(NUM_RANKS)) # (NUM_RANKS,)

        return valid_color_clues, valid_rank_clues
