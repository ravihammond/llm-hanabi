from conventions.base import BaseConventionVerifier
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

    def get_prompt_clues(self, state, **kwargs):
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2

        coplayer_hand = state.player_hands.at[coplayer_idx].get()  # (HAND_SIZE, NUM_COLORS, NUM_RANKS)

        giver_hand = state.player_hands.at[cur_player_idx].get()  # (HAND_SIZE, NUM_COLORS, NUM_RANKS)
        giver_colors_clued = state.colors_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)  # (HAND_SIZE,)
        giver_ranks_clued  = state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)   # (HAND_SIZE,)
        giver_fully_clued  = jnp.logical_and(giver_colors_clued, giver_ranks_clued)                          # (HAND_SIZE,)

        # get hint information
        colors_hint_received = state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)

        # chop information
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        def get_color_hint_focus(color: int) -> tuple[bool, int]:
            # has any cards with this color
            color_mask = coplayer_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE,)
            has_any = jnp.any(color_mask)

            # has unhinted cards with this color
            unhinted_color_mask = jnp.logical_and(color_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(has_chop, lambda: unhinted_color_mask.at[chop_index].get(), lambda: jnp.array(False))
            has_unhinted = jnp.any(unhinted_color_mask)

            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_color_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(color_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus

        def get_rank_hint_focus(rank: int) -> tuple[bool, int]:
            rank_mask = coplayer_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_)  # (HAND_SIZE,)
            has_any = jnp.any(rank_mask)

            unhinted_rank_mask = jnp.logical_and(rank_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(has_chop, lambda: unhinted_rank_mask.at[chop_index].get(), lambda: jnp.array(False))
            has_unhinted = jnp.any(unhinted_rank_mask)

            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_rank_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(rank_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus

        def find_connecting_chain(focus_color, focus_rank, fireworks_count, focus_pos):
            """
            Check that all connecting cards between fireworks_count and focus_rank
            exist in the coplayer's hand as prompts (hinted cards matching the
            needed identity, leftmost first).

            In 2P at level 1, finesses are not allowed (no player is "between"
            giver and target), so only prompted (already-hinted) cards qualify.

            Uses jax.lax.fori_loop with fixed NUM_RANKS iterations.
            """
            # carry: (receiver_used_mask, giver_used_mask, chain_valid)
            init_receiver_used = jnp.zeros(HAND_SIZE, dtype=jnp.bool_).at[focus_pos].set(True)
            init_giver_used    = jnp.zeros(HAND_SIZE, dtype=jnp.bool_)
            init_carry = (init_receiver_used, init_giver_used, jnp.array(True))

            def loop_body(i, carry):
                receiver_used, giver_used, chain_valid = carry
                needed_rank = i  # i goes from 0 to NUM_RANKS-1

                # This iteration is only active for ranks in [fireworks_count, focus_rank)
                active = jnp.logical_and(needed_rank >= fireworks_count, needed_rank < focus_rank)

                # --- Receiver prompt (hinted card in coplayer's hand) ---
                receiver_card = coplayer_hand[:, focus_color, needed_rank].astype(jnp.bool_)
                prompt_candidates = jnp.logical_and(receiver_card, jnp.logical_and(hint_received, ~receiver_used))
                has_prompt = jnp.any(prompt_candidates)
                # leftmost = highest index (hands stored right-to-left: index 4 = leftmost)
                prompt_pos = (HAND_SIZE - 1) - jnp.argmax(prompt_candidates[::-1])

                # --- Giver fully-clued card ---
                giver_card = giver_hand[:, focus_color, needed_rank].astype(jnp.bool_)
                giver_candidates = jnp.logical_and(giver_card, jnp.logical_and(giver_fully_clued, ~giver_used))
                has_giver = jnp.any(giver_candidates)
                giver_pos = (HAND_SIZE - 1) - jnp.argmax(giver_candidates[::-1])

                # Has any valid connecting card from either source
                has_connection = jnp.logical_or(has_prompt, has_giver)

                # Prefer receiver prompt; fall back to giver card
                use_receiver = has_prompt

                new_receiver_used = jax.lax.select(
                    jnp.logical_and(active, use_receiver),
                    receiver_used.at[prompt_pos].set(True),
                    receiver_used,
                )
                new_giver_used = jax.lax.select(
                    jnp.logical_and(active, jnp.logical_and(~use_receiver, has_giver)),
                    giver_used.at[giver_pos].set(True),
                    giver_used,
                )
                new_chain_valid = jax.lax.select(
                    active,
                    jnp.logical_and(chain_valid, has_connection),
                    chain_valid,
                )

                return (new_receiver_used, new_giver_used, new_chain_valid)

            _, _, chain_valid = jax.lax.fori_loop(0, NUM_RANKS, loop_body, init_carry)
            return chain_valid

        def can_give_color_hint(color):
            has_any, focus = get_color_hint_focus(color)

            focus_colors, focus_ranks = jnp.nonzero(coplayer_hand.at[focus].get(), size=1)
            focus_color = focus_colors[0]
            focus_rank = focus_ranks[0]
            fireworks_count = jnp.sum(state.fireworks.at[focus_color].get())

            # Focus must be above directly playable (not a plain play clue)
            is_above_playable = focus_rank > fireworks_count

            chain_valid = find_connecting_chain(focus_color, focus_rank, fireworks_count, focus)

            return jax.lax.cond(
                has_any,
                lambda: jnp.logical_and(is_above_playable, chain_valid),
                lambda: jnp.array(False)
            )

        def can_give_rank_hint(rank):
            has_any, focus = get_rank_hint_focus(rank)

            focus_colors, focus_ranks = jnp.nonzero(coplayer_hand.at[focus].get(), size=1)
            focus_color = focus_colors[0]
            focus_rank = focus_ranks[0]
            fireworks_count = jnp.sum(state.fireworks.at[focus_color].get())

            is_above_playable = focus_rank > fireworks_count

            chain_valid = find_connecting_chain(focus_color, focus_rank, fireworks_count, focus)

            return jax.lax.cond(
                has_any,
                lambda: jnp.logical_and(is_above_playable, chain_valid),
                lambda: jnp.array(False)
            )

        valid_color_clues = jax.vmap(can_give_color_hint)(jnp.arange(NUM_COLORS)) # (NUM_COLORS,)
        valid_rank_clues = jax.vmap(can_give_rank_hint)(jnp.arange(NUM_RANKS)) # (NUM_RANKS,)

        return valid_color_clues, valid_rank_clues
    
    def check_convention_applies(self, state, **kwargs):
        valid_color_clues, valid_rank_clues = self.get_prompt_clues(state, **kwargs)
        hint_tokens_available = jnp.sum(state.info_tokens) > 0
        has_valid_clue = jnp.logical_or(jnp.any(valid_color_clues), jnp.any(valid_rank_clues))
        return jnp.logical_and(hint_tokens_available, has_valid_clue)
    
    def get_all_clue_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        # actions 10-14: color hints, 15-19: rank hints
        mask = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        mask = mask.at[10:20].set(True)
        return mask  # (N_ACTIONS,)
    
    def get_prompt_clue_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        valid_color_clues, valid_rank_clues = self.get_prompt_clues(state, **kwargs)
        # map color 0-4 -> actions 10-14, rank 0-4 -> actions 15-19
        mask = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        mask = mask.at[10:15].set(valid_color_clues)
        mask = mask.at[15:20].set(valid_rank_clues)
        return mask  # (N_ACTIONS,) 
    
    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        return jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
    
    def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        
        all_clue_action_idxs = self.get_all_clue_action_idxs(state, **kwargs)
        return  all_clue_action_idxs[a]
    
    def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        
        all_clue_action_idxs = self.get_all_clue_action_idxs(state, **kwargs)
        clue_action_taken = all_clue_action_idxs[a]
        convention_action_taken = clue_action_taken
        
        prompt_clue_action_idxs = self.get_prompt_clue_action_idxs(state, **kwargs)
        prompt_clue_action_taken = prompt_clue_action_idxs[a]

        convention_played = jnp.logical_and(convention_action_taken, prompt_clue_action_taken)
        convention_broken = jnp.logical_and(convention_action_taken, ~prompt_clue_action_taken)
        return convention_applies, convention_played, convention_broken, convention_action_taken, {}

    def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
        def _unset_non_prompt_hints(avail_actions):
            all_clue_idxs = self.get_all_clue_action_idxs(state, **kwargs)
            prompt_idxs = self.get_prompt_clue_action_idxs(state, **kwargs)

            # Keep all non-hint actions, and among hints only allow prompt clues
            allowed = jnp.logical_or(
                jnp.logical_not(all_clue_idxs),
                prompt_idxs,
            )
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.logical_and(avail_actions[agent], allowed).astype(jnp.float32)
            return new_avail_actions

        def _set_prompt_only(avail_actions):
            prompt_idxs = self.get_prompt_clue_action_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = prompt_idxs.astype(jnp.float32)
            return new_avail_actions

        def _add_prompt_actions(avail_actions):
            prompt_idxs = self.get_prompt_clue_action_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.logical_or(
                    avail_actions[agent].astype(jnp.bool_),
                    prompt_idxs,
                ).astype(jnp.float32)
            return new_avail_actions

        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = _unset_non_prompt_hints(avail_actions)
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_prompt_only(avail_actions), lambda: avail_actions)
        if mask_type == "IN":
            avail_actions = jax.lax.cond(convention_applies, lambda: _add_prompt_actions(avail_actions), lambda: avail_actions)
        return avail_actions
