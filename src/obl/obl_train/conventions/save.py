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
HINT_5_ACTION_IDX = 19

class FiveSaveConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        super().__init__()

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        # check if there's a 5 on the chop
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)
        chop_index = jnp.argmax(unhinted)
        has_chop_card = jnp.any(unhinted)

        chop_color, chop_rank = jnp.nonzero(player_hand.at[chop_index].get(), size=1)
        chop_color = chop_color[0]
        chop_rank = chop_rank[0]

        jax.debug.print("chop_rank={}", chop_rank)
        jax.debug.print("chop_color={}", chop_color)
        jax.debug.print("has_chop_card={}", has_chop_card)
        jax.debug.print("chop_index={}", chop_index)
        jax.debug.print("unhinted={}", unhinted)
        
        def hint_tokens_available_check() -> bool:
            return jnp.sum(state.info_tokens) > 0 

        return jax.lax.cond(
            has_chop_card,
            lambda _: jnp.logical_and(hint_tokens_available_check(), chop_rank == 4),
            lambda _: False,
            operand=None,
        )

    def get_5_chop_hint_color_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        # check if there's a 5 on the chop
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)
        chop_index = jnp.argmax(unhinted)
        has_chop_card = jnp.any(unhinted)

        chop_color, chop_rank = jnp.nonzero(player_hand.at[chop_index].get(), size=1)
        chop_color = chop_color[0]
        chop_rank = chop_rank[0]

        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = jax.lax.cond(
            has_chop_card,
            lambda _: conv_action_idxs.at[2*HAND_SIZE + chop_color].set(True),
            lambda _: conv_action_idxs,
            operand=None,
        )
        return conv_action_idxs

    def get_5_chop_hint_rank_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[HINT_5_ACTION_IDX].set(True)
        return conv_action_idxs

    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        return conv_action_idxs

    def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        # check if hint 5 rank action is taken
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        conv_action_mask = self.get_5_chop_hint_rank_idxs(state, **kwargs) # NOTE: just check if a hint action is taken
        return conv_action_mask[a]

    def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]

        conv_hint_5_rank_idxs = self.get_5_chop_hint_rank_idxs(state, **kwargs)
        hint_5_rank_action_taken = conv_hint_5_rank_idxs[a]

        conv_hint_5_color_idxs = self.get_5_chop_hint_color_idxs(state, **kwargs)
        chop_5_color_action_taken = conv_hint_5_color_idxs[a]

        convention_played = jnp.logical_and(convention_applies, hint_5_rank_action_taken).astype(jnp.bool_)
        convention_broken = jnp.logical_and(convention_applies, chop_5_color_action_taken).astype(jnp.bool_)
        convention_action_taken = hint_5_rank_action_taken

        return convention_applies, convention_played, convention_broken, convention_action_taken, {}

    def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
        def _unset_color_hint_of_chop(avail_actions):
            chop_color_hint_idxs = self.get_5_chop_hint_color_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.logical_and(avail_actions[agent], jnp.logical_not(chop_color_hint_idxs)).astype(jnp.float32)
            return new_avail_actions

        def _set_5_rank_hint_only_if_conv_applies(avail_actions):
            conv_hint_5_rank_idxs = self.get_5_chop_hint_rank_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.zeros_like(avail_actions[agent], dtype=jnp.float32) # set all actions to False
                new_avail_actions[agent] = jnp.logical_or(new_avail_actions[agent], conv_hint_5_rank_idxs).astype(jnp.float32)
            return new_avail_actions

        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _unset_color_hint_of_chop(avail_actions), lambda: avail_actions)
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_5_rank_hint_only_if_conv_applies(avail_actions), lambda: avail_actions)
        return avail_actions