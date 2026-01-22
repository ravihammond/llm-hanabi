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

class PlayConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        super().__init__()

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer].get()
        
        def is_playable(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()
            is_playable = rank == jnp.sum(color_fireworks)
            return is_playable

        def hint_tokens_available_check() -> bool:
            hint_tokens_available = jnp.sum(state.info_tokens) > 0
            return hint_tokens_available

        playable_cards_mask = jax.vmap(is_playable, in_axes=[0])(player_hand) # (HAND_SIZE, )
        exists_playable_card = jnp.any(playable_cards_mask) # scalar
        conv_applies = jnp.logical_and(exists_playable_card, hint_tokens_available_check())

        return conv_applies

    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        return jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

    def get_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        conv_action_idxs_hint = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs_hint = conv_action_idxs_hint.at[2*HAND_SIZE + jnp.arange(NUM_COLORS+NUM_RANKS)].set(True)
        return conv_action_idxs_hint

    def get_play_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer].get()
        
        def is_playable(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()
            is_playable = rank == jnp.sum(color_fireworks)
            return is_playable 

        playable_cards_mask = jax.vmap(is_playable, in_axes=[0])(player_hand) # (HAND_SIZE, )
        
        color_hint_available_mask = jnp.zeros(NUM_COLORS, dtype=jnp.bool_)
        rank_hint_available_mask = jnp.zeros(NUM_RANKS, dtype=jnp.bool_)

        def _body(i, masks):
            color_mask, rank_mask = masks

            def _update(_):
                color, rank = jnp.nonzero(player_hand.at[i].get(), size=1)
                color = color[0]
                rank = rank[0]
                return (
                    color_mask.at[color].set(True),
                    rank_mask.at[rank].set(True),
                )

            return jax.lax.cond(
                playable_cards_mask[i],
                _update,
                lambda _: (color_mask, rank_mask),
                operand=None,
            )

        color_hint_available_mask, rank_hint_available_mask = jax.lax.fori_loop(
            0,
            HAND_SIZE,
            _body,
            (color_hint_available_mask, rank_hint_available_mask),
        )

        conv_action_idxs_play_hints = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        # set only those color/rank hints that are available
        conv_action_idxs_play_hints = conv_action_idxs_play_hints.at[2*HAND_SIZE + jnp.arange(NUM_COLORS)].set(color_hint_available_mask)
        conv_action_idxs_play_hints = conv_action_idxs_play_hints.at[2*HAND_SIZE + NUM_COLORS + jnp.arange(NUM_RANKS)].set(rank_hint_available_mask)
        return conv_action_idxs_play_hints

    def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        conv_action_mask = self.get_hint_action_idxs(state, **kwargs) # NOTE: just check if a hint action is taken
        return conv_action_mask[a]

    def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        convention_applies = self.check_convention_applies(state, **kwargs)
        
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        conv_action_mask = self.get_hint_action_idxs(state, **kwargs) # NOTE: just check if a hint action is taken
        convention_action_taken = conv_action_mask[a]

        play_hint_action_idxs = self.get_play_hint_action_idxs(state, **kwargs)
        play_hint_action_taken = play_hint_action_idxs[a]
        
        convention_played = jnp.logical_and(convention_action_taken, play_hint_action_taken).astype(jnp.bool_)
        convention_broken = jnp.logical_and(convention_action_taken, jnp.logical_not(play_hint_action_taken)).astype(jnp.bool_)
        return convention_applies, convention_played, convention_broken, convention_action_taken, {}

    def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
        def _unset_hint_for_non_playable_idxs(avail_actions):
            hint_action_idxs = self.get_hint_action_idxs(state, **kwargs)
            play_hint_action_idxs = self.get_play_hint_action_idxs(state, **kwargs)
            conv_action_idxs = hint_action_idxs.copy()
            conv_action_idxs = conv_action_idxs.at[2*HAND_SIZE + jnp.arange(NUM_COLORS+NUM_RANKS)].set(
                jnp.logical_and(
                    hint_action_idxs[2*HAND_SIZE + jnp.arange(NUM_COLORS+NUM_RANKS)],
                    jnp.logical_not(play_hint_action_idxs[2*HAND_SIZE + jnp.arange(NUM_COLORS+NUM_RANKS)])
                )
            )
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.logical_and(avail_actions[agent], jnp.logical_not(conv_action_idxs)).astype(jnp.float32)
            return new_avail_actions

        

    


        
        

        