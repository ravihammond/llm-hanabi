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

class ChopConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        super().__init__()

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        colors_hint_received = state.colors_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        has_unhinted = jnp.any(jnp.logical_not(hint_received))
        return has_unhinted

    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        return jnp.zeros(N_ACTIONS, dtype=jnp.bool_) # NOTE: Not applicable here since we have two separate actions

    def get_discard_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:

        conv_action_idxs_discard = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs_discard = conv_action_idxs_discard.at[jnp.arange(HAND_SIZE)].set(True)

        return conv_action_idxs_discard

    def get_chop_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        
        colors_hint_received = state.colors_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)

        unhinted = jnp.logical_not(hint_received)
        # jax.debug.print("unhinted={}", unhinted)
        # jax.debug.print("colors_hint_received={}", colors_hint_received)
        # jax.debug.print("ranks_hint_received={}", ranks_hint_received)
        has_unhinted = jnp.any(unhinted)
        # Want the oldest unhinted slot
        # - `argmax(unhinted)` returns the first True (what we want)
        chop_idx = jnp.argmax(unhinted)
        # jax.debug.print("chop_idx={}", chop_idx)

        conv_action_idxs_chop = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs_chop = conv_action_idxs_chop.at[chop_idx].set(True)

        return jax.lax.cond( # Return zeros if no unhinted card, then chop has no meaning
            has_unhinted,
            lambda _: conv_action_idxs_chop,
            lambda _: jnp.zeros(N_ACTIONS, dtype=jnp.bool_),
            operand=None,
        ), chop_idx

    def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        # `UnionConventionVerifier.verify()` expects scalar booleans per verifier.
        # `actions` is shape (num_agents,), so index the acting player's action first.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]

        convention_actions_discard_mask = self.get_discard_action_idxs(state, **kwargs)
        return convention_actions_discard_mask[a]

    def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        convention_applies = self.check_convention_applies(state, **kwargs)

        # `UnionConventionVerifier.verify()` expects scalar booleans per verifier.
        # `actions` is shape (num_agents,), so index the acting player's action first.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        
        convention_actions_discard_mask = self.get_discard_action_idxs(state, **kwargs)
        convention_actions_discard_taken = convention_actions_discard_mask[a] # scalar: did acting player discard?

        # convention played if discard action taken and chop action taken
        convention_actions_chop_mask, _ = self.get_chop_action_idxs(state, **kwargs)
        convention_actions_chop_taken = convention_actions_chop_mask[a] # di
        convention_played = jnp.logical_and(convention_actions_discard_taken, convention_actions_chop_taken).astype(jnp.bool_)  # scalar

        # convention broken if discard action taken but chop action not taken
        convention_broken = jnp.logical_and(convention_actions_discard_taken, jnp.logical_not(convention_actions_chop_taken)).astype(jnp.bool_)  # scalar

        # convention action taken if discard action taken 
        convention_action_taken = convention_actions_discard_taken

        return convention_applies, convention_played, convention_broken, convention_action_taken, {}

    def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
        def _unset_discard_for_non_chop_idxs(avail_actions):
            chop_action_idxs, _ = self.get_chop_action_idxs(state, **kwargs)
            discard_action_idxs = self.get_discard_action_idxs(state, **kwargs)
            conv_action_idxs = discard_action_idxs.copy()
            conv_action_idxs = conv_action_idxs.at[jnp.arange(HAND_SIZE)].set(
                jnp.logical_and(
                    discard_action_idxs[jnp.arange(HAND_SIZE)],
                    jnp.logical_not(chop_action_idxs[jnp.arange(HAND_SIZE)])
                )
            )
            
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.logical_and(avail_actions[agent], jnp.logical_not(conv_action_idxs)).astype(jnp.float32)
            return new_avail_actions
        
        def _set_chop_action_only_if_conv_applies(avail_actions):
            chop_action_idxs, chop_idx = self.get_chop_action_idxs(state, **kwargs)
            
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.zeros_like(avail_actions[agent], dtype=jnp.float32) # set all actions to False
                new_avail_actions[agent] = jnp.logical_or(new_avail_actions[agent], chop_action_idxs).astype(jnp.float32)
            return new_avail_actions

        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = _unset_discard_for_non_chop_idxs(avail_actions) # NOTE: restrict discard of non-chop cards. If all cards are hinted, then no discard is allowed.
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_chop_action_only_if_conv_applies(avail_actions), lambda: avail_actions) # NOTE: set chop discard only if convention applies.
        
        return avail_actions


    