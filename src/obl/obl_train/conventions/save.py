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
HINT_2_ACTION_IDX = 16
HINT_5_ACTION_IDX = 19
NUM_CARDS_OF_RANK=jnp.array([3, 2, 2, 2, 1])

class CriticalSaveConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        super().__init__()

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get() # (HAND_SIZE, NUM_COLORS, NUM_RANKS)

        # get hint information
        colors_hint_received = state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)

        # get chop index
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        def hint_tokens_available_check() -> bool:
            hint_tokens_available = jnp.sum(state.info_tokens) > 0
            return hint_tokens_available

        def is_critical_card(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]

            # is rank 5
            is_rank_5 = rank == 4
            
            # check if other versions have been discarded
            def get_discard_sums(color, rank) -> int:
                discard_sums = jnp.sum(state.discard_pile.at[:, color, rank].get())
                return discard_sums

            n_discarded = get_discard_sums(color, rank)
            n_remaining = NUM_CARDS_OF_RANK.at[rank].get() - n_discarded
            is_critical = n_remaining == 1
            return jnp.logical_and(is_critical, jnp.logical_not(is_rank_5)) # rank 5 is not part of critical save, have to use 5Save instead

        def get_color_hint_focus(color: int) -> tuple[bool, int]:
            # has any cards with this color
            color_mask = player_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE,)
            has_any = jnp.any(color_mask)

            # has unhinted cards with this color
            unhinted_color_mask = jnp.logical_and(color_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(
                has_chop,
                lambda: unhinted_color_mask.at[chop_index].get(),
                lambda: jnp.array(False, dtype=jnp.bool_),
            )
            has_unhinted = jnp.any(unhinted_color_mask)
            
            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_color_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(color_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus

        def get_rank_hint_focus(rank: int) -> tuple[bool, int]:
            # has any cards with this rank
            rank_mask = player_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE,)
            has_any = jnp.any(rank_mask)

            # has unhinted cards with this rank
            unhinted_rank_mask = jnp.logical_and(rank_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(
                has_chop,
                lambda: unhinted_rank_mask.at[chop_index].get(),
                lambda: jnp.array(False, dtype=jnp.bool_),
            )
            has_unhinted = jnp.any(unhinted_rank_mask)
            
            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_rank_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(rank_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus

        def can_give_color_hint(color: int) -> bool:
            has_any, focus = get_color_hint_focus(color)
            # check if chop is the focus
            is_chop_focus = focus == chop_index
            # check if the card at the focus is critical
            is_critical = is_critical_card(player_hand.at[focus].get())
            
            return jnp.logical_and(has_any, jnp.logical_and(is_chop_focus, is_critical))
            

        def can_give_rank_hint(rank: int) -> bool:
            has_any, focus = get_rank_hint_focus(rank)
            # check if has any cards with this rank
            # check if chop is the focus
            is_chop_focus = focus == chop_index
            # check if the card at the focus is critical
            is_critical = is_critical_card(player_hand.at[focus].get())
            return jnp.logical_and(has_any, jnp.logical_and(is_chop_focus, is_critical))

        can_give_color_hints = jax.vmap(can_give_color_hint, in_axes=[0])(jnp.arange(NUM_COLORS))
        can_give_rank_hints = jax.vmap(can_give_rank_hint, in_axes=[0])(jnp.arange(NUM_RANKS))
        conv_applies = jnp.logical_or(can_give_color_hints.any(), can_give_rank_hints.any()).astype(jnp.bool_)
        return jnp.logical_and(conv_applies, hint_tokens_available_check()) # Hint tokens need to be available

    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        return jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

    def get_chop_focus_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)
        has_chop = jnp.any(unhinted)

        # get chop index
        chop_index = jnp.argmax(unhinted)

        def get_color_hint_focus(color: int) -> tuple[bool, int]:
            # has any cards with this color
            color_mask = player_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE,)
            has_any = jnp.any(color_mask)

            # has unhinted cards with this color
            unhinted_color_mask = jnp.logical_and(color_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(
                has_chop,
                lambda: unhinted_color_mask.at[chop_index].get(),
                lambda: jnp.array(False, dtype=jnp.bool_),
            )
            has_unhinted = jnp.any(unhinted_color_mask)
            
            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_color_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(color_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus

        def get_rank_hint_focus(rank: int) -> tuple[bool, int]:
            # has any cards with this rank
            rank_mask = player_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE,)
            has_any = jnp.any(rank_mask)

            # has unhinted cards with this rank
            unhinted_rank_mask = jnp.logical_and(rank_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(
                has_chop,
                lambda: unhinted_rank_mask.at[chop_index].get(),
                lambda: jnp.array(False, dtype=jnp.bool_),
            )

            has_unhinted = jnp.any(unhinted_rank_mask)
            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_rank_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(rank_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus

        def can_give_color_hint(color: int) -> bool:
            has_any, focus = get_color_hint_focus(color)
            # check if chop is the focus
            is_chop_focus = focus == chop_index
            return jnp.logical_and(has_any, is_chop_focus)

        def can_give_rank_hint(rank: int) -> bool:
            has_any, focus = get_rank_hint_focus(rank)
            # check if chop is the focus
            is_chop_focus = focus == chop_index
            return jnp.logical_and(has_any, is_chop_focus)

        can_give_color_hints = jax.vmap(can_give_color_hint, in_axes=[0])(jnp.arange(NUM_COLORS))
        can_give_rank_hints = jax.vmap(can_give_rank_hint, in_axes=[0])(jnp.arange(NUM_RANKS))

        valid_critical_save_hint_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        valid_critical_save_hint_action_idxs = valid_critical_save_hint_action_idxs.at[2*HAND_SIZE + jnp.arange(NUM_COLORS)].set(can_give_color_hints)
        valid_critical_save_hint_action_idxs = valid_critical_save_hint_action_idxs.at[2*HAND_SIZE + NUM_COLORS + jnp.arange(NUM_RANKS)].set(can_give_rank_hints)
        return valid_critical_save_hint_action_idxs

    def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        conv_action_mask = self.get_chop_focus_hint_action_idxs(state, **kwargs) # NOTE: just check if a hint action taken that has a chop focus
        return conv_action_mask[a]

    def get_critical_save_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)
        has_chop = jnp.any(unhinted)

        # get chop index
        chop_index = jnp.argmax(unhinted)

        def is_critical_card(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            # Rank 5 is not part of critical save (use 5-Save convention instead)
            is_rank_5 = rank == 4
            n_discarded = jnp.sum(state.discard_pile.at[:, color, rank].get())
            n_remaining = NUM_CARDS_OF_RANK.at[rank].get() - n_discarded
            is_critical = n_remaining == 1
            return jnp.logical_and(is_critical, jnp.logical_not(is_rank_5))

        def get_color_hint_focus(color: int) -> tuple[bool, int]:
            # has any cards with this color
            color_mask = player_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE,)
            has_any = jnp.any(color_mask)

            # has unhinted cards with this color
            unhinted_color_mask = jnp.logical_and(color_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(
                has_chop,
                lambda: unhinted_color_mask.at[chop_index].get(),
                lambda: jnp.array(False, dtype=jnp.bool_),
            )
            has_unhinted = jnp.any(unhinted_color_mask)
            
            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_color_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(color_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus

        def get_rank_hint_focus(rank: int) -> tuple[bool, int]:
            # has any cards with this rank
            rank_mask = player_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE,)
            has_any = jnp.any(rank_mask)

            # has unhinted cards with this rank
            unhinted_rank_mask = jnp.logical_and(rank_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(
                has_chop,
                lambda: unhinted_rank_mask.at[chop_index].get(),
                lambda: jnp.array(False, dtype=jnp.bool_),
            )

            has_unhinted = jnp.any(unhinted_rank_mask)
            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_rank_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(rank_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus

        def can_give_color_hint(color: int) -> bool:
            has_any, focus = get_color_hint_focus(color)
            # check if chop is the focus
            is_chop_focus = focus == chop_index
            # check if the card at the focus is critical
            is_critical = is_critical_card(player_hand.at[focus].get())
            return jnp.logical_and(has_any, jnp.logical_and(is_chop_focus, is_critical))

        def can_give_rank_hint(rank: int) -> bool:
            has_any, focus = get_rank_hint_focus(rank)
            # if has_any is False, then no cards with this rank, so can't clue
            # check if chop is the focus
            is_chop_focus = focus == chop_index
            # check if the card at the focus is critical
            is_critical = is_critical_card(player_hand.at[focus].get())
            return jnp.logical_and(has_any, jnp.logical_and(is_chop_focus, is_critical))

        can_give_color_hints = jax.vmap(can_give_color_hint, in_axes=[0])(jnp.arange(NUM_COLORS))
        can_give_rank_hints = jax.vmap(can_give_rank_hint, in_axes=[0])(jnp.arange(NUM_RANKS))

        valid_critical_save_hint_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        valid_critical_save_hint_action_idxs = valid_critical_save_hint_action_idxs.at[2*HAND_SIZE + jnp.arange(NUM_COLORS)].set(can_give_color_hints)
        valid_critical_save_hint_action_idxs = valid_critical_save_hint_action_idxs.at[2*HAND_SIZE + NUM_COLORS + jnp.arange(NUM_RANKS)].set(can_give_rank_hints)
        return valid_critical_save_hint_action_idxs

    def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        conv_action_mask = self.get_chop_focus_hint_action_idxs(state, **kwargs) # NOTE: just check if a hint action is taken
        convention_action_taken = conv_action_mask[a]

        critical_save_hint_action_idxs = self.get_critical_save_hint_action_idxs(state, **kwargs)
        critical_save_hint_action_taken = critical_save_hint_action_idxs[a]

        convention_played = jnp.logical_and(convention_action_taken, critical_save_hint_action_taken).astype(jnp.bool_)
        convention_broken = jnp.logical_and(convention_action_taken, jnp.logical_not(critical_save_hint_action_taken)).astype(jnp.bool_)

        return convention_applies, convention_played, convention_broken, convention_action_taken, {}

    def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
        def _unset_hint_for_non_critical_save_idxs(avail_actions):
            chop_focus_hint_action_idxs = self.get_chop_focus_hint_action_idxs(state, **kwargs)
            critical_save_hint_action_idxs = self.get_critical_save_hint_action_idxs(state, **kwargs)
            allowed = jnp.logical_or(
                jnp.logical_not(chop_focus_hint_action_idxs),   # keep all non-hint actions
                critical_save_hint_action_idxs,     # among hints, allow only critical save hints
            )
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.logical_and(avail_actions[agent], allowed).astype(jnp.float32) # zero out hint actions for non-critical save cards
            return new_avail_actions

        def _set_critical_save_hint_action_only_if_conv_applies(avail_actions): # Add critical save hint actions to zeroed out actions
            critical_save_hint_action_idxs = self.get_critical_save_hint_action_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                # Restrict to critical-save hints that are also legal (e.g. hint tokens available)
                new_avail_actions[agent] = jnp.logical_or(
                    jnp.zeros_like(avail_actions[agent], dtype=jnp.bool_),
                    critical_save_hint_action_idxs,
                ).astype(jnp.float32)
            return new_avail_actions

        def _set_critical_save_hint_actions(avail_actions): # Add chop focus hint actions to avail actions
            critical_save_hint_action_idxs = self.get_critical_save_hint_action_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.logical_or(
                    avail_actions[agent].astype(jnp.bool_),
                    critical_save_hint_action_idxs,
                ).astype(jnp.float32)
            return new_avail_actions

        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            # avail_actions = _set_critical_save_hint_actions(avail_actions)
            # Only restrict hints when the convention doesn't apply.
            avail_actions = jax.lax.cond(convention_applies, lambda: avail_actions, lambda: _unset_hint_for_non_critical_save_idxs(avail_actions))
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_critical_save_hint_action_only_if_conv_applies(avail_actions), lambda: avail_actions)
        if mask_type == "IN":
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_critical_save_hint_actions(avail_actions), lambda: avail_actions)
        return avail_actions

class FiveSaveConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        super().__init__()

    def get_chop_metrics(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> dict:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        chop_color, chop_rank = jnp.nonzero(player_hand.at[chop_index].get(), size=1)
        chop_color = chop_color[0]
        chop_rank = chop_rank[0]

        is_5_on_chop = jnp.logical_and(has_chop, chop_rank == 4)

        def is_playable(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()
            is_playable = rank == jnp.sum(color_fireworks)
            return is_playable

        _is_playable = is_playable(player_hand.at[chop_index].get())

        return {
            "has_chop": has_chop,
            "chop_index": chop_index,
            "chop_color": chop_color,
            "chop_rank": chop_rank,
            "is_5_on_chop": is_5_on_chop,
            "is_playable": _is_playable,
            
        }

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        has_chop = chop_metrics["has_chop"]
        is_5_on_chop = chop_metrics["is_5_on_chop"]
        is_playable = chop_metrics["is_playable"]

        def hint_tokens_available_check() -> bool:  
            return jnp.sum(state.info_tokens) > 0

        # convention applies if chop exists, there's a 5 on the chop, it's playable on chop, and hint tokens are available
        convention_applies = jnp.logical_and(
            jnp.logical_and(has_chop, is_5_on_chop),
            jnp.logical_and(jnp.logical_not(is_playable), hint_tokens_available_check()),
        )
        return convention_applies

    def get_5save_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:

        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[HINT_5_ACTION_IDX].set(True)
        return conv_action_idxs

    def get_color_or_5save_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[2*HAND_SIZE + chop_color].set(True)
        conv_action_idxs = conv_action_idxs.at[HINT_5_ACTION_IDX].set(True)
        return conv_action_idxs

    def color_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[2*HAND_SIZE + chop_color].set(True)
        return conv_action_idxs
   
    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        return conv_action_idxs

    def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        # check convention applies
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        conv_action_mask = self.get_color_or_5save_hint_action_idxs(state, **kwargs) # NOTE: just check if a hint action is taken
        return jax.lax.cond(convention_applies, lambda: conv_action_mask[a], lambda: False)

    def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]

        color_or_5save_hint_action_idxs = self.get_color_or_5save_hint_action_idxs(state, **kwargs)
        convention_action_taken = color_or_5save_hint_action_idxs[a]

        color_hint_action_idxs = self.color_hint_action_idxs(state, **kwargs)
        color_hint_action_taken = color_hint_action_idxs[a]

        _5save_hint_action_idxs = self.get_5save_hint_action_idxs(state, **kwargs)
        _5save_hint_action_taken = _5save_hint_action_idxs[a]

        convention_played = jnp.logical_and(convention_applies, _5save_hint_action_taken).astype(jnp.bool_)
        convention_broken = jnp.logical_and(convention_applies, color_hint_action_taken).astype(jnp.bool_)
        return convention_applies, convention_played, convention_broken, convention_action_taken, {}

    def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
        def _unset_color_hint_for_5save(avail_actions):
            chop_metrics = self.get_chop_metrics(state, **kwargs)
            chop_color = chop_metrics["chop_color"]
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = avail_actions[agent].at[2*HAND_SIZE + chop_color].set(False).astype(jnp.float32)
            return new_avail_actions

        def _set_5save_hint_only_if_conv_applies(avail_actions):
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.zeros_like(avail_actions[agent], dtype=jnp.float32) # set all actions to False
                new_avail_actions[agent] = new_avail_actions[agent].at[HINT_5_ACTION_IDX].set(True).astype(jnp.float32)
            return new_avail_actions

        def _set_5save_hint_actions(avail_actions):
            _5save_hint_action_idxs = self.get_5save_hint_action_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = avail_actions[agent].at[HINT_5_ACTION_IDX].set(True).astype(jnp.float32)
            return new_avail_actions

        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _unset_color_hint_for_5save(avail_actions), lambda: avail_actions)
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_5save_hint_only_if_conv_applies(avail_actions), lambda: avail_actions)
        if mask_type == "IN":
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_5save_hint_actions(avail_actions), lambda: avail_actions)
        return avail_actions

class TwoSaveConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        super().__init__()

    def get_chop_metrics(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> dict:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        chop_color, chop_rank = jnp.nonzero(player_hand.at[chop_index].get(), size=1)
        chop_color = chop_color[0]
        chop_rank = chop_rank[0]

        is_2_on_chop = jnp.logical_and(has_chop, chop_rank == 1)

        def is_playable(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()
            is_playable = rank == jnp.sum(color_fireworks)
            return is_playable

        _is_playable = is_playable(player_hand.at[chop_index].get())

        def is_only_visible_copy(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]

            # Check 1: another unhinted identical copy in coplayer's hand (excluding chop itself)
            color_rank_mask = player_hand[:, color, rank].astype(jnp.bool_)
            unclued_copy_mask = jnp.logical_and(color_rank_mask, unhinted).at[chop_index].set(False)
            has_other_unclued_copy_in_coplayer_hand = unclued_copy_mask.any()

            # Check 2: fully hinted (color AND rank known) identical copy in current player's own hand
            cur_player_hand = state.player_hands.at[cur_player_idx].get()
            cur_colors_hinted = state.colors_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)
            cur_ranks_hinted = state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)
            cur_fully_hinted = jnp.logical_and(cur_colors_hinted, cur_ranks_hinted)
            cur_color_rank_mask = cur_player_hand[:, color, rank].astype(jnp.bool_)
            has_fully_hinted_copy_in_own_hand = jnp.logical_and(cur_color_rank_mask, cur_fully_hinted).any()

            return jnp.logical_and(
                jnp.logical_not(has_other_unclued_copy_in_coplayer_hand),
                jnp.logical_not(has_fully_hinted_copy_in_own_hand),
            )

        _is_only_visible_copy = is_only_visible_copy(player_hand.at[chop_index].get())

        return {
            "has_chop": has_chop,
            "chop_index": chop_index,
            "chop_color": chop_color,
            "chop_rank": chop_rank,
            "is_2_on_chop": is_2_on_chop,
            "is_playable": _is_playable,
            "is_only_visible_copy": _is_only_visible_copy,
        }

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        has_chop = chop_metrics["has_chop"]
        is_2_on_chop = chop_metrics["is_2_on_chop"]
        is_playable = chop_metrics["is_playable"]
        is_only_visible_copy = chop_metrics["is_only_visible_copy"]
        
        def hint_tokens_available_check() -> bool:
            return jnp.sum(state.info_tokens) > 0
        
        convention_applies = jnp.logical_and(
            jnp.logical_and(has_chop, is_2_on_chop),
            jnp.logical_and(jnp.logical_not(is_playable), 
            jnp.logical_and(is_only_visible_copy, hint_tokens_available_check())),
        )
        return convention_applies

    def get_2save_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[HINT_2_ACTION_IDX].set(True)
        return conv_action_idxs

    def get_color_or_2save_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[2*HAND_SIZE + chop_color].set(True)
        conv_action_idxs = conv_action_idxs.at[HINT_2_ACTION_IDX].set(True)
        return conv_action_idxs

    def color_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[2*HAND_SIZE + chop_color].set(True)
        return conv_action_idxs

    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        return conv_action_idxs

    def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        color_or_2save_hint_action_idxs = self.get_color_or_2save_hint_action_idxs(state, **kwargs)
        return jax.lax.cond(convention_applies, lambda: color_or_2save_hint_action_idxs[a], lambda: False)
    
    def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        
        color_or_2save_hint_action_idxs = self.get_color_or_2save_hint_action_idxs(state, **kwargs)
        convention_action_taken = color_or_2save_hint_action_idxs[a]
        
        color_hint_action_idxs = self.color_hint_action_idxs(state, **kwargs)
        color_hint_action_taken = color_hint_action_idxs[a]
        
        _2save_hint_action_idxs = self.get_2save_hint_action_idxs(state, **kwargs)
        _2save_hint_action_taken = _2save_hint_action_idxs[a]
        
        convention_played = jnp.logical_and(convention_applies, _2save_hint_action_taken).astype(jnp.bool_)
        convention_broken = jnp.logical_and(convention_applies, color_hint_action_taken).astype(jnp.bool_)
        return convention_applies, convention_played, convention_broken, convention_action_taken, {}

    def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
        def _unset_color_hint_for_2save(avail_actions):
            chop_metrics = self.get_chop_metrics(state, **kwargs)
            chop_color = chop_metrics["chop_color"]
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = avail_actions[agent].at[2*HAND_SIZE + chop_color].set(False).astype(jnp.float32)
            return new_avail_actions

        def _set_2save_hint_only_if_conv_applies(avail_actions):
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.zeros_like(avail_actions[agent], dtype=jnp.float32) # set all actions to False
                new_avail_actions[agent] = new_avail_actions[agent].at[HINT_2_ACTION_IDX].set(True).astype(jnp.float32)
            return new_avail_actions

        def _set_2save_hint_actions(avail_actions):
            _2save_hint_action_idxs = self.get_2save_hint_action_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = avail_actions[agent].at[HINT_2_ACTION_IDX].set(True).astype(jnp.float32)
            return new_avail_actions
        
        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _unset_color_hint_for_2save(avail_actions), lambda: avail_actions)
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_2save_hint_only_if_conv_applies(avail_actions), lambda: avail_actions)
        if mask_type == "IN":
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_2save_hint_actions(avail_actions), lambda: avail_actions)
        return avail_actions