from conventions.base import BaseConventionVerifier
from conventions.registry import register_convention
import jax
import jaxmarl
import jax.numpy as jnp
from typing import Any, List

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

@register_convention("play")
class PlayConventionVerifier(BaseConventionVerifier):
    # "play" atom has no payload params.
    PARAM_SIZE: int = 0

    def __init__(self):
        super().__init__()

    @classmethod
    def encode_params(cls, atom_spec: Any) -> jnp.ndarray:
        """
        Encode params for a single play atom.

        Supported forms:
          - "play"
          - ["play"]
          - ["play", ...] (extra payload ignored for compatibility)
        """
        if isinstance(atom_spec, str):
            if atom_spec != "play":
                raise ValueError(f"Expected 'play' atom, got: {atom_spec!r}")
            return jnp.zeros((0,), dtype=jnp.int32)

        if isinstance(atom_spec, (list, tuple)) and len(atom_spec) >= 1:
            if atom_spec[0] != "play":
                raise ValueError(f"Expected ['play', ...] atom, got: {atom_spec!r}")
            return jnp.zeros((0,), dtype=jnp.int32)

        raise ValueError(f"Unrecognized play atom format: {atom_spec!r}")

    @classmethod
    def atom_applies(
        cls,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        params: jnp.ndarray,
    ) -> jnp.bool_:
        # "play" carries no params; ignore `params`.
        verifier = cls()
        return verifier.check_convention_applies(state)

    @classmethod
    def atom_action_mask(
        cls,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        params: jnp.ndarray,
    ) -> jnp.ndarray:
        # "play" carries no params; ignore `params`.
        verifier = cls()
        return verifier.get_play_hint_action_idxs(state).astype(jnp.bool_)

    @classmethod
    def atom_verify(
        cls,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        params: jnp.ndarray,
        actions: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        Legacy-compatible play metrics:
        - action_taken: any hint action
        - played: hint AND play-hint
        - broken: hint AND NOT play-hint
        """
        verifier = cls()
        convention_applies = verifier.check_convention_applies(state)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        action = actions[cur_player_idx]

        hint_action_mask = verifier.get_hint_action_idxs(state)
        play_hint_action_mask = verifier.get_play_hint_action_idxs(state)

        convention_action_taken = hint_action_mask[action]
        play_hint_action_taken = play_hint_action_mask[action]
        convention_played = jnp.logical_and(convention_action_taken, play_hint_action_taken).astype(jnp.bool_)
        convention_broken = jnp.logical_and(convention_action_taken, jnp.logical_not(play_hint_action_taken)).astype(jnp.bool_)
        return jnp.stack(
            [
                jnp.asarray(convention_applies, dtype=jnp.bool_),
                jnp.asarray(convention_played, dtype=jnp.bool_),
                jnp.asarray(convention_broken, dtype=jnp.bool_),
                jnp.asarray(convention_action_taken, dtype=jnp.bool_),
            ],
            axis=0,
        )

    @classmethod
    def atom_apply_mask_if(
        cls,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        params: jnp.ndarray,
        legal_actions_AN: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        Legacy IF behavior for play:
        zero out hint actions that are not play-hints (applies regardless of convention_applies).
        """
        verifier = cls()
        legal_actions_AN = jnp.asarray(legal_actions_AN, dtype=jnp.bool_)
        hint_action_idxs = verifier.get_hint_action_idxs(state).astype(jnp.bool_)
        play_hint_action_idxs = verifier.get_play_hint_action_idxs(state).astype(jnp.bool_)
        allowed_A = jnp.logical_or(
            jnp.logical_not(hint_action_idxs),
            play_hint_action_idxs,
        )
        return jnp.logical_and(legal_actions_AN, allowed_A[None, :])

    @classmethod
    def atom_apply_mask_fi(
        cls,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        params: jnp.ndarray,
        legal_actions_AN: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        Legacy FI behavior for play:
        if convention applies, allow only play-hints; otherwise keep actions unchanged.
        """
        verifier = cls()
        legal_actions_AN = jnp.asarray(legal_actions_AN, dtype=jnp.bool_)
        convention_applies = verifier.check_convention_applies(state)
        play_hint_action_idxs = verifier.get_play_hint_action_idxs(state).astype(jnp.bool_)
        only_play_hints_AN = jnp.broadcast_to(play_hint_action_idxs[None, :], legal_actions_AN.shape)
        return jax.lax.cond(
            convention_applies,
            lambda _: only_play_hints_AN,
            lambda _: legal_actions_AN,
            operand=None,
        )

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

        # jax.debug.print("unhinted={}", unhinted)
        # jax.debug.print("chop_index={}", chop_index)
        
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

        def get_color_hint_focus(color: int) -> tuple[bool, int]:
            # has any cards with this color
            color_mask = player_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE,)
            has_any = jnp.any(color_mask)

            # has unhinted cards with this color
            unhinted_color_mask = jnp.logical_and(color_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(
                has_chop,
                lambda: unhinted_color_mask.at[chop_index].get(),
                lambda: False,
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
                lambda: False,
            )
            has_unhinted = jnp.any(unhinted_rank_mask)
            
            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_rank_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(rank_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus

        def can_give_color_hint(color: int) -> bool:
            has_any, last_true = get_color_hint_focus(color)
            # if has_any is False, then no cards with this color, so can't clue
            # if has_any is True, check if that card is playable
            return jax.lax.cond(has_any, lambda: is_playable(player_hand.at[last_true].get()), lambda: False)

        def can_give_rank_hint(rank: int) -> bool:
            has_any, last_true = get_rank_hint_focus(rank)
            # if has_any is False, then no cards with this rank, so can't clue
            # if has_any is True, check if that card is playable
            return jax.lax.cond(has_any, lambda: is_playable(player_hand.at[last_true].get()), lambda: False)
        
        can_give_color_hints = jax.vmap(can_give_color_hint, in_axes=[0])(jnp.arange(NUM_COLORS))
        can_give_rank_hints = jax.vmap(can_give_rank_hint, in_axes=[0])(jnp.arange(NUM_RANKS))
        conv_applies = jnp.logical_or(can_give_color_hints.any(), can_give_rank_hints.any()).astype(jnp.bool_)
        return jnp.logical_and(conv_applies, hint_tokens_available_check()) # Hint tokens need to be available

    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        return jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

    def get_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        hint_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        hint_action_idxs = hint_action_idxs.at[2*HAND_SIZE + jnp.arange(NUM_COLORS+NUM_RANKS)].set(True)
        return hint_action_idxs

    def get_play_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        # get hint information
        colors_hint_received = state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)
        has_chop = jnp.any(unhinted)

        # get chop index
        chop_index = jnp.argmax(unhinted)

        def is_playable(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()
            is_playable = rank == jnp.sum(color_fireworks)
            return is_playable

        def get_color_hint_focus(color: int) -> tuple[bool, int]:
            # has any cards with this color
            color_mask = player_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE,)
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

        def get_rank_hint_focus(rank: int) -> tuple[bool, int]:
            # has any cards with this rank
            rank_mask = player_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE,)
            has_any = jnp.any(rank_mask)

            # has unhinted cards with this rank
            unhinted_rank_mask = jnp.logical_and(rank_mask, unhinted)
            unhinted_includes_chop = jax.lax.cond(
                has_chop,
                lambda: unhinted_rank_mask.at[chop_index].get(),
                lambda: False,
            )
            has_unhinted = jnp.any(unhinted_rank_mask)
            
            last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_rank_mask[::-1])
            unhinted_focus = jax.lax.select(unhinted_includes_chop, chop_index, last_true_unhinted)
            hinted_focus = (HAND_SIZE - 1) - jnp.argmax(rank_mask[::-1])
            focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

            return has_any, focus

        def can_give_color_hint(color: int) -> bool:
            has_any, last_true = get_color_hint_focus(color)
            # jax.debug.print("color={} focus={}", color, last_true)
            # if has_any is False, then no cards with this color, so can't clue
            # if has_any is True, check if that card is playable
            return jax.lax.cond(has_any, lambda: is_playable(player_hand.at[last_true].get()), lambda: False)

        def can_give_rank_hint(rank: int) -> bool:
            has_any, last_true = get_rank_hint_focus(rank)
            # jax.debug.print("rank={} focus={}", rank, last_true)
            # if has_any is False, then no cards with this rank, so can't clue
            # if has_any is True, check if that card is playable
            return jax.lax.cond(has_any, lambda: is_playable(player_hand.at[last_true].get()), lambda: False)

        can_give_color_hints = jax.vmap(can_give_color_hint, in_axes=[0])(jnp.arange(NUM_COLORS)).astype(jnp.bool_)
        can_give_rank_hints = jax.vmap(can_give_rank_hint, in_axes=[0])(jnp.arange(NUM_RANKS)).astype(jnp.bool_)

        valid_play_hint_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        valid_play_hint_action_idxs = valid_play_hint_action_idxs.at[2*HAND_SIZE + jnp.arange(NUM_COLORS)].set(can_give_color_hints)
        valid_play_hint_action_idxs = valid_play_hint_action_idxs.at[2*HAND_SIZE + NUM_COLORS + jnp.arange(NUM_RANKS)].set(can_give_rank_hints)
        return valid_play_hint_action_idxs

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

            allowed = jnp.logical_or(
                jnp.logical_not(hint_action_idxs),   # keep all non-hint actions
                play_hint_action_idxs,               # among hints, allow only play-hints
            )
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.logical_and(avail_actions[agent], allowed).astype(jnp.float32) # zero out hint actions for non-playable cards
            return new_avail_actions

        def _set_play_hint_action_only_if_conv_applies(avail_actions):
            play_hint_action_idxs = self.get_play_hint_action_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.zeros_like(avail_actions[agent], dtype=jnp.float32) # set all actions to False
                new_avail_actions[agent] = jnp.logical_or(new_avail_actions[agent], play_hint_action_idxs).astype(jnp.float32)
            return new_avail_actions

        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = _unset_hint_for_non_playable_idxs(avail_actions) # NOTE: unset hint actions when focus is not playable
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_play_hint_action_only_if_conv_applies(avail_actions), lambda: avail_actions)
        return avail_actions

        

    


        
        

        