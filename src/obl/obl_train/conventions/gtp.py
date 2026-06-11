from conventions.base import BaseConventionVerifier
from conventions.semantic import ConventionSemanticProviderResult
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
NUM_CARDS_OF_RANK = jnp.array([3, 2, 2, 2, 1])

class GTPConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        super().__init__()

    def hint_tokens_available(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        return jnp.sum(state.info_tokens) > 0

    def get_good_touch_clues(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        coplayer_hand = state.player_hands.at[coplayer_idx].get()
        cur_player_hand = state.player_hands.at[cur_player_idx].get()

        def is_already_played(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()
            return rank < jnp.sum(color_fireworks)

        def is_unplayable(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()
            played_count = jnp.sum(color_fireworks)
            discard_pile = getattr(
                state,
                "discard_pile",
                jnp.zeros((0, NUM_COLORS, NUM_RANKS), dtype=jnp.int32),
            )

            lower_ranks = jnp.arange(NUM_RANKS)
            lower_needed = jnp.logical_and(lower_ranks < rank, lower_ranks >= played_count)
            discarded_by_rank = jnp.sum(discard_pile[:, color, :], axis=0)
            all_lower_copies_discarded = discarded_by_rank >= NUM_CARDS_OF_RANK
            blocked_lower_rank = jnp.any(jnp.logical_and(lower_needed, all_lower_copies_discarded))
            return jnp.logical_or(is_already_played(card), blocked_lower_rank)

        def is_duplicate(card_idx: jnp.ndarray, coplayer_hand: jnp.ndarray, cur_player_hand: jnp.ndarray) -> bool:
            card = coplayer_hand.at[card_idx].get()
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]

            # Check 1: another copy of the same card exists elsewhere in the coplayer's hand
            copies_in_coplayer = jnp.sum(coplayer_hand[:, color, rank])
            has_duplicate_in_coplayer = copies_in_coplayer > 1

            # Check 2: same card is fully clued (color AND rank revealed) in the current player's hand
            cur_colors_revealed = state.colors_revealed.at[cur_player_idx].get()  # (HAND_SIZE, NUM_COLORS)
            cur_ranks_revealed = state.ranks_revealed.at[cur_player_idx].get()    # (HAND_SIZE, NUM_RANKS)
            fully_clued = jnp.logical_and(
                cur_colors_revealed[:, color].astype(jnp.bool_),
                cur_ranks_revealed[:, rank].astype(jnp.bool_),
            )  # (HAND_SIZE,)
            cur_player_has_matching_card = cur_player_hand[:, color, rank].astype(jnp.bool_)  # (HAND_SIZE,)
            has_fully_clued_copy = jnp.any(jnp.logical_and(fully_clued, cur_player_has_matching_card))

            return jnp.logical_or(has_duplicate_in_coplayer, has_fully_clued_copy)

        def is_color_clue_good_touch(color: int, cur_player_hand: jnp.ndarray, coplayer_hand: jnp.ndarray) -> bool:
            color_mask = coplayer_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_)  # (HAND_SIZE,)

            # no touched card should be already played (trash)
            is_trash = jax.vmap(is_unplayable, in_axes=[0])(coplayer_hand)  # (HAND_SIZE,)
            has_no_trash_touch = ~jnp.any(jnp.logical_and(is_trash, color_mask))

            # no touched card should be a duplicate
            is_dup = jax.vmap(is_duplicate, in_axes=[0, None, None])(jnp.arange(HAND_SIZE), coplayer_hand, cur_player_hand)  # (HAND_SIZE,)
            has_no_dup_touch = ~jnp.any(jnp.logical_and(is_dup, color_mask))

            return jnp.logical_and(has_no_trash_touch, has_no_dup_touch)

        def is_rank_clue_good_touch(rank: int, cur_player_hand: jnp.ndarray, coplayer_hand: jnp.ndarray) -> bool:
            rank_mask = coplayer_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_)  # (HAND_SIZE,)

            # no touched card should be already played (trash)
            is_trash = jax.vmap(is_unplayable, in_axes=[0])(coplayer_hand)  # (HAND_SIZE,)
            has_no_trash_touch = ~jnp.any(jnp.logical_and(is_trash, rank_mask))

            # no touched card should be a duplicate
            is_dup = jax.vmap(is_duplicate, in_axes=[0, None, None])(jnp.arange(HAND_SIZE), coplayer_hand, cur_player_hand)  # (HAND_SIZE,)
            has_no_dup_touch = ~jnp.any(jnp.logical_and(is_dup, rank_mask))

            return jnp.logical_and(has_no_trash_touch, has_no_dup_touch)

        
        valid_color_clues = jax.vmap(is_color_clue_good_touch, in_axes=[0, None, None])(jnp.arange(NUM_COLORS), cur_player_hand, coplayer_hand)
        valid_rank_clues = jax.vmap(is_rank_clue_good_touch, in_axes=[0, None, None])(jnp.arange(NUM_RANKS), cur_player_hand, coplayer_hand)

        return valid_color_clues, valid_rank_clues

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        valid_color_clues, valid_rank_clues = self.get_good_touch_clues(state, **kwargs)
        hint_tokens_available = self.hint_tokens_available(state, **kwargs)
        any_good_touch_clue = jnp.logical_or(jnp.any(valid_color_clues), jnp.any(valid_rank_clues))
        return jnp.logical_and(hint_tokens_available, any_good_touch_clue)

    def get_all_clue_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        # actions 10-14: color hints, 15-19: rank hints
        mask = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        mask = mask.at[10:20].set(True)
        return mask  # (N_ACTIONS,)

    def get_good_touch_clue_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        valid_color_clues, valid_rank_clues = self.get_good_touch_clues(state, **kwargs)
        # map color 0-4 -> actions 10-14, rank 0-4 -> actions 15-19
        mask = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        mask = mask.at[10:15].set(valid_color_clues)
        mask = mask.at[15:20].set(valid_rank_clues)
        return mask  # (N_ACTIONS,)

    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        return jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

    def semantic_provider_result(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> ConventionSemanticProviderResult:
        """Return GTP clue semantic masks for resolved count-only costs.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional verifier context accepted by legacy helpers.

        Returns:
            GTP clue action domain, good-touch compatible clues, bad-touch
            candidate violations, availability, and public diagnostics.
        """

        action_domain = self.get_all_clue_action_idxs(state, **kwargs)
        compatible_actions = jnp.logical_and(
            self.hint_tokens_available(state, **kwargs),
            self.get_good_touch_clue_action_idxs(state, **kwargs),
        )
        candidate_violation_actions = jnp.logical_and(
            action_domain,
            jnp.logical_not(compatible_actions),
        )
        convention_available = jnp.any(compatible_actions)
        return ConventionSemanticProviderResult(
            action_domain=action_domain,
            compatible_actions=compatible_actions,
            candidate_violation_actions=candidate_violation_actions,
            convention_available=convention_available,
            diagnostics={
                "gtp_action_domain": action_domain,
                "gtp_compatible_actions": compatible_actions,
                "gtp_candidate_violation_actions": candidate_violation_actions,
                "gtp_available": convention_available,
            },
        )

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
        
        good_touch_clue_action_idxs = self.get_good_touch_clue_action_idxs(state, **kwargs)
        good_touch_clue_action_taken = good_touch_clue_action_idxs[a]
        
        convention_played = jnp.logical_and(clue_action_taken, good_touch_clue_action_taken).astype(jnp.bool_)
        convention_broken = jnp.logical_and(clue_action_taken, jnp.logical_not(good_touch_clue_action_taken)).astype(jnp.bool_)
        return convention_applies, convention_played, convention_broken, convention_action_taken, {}

    def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
        good_touch_clue_idxs = self.get_good_touch_clue_action_idxs(state, **kwargs)   # (N_ACTIONS,) bool
        all_clue_idxs = self.get_all_clue_action_idxs(state, **kwargs)                 # (N_ACTIONS,) bool
        non_good_touch_clue_idxs = jnp.logical_and(all_clue_idxs, jnp.logical_not(good_touch_clue_idxs))

        def _unset_hint_for_non_good_touch_clue_actions(avail_actions):
            # remove clue actions that are not good touch
            new_avail = {}
            for agent in agents:
                new_avail[agent] = jnp.logical_and(
                    avail_actions[agent].astype(jnp.bool_),
                    jnp.logical_not(non_good_touch_clue_idxs),
                ).astype(jnp.float32)
            return new_avail

        def _set_good_touch_clue_actions_only_if_conv_applies(avail_actions):
            # restrict to only good touch clue actions
            new_avail = {}
            for agent in agents:
                new_avail[agent] = good_touch_clue_idxs.astype(jnp.float32)
            return new_avail

        def _set_good_touch_clue_actions(avail_actions):
            # add good touch clue actions to whatever is already available
            new_avail = {}
            for agent in agents:
                new_avail[agent] = jnp.logical_or(
                    avail_actions[agent].astype(jnp.bool_),
                    good_touch_clue_idxs,
                ).astype(jnp.float32)
            return new_avail

        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _unset_hint_for_non_good_touch_clue_actions(avail_actions), lambda: avail_actions)
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_good_touch_clue_actions_only_if_conv_applies(avail_actions), lambda: avail_actions)
        if mask_type == "IN":
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_good_touch_clue_actions(avail_actions), lambda: avail_actions)
        return avail_actions

