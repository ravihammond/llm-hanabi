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
HINT_2_ACTION_IDX = 16
HINT_5_ACTION_IDX = 19
NUM_CARDS_OF_RANK=jnp.array([3, 2, 2, 2, 1])

class CriticalSaveConventionVerifier(BaseConventionVerifier):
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

        is_rank_5 = chop_rank == 4
        n_discarded = jnp.sum(state.discard_pile.at[:, chop_color, chop_rank].get())
        n_remaining = NUM_CARDS_OF_RANK.at[chop_rank].get() - n_discarded
        is_critical = jnp.logical_and(n_remaining == 1, jnp.logical_not(is_rank_5))

        color_fireworks = state.fireworks.at[chop_color].get()
        is_playable = chop_rank == jnp.sum(color_fireworks)

        return {
            "has_chop": has_chop,
            "chop_index": chop_index,
            "chop_color": chop_color,
            "chop_rank": chop_rank,
            "is_critical": is_critical,
            "is_playable": is_playable,
        }

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        has_chop = chop_metrics["has_chop"]
        is_critical = chop_metrics["is_critical"]
        is_playable = chop_metrics["is_playable"]
        hint_tokens_available = jnp.sum(state.info_tokens) > 0
        return jnp.logical_and(
            has_chop,
            jnp.logical_and(is_critical, jnp.logical_and(jnp.logical_not(is_playable), hint_tokens_available)),
        )

    def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        return jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

    def get_critical_save_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        chop_rank = chop_metrics["chop_rank"]
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[2*HAND_SIZE + chop_color].set(True)
        conv_action_idxs = conv_action_idxs.at[2*HAND_SIZE + NUM_COLORS + chop_rank].set(True)
        return conv_action_idxs

    def get_chop_focused_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return clue actions whose touched-card focus is the current chop."""

        del kwargs
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = (
            state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )
        ranks_hint_received = (
            state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )
        unhinted = jnp.logical_not(
            jnp.logical_or(colors_hint_received, ranks_hint_received)
        )
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        def clue_focuses_chop(touched_mask: jnp.ndarray) -> jnp.ndarray:
            has_any = jnp.any(touched_mask)
            new_touched_mask = jnp.logical_and(touched_mask, unhinted)
            has_new = jnp.any(new_touched_mask)
            new_count = jnp.sum(new_touched_mask.astype(jnp.int32))
            new_touched_includes_chop = jax.lax.cond(
                has_chop,
                lambda: new_touched_mask.at[chop_index].get(),
                lambda: jnp.array(False),
            )
            leftmost_new = (HAND_SIZE - 1) - jnp.argmax(new_touched_mask[::-1])
            new_focus = jax.lax.select(
                jnp.logical_and(new_count > 1, new_touched_includes_chop),
                chop_index,
                leftmost_new,
            )
            leftmost_retouched = (HAND_SIZE - 1) - jnp.argmax(touched_mask[::-1])
            focus = jax.lax.select(has_new, new_focus, leftmost_retouched)
            return jnp.logical_and(
                has_any,
                jnp.logical_and(has_chop, focus == chop_index),
            )

        color_focused = jax.vmap(
            lambda color: clue_focuses_chop(
                player_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_)
            )
        )(jnp.arange(NUM_COLORS))
        rank_focused = jax.vmap(
            lambda rank: clue_focuses_chop(
                player_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_)
            )
        )(jnp.arange(NUM_RANKS))

        focused_actions = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        focused_actions = focused_actions.at[
            2 * HAND_SIZE + jnp.arange(NUM_COLORS)
        ].set(color_focused)
        focused_actions = focused_actions.at[
            2 * HAND_SIZE + NUM_COLORS + jnp.arange(NUM_RANKS)
        ].set(rank_focused)
        return focused_actions

    def get_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return the clue-action domain governed by critical save."""

        del state, kwargs
        return (
            jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
            .at[2 * HAND_SIZE : 2 * HAND_SIZE + NUM_COLORS + NUM_RANKS]
            .set(True)
        )

    def semantic_provider_result(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> ConventionSemanticProviderResult:
        """Return critical-save semantic masks for resolved count-only costs.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional verifier context accepted by legacy helpers.

        Returns:
            Critical-save action domain, compatible save clues, candidate
            critical-save clue violations, availability, and public diagnostics.
        """

        action_domain = self.get_hint_action_idxs(state, **kwargs)
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        hint_tokens_available = jnp.sum(state.info_tokens) > 0
        compatible_available = jnp.logical_and(
            chop_metrics["has_chop"],
            jnp.logical_and(chop_metrics["is_critical"], hint_tokens_available),
        )
        chop_focused_actions = self.get_chop_focused_hint_action_idxs(state, **kwargs)
        # The resolved-cost path accepts playable critical chop cards too; the
        # legacy reward-mix apply check still excludes them for old experiments.
        compatible_actions = jnp.logical_and(
            compatible_available,
            jnp.logical_and(
                self.get_critical_save_hint_action_idxs(state, **kwargs),
                chop_focused_actions,
            ),
        )
        candidate_violation_actions = jnp.logical_and(
            action_domain,
            jnp.logical_not(compatible_actions),
        )
        critical_save_available = jnp.any(compatible_actions)
        return ConventionSemanticProviderResult(
            action_domain=action_domain,
            compatible_actions=compatible_actions,
            candidate_violation_actions=candidate_violation_actions,
            convention_available=critical_save_available,
            diagnostics={
                "critical_save_action_domain": action_domain,
                "critical_save_chop_focused_actions": chop_focused_actions,
                "critical_save_compatible_actions": compatible_actions,
                "critical_save_candidate_violation_actions": candidate_violation_actions,
                "critical_save_available": critical_save_available,
                "critical_save_chop_index": chop_metrics["chop_index"],
                "critical_save_chop_color": chop_metrics["chop_color"],
                "critical_save_chop_rank": chop_metrics["chop_rank"],
                "critical_save_is_critical": chop_metrics["is_critical"],
            },
        )

    def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        return self.get_critical_save_hint_action_idxs(state, **kwargs)[a]

    def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        convention_action_taken = self.get_critical_save_hint_action_idxs(state, **kwargs)[a]
        convention_played = jnp.logical_and(convention_applies, convention_action_taken).astype(jnp.bool_)
        convention_broken = jnp.logical_and(jnp.logical_not(convention_applies), convention_action_taken).astype(jnp.bool_)
        return convention_applies, convention_played, convention_broken, convention_action_taken, {}

    def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
        def _unset_critical_save_hint_idxs(avail_actions):
            critical_save_hint_action_idxs = self.get_critical_save_hint_action_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.logical_and(
                    avail_actions[agent].astype(jnp.bool_),
                    jnp.logical_not(critical_save_hint_action_idxs),
                ).astype(jnp.float32)
            return new_avail_actions

        def _set_critical_save_hint_action_only_if_conv_applies(avail_actions):
            critical_save_hint_action_idxs = self.get_critical_save_hint_action_idxs(state, **kwargs)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = jnp.logical_or(
                    jnp.zeros_like(avail_actions[agent], dtype=jnp.bool_),
                    critical_save_hint_action_idxs,
                ).astype(jnp.float32)
            return new_avail_actions

        def _set_critical_save_hint_actions(avail_actions):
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
            avail_actions = jax.lax.cond(convention_applies, lambda: avail_actions, lambda: _unset_critical_save_hint_idxs(avail_actions))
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

    def get_chop_focused_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return clue actions whose touched-card focus is the current chop."""

        del kwargs
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = (
            state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )
        ranks_hint_received = (
            state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )
        unhinted = jnp.logical_not(
            jnp.logical_or(colors_hint_received, ranks_hint_received)
        )
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        def clue_focuses_chop(touched_mask: jnp.ndarray) -> jnp.ndarray:
            has_any = jnp.any(touched_mask)
            new_touched_mask = jnp.logical_and(touched_mask, unhinted)
            has_new = jnp.any(new_touched_mask)
            new_count = jnp.sum(new_touched_mask.astype(jnp.int32))
            new_touched_includes_chop = jax.lax.cond(
                has_chop,
                lambda: new_touched_mask.at[chop_index].get(),
                lambda: jnp.array(False),
            )
            leftmost_new = (HAND_SIZE - 1) - jnp.argmax(new_touched_mask[::-1])
            new_focus = jax.lax.select(
                jnp.logical_and(new_count > 1, new_touched_includes_chop),
                chop_index,
                leftmost_new,
            )
            leftmost_retouched = (HAND_SIZE - 1) - jnp.argmax(touched_mask[::-1])
            focus = jax.lax.select(has_new, new_focus, leftmost_retouched)
            return jnp.logical_and(
                has_any,
                jnp.logical_and(has_chop, focus == chop_index),
            )

        color_focused = jax.vmap(
            lambda color: clue_focuses_chop(
                player_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_)
            )
        )(jnp.arange(NUM_COLORS))
        rank_focused = jax.vmap(
            lambda rank: clue_focuses_chop(
                player_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_)
            )
        )(jnp.arange(NUM_RANKS))

        focused_actions = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        focused_actions = focused_actions.at[
            2 * HAND_SIZE + jnp.arange(NUM_COLORS)
        ].set(color_focused)
        focused_actions = focused_actions.at[
            2 * HAND_SIZE + NUM_COLORS + jnp.arange(NUM_RANKS)
        ].set(rank_focused)
        return focused_actions

    def get_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return the clue-action domain governed by 5-save."""

        del state, kwargs
        return (
            jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
            .at[2 * HAND_SIZE : 2 * HAND_SIZE + NUM_COLORS + NUM_RANKS]
            .set(True)
        )

    def semantic_provider_result(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> ConventionSemanticProviderResult:
        """Return 5-save semantic masks for resolved count-only costs.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional verifier context accepted by legacy helpers.

        Returns:
            5-save action domain, compatible rank-5 chop clues, candidate
            5-save clue violations, availability, and public diagnostics.
        """

        action_domain = self.get_hint_action_idxs(state, **kwargs)
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        hint_tokens_available = jnp.sum(state.info_tokens) > 0
        compatible_available = jnp.logical_and(
            chop_metrics["has_chop"],
            jnp.logical_and(chop_metrics["is_5_on_chop"], hint_tokens_available),
        )
        chop_focused_actions = self.get_chop_focused_hint_action_idxs(state, **kwargs)
        compatible_actions = jnp.logical_and(
            compatible_available,
            jnp.logical_and(
                self.get_5save_hint_action_idxs(state, **kwargs),
                chop_focused_actions,
            ),
        )
        candidate_violation_actions = jnp.logical_and(
            action_domain,
            jnp.logical_not(compatible_actions),
        )
        five_save_available = jnp.any(compatible_actions)
        return ConventionSemanticProviderResult(
            action_domain=action_domain,
            compatible_actions=compatible_actions,
            candidate_violation_actions=candidate_violation_actions,
            convention_available=five_save_available,
            diagnostics={
                "five_save_action_domain": action_domain,
                "five_save_chop_focused_actions": chop_focused_actions,
                "five_save_compatible_actions": compatible_actions,
                "five_save_candidate_violation_actions": candidate_violation_actions,
                "five_save_available": five_save_available,
                "five_save_chop_index": chop_metrics["chop_index"],
                "five_save_chop_color": chop_metrics["chop_color"],
                "five_save_chop_rank": chop_metrics["chop_rank"],
                "five_save_is_5_on_chop": chop_metrics["is_5_on_chop"],
            },
        )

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
        return jax.lax.cond(convention_applies, lambda: conv_action_mask[a], lambda: jnp.array(False, dtype=jnp.bool_))

    def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]

        color_or_5save_hint_action_idxs = self.get_color_or_5save_hint_action_idxs(state, **kwargs)
        convention_action_taken = jnp.logical_and(convention_applies, color_or_5save_hint_action_idxs[a])

        color_hint_action_idxs = self.color_hint_action_idxs(state, **kwargs)
        color_hint_action_taken = color_hint_action_idxs[a]

        _5save_hint_action_idxs = self.get_5save_hint_action_idxs(state, **kwargs)
        _5save_hint_action_taken = _5save_hint_action_idxs[a]

        convention_played = jnp.logical_and(convention_action_taken, _5save_hint_action_taken).astype(jnp.bool_)
        convention_broken = jnp.logical_and(convention_action_taken, color_hint_action_taken).astype(jnp.bool_)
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

        def is_already_played(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()
            return jnp.sum(color_fireworks) > rank

        _is_already_played = is_already_played(player_hand.at[chop_index].get())

        def is_critical(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            n_discarded = jnp.sum(state.discard_pile.at[:, color, rank].get())
            n_remaining = NUM_CARDS_OF_RANK.at[rank].get() - n_discarded
            return n_remaining == 1

        _is_critical = is_critical(player_hand.at[chop_index].get())

        def is_only_visible_copy(card: jnp.ndarray) -> bool:
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]

            # Check 1: another copy of the chop card exists anywhere in coplayer's hand (excluding chop itself)
            color_rank_mask = player_hand[:, color, rank].astype(jnp.bool_)
            has_other_copy_in_coplayer_hand = color_rank_mask.at[chop_index].set(False).any()

            # Check 2: identical visible copy in the current player's hand.
            # The h-group double-chop exception allows the duplicate only when
            # that copy is also on the current player's chop.
            cur_player_hand = state.player_hands.at[cur_player_idx].get()
            cur_colors_hinted = state.colors_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)
            cur_ranks_hinted = state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)
            cur_unhinted = jnp.logical_not(jnp.logical_or(cur_colors_hinted, cur_ranks_hinted))
            cur_chop_index = jnp.argmax(cur_unhinted)
            cur_has_chop = jnp.any(cur_unhinted)
            cur_color_rank_mask = cur_player_hand[:, color, rank].astype(jnp.bool_)
            cur_non_chop_mask = jax.lax.cond(
                cur_has_chop,
                lambda: cur_color_rank_mask.at[cur_chop_index].set(False),
                lambda: cur_color_rank_mask,
            )
            has_visible_non_chop_copy_in_current_player_hand = cur_non_chop_mask.any()

            return jnp.logical_and(
                jnp.logical_not(has_other_copy_in_coplayer_hand),
                jnp.logical_not(has_visible_non_chop_copy_in_current_player_hand),
            )

        _is_only_visible_copy = is_only_visible_copy(player_hand.at[chop_index].get())

        return {
            "has_chop": has_chop,
            "chop_index": chop_index,
            "chop_color": chop_color,
            "chop_rank": chop_rank,
            "is_2_on_chop": is_2_on_chop,
            "is_playable": _is_playable,
            "is_already_played": _is_already_played,
            "is_critical": _is_critical,
            "is_only_visible_copy": _is_only_visible_copy,
        }

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        has_chop = chop_metrics["has_chop"]
        is_2_on_chop = chop_metrics["is_2_on_chop"]
        is_playable = chop_metrics["is_playable"]
        is_already_played = chop_metrics["is_already_played"]
        is_critical = chop_metrics["is_critical"]
        is_only_visible_copy = chop_metrics["is_only_visible_copy"]

        def hint_tokens_available_check() -> bool:
            return jnp.sum(state.info_tokens) > 0

        convention_applies = jnp.logical_and(
            jnp.logical_and(has_chop, is_2_on_chop),
            jnp.logical_and(jnp.logical_not(is_playable),
            jnp.logical_and(jnp.logical_not(is_already_played),
            jnp.logical_and(jnp.logical_not(is_critical),
            jnp.logical_and(is_only_visible_copy, hint_tokens_available_check())))),
        )
        return convention_applies

    def get_2save_hint_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[HINT_2_ACTION_IDX].set(True)
        return conv_action_idxs

    def get_chop_focused_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return clue actions whose touched-card focus is the current chop."""

        del kwargs
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = (
            state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )
        ranks_hint_received = (
            state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )
        unhinted = jnp.logical_not(
            jnp.logical_or(colors_hint_received, ranks_hint_received)
        )
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        def clue_focuses_chop(touched_mask: jnp.ndarray) -> jnp.ndarray:
            has_any = jnp.any(touched_mask)
            new_touched_mask = jnp.logical_and(touched_mask, unhinted)
            has_new = jnp.any(new_touched_mask)
            new_count = jnp.sum(new_touched_mask.astype(jnp.int32))
            new_touched_includes_chop = jax.lax.cond(
                has_chop,
                lambda: new_touched_mask.at[chop_index].get(),
                lambda: jnp.array(False),
            )
            leftmost_new = (HAND_SIZE - 1) - jnp.argmax(new_touched_mask[::-1])
            new_focus = jax.lax.select(
                jnp.logical_and(new_count > 1, new_touched_includes_chop),
                chop_index,
                leftmost_new,
            )
            leftmost_retouched = (HAND_SIZE - 1) - jnp.argmax(touched_mask[::-1])
            focus = jax.lax.select(has_new, new_focus, leftmost_retouched)
            return jnp.logical_and(
                has_any,
                jnp.logical_and(has_chop, focus == chop_index),
            )

        color_focused = jax.vmap(
            lambda color: clue_focuses_chop(
                player_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_)
            )
        )(jnp.arange(NUM_COLORS))
        rank_focused = jax.vmap(
            lambda rank: clue_focuses_chop(
                player_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_)
            )
        )(jnp.arange(NUM_RANKS))

        focused_actions = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        focused_actions = focused_actions.at[
            2 * HAND_SIZE + jnp.arange(NUM_COLORS)
        ].set(color_focused)
        focused_actions = focused_actions.at[
            2 * HAND_SIZE + NUM_COLORS + jnp.arange(NUM_RANKS)
        ].set(rank_focused)
        return focused_actions

    def get_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return the clue-action domain governed by 2-save."""

        del state, kwargs
        return (
            jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
            .at[2 * HAND_SIZE : 2 * HAND_SIZE + NUM_COLORS + NUM_RANKS]
            .set(True)
        )

    def semantic_provider_result(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> ConventionSemanticProviderResult:
        """Return 2-save semantic masks for resolved count-only costs.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional verifier context accepted by legacy helpers.

        Returns:
            2-save action domain, compatible rank-2 chop clues, candidate
            2-save clue violations, availability, and public diagnostics.
        """

        action_domain = self.get_hint_action_idxs(state, **kwargs)
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        hint_tokens_available = jnp.sum(state.info_tokens) > 0
        compatible_available = jnp.logical_and(
            chop_metrics["has_chop"],
            jnp.logical_and(
                chop_metrics["is_2_on_chop"],
                jnp.logical_and(
                    jnp.logical_not(chop_metrics["is_already_played"]),
                    jnp.logical_and(
                        jnp.logical_not(chop_metrics["is_critical"]),
                        jnp.logical_and(
                            chop_metrics["is_only_visible_copy"],
                            hint_tokens_available,
                        ),
                    ),
                ),
            ),
        )
        chop_focused_actions = self.get_chop_focused_hint_action_idxs(state, **kwargs)
        compatible_actions = jnp.logical_and(
            compatible_available,
            jnp.logical_and(
                self.get_2save_hint_action_idxs(state, **kwargs),
                chop_focused_actions,
            ),
        )
        candidate_violation_actions = jnp.logical_and(
            action_domain,
            jnp.logical_not(compatible_actions),
        )
        two_save_available = jnp.any(compatible_actions)
        return ConventionSemanticProviderResult(
            action_domain=action_domain,
            compatible_actions=compatible_actions,
            candidate_violation_actions=candidate_violation_actions,
            convention_available=two_save_available,
            diagnostics={
                "two_save_action_domain": action_domain,
                "two_save_chop_focused_actions": chop_focused_actions,
                "two_save_compatible_actions": compatible_actions,
                "two_save_candidate_violation_actions": candidate_violation_actions,
                "two_save_available": two_save_available,
                "two_save_chop_index": chop_metrics["chop_index"],
                "two_save_chop_color": chop_metrics["chop_color"],
                "two_save_chop_rank": chop_metrics["chop_rank"],
                "two_save_is_2_on_chop": chop_metrics["is_2_on_chop"],
                "two_save_is_only_visible_copy": chop_metrics["is_only_visible_copy"],
            },
        )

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
        return jax.lax.cond(convention_applies, lambda: color_or_2save_hint_action_idxs[a], lambda: jnp.array(False, dtype=jnp.bool_))
    
    def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        
        color_or_2save_hint_action_idxs = self.get_color_or_2save_hint_action_idxs(state, **kwargs)
        convention_action_taken = jnp.logical_and(convention_applies, color_or_2save_hint_action_idxs[a])
        
        color_hint_action_idxs = self.color_hint_action_idxs(state, **kwargs)
        color_hint_action_taken = color_hint_action_idxs[a]
        
        _2save_hint_action_idxs = self.get_2save_hint_action_idxs(state, **kwargs)
        _2save_hint_action_taken = _2save_hint_action_idxs[a]
        
        convention_played = jnp.logical_and(convention_action_taken, _2save_hint_action_taken).astype(jnp.bool_)
        convention_broken = jnp.logical_and(convention_action_taken, color_hint_action_taken).astype(jnp.bool_)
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
