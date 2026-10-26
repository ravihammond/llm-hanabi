from rl.conventions.base import BaseConventionVerifier
from rl.conventions.gtp import GTPConventionVerifier
from rl.conventions.semantic import ConventionSemanticProviderResult
from rl.conventions.card_checks import card_is_playable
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


def _hint_focus(touched_mask, unhinted, chop_index, has_chop):
    """Select the existing play-clue focus among touched receiver cards.

    Args:
        touched_mask: Receiver slots touched by one candidate clue.
        unhinted: Receiver slots that have not received a clue.
        chop_index: Index of the receiver’s first unclued slot.
        has_chop: Whether the receiver has any unclued slot.

    Returns:
        Whether any receiver card is touched and the selected focus slot.
    """

    # Prefer newly touched cards, using chop when the clue touches that unclued slot.
    has_any = jnp.any(touched_mask)

    # Check which touched cards have not received a clue.
    unhinted_mask = jnp.logical_and(touched_mask, unhinted)
    unhinted_includes_chop = jax.lax.cond(
        has_chop,
        lambda: unhinted_mask.at[chop_index].get(),
        lambda: False,
    )
    has_unhinted = jnp.any(unhinted_mask)

    last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_mask[::-1])
    unhinted_focus = jax.lax.select(
        unhinted_includes_chop, chop_index, last_true_unhinted
    )
    hinted_focus = (HAND_SIZE - 1) - jnp.argmax(touched_mask[::-1])
    focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

    return has_any, focus


def _play_clue_functions(state, player_hand, unhinted, chop_index, has_chop):
    """Bind color and rank play-clue checks to the current receiver hand.

    Args:
        state: Pre-action Hanabi state.
        player_hand: Physical cards in the receiver hand.
        unhinted: Receiver slots that have not received a clue.
        chop_index: Index of the receiver’s first unclued slot.
        has_chop: Whether the receiver has any unclued slot.

    Returns:
        Bound colour-clue and rank-clue predicates.
    """

    # Keep the conditional playability checks inside the original vectorized callbacks.
    def can_give_color_hint(color: int) -> bool:
        """Check whether this color clue focuses a playable card.

        Args:
            color: Zero-based candidate clue color.

        Returns:
            Whether the colour clue touches a card and focuses a playable identity.
        """

        # Find the touched-card focus before conditionally reading its playability.
        has_any, last_true = _hint_focus(
            player_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_),
            unhinted,
            chop_index,
            has_chop,
        )
        # if has_any is False, then no cards with this color, so can't clue
        # if has_any is True, check if that card is playable
        return jax.lax.cond(
            has_any,
            lambda: card_is_playable(state, player_hand.at[last_true].get()),
            lambda: False,
        )

    def can_give_rank_hint(rank: int) -> bool:
        """Check whether this rank clue focuses a playable card.

        Args:
            rank: Zero-based candidate clue rank.

        Returns:
            Whether the rank clue touches a card and focuses a playable identity.
        """

        # Find the touched-card focus before conditionally reading its playability.
        has_any, last_true = _hint_focus(
            player_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_),
            unhinted,
            chop_index,
            has_chop,
        )
        # if has_any is False, then no cards with this rank, so can't clue
        # if has_any is True, check if that card is playable
        return jax.lax.cond(
            has_any,
            lambda: card_is_playable(state, player_hand.at[last_true].get()),
            lambda: False,
        )

    return can_give_color_hint, can_give_rank_hint


class PlayConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        """Initialize the play verifier through its existing base class."""

        # Keep base-class initialization unchanged for public verifier callers.
        super().__init__()

    def check_convention_applies(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> bool:
        """Check whether a playable clue exists and a token is available.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether a playable clue exists and a clue token is available.
        """

        # Locate unclued receiver cards before checking color clues and then rank clues.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[
            coplayer_idx
        ].get()  # (HAND_SIZE, NUM_COLORS, NUM_RANKS)

        # get hint information
        colors_hint_received = (
            state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        ranks_hint_received = (
            state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)

        # get chop index
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        # jax.debug.print("unhinted={}", unhinted)
        # jax.debug.print("chop_index={}", chop_index)

        def hint_tokens_available_check() -> bool:
            """Return whether a clue token can be spent.

            Returns:
                Whether a clue token can be spent.
            """

            # Count the current tokens before deciding whether a clue is available.
            hint_tokens_available = jnp.sum(state.info_tokens) > 0
            return hint_tokens_available

        can_give_color_hint, can_give_rank_hint = _play_clue_functions(
            state, player_hand, unhinted, chop_index, has_chop
        )

        can_give_color_hints = jax.vmap(can_give_color_hint, in_axes=[0])(
            jnp.arange(NUM_COLORS)
        )
        can_give_rank_hints = jax.vmap(can_give_rank_hint, in_axes=[0])(
            jnp.arange(NUM_RANKS)
        )
        conv_applies = jnp.logical_or(
            can_give_color_hints.any(), can_give_rank_hints.any()
        ).astype(jnp.bool_)
        return jnp.logical_and(
            conv_applies, hint_tokens_available_check()
        )  # Hint tokens need to be available

    def get_conv_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the empty generic mask used by the play verifier.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The empty generic mask used by the play verifier.
        """

        # Play clues are supplied through their dedicated action-mask method.
        return jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

    def get_hint_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the complete clue-action domain.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The complete clue-action domain.
        """

        # Enable the color and rank clue IDs in an otherwise empty mask.
        hint_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        hint_action_idxs = hint_action_idxs.at[
            2 * HAND_SIZE + jnp.arange(NUM_COLORS + NUM_RANKS)
        ].set(True)
        return hint_action_idxs

    def get_play_hint_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return clue IDs whose focused receiver card is playable.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Clue IDs whose focused receiver card is playable.
        """

        # Check the existing color and rank callbacks before projecting their action IDs.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        # get hint information
        colors_hint_received = (
            state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        ranks_hint_received = (
            state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)
        has_chop = jnp.any(unhinted)

        # get chop index
        chop_index = jnp.argmax(unhinted)

        can_give_color_hint, can_give_rank_hint = _play_clue_functions(
            state, player_hand, unhinted, chop_index, has_chop
        )

        can_give_color_hints = jax.vmap(can_give_color_hint, in_axes=[0])(
            jnp.arange(NUM_COLORS)
        ).astype(jnp.bool_)
        can_give_rank_hints = jax.vmap(can_give_rank_hint, in_axes=[0])(
            jnp.arange(NUM_RANKS)
        ).astype(jnp.bool_)

        valid_play_hint_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        valid_play_hint_action_idxs = valid_play_hint_action_idxs.at[
            2 * HAND_SIZE + jnp.arange(NUM_COLORS)
        ].set(can_give_color_hints)
        valid_play_hint_action_idxs = valid_play_hint_action_idxs.at[
            2 * HAND_SIZE + NUM_COLORS + jnp.arange(NUM_RANKS)
        ].set(can_give_rank_hints)
        return valid_play_hint_action_idxs

    def semantic_provider_result(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> ConventionSemanticProviderResult:
        """Return play-clue semantic masks for resolved count-only costs.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional verifier context accepted by legacy helpers.

        Returns:
            Play-clue action domain, compatible play clues, candidate play-clue
            violations, availability, and public diagnostics.
        """

        # Build compatibility first, then mark the remaining clue-domain violations.

        action_domain = self.get_hint_action_idxs(state, **kwargs)
        compatible_actions = self.get_play_hint_action_idxs(state, **kwargs)
        candidate_violation_actions = jnp.logical_and(
            action_domain,
            jnp.logical_not(compatible_actions),
        )
        convention_available = self.check_convention_applies(state, **kwargs)
        return ConventionSemanticProviderResult(
            action_domain=action_domain,
            compatible_actions=compatible_actions,
            candidate_violation_actions=candidate_violation_actions,
            convention_available=convention_available,
            diagnostics={
                "play_action_domain": action_domain,
                "play_compatible_actions": compatible_actions,
                "play_candidate_violation_actions": candidate_violation_actions,
                "play_available": convention_available,
            },
        )

    def convention_action_taken(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        """Check whether the acting player selected a clue.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether the acting action belongs to the clue domain.
        """

        # Select the acting action before indexing the full clue domain.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        conv_action_mask = self.get_hint_action_idxs(
            state, **kwargs
        )  # NOTE: just check if a hint action is taken
        return conv_action_mask[a]

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        """Return legacy play-clue applicability, follow, and violation diagnostics.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Applicability, follow, violation, and convention-action flags, together with
            diagnostic info.
        """

        # Compare the chosen clue with the playable-focus clue mask.
        convention_applies = self.check_convention_applies(state, **kwargs)

        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        conv_action_mask = self.get_hint_action_idxs(
            state, **kwargs
        )  # NOTE: just check if a hint action is taken
        convention_action_taken = conv_action_mask[a]

        play_hint_action_idxs = self.get_play_hint_action_idxs(state, **kwargs)
        play_hint_action_taken = play_hint_action_idxs[a]

        convention_played = jnp.logical_and(
            convention_action_taken, play_hint_action_taken
        ).astype(jnp.bool_)
        convention_broken = jnp.logical_and(
            convention_action_taken, jnp.logical_not(play_hint_action_taken)
        ).astype(jnp.bool_)
        return (
            convention_applies,
            convention_played,
            convention_broken,
            convention_action_taken,
            {},
        )

    def get_available_actions(
        self,
        agents: List[str],
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        avail_actions: dict,
        mask_type: str,
        **kwargs,
    ) -> dict:
        """Apply configured legacy play-clue restrictions to agent action masks.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            mask_type: Legacy IF, FI, combined, or IN mask selection.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Per-agent available-action masks after configured play-clue restrictions.
        """

        # Apply IF, FI, and IN in the original order, retaining their conditional branches.
        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = self._unset_hint_for_non_playable_idxs(
                agents, state, avail_actions, **kwargs
            )  # NOTE: unset hint actions when focus is not playable
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_play_hint_action_only_if_conv_applies(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        if mask_type == "IN":
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_play_hint_actions(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        return avail_actions

    def _unset_hint_for_non_playable_idxs(self, agents, state, avail_actions, **kwargs):
        """Remove non-play clues while preserving non-clue actions.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Build the permitted clue mask before intersecting each agent’s current actions.
        hint_action_idxs = self.get_hint_action_idxs(state, **kwargs)
        play_hint_action_idxs = self.get_play_hint_action_idxs(state, **kwargs)

        allowed = jnp.logical_or(
            jnp.logical_not(hint_action_idxs),  # keep all non-hint actions
            play_hint_action_idxs,  # among hints, allow only play-hints
        )
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.logical_and(
                avail_actions[agent], allowed
            ).astype(
                jnp.float32
            )  # zero out hint actions for non-playable cards
        return new_avail_actions

    def _set_play_hint_action_only_if_conv_applies(
        self, agents, state, avail_actions, **kwargs
    ):
        """Restrict each agent to playable-focus clue actions.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Start from an empty mask and enable the established play clues.
        play_hint_action_idxs = self.get_play_hint_action_idxs(state, **kwargs)
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.zeros_like(
                avail_actions[agent], dtype=jnp.float32
            )  # set all actions to False
            new_avail_actions[agent] = jnp.logical_or(
                new_avail_actions[agent], play_hint_action_idxs
            ).astype(jnp.float32)
        return new_avail_actions

    def _set_play_hint_actions(self, agents, state, avail_actions, **kwargs):
        """Add playable-focus clues to each current action mask.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Retain each agent’s actions while enabling compatible play clues.
        play_hint_action_idxs = self.get_play_hint_action_idxs(state, **kwargs)
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.logical_or(
                avail_actions[agent].astype(jnp.bool_),
                play_hint_action_idxs,
            ).astype(jnp.float32)
        return new_avail_actions


# class PlayANDGTPVerifier(BaseConventionVerifier):
#     def __init__(self):
#         super().__init__()

#         self.play_verifier = PlayConventionVerifier()
#         self.gtp_verifier = GTPConventionVerifier()

#     def get_play_gtp_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
#         play_hint_idxs = self.play_verifier.get_play_hint_action_idxs(state, **kwargs)       # (N_ACTIONS,)
#         good_touch_idxs = self.gtp_verifier.get_good_touch_clue_action_idxs(state, **kwargs) # (N_ACTIONS,)
#         return jnp.logical_and(play_hint_idxs, good_touch_idxs)                              # (N_ACTIONS,)

#     def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
#         hint_tokens_available = jnp.sum(state.info_tokens) > 0
#         return jnp.logical_and(jnp.any(self.get_play_gtp_action_idxs(state, **kwargs)), hint_tokens_available)

#     def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
#         return jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

#     def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
#         cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
#         a = actions[cur_player_idx]
#         hint_action_idxs = self.play_verifier.get_hint_action_idxs(state, **kwargs)
#         return hint_action_idxs[a]

#     def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
#         convention_applies = self.check_convention_applies(state, **kwargs)

#         cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
#         a = actions[cur_player_idx]

#         hint_action_idxs = self.play_verifier.get_hint_action_idxs(state, **kwargs)
#         convention_action_taken = hint_action_idxs[a]

#         play_gtp_action_idxs = self.get_play_gtp_action_idxs(state, **kwargs)
#         play_gtp_action_taken = play_gtp_action_idxs[a]

#         convention_played = jnp.logical_and(convention_action_taken, play_gtp_action_taken).astype(jnp.bool_)
#         convention_broken = jnp.logical_and(convention_action_taken, jnp.logical_not(play_gtp_action_taken)).astype(jnp.bool_)
#         return convention_applies, convention_played, convention_broken, convention_action_taken, {}

#     def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
#         play_gtp_idxs = self.get_play_gtp_action_idxs(state, **kwargs)           # (N_ACTIONS,)
#         all_hint_idxs = self.play_verifier.get_hint_action_idxs(state, **kwargs)  # (N_ACTIONS,)
#         non_play_gtp_hint_idxs = jnp.logical_and(all_hint_idxs, jnp.logical_not(play_gtp_idxs))

#         def _unset_hint_for_non_play_gtp_actions(avail_actions):
#             new_avail = {}
#             for agent in agents:
#                 new_avail[agent] = jnp.logical_and(
#                     avail_actions[agent].astype(jnp.bool_),
#                     jnp.logical_not(non_play_gtp_hint_idxs),
#                 ).astype(jnp.float32)
#             return new_avail

#         def _set_play_gtp_actions_only(avail_actions):
#             new_avail = {}
#             for agent in agents:
#                 new_avail[agent] = play_gtp_idxs.astype(jnp.float32)
#             return new_avail

#         def _set_play_gtp_actions(avail_actions):
#             new_avail = {}
#             for agent in agents:
#                 new_avail[agent] = jnp.logical_or(
#                     avail_actions[agent].astype(jnp.bool_),
#                     play_gtp_idxs,
#                 ).astype(jnp.float32)
#             return new_avail

#         convention_applies = self.check_convention_applies(state, **kwargs)
#         if "IF" in mask_type:
#             avail_actions = _unset_hint_for_non_play_gtp_actions(avail_actions) # always remove hints for non-play clues
#         if "FI" in mask_type:
#             avail_actions = jax.lax.cond(convention_applies, lambda: _set_play_gtp_actions_only(avail_actions), lambda: avail_actions)
#         if mask_type == "IN":
#             avail_actions = jax.lax.cond(convention_applies, lambda: _set_play_gtp_actions(avail_actions), lambda: avail_actions)
#         return avail_actions
