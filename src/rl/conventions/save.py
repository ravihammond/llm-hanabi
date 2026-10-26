from rl.conventions.base import BaseConventionVerifier
from rl.conventions.semantic import ConventionSemanticProviderResult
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

from rl.conventions.card_checks import (
    NUM_CARDS_OF_RANK,
    card_is_playable,
    card_is_already_played,
    card_is_critical,
    card_is_only_visible_copy,
)
from rl.conventions.save_helpers import (
    N_ACTIONS,
    HAND_SIZE,
    NUM_COLORS,
    NUM_RANKS,
    HINT_2_ACTION_IDX,
    HINT_5_ACTION_IDX,
    chop_focused_hint_action_idxs,
    two_save_compatible_available,
)


class CriticalSaveConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        """Initialize the save verifier through its existing base class."""

        # Keep base-class initialization unchanged for public verifier callers.
        super().__init__()

    def get_chop_metrics(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> dict:
        """Describe the receiver’s chop card and its save conditions.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Mapping of chop presence, identity, criticality, and playability.
        """

        # Locate the receiver’s first unclued card before checking its rank and copies.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = (
            state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        ranks_hint_received = (
            state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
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

    def check_convention_applies(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> bool:
        """Check the legacy save conditions and available clue tokens.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether a critical unplayable chop card can receive a clue.
        """

        # Read chop diagnostics before applying the existing reward-mix conditions.
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        has_chop = chop_metrics["has_chop"]
        is_critical = chop_metrics["is_critical"]
        is_playable = chop_metrics["is_playable"]
        hint_tokens_available = jnp.sum(state.info_tokens) > 0
        return jnp.logical_and(
            has_chop,
            jnp.logical_and(
                is_critical,
                jnp.logical_and(jnp.logical_not(is_playable), hint_tokens_available),
            ),
        )

    def get_conv_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the empty generic mask used by this save verifier.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The empty generic mask used by this save verifier.
        """

        # Save clues are supplied through their dedicated action-mask methods.
        return jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

    def get_critical_save_hint_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the chop card’s color and rank clue actions.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The chop card’s color and rank clue actions.
        """

        # Read chop identity before setting its two matching clue IDs.
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        chop_rank = chop_metrics["chop_rank"]
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[2 * HAND_SIZE + chop_color].set(True)
        conv_action_idxs = conv_action_idxs.at[
            2 * HAND_SIZE + NUM_COLORS + chop_rank
        ].set(True)
        return conv_action_idxs

    def get_chop_focused_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return clue actions whose touched-card focus is the current chop.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Clue actions whose touched-card focus is the current chop.
        """

        # Use the shared focus rule while preserving the public verifier method.
        del kwargs
        return chop_focused_hint_action_idxs(state)

    def get_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return the clue-action domain governed by critical save.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The clue-action domain governed by critical save.
        """

        # Mark only clue IDs and leave play and discard actions outside the domain.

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

        # Determine compatible save clues before constructing violations and diagnostics.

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

    def convention_action_taken(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        """Check the acting player’s action under the legacy save contract.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether the acting action selects a critical-save clue.
        """

        # Select the acting action and apply the convention’s established availability rule.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        return self.get_critical_save_hint_action_idxs(state, **kwargs)[a]

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        """Return legacy save applicability, follow, and violation diagnostics.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Applicability, follow, violation, and convention-action flags, together with
            diagnostic info.
        """

        # Read the acting action before combining the existing save and clue masks.
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        convention_action_taken = self.get_critical_save_hint_action_idxs(
            state, **kwargs
        )[a]
        convention_played = jnp.logical_and(
            convention_applies, convention_action_taken
        ).astype(jnp.bool_)
        convention_broken = jnp.logical_and(
            jnp.logical_not(convention_applies), convention_action_taken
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
        """Apply configured legacy save restrictions to agent action masks.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            mask_type: Legacy IF, FI, combined, or IN mask selection.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Per-agent available-action masks after configured save restrictions.
        """

        # Apply IF, FI, and IN branches in their established order with the same conditions.
        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: avail_actions,
                lambda: self._unset_critical_save_hint_idxs(
                    agents, state, avail_actions, **kwargs
                ),
            )
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_critical_save_hint_action_only_if_conv_applies(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        if mask_type == "IN":
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_critical_save_hint_actions(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        return avail_actions

    def _unset_critical_save_hint_idxs(self, agents, state, avail_actions, **kwargs):
        """Remove critical-save clue IDs from each agent’s action mask.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Keep each agent’s other actions while clearing the critical-save clues.
        critical_save_hint_action_idxs = self.get_critical_save_hint_action_idxs(
            state, **kwargs
        )
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.logical_and(
                avail_actions[agent].astype(jnp.bool_),
                jnp.logical_not(critical_save_hint_action_idxs),
            ).astype(jnp.float32)
        return new_avail_actions

    def _set_critical_save_hint_action_only_if_conv_applies(
        self, agents, state, avail_actions, **kwargs
    ):
        """Restrict each agent’s action mask to critical-save clues.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Start from an empty mask and retain only the save clue IDs.
        critical_save_hint_action_idxs = self.get_critical_save_hint_action_idxs(
            state, **kwargs
        )
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.logical_or(
                jnp.zeros_like(avail_actions[agent], dtype=jnp.bool_),
                critical_save_hint_action_idxs,
            ).astype(jnp.float32)
        return new_avail_actions

    def _set_critical_save_hint_actions(self, agents, state, avail_actions, **kwargs):
        """Add critical-save clues to each agent’s current action mask.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Retain existing actions while enabling the critical-save clue IDs.
        critical_save_hint_action_idxs = self.get_critical_save_hint_action_idxs(
            state, **kwargs
        )
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.logical_or(
                avail_actions[agent].astype(jnp.bool_),
                critical_save_hint_action_idxs,
            ).astype(jnp.float32)
        return new_avail_actions


class FiveSaveConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        """Initialize the save verifier through its existing base class."""

        # Keep base-class initialization unchanged for public verifier callers.
        super().__init__()

    def get_chop_metrics(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> dict:
        """Describe the receiver’s chop card and its save conditions.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Mapping of chop presence, identity, rank-five status, and playability.
        """

        # Locate the receiver’s first unclued card before checking its rank and copies.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = (
            state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        ranks_hint_received = (
            state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        chop_color, chop_rank = jnp.nonzero(player_hand.at[chop_index].get(), size=1)
        chop_color = chop_color[0]
        chop_rank = chop_rank[0]

        is_5_on_chop = jnp.logical_and(has_chop, chop_rank == 4)

        _is_playable = card_is_playable(state, player_hand.at[chop_index].get())

        return {
            "has_chop": has_chop,
            "chop_index": chop_index,
            "chop_color": chop_color,
            "chop_rank": chop_rank,
            "is_5_on_chop": is_5_on_chop,
            "is_playable": _is_playable,
        }

    def check_convention_applies(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> bool:
        """Check the legacy save conditions and available clue tokens.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether the five-save convention applies to the current state.
        """

        # Read chop diagnostics before applying the existing reward-mix conditions.
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        has_chop = chop_metrics["has_chop"]
        is_5_on_chop = chop_metrics["is_5_on_chop"]
        is_playable = chop_metrics["is_playable"]

        def hint_tokens_available_check() -> bool:
            """Return whether a clue token can be spent.

            Returns:
                Whether a clue token can be spent.
            """

            # Count the current tokens before deciding whether a clue is available.
            return jnp.sum(state.info_tokens) > 0

        # convention applies if chop exists, there's a 5 on the chop, it's playable on chop, and hint tokens are available
        convention_applies = jnp.logical_and(
            jnp.logical_and(has_chop, is_5_on_chop),
            jnp.logical_and(
                jnp.logical_not(is_playable), hint_tokens_available_check()
            ),
        )
        return convention_applies

    def get_5save_hint_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the rank-five clue action mask.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The rank-five clue action mask.
        """

        # Enable the single rank-five clue ID in an otherwise empty mask.
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[HINT_5_ACTION_IDX].set(True)
        return conv_action_idxs

    def get_chop_focused_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return clue actions whose touched-card focus is the current chop.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Clue actions whose touched-card focus is the current chop.
        """

        # Use the shared focus rule while preserving the public verifier method.
        del kwargs
        return chop_focused_hint_action_idxs(state)

    def get_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return the clue-action domain governed by 5-save.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The clue-action domain governed by 5-save.
        """

        # Mark only clue IDs and leave play and discard actions outside the domain.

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

        # Determine compatible save clues before constructing violations and diagnostics.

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

    def get_color_or_5save_hint_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the chop-color and rank-five clue action mask.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The chop-color and rank-five clue action mask.
        """

        # Enable the chop card’s color clue before adding the rank-five clue.
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[2 * HAND_SIZE + chop_color].set(True)
        conv_action_idxs = conv_action_idxs.at[HINT_5_ACTION_IDX].set(True)
        return conv_action_idxs

    def color_hint_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the clue action matching the chop card’s color.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The clue action matching the chop card’s color.
        """

        # Read the chop color and enable its single color-clue ID.
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[2 * HAND_SIZE + chop_color].set(True)
        return conv_action_idxs

    def get_conv_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the empty generic mask used by this save verifier.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The empty generic mask used by this save verifier.
        """

        # Save clues are supplied through their dedicated action-mask methods.
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        return conv_action_idxs

    def convention_action_taken(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        # check convention applies
        """Check the acting player’s action under the legacy save contract.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether the acting action follows the applicable save convention.
        """

        # Select the acting action and apply the convention’s established availability rule.
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        conv_action_mask = self.get_color_or_5save_hint_action_idxs(
            state, **kwargs
        )  # NOTE: just check if a hint action is taken
        return jax.lax.cond(
            convention_applies,
            lambda: conv_action_mask[a],
            lambda: jnp.array(False, dtype=jnp.bool_),
        )

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        """Return legacy save applicability, follow, and violation diagnostics.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Applicability, follow, violation, and convention-action flags, together with
            diagnostic info.
        """

        # Read the acting action before combining the existing save and clue masks.
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]

        color_or_5save_hint_action_idxs = self.get_color_or_5save_hint_action_idxs(
            state, **kwargs
        )
        convention_action_taken = jnp.logical_and(
            convention_applies, color_or_5save_hint_action_idxs[a]
        )

        color_hint_action_idxs = self.color_hint_action_idxs(state, **kwargs)
        color_hint_action_taken = color_hint_action_idxs[a]

        _5save_hint_action_idxs = self.get_5save_hint_action_idxs(state, **kwargs)
        _5save_hint_action_taken = _5save_hint_action_idxs[a]

        convention_played = jnp.logical_and(
            convention_action_taken, _5save_hint_action_taken
        ).astype(jnp.bool_)
        convention_broken = jnp.logical_and(
            convention_action_taken, color_hint_action_taken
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
        """Apply configured legacy save restrictions to agent action masks.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            mask_type: Legacy IF, FI, combined, or IN mask selection.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Per-agent available-action masks after configured save restrictions.
        """

        # Apply IF, FI, and IN branches in their established order with the same conditions.
        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._unset_color_hint_for_5save(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_5save_hint_only_if_conv_applies(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        if mask_type == "IN":
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_5save_hint_actions(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        return avail_actions

    def _unset_color_hint_for_5save(self, agents, state, avail_actions, **kwargs):
        """Remove the chop-color clue for the rank-five save rule.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Clear the chop-color clue while preserving each agent’s other actions.
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = (
                avail_actions[agent]
                .at[2 * HAND_SIZE + chop_color]
                .set(False)
                .astype(jnp.float32)
            )
        return new_avail_actions

    def _set_5save_hint_only_if_conv_applies(
        self, agents, state, avail_actions, **kwargs
    ):
        """Restrict each agent to the rank-five clue action.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Create an empty mask before enabling only the rank-five clue.
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.zeros_like(
                avail_actions[agent], dtype=jnp.float32
            )  # set all actions to False
            new_avail_actions[agent] = (
                new_avail_actions[agent]
                .at[HINT_5_ACTION_IDX]
                .set(True)
                .astype(jnp.float32)
            )
        return new_avail_actions

    def _set_5save_hint_actions(self, agents, state, avail_actions, **kwargs):
        """Add the rank-five clue to every current action mask.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Preserve each agent’s actions and enable its rank-five clue.
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = (
                avail_actions[agent].at[HINT_5_ACTION_IDX].set(True).astype(jnp.float32)
            )
        return new_avail_actions


class TwoSaveConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        """Initialize the save verifier through its existing base class."""

        # Keep base-class initialization unchanged for public verifier callers.
        super().__init__()

    def get_chop_metrics(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> dict:
        """Describe the receiver’s chop card and its save conditions.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Mapping of chop presence, identity, rank-two status, playability, and remaining-
            copy facts.
        """

        # Locate the receiver’s first unclued card before checking its rank and copies.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer_idx].get()

        colors_hint_received = (
            state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        ranks_hint_received = (
            state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        chop_color, chop_rank = jnp.nonzero(player_hand.at[chop_index].get(), size=1)
        chop_color = chop_color[0]
        chop_rank = chop_rank[0]

        is_2_on_chop = jnp.logical_and(has_chop, chop_rank == 1)

        _is_playable = card_is_playable(state, player_hand.at[chop_index].get())

        _is_already_played = card_is_already_played(
            state, player_hand.at[chop_index].get()
        )

        _is_critical = card_is_critical(state, player_hand.at[chop_index].get())

        _is_only_visible_copy = card_is_only_visible_copy(
            state,
            player_hand,
            cur_player_idx,
            chop_index,
            player_hand.at[chop_index].get(),
        )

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

    def check_convention_applies(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> bool:
        """Check the legacy save conditions and available clue tokens.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether the two-save convention applies to the current state.
        """

        # Read chop diagnostics before applying the existing reward-mix conditions.
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        has_chop = chop_metrics["has_chop"]
        is_2_on_chop = chop_metrics["is_2_on_chop"]
        is_playable = chop_metrics["is_playable"]
        is_already_played = chop_metrics["is_already_played"]
        is_critical = chop_metrics["is_critical"]
        is_only_visible_copy = chop_metrics["is_only_visible_copy"]

        def hint_tokens_available_check() -> bool:
            """Return whether a clue token can be spent.

            Returns:
                Whether a clue token can be spent.
            """

            # Count the current tokens before deciding whether a clue is available.
            return jnp.sum(state.info_tokens) > 0

        convention_applies = jnp.logical_and(
            jnp.logical_and(has_chop, is_2_on_chop),
            jnp.logical_and(
                jnp.logical_not(is_playable),
                jnp.logical_and(
                    jnp.logical_not(is_already_played),
                    jnp.logical_and(
                        jnp.logical_not(is_critical),
                        jnp.logical_and(
                            is_only_visible_copy, hint_tokens_available_check()
                        ),
                    ),
                ),
            ),
        )
        return convention_applies

    def get_2save_hint_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the rank-two clue action mask.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The rank-two clue action mask.
        """

        # Enable the single rank-two clue ID in an otherwise empty mask.
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[HINT_2_ACTION_IDX].set(True)
        return conv_action_idxs

    def get_chop_focused_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return clue actions whose touched-card focus is the current chop.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Clue actions whose touched-card focus is the current chop.
        """

        # Use the shared focus rule while preserving the public verifier method.
        del kwargs
        return chop_focused_hint_action_idxs(state)

    def get_hint_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> jnp.ndarray:
        """Return the clue-action domain governed by 2-save.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The clue-action domain governed by 2-save.
        """

        # Mark only clue IDs and leave play and discard actions outside the domain.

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

        # Determine compatible save clues before constructing violations and diagnostics.

        action_domain = self.get_hint_action_idxs(state, **kwargs)
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        hint_tokens_available = jnp.sum(state.info_tokens) > 0
        compatible_available = two_save_compatible_available(
            chop_metrics, hint_tokens_available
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

    def get_color_or_2save_hint_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the chop-color and rank-two clue action mask.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The chop-color and rank-two clue action mask.
        """

        # Enable the chop card’s color clue before adding the rank-two clue.
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[2 * HAND_SIZE + chop_color].set(True)
        conv_action_idxs = conv_action_idxs.at[HINT_2_ACTION_IDX].set(True)
        return conv_action_idxs

    def color_hint_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the clue action matching the chop card’s color.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The clue action matching the chop card’s color.
        """

        # Read the chop color and enable its single color-clue ID.
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[2 * HAND_SIZE + chop_color].set(True)
        return conv_action_idxs

    def get_conv_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the empty generic mask used by this save verifier.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The empty generic mask used by this save verifier.
        """

        # Save clues are supplied through their dedicated action-mask methods.
        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        return conv_action_idxs

    def convention_action_taken(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        """Check the acting player’s action under the legacy save contract.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether the acting action follows the applicable save convention.
        """

        # Select the acting action and apply the convention’s established availability rule.
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]
        color_or_2save_hint_action_idxs = self.get_color_or_2save_hint_action_idxs(
            state, **kwargs
        )
        return jax.lax.cond(
            convention_applies,
            lambda: color_or_2save_hint_action_idxs[a],
            lambda: jnp.array(False, dtype=jnp.bool_),
        )

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        """Return legacy save applicability, follow, and violation diagnostics.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Applicability, follow, violation, and convention-action flags, together with
            diagnostic info.
        """

        # Read the acting action before combining the existing save and clue masks.
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]

        color_or_2save_hint_action_idxs = self.get_color_or_2save_hint_action_idxs(
            state, **kwargs
        )
        convention_action_taken = jnp.logical_and(
            convention_applies, color_or_2save_hint_action_idxs[a]
        )

        color_hint_action_idxs = self.color_hint_action_idxs(state, **kwargs)
        color_hint_action_taken = color_hint_action_idxs[a]

        _2save_hint_action_idxs = self.get_2save_hint_action_idxs(state, **kwargs)
        _2save_hint_action_taken = _2save_hint_action_idxs[a]

        convention_played = jnp.logical_and(
            convention_action_taken, _2save_hint_action_taken
        ).astype(jnp.bool_)
        convention_broken = jnp.logical_and(
            convention_action_taken, color_hint_action_taken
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
        """Apply configured legacy save restrictions to agent action masks.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            mask_type: Legacy IF, FI, combined, or IN mask selection.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Per-agent available-action masks after configured save restrictions.
        """

        # Apply IF, FI, and IN branches in their established order with the same conditions.
        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._unset_color_hint_for_2save(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_2save_hint_only_if_conv_applies(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        if mask_type == "IN":
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_2save_hint_actions(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        return avail_actions

    def _unset_color_hint_for_2save(self, agents, state, avail_actions, **kwargs):
        """Remove the chop-color clue for the rank-two save rule.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Clear the chop-color clue while preserving each agent’s other actions.
        chop_metrics = self.get_chop_metrics(state, **kwargs)
        chop_color = chop_metrics["chop_color"]
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = (
                avail_actions[agent]
                .at[2 * HAND_SIZE + chop_color]
                .set(False)
                .astype(jnp.float32)
            )
        return new_avail_actions

    def _set_2save_hint_only_if_conv_applies(
        self, agents, state, avail_actions, **kwargs
    ):
        """Restrict each agent to the rank-two clue action.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Create an empty mask before enabling only the rank-two clue.
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.zeros_like(
                avail_actions[agent], dtype=jnp.float32
            )  # set all actions to False
            new_avail_actions[agent] = (
                new_avail_actions[agent]
                .at[HINT_2_ACTION_IDX]
                .set(True)
                .astype(jnp.float32)
            )
        return new_avail_actions

    def _set_2save_hint_actions(self, agents, state, avail_actions, **kwargs):
        """Add the rank-two clue to every current action mask.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Preserve each agent’s actions and enable its rank-two clue.
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = (
                avail_actions[agent].at[HINT_2_ACTION_IDX].set(True).astype(jnp.float32)
            )
        return new_avail_actions
