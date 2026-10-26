from functools import partial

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

N_ACTIONS = 21
HAND_SIZE = 5
NUM_COLORS = 5
NUM_RANKS = 5
NUM_CARDS_OF_RANK = jnp.array([3, 2, 2, 2, 1])


def _is_already_played(state, card):
    """Check whether a physical card’s rank is already on the fireworks.

    Args:
        state: Pre-action Hanabi state.
        card: One-hot physical card indexed by color and rank.

    Returns:
        Whether the card rank is already played.
    """

    # Decode the card before comparing its rank with the played stack.
    color, rank = jnp.nonzero(card, size=1)
    color = color[0]
    rank = rank[0]
    color_fireworks = state.fireworks.at[color].get()
    return rank < jnp.sum(color_fireworks)


def _is_unplayable(state, card):
    """Check played cards and missing lower ranks that block this card.

    Args:
        state: Pre-action Hanabi state.
        card: One-hot physical card indexed by color and rank.

    Returns:
        Whether the card is already played or blocked by a missing lower rank.
    """

    # Find needed lower ranks before combining discarded blockers with played status.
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
    blocked_lower_rank = jnp.any(
        jnp.logical_and(lower_needed, all_lower_copies_discarded)
    )
    return jnp.logical_or(_is_already_played(state, card), blocked_lower_rank)


def _is_duplicate(state, cur_player_idx, card_idx, coplayer_hand, cur_player_hand):
    """Check receiver duplicates and matching clued cards in the giver hand.

    Args:
        state: Pre-action Hanabi state.
        cur_player_idx: Index of the acting clue giver.
        card_idx: Receiver hand slot being checked for duplicate identities.
        coplayer_hand: Physical cards in the receiver hand.
        cur_player_hand: Physical cards in the clue giver hand.

    Returns:
        Whether the receiver or giver has a disqualifying duplicate.
    """

    # Count receiver copies before inspecting the giver’s color and rank clues.
    card = coplayer_hand.at[card_idx].get()
    color, rank = jnp.nonzero(card, size=1)
    color = color[0]
    rank = rank[0]

    # Check 1: another copy of the same card exists elsewhere in the coplayer's hand
    copies_in_coplayer = jnp.sum(coplayer_hand[:, color, rank])
    has_duplicate_in_coplayer = copies_in_coplayer > 1

    # Check 2: same card is already clued in the current player's hand
    cur_colors_revealed = state.colors_revealed.at[
        cur_player_idx
    ].get()  # (HAND_SIZE, NUM_COLORS)
    cur_ranks_revealed = state.ranks_revealed.at[
        cur_player_idx
    ].get()  # (HAND_SIZE, NUM_RANKS)
    already_clued = jnp.logical_or(
        cur_colors_revealed[:, color].astype(jnp.bool_),
        cur_ranks_revealed[:, rank].astype(jnp.bool_),
    )  # (HAND_SIZE,)
    cur_player_has_matching_card = cur_player_hand[:, color, rank].astype(
        jnp.bool_
    )  # (HAND_SIZE,)
    has_clued_copy = jnp.any(
        jnp.logical_and(already_clued, cur_player_has_matching_card)
    )

    return jnp.logical_or(has_duplicate_in_coplayer, has_clued_copy)


def _unset_hint_for_non_good_touch_clue_actions(
    agents, non_good_touch_clue_idxs, avail_actions
):
    """Remove clue actions that violate good-touch requirements.

    Args:
        agents: Agent names whose action masks are updated.
        non_good_touch_clue_idxs: Clue IDs excluded by good-touch requirements.
        avail_actions: Current action mask for each agent.

    Returns:
        Updated per-agent available-action masks after this convention operation.
    """

    # Clear excluded clues while preserving each agent’s remaining action mask.
    new_avail = {}
    for agent in agents:
        new_avail[agent] = jnp.logical_and(
            avail_actions[agent].astype(jnp.bool_),
            jnp.logical_not(non_good_touch_clue_idxs),
        ).astype(jnp.float32)
    return new_avail


def _set_good_touch_clue_actions_only_if_conv_applies(
    agents, good_touch_clue_idxs, avail_actions
):
    """Restrict every agent to good-touch clue actions.

    Args:
        agents: Agent names whose action masks are updated.
        good_touch_clue_idxs: Clue IDs accepted by good-touch requirements.
        avail_actions: Current action mask for each agent.

    Returns:
        Updated per-agent available-action masks after this convention operation.
    """

    # Use the existing compatible clue mask for every configured agent.
    new_avail = {}
    for agent in agents:
        new_avail[agent] = good_touch_clue_idxs.astype(jnp.float32)
    return new_avail


def _set_good_touch_clue_actions(agents, good_touch_clue_idxs, avail_actions):
    """Add good-touch clues to each current action mask.

    Args:
        agents: Agent names whose action masks are updated.
        good_touch_clue_idxs: Clue IDs accepted by good-touch requirements.
        avail_actions: Current action mask for each agent.

    Returns:
        Updated per-agent available-action masks after this convention operation.
    """

    # Retain current actions while enabling compatible clue IDs.
    new_avail = {}
    for agent in agents:
        new_avail[agent] = jnp.logical_or(
            avail_actions[agent].astype(jnp.bool_),
            good_touch_clue_idxs,
        ).astype(jnp.float32)
    return new_avail


class GTPConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        """Initialize the good-touch verifier through its existing base class."""

        # Keep base-class initialization unchanged for public verifier callers.
        super().__init__()

    def hint_tokens_available(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> bool:
        """Return whether the environment has a clue token available.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether the environment has a clue token available.
        """

        # Count the current tokens before allowing a clue.
        return jnp.sum(state.info_tokens) > 0

    def get_good_touch_clues(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> bool:
        """Check every color and rank clue against trash and duplicate touches.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Boolean valid-clue arrays for colours and ranks.
        """

        # Read both hands before applying the original nested vectorized checks.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer_idx = (cur_player_idx + 1) % 2
        coplayer_hand = state.player_hands.at[coplayer_idx].get()
        cur_player_hand = state.player_hands.at[cur_player_idx].get()

        is_unplayable = partial(_is_unplayable, state)
        is_duplicate = partial(_is_duplicate, state, cur_player_idx)

        def is_color_clue_good_touch(
            color: int, cur_player_hand: jnp.ndarray, coplayer_hand: jnp.ndarray
        ) -> bool:
            """Check whether this color clue avoids trash and duplicates.

            Args:
                color: Zero-based candidate clue color.
                cur_player_hand: Physical cards in the clue giver hand.
                coplayer_hand: Physical cards in the receiver hand.

            Returns:
                Whether the colour clue avoids trash and duplicate touches.
            """

            # Mark touched cards before checking trash and then duplicate identities.
            color_mask = (
                coplayer_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_)
            )  # (HAND_SIZE,)

            # no touched card should be already played (trash)
            is_trash = jax.vmap(is_unplayable, in_axes=[0])(
                coplayer_hand
            )  # (HAND_SIZE,)
            has_no_trash_touch = ~jnp.any(jnp.logical_and(is_trash, color_mask))

            # no touched card should be a duplicate
            is_dup = jax.vmap(is_duplicate, in_axes=[0, None, None])(
                jnp.arange(HAND_SIZE), coplayer_hand, cur_player_hand
            )  # (HAND_SIZE,)
            has_no_dup_touch = ~jnp.any(jnp.logical_and(is_dup, color_mask))

            return jnp.logical_and(has_no_trash_touch, has_no_dup_touch)

        def is_rank_clue_good_touch(
            rank: int, cur_player_hand: jnp.ndarray, coplayer_hand: jnp.ndarray
        ) -> bool:
            """Check whether this rank clue avoids trash and duplicates.

            Args:
                rank: Zero-based candidate clue rank.
                cur_player_hand: Physical cards in the clue giver hand.
                coplayer_hand: Physical cards in the receiver hand.

            Returns:
                Whether the rank clue avoids trash and duplicate touches.
            """

            # Mark touched cards before checking trash and then duplicate identities.
            rank_mask = (
                coplayer_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_)
            )  # (HAND_SIZE,)

            # no touched card should be already played (trash)
            is_trash = jax.vmap(is_unplayable, in_axes=[0])(
                coplayer_hand
            )  # (HAND_SIZE,)
            has_no_trash_touch = ~jnp.any(jnp.logical_and(is_trash, rank_mask))

            # no touched card should be a duplicate
            is_dup = jax.vmap(is_duplicate, in_axes=[0, None, None])(
                jnp.arange(HAND_SIZE), coplayer_hand, cur_player_hand
            )  # (HAND_SIZE,)
            has_no_dup_touch = ~jnp.any(jnp.logical_and(is_dup, rank_mask))

            return jnp.logical_and(has_no_trash_touch, has_no_dup_touch)

        valid_color_clues = jax.vmap(is_color_clue_good_touch, in_axes=[0, None, None])(
            jnp.arange(NUM_COLORS), cur_player_hand, coplayer_hand
        )
        valid_rank_clues = jax.vmap(is_rank_clue_good_touch, in_axes=[0, None, None])(
            jnp.arange(NUM_RANKS), cur_player_hand, coplayer_hand
        )

        return valid_color_clues, valid_rank_clues

    def check_convention_applies(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> bool:
        """Check whether a good-touch clue exists and a token is available.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether a good-touch clue exists and a clue token is available.
        """

        # Read color and rank compatibility before requiring a clue token.
        valid_color_clues, valid_rank_clues = self.get_good_touch_clues(state, **kwargs)
        hint_tokens_available = self.hint_tokens_available(state, **kwargs)
        any_good_touch_clue = jnp.logical_or(
            jnp.any(valid_color_clues), jnp.any(valid_rank_clues)
        )
        return jnp.logical_and(hint_tokens_available, any_good_touch_clue)

    def get_all_clue_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        # actions 10-14: color hints, 15-19: rank hints
        """Return the full color and rank clue-action domain.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The full color and rank clue-action domain.
        """

        # Enable clue IDs while leaving discard and play actions outside the domain.
        mask = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        mask = mask.at[10:20].set(True)
        return mask  # (N_ACTIONS,)

    def get_good_touch_clue_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Project good-touch color and rank checks to action IDs.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Action mask containing good-touch clues.
        """

        # Set color clue IDs first, then rank clue IDs in the same mask.
        valid_color_clues, valid_rank_clues = self.get_good_touch_clues(state, **kwargs)
        # map color 0-4 -> actions 10-14, rank 0-4 -> actions 15-19
        mask = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        mask = mask.at[10:15].set(valid_color_clues)
        mask = mask.at[15:20].set(valid_rank_clues)
        return mask  # (N_ACTIONS,)

    def get_conv_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the empty generic mask used by the good-touch verifier.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The empty generic mask used by the good-touch verifier.
        """

        # Good-touch clues are supplied through their dedicated action-mask method.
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

        # Build compatible legal-token clues before marking the remaining clue violations.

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

        # Select one acting action before indexing the full clue domain.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]

        all_clue_action_idxs = self.get_all_clue_action_idxs(state, **kwargs)
        return all_clue_action_idxs[a]

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        """Return legacy good-touch applicability, follow, and violation diagnostics.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Applicability, follow, violation, and convention-action flags, together with
            diagnostic info.
        """

        # Compare the selected clue with the existing good-touch mask.
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]

        all_clue_action_idxs = self.get_all_clue_action_idxs(state, **kwargs)
        clue_action_taken = all_clue_action_idxs[a]
        convention_action_taken = clue_action_taken

        good_touch_clue_action_idxs = self.get_good_touch_clue_action_idxs(
            state, **kwargs
        )
        good_touch_clue_action_taken = good_touch_clue_action_idxs[a]

        convention_played = jnp.logical_and(
            clue_action_taken, good_touch_clue_action_taken
        ).astype(jnp.bool_)
        convention_broken = jnp.logical_and(
            clue_action_taken, jnp.logical_not(good_touch_clue_action_taken)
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
        """Apply configured good-touch restrictions to agent action masks.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            mask_type: Legacy IF, FI, combined, or IN mask selection.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Per-agent available-action masks after configured good-touch restrictions.
        """

        # Compute clue masks before applying IF, FI, and IN in their original order.
        good_touch_clue_idxs = self.get_good_touch_clue_action_idxs(
            state, **kwargs
        )  # (N_ACTIONS,) bool
        all_clue_idxs = self.get_all_clue_action_idxs(
            state, **kwargs
        )  # (N_ACTIONS,) bool
        non_good_touch_clue_idxs = jnp.logical_and(
            all_clue_idxs, jnp.logical_not(good_touch_clue_idxs)
        )

        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: _unset_hint_for_non_good_touch_clue_actions(
                    agents, non_good_touch_clue_idxs, avail_actions
                ),
                lambda: avail_actions,
            )
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: _set_good_touch_clue_actions_only_if_conv_applies(
                    agents, good_touch_clue_idxs, avail_actions
                ),
                lambda: avail_actions,
            )
        if mask_type == "IN":
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: _set_good_touch_clue_actions(
                    agents, good_touch_clue_idxs, avail_actions
                ),
                lambda: avail_actions,
            )
        return avail_actions
