from functools import partial

from rl.conventions.base import BaseConventionVerifier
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


def _prompt_focus(touched_mask, unhinted, chop_index, has_chop):
    """Select the existing prompt-clue focus among touched receiver cards.

    Args:
        touched_mask: Receiver slots touched by one candidate clue.
        unhinted: Receiver slots that have not received a clue.
        chop_index: Index of the receiver’s first unclued slot.
        has_chop: Whether the receiver has any unclued slot.

    Returns:
        Whether any receiver card is touched and the selected focus slot.
    """

    # Prefer newly touched cards and retain the original chop selection rule.
    has_any = jnp.any(touched_mask)

    # Check which touched cards have not received a clue.
    unhinted_mask = jnp.logical_and(touched_mask, unhinted)
    unhinted_includes_chop = jax.lax.cond(
        has_chop,
        lambda: unhinted_mask.at[chop_index].get(),
        lambda: jnp.array(False),
    )
    has_unhinted = jnp.any(unhinted_mask)

    last_true_unhinted = (HAND_SIZE - 1) - jnp.argmax(unhinted_mask[::-1])
    unhinted_focus = jax.lax.select(
        unhinted_includes_chop, chop_index, last_true_unhinted
    )
    hinted_focus = (HAND_SIZE - 1) - jnp.argmax(touched_mask[::-1])
    focus = jax.lax.select(has_unhinted, unhinted_focus, hinted_focus)

    return has_any, focus


def _chain_candidates(hand, clued, used, color, rank):
    """Find an unused clued connector of the required identity.

    Args:
        hand: Physical cards in the candidate connector hand.
        clued: Slots whose clue knowledge permits their use as connectors.
        used: Slots already consumed by this connection chain.
        color: Color of the required connecting card.
        rank: Rank of the required connecting card.

    Returns:
        Whether an unused connector exists and its selected hand position.
    """

    # Filter physical matches by clue knowledge before choosing the leftmost slot.
    card = hand[:, color, rank].astype(jnp.bool_)
    candidates = jnp.logical_and(card, jnp.logical_and(clued, ~used))
    has_candidate = jnp.any(candidates)
    position = (HAND_SIZE - 1) - jnp.argmax(candidates[::-1])
    return has_candidate, position


def _find_connecting_chain(
    coplayer_hand,
    hint_received,
    giver_hand,
    giver_fully_clued,
    focus_color,
    focus_rank,
    fireworks_count,
    focus_pos,
):
    """Check every missing rank using the existing bounded connector loop.

    Args:
        coplayer_hand: Physical cards in the clue receiver hand.
        hint_received: Receiver slots that have already received a clue.
        giver_hand: Physical cards in the clue giver hand.
        giver_fully_clued: Giver slots with both color and rank clues.
        focus_color: Color of the clue’s focused card.
        focus_rank: Rank of the clue’s focused card.
        fireworks_count: Number of ranks already played in the focus color.
        focus_pos: Receiver slot containing the focused card.

    Returns:
        Whether all missing ranks have valid connecting cards.
    """

    # Reserve the focus slot before scanning ranks with receiver-first connector priority.
    init_receiver_used = jnp.zeros(HAND_SIZE, dtype=jnp.bool_).at[focus_pos].set(True)
    init_giver_used = jnp.zeros(HAND_SIZE, dtype=jnp.bool_)
    init_carry = (init_receiver_used, init_giver_used, jnp.array(True))

    def loop_body(i, carry):
        """Consume one connector for an active missing rank.

        Args:
            i: Current rank in the fixed NUM_RANKS loop.
            carry: Used receiver slots, used giver slots, and chain-validity flag.

        Returns:
            Updated receiver and giver used-card masks and chain-validity flag.
        """

        # Check receiver prompts before giver cards and update only active chain ranks.
        receiver_used, giver_used, chain_valid = carry
        needed_rank = i  # i goes from 0 to NUM_RANKS-1

        # This iteration is only active for ranks in [fireworks_count, focus_rank)
        active = jnp.logical_and(
            needed_rank >= fireworks_count, needed_rank < focus_rank
        )

        # --- Receiver prompt (hinted card in coplayer's hand) ---
        has_prompt, prompt_pos = _chain_candidates(
            coplayer_hand, hint_received, receiver_used, focus_color, needed_rank
        )

        # --- Giver fully-clued card ---
        has_giver, giver_pos = _chain_candidates(
            giver_hand, giver_fully_clued, giver_used, focus_color, needed_rank
        )

        # Has any valid connecting card from either source
        has_connection = jnp.logical_or(has_prompt, has_giver)

        # Prefer receiver prompt; fall back to giver card
        use_receiver = has_prompt

        new_receiver_used = jax.lax.select(
            jnp.logical_and(active, use_receiver),
            receiver_used.at[prompt_pos].set(True),
            receiver_used,
        )
        new_giver_used = jax.lax.select(
            jnp.logical_and(active, jnp.logical_and(~use_receiver, has_giver)),
            giver_used.at[giver_pos].set(True),
            giver_used,
        )
        new_chain_valid = jax.lax.select(
            active,
            jnp.logical_and(chain_valid, has_connection),
            chain_valid,
        )

        return (new_receiver_used, new_giver_used, new_chain_valid)

    _, _, chain_valid = jax.lax.fori_loop(0, NUM_RANKS, loop_body, init_carry)
    return chain_valid


def _prompt_clue_check(
    state,
    coplayer_hand,
    unhinted,
    chop_index,
    has_chop,
    find_connecting_chain,
    touched_mask,
):
    """Check whether the clue focus has a valid delayed-play connection.

    Args:
        state: Pre-action Hanabi state.
        coplayer_hand: Physical cards in the clue receiver hand.
        unhinted: Receiver slots that have not received a clue.
        chop_index: Index of the receiver’s first unclued slot.
        has_chop: Whether the receiver has any unclued slot.
        find_connecting_chain: Existing chain check bound to the two physical hands.
        touched_mask: Receiver slots touched by one candidate clue.

    Returns:
        Whether the clue focus has a valid delayed-play connection.
    """

    # Resolve focus identity before requiring an above-playable rank and a complete chain.
    has_any, focus = _prompt_focus(touched_mask, unhinted, chop_index, has_chop)
    focus_colors, focus_ranks = jnp.nonzero(coplayer_hand.at[focus].get(), size=1)
    focus_color = focus_colors[0]
    focus_rank = focus_ranks[0]
    fireworks_count = jnp.sum(state.fireworks.at[focus_color].get())

    # Focus must be above directly playable (not a plain play clue)
    is_above_playable = focus_rank > fireworks_count

    chain_valid = find_connecting_chain(focus_color, focus_rank, fireworks_count, focus)

    return jax.lax.cond(
        has_any,
        lambda: jnp.logical_and(is_above_playable, chain_valid),
        lambda: jnp.array(False),
    )


def _prompt_hand_context(state):
    """Read receiver and giver hands with the giver’s complete clue flags.

    Args:
        state: Pre-action Hanabi state.

    Returns:
        Receiver index and hand, giver hand, and giver fully-clued flags.
    """

    # Resolve the two seats before reading their hands and giver clue knowledge.
    cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
    coplayer_idx = (cur_player_idx + 1) % 2

    coplayer_hand = state.player_hands.at[
        coplayer_idx
    ].get()  # (HAND_SIZE, NUM_COLORS, NUM_RANKS)

    giver_hand = state.player_hands.at[
        cur_player_idx
    ].get()  # (HAND_SIZE, NUM_COLORS, NUM_RANKS)
    giver_colors_clued = (
        state.colors_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)
    )  # (HAND_SIZE,)
    giver_ranks_clued = (
        state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)
    )  # (HAND_SIZE,)
    giver_fully_clued = jnp.logical_and(
        giver_colors_clued, giver_ranks_clued
    )  # (HAND_SIZE,)

    return coplayer_idx, coplayer_hand, giver_hand, giver_fully_clued


class PromptConventionVerifier(BaseConventionVerifier):

    def get_prompt_clues(self, state, **kwargs):
        """Return prompt-compatible color and rank clues for the current hand.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Prompt-compatible color and rank clues for the current hand.
        """

        # Prepare clue knowledge before vectorizing the existing focus and chain checks.
        coplayer_idx, coplayer_hand, giver_hand, giver_fully_clued = (
            _prompt_hand_context(state)
        )

        # get hint information
        colors_hint_received = (
            state.colors_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        ranks_hint_received = (
            state.ranks_revealed.at[coplayer_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        unhinted = jnp.logical_not(hint_received)

        # chop information
        chop_index = jnp.argmax(unhinted)
        has_chop = jnp.any(unhinted)

        find_connecting_chain = partial(
            _find_connecting_chain,
            coplayer_hand,
            hint_received,
            giver_hand,
            giver_fully_clued,
        )
        can_give_hint = partial(
            _prompt_clue_check,
            state,
            coplayer_hand,
            unhinted,
            chop_index,
            has_chop,
            find_connecting_chain,
        )
        valid_color_clues = jax.vmap(
            lambda color: can_give_hint(
                coplayer_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_)
            )
        )(jnp.arange(NUM_COLORS))
        valid_rank_clues = jax.vmap(
            lambda rank: can_give_hint(
                coplayer_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_)
            )
        )(jnp.arange(NUM_RANKS))
        return valid_color_clues, valid_rank_clues

    def check_convention_applies(self, state, **kwargs):
        """Check whether a prompt clue exists and a token is available.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether a prompt clue exists and a clue token is available.
        """

        # Read color and rank compatibility before requiring a clue token.
        valid_color_clues, valid_rank_clues = self.get_prompt_clues(state, **kwargs)
        hint_tokens_available = jnp.sum(state.info_tokens) > 0
        has_valid_clue = jnp.logical_or(
            jnp.any(valid_color_clues), jnp.any(valid_rank_clues)
        )
        return jnp.logical_and(hint_tokens_available, has_valid_clue)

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

    def get_prompt_clue_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Project prompt-compatible color and rank checks to action IDs.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Action mask containing prompt-compatible clues.
        """

        # Set the color clue IDs before setting the rank clue IDs.
        valid_color_clues, valid_rank_clues = self.get_prompt_clues(state, **kwargs)
        # map color 0-4 -> actions 10-14, rank 0-4 -> actions 15-19
        mask = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        mask = mask.at[10:15].set(valid_color_clues)
        mask = mask.at[15:20].set(valid_rank_clues)
        return mask  # (N_ACTIONS,)

    def get_conv_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the empty generic mask used by the prompt verifier.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The empty generic mask used by the prompt verifier.
        """

        # Prompt clues are supplied through their dedicated action-mask method.
        return jnp.zeros(N_ACTIONS, dtype=jnp.bool_)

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

        all_clue_action_idxs = self.get_all_clue_action_idxs(state, **kwargs)
        return all_clue_action_idxs[a]

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        """Return legacy prompt applicability, follow, and violation diagnostics.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Applicability, follow, violation, and convention-action flags, together with
            diagnostic info.
        """

        # Compare the selected clue with the existing prompt-compatible mask.
        convention_applies = self.check_convention_applies(state, **kwargs)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]

        all_clue_action_idxs = self.get_all_clue_action_idxs(state, **kwargs)
        clue_action_taken = all_clue_action_idxs[a]
        convention_action_taken = clue_action_taken

        prompt_clue_action_idxs = self.get_prompt_clue_action_idxs(state, **kwargs)
        prompt_clue_action_taken = prompt_clue_action_idxs[a]

        convention_played = jnp.logical_and(
            convention_action_taken, prompt_clue_action_taken
        )
        convention_broken = jnp.logical_and(
            convention_action_taken, ~prompt_clue_action_taken
        )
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
        """Apply configured prompt restrictions to agent action masks.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            mask_type: Legacy IF, FI, combined, or IN mask selection.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Per-agent available-action masks after configured prompt restrictions.
        """

        # Apply IF, FI, and IN in the original order and preserve their conditions.
        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            avail_actions = self._unset_non_prompt_hints(
                agents, state, avail_actions, **kwargs
            )
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_prompt_only(agents, state, avail_actions, **kwargs),
                lambda: avail_actions,
            )
        if mask_type == "IN":
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._add_prompt_actions(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        return avail_actions

    def _unset_non_prompt_hints(self, agents, state, avail_actions, **kwargs):
        """Remove non-prompt clues while preserving non-clue actions.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Build the permitted clue mask before intersecting each agent’s current actions.
        all_clue_idxs = self.get_all_clue_action_idxs(state, **kwargs)
        prompt_idxs = self.get_prompt_clue_action_idxs(state, **kwargs)

        # Keep all non-hint actions, and among hints only allow prompt clues
        allowed = jnp.logical_or(
            jnp.logical_not(all_clue_idxs),
            prompt_idxs,
        )
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.logical_and(
                avail_actions[agent], allowed
            ).astype(jnp.float32)
        return new_avail_actions

    def _set_prompt_only(self, agents, state, avail_actions, **kwargs):
        """Restrict every agent to prompt-compatible clue actions.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Use the existing prompt mask for every configured agent.
        prompt_idxs = self.get_prompt_clue_action_idxs(state, **kwargs)
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = prompt_idxs.astype(jnp.float32)
        return new_avail_actions

    def _add_prompt_actions(self, agents, state, avail_actions, **kwargs):
        """Add prompt-compatible clues to each current action mask.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Retain current actions while enabling compatible prompt clues.
        prompt_idxs = self.get_prompt_clue_action_idxs(state, **kwargs)
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.logical_or(
                avail_actions[agent].astype(jnp.bool_),
                prompt_idxs,
            ).astype(jnp.float32)
        return new_avail_actions
