from rl.conventions.base import BaseConventionVerifier
from rl.conventions.semantic import ConventionSemanticProviderResult
from rl.conventions.card_checks import card_type_is_discardable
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
NUM_CARDS_OF_RANK = jnp.array([3, 2, 2, 2, 1])
NUM_COLORS = 5
NUM_RANKS = 5


def _discardable_slots(state, cur_player_card_knowledge, rank_count):
    """Find hand slots whose possible identities are all discardable.

    Args:
        state: Pre-action Hanabi state.
        cur_player_card_knowledge: Acting-player identity possibilities for each hand slot.
        rank_count: Existing rank bound supplied by the calling verifier method.

    Returns:
        Boolean flags identifying slots whose possible identities are all discardable.
    """

    # Build the discardable identity mask before checking each slot’s knowledge.
    cc, rr = jnp.meshgrid(jnp.arange(NUM_COLORS), jnp.arange(NUM_RANKS), indexing="ij")
    discardable_cardtype_mask = (
        jax.vmap(
            lambda color, rank: card_type_is_discardable(
                state, color, rank, rank_count
            ),
            in_axes=[0, 0],
        )(cc.reshape(-1), rr.reshape(-1))
        .reshape(1, NUM_COLORS, NUM_RANKS)
        .repeat(HAND_SIZE, axis=0)
    ).reshape(HAND_SIZE, NUM_COLORS * NUM_RANKS)

    def is_card_known_to_be_discardable(card_knowledge, discard_knowledge_mask):
        """Check that every possible identity is discardable.

        Args:
            card_knowledge: Identity possibilities for one hand slot.
            discard_knowledge_mask: Card identities already played or blocked by discards.

        Returns:
            Whether every remaining identity is discardable.
        """

        # Ignore impossible identities and require every remaining possibility to be trash.
        possible = card_knowledge.reshape(-1).astype(jnp.bool_)
        discardable = discard_knowledge_mask.astype(jnp.bool_)
        return jnp.all(jnp.logical_or(jnp.logical_not(possible), discardable))

    return jax.vmap(is_card_known_to_be_discardable, in_axes=[0, 0])(
        cur_player_card_knowledge, discardable_cardtype_mask
    )


def _resolve_discard_masks(
    action_domain,
    known_trash_actions,
    known_trash_available,
    chop_actions,
    chop_available,
):
    """Prefer known trash over chop and classify the remaining discards.

    Args:
        action_domain: Full discard-action domain.
        known_trash_actions: Legal clued cards that are known to be discardable.
        known_trash_available: Whether a legal known-trash discard exists.
        chop_actions: Legal chop discard mask.
        chop_available: Whether a legal chop discard satisfies the legacy apply check.

    Returns:
        Compatible discard mask, candidate violation mask, and convention-availability
        flag.
    """

    # Choose the compatible discard mask before marking explicit violations.
    compatible_actions = jnp.where(
        known_trash_available,
        known_trash_actions,
        jnp.where(
            chop_available,
            chop_actions,
            jnp.zeros(N_ACTIONS, dtype=jnp.bool_),
        ),
    )
    discard_rule_available = jnp.logical_or(
        known_trash_available,
        chop_available,
    )
    candidate_violation_actions = jnp.where(
        discard_rule_available,
        jnp.logical_and(action_domain, jnp.logical_not(compatible_actions)),
        action_domain,
    )
    convention_available = jnp.any(compatible_actions)
    return compatible_actions, candidate_violation_actions, convention_available


class ChopConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        """Initialize the chop verifier through its existing base class."""

        # Keep base-class initialization unchanged for public verifier callers.
        super().__init__()

    def check_convention_applies(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> bool:
        # check if chop exists
        """Check whether chop or a known-discardable card is available.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether a chop or known-discardable card is available.
        """

        # Read clue history before combining chop existence with discardable slots.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]

        colors_hint_received = (
            state.colors_revealed.at[cur_player_idx]
            .get()
            .sum(axis=-1)
            .astype(jnp.bool_)
        )  # (HAND_SIZE, )
        ranks_hint_received = (
            state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        chop_exists = jnp.any(jnp.logical_not(hint_received))
        chop_idx = jnp.argmax(jnp.logical_not(hint_received))
        cur_player_card_knowledge = state.card_knowledge.at[
            cur_player_idx
        ].get()  # (HAND_SIZE, NUM_COLORS, NUM_RANKS)

        _discardable_cards_in_hand = _discardable_slots(
            state, cur_player_card_knowledge, 5
        )
        # jax.debug.print("discardable_cards_in_hand={}", _discardable_cards_in_hand)
        # jax.debug.print("hint_received={}", hint_received)
        # jax.debug.print("chop_exists={}", chop_exists)
        # jax.debug.print("chop_idx={}", chop_idx)
        return jnp.logical_or(chop_exists, jnp.any(_discardable_cards_in_hand)).astype(
            jnp.bool_
        )

    def get_conv_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the empty generic mask used by the chop verifier.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The empty generic mask used by the chop verifier.
        """

        # Discard and chop masks are supplied through their dedicated methods.
        return jnp.zeros(
            N_ACTIONS, dtype=jnp.bool_
        )  # NOTE: Not applicable here since we have two separate actions

    def get_discard_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the discard-action domain for every hand slot.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The discard-action domain for every hand slot.
        """

        # Enable discard IDs while leaving play and clue actions outside the domain.
        conv_action_idxs_discard = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs_discard = conv_action_idxs_discard.at[
            jnp.arange(HAND_SIZE)
        ].set(True)

        return conv_action_idxs_discard

    def get_chop_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the first unclued discard slot and its index.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The first unclued discard slot and its index.
        """

        # Locate the oldest unclued card, then suppress its mask if no such card exists.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]

        colors_hint_received = (
            state.colors_revealed.at[cur_player_idx]
            .get()
            .sum(axis=-1)
            .astype(jnp.bool_)
        )  # (HAND_SIZE, )
        ranks_hint_received = (
            state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)
        )  # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)

        unhinted = jnp.logical_not(hint_received)
        has_unhinted = jnp.any(unhinted)
        chop_idx = jnp.argmax(unhinted)

        conv_action_idxs_chop = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs_chop = conv_action_idxs_chop.at[chop_idx].set(True)

        return (
            jax.lax.cond(  # Return zeros if no unhinted card, then chop has no meaning
                has_unhinted,
                lambda _: conv_action_idxs_chop,
                lambda _: jnp.zeros(N_ACTIONS, dtype=jnp.bool_),
                operand=None,
            ),
            chop_idx,
        )

    def get_discardable_cards_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return discard IDs for cards known to be discardable.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Discard IDs for cards known to be discardable.
        """

        # Check identity possibilities before projecting discardable slots to action IDs.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        cur_player_card_knowledge = state.card_knowledge.at[
            cur_player_idx
        ].get()  # (HAND_SIZE, NUM_COLORS, NUM_RANKS)

        discardable_slots = _discardable_slots(
            state, cur_player_card_knowledge, NUM_RANKS
        )

        discardable_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        discardable_action_idxs = discardable_action_idxs.at[jnp.arange(HAND_SIZE)].set(
            discardable_slots
        )
        return discardable_action_idxs

    def get_convention_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Combine known-discardable and chop discard actions.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Action mask containing known-discardable and chop discards.
        """

        # Read the known-trash mask before adding the chop mask.
        conv_action_idxs_discardable_cards = self.get_discardable_cards_action_idxs(
            state, **kwargs
        )
        conv_action_idxs_chop, _ = self.get_chop_action_idxs(state, **kwargs)
        return jnp.logical_or(conv_action_idxs_discardable_cards, conv_action_idxs_chop)

    def semantic_provider_result(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        **kwargs,
    ) -> ConventionSemanticProviderResult:
        """Return chop discard semantic masks for resolved count-only costs.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional verifier context accepted by legacy helpers.

        Returns:
            Chop discard action domain, compatible trash-before-chop/chop
            discards, candidate unsafe discards, availability, and public
            diagnostics.
        """

        # Restrict the domain to legal actions before applying trash-before-chop priority.

        legal_action_mask = kwargs.get(
            "legal_action_mask",
            jnp.ones(N_ACTIONS, dtype=jnp.bool_),
        ).astype(jnp.bool_)
        action_domain = self.get_discard_action_idxs(state, **kwargs)
        legal_discards = jnp.logical_and(action_domain, legal_action_mask)
        known_trash_actions, known_trash_available = self._known_trash_actions(
            state, legal_discards, **kwargs
        )

        chop_actions, chop_index = self.get_chop_action_idxs(state, **kwargs)
        chop_actions = jnp.logical_and(legal_discards, chop_actions)
        chop_available = jnp.logical_and(
            self.check_convention_applies(state, **kwargs),
            jnp.any(chop_actions),
        )

        compatible_actions, candidate_violation_actions, convention_available = (
            _resolve_discard_masks(
                action_domain,
                known_trash_actions,
                known_trash_available,
                chop_actions,
                chop_available,
            )
        )
        return ConventionSemanticProviderResult(
            action_domain=action_domain,
            compatible_actions=compatible_actions,
            candidate_violation_actions=candidate_violation_actions,
            convention_available=convention_available,
            diagnostics={
                "chop_action_domain": action_domain,
                "chop_compatible_actions": compatible_actions,
                "chop_candidate_violation_actions": candidate_violation_actions,
                "chop_known_trash_actions": known_trash_actions,
                "chop_known_trash_available": known_trash_available,
                "chop_actions": chop_actions,
                "chop_available": chop_available,
                "chop_index": chop_index,
            },
        )

    def _known_trash_actions(self, state, legal_discards, **kwargs):
        """Find legal known-trash discards among already clued cards.

        Args:
            state: Pre-action Hanabi state.
            legal_discards: Environment-legal actions restricted to the discard domain.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Known-trash discard mask and availability flag.
        """

        # Mark clued slots before intersecting their discardability and authority legality.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        colors_hint_received = (
            state.colors_revealed.at[cur_player_idx]
            .get()
            .sum(axis=-1)
            .astype(jnp.bool_)
        )
        ranks_hint_received = (
            state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)
        )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        clued_actions = (
            jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
            .at[jnp.arange(HAND_SIZE)]
            .set(hint_received)
        )
        known_trash_actions = jnp.logical_and(
            legal_discards,
            jnp.logical_and(
                clued_actions,
                self.get_discardable_cards_action_idxs(state, **kwargs),
            ),
        )
        known_trash_available = jnp.any(known_trash_actions)

        return known_trash_actions, known_trash_available

    def convention_action_taken(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        # `UnionConventionVerifier.verify()` expects scalar booleans per verifier.
        # `actions` is shape (num_agents,), so index the acting player's action first.
        """Check whether the acting player selected a discard action.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether the acting action belongs to the discard domain.
        """

        # Select one acting action before indexing the discard domain.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]

        convention_actions_discard_mask = self.get_discard_action_idxs(state, **kwargs)
        return convention_actions_discard_mask[a]

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        """Return legacy discard applicability, follow, and violation diagnostics.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Applicability, follow, violation, and convention-action flags, together with
            diagnostic info.
        """

        # Compare the acting discard with the combined chop and known-trash mask.
        convention_applies = self.check_convention_applies(state, **kwargs)

        # `UnionConventionVerifier.verify()` expects scalar booleans per verifier.
        # `actions` is shape (num_agents,), so index the acting player's action first.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        a = actions[cur_player_idx]

        discard_action_idxs = self.get_discard_action_idxs(state, **kwargs)
        discard_action_taken = discard_action_idxs[
            a
        ]  # scalar: did acting player discard?

        # convention played if discard action taken and convention action taken
        chop_or_known_discard_action_idxs = self.get_convention_action_idxs(
            state, **kwargs
        )
        chop_or_known_discard_action_selected = chop_or_known_discard_action_idxs[a]
        convention_played = jnp.logical_and(
            discard_action_taken, chop_or_known_discard_action_selected
        ).astype(
            jnp.bool_
        )  # scalar

        # convention broken if discard action taken but convention action not taken
        convention_broken = jnp.logical_and(
            discard_action_taken, jnp.logical_not(chop_or_known_discard_action_selected)
        ).astype(
            jnp.bool_
        )  # scalar

        # convention action taken if discard action taken
        convention_action_taken = discard_action_taken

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
        """Apply configured legacy chop restrictions to agent action masks.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            mask_type: Legacy IF, FI, combined, or IN mask selection.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Per-agent available-action masks after configured chop restrictions.
        """

        # Keep the existing IF, FI, and IN order and their original conditional behavior.
        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            # avail_actions = self._set_chop_actions(agents, state, avail_actions, **kwargs)
            avail_actions = self._unset_discard_for_non_chop_idxs(
                agents, state, avail_actions, **kwargs
            )  # NOTE: restrict discard of non-chop cards. If all cards are hinted, then no discard is allowed.
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_chop_action_only_if_conv_applies(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )  # NOTE: set chop discard only if convention applies.
        if mask_type == "IN":
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_chop_actions(agents, state, avail_actions, **kwargs),
                lambda: avail_actions,
            )

        return avail_actions

    def _unset_discard_for_non_chop_idxs(self, agents, state, avail_actions, **kwargs):
        """Restrict discard slots while retaining each agent’s other actions.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Intersect only the discard prefix with convention-compatible discards.
        new_avail_actions = {}
        allowed_discard = self.get_convention_action_idxs(state, **kwargs)[
            :HAND_SIZE
        ].astype(jnp.bool_)
        for agent in agents:
            # Keep non-discard actions as-is; restrict discard slots to allowed convention discards.
            _avail_actions = avail_actions[agent].astype(jnp.bool_)
            _avail_actions = _avail_actions.at[:HAND_SIZE].set(
                jnp.logical_and(_avail_actions[:HAND_SIZE], allowed_discard)
            )
            new_avail_actions[agent] = _avail_actions.astype(jnp.float32)
        return new_avail_actions

    def _set_chop_action_only_if_conv_applies(
        self, agents, state, avail_actions, **kwargs
    ):
        """Restrict each agent to convention-compatible discard actions.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Start from an empty action mask and fill its allowed discard slots.
        new_avail_actions = {}
        allowed_discard = self.get_convention_action_idxs(state, **kwargs)[
            :HAND_SIZE
        ].astype(jnp.float32)
        for agent in agents:
            _avail_actions = jnp.zeros_like(avail_actions[agent], dtype=jnp.float32)
            _avail_actions = _avail_actions.at[:HAND_SIZE].set(allowed_discard)
            new_avail_actions[agent] = _avail_actions
        return new_avail_actions

    def _set_chop_actions(self, agents, state, avail_actions, **kwargs):
        """Evaluate legacy discard-mask additions and preserve the established return.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The original available-action mapping, as required by the existing
            implementation.
        """

        # Build the legacy candidate masks, then retain the existing returned input mapping.
        chop_action_idxs = self.get_convention_action_idxs(state, **kwargs)[
            :HAND_SIZE
        ].astype(jnp.float32)
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = (
                avail_actions[agent]
                .at[:HAND_SIZE]
                .set(
                    jnp.logical_or(
                        avail_actions[agent][:HAND_SIZE].astype(jnp.bool_),
                        chop_action_idxs[:HAND_SIZE],
                    )
                )
                .astype(jnp.float32)
            )
        return avail_actions


# ------------------------------------------------------------------------------------------------ # OLD CODE
# from conventions.base import BaseConventionVerifier
# import jax
# import jaxmarl
# import jax.numpy as jnp
# from typing import List

# # action_encoding = {0: 'D0',
# #  1: 'D1',
# #  2: 'D2',
# #  3: 'D3',
# #  4: 'D4',
# #  5: 'P0',
# #  6: 'P1',
# #  7: 'P2',
# #  8: 'P3',
# #  9: 'P4',
# #  10: 'HR to P1 relative',
# #  11: 'HY to P1 relative',
# #  12: 'HG to P1 relative',
# #  13: 'HW to P1 relative',
# #  14: 'HB to P1 relative',
# #  15: 'H1 to P1 relative',
# #  16: 'H2 to P1 relative',
# #  17: 'H3 to P1 relative',
# #  18: 'H4 to P1 relative',
# #  19: 'H5 to P1 relative',
# #  20: 'N'}

# N_ACTIONS = 21
# HAND_SIZE = 5

# class ChopConventionVerifier(BaseConventionVerifier):
#     def __init__(self):
#         super().__init__()

#     def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
#         cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
#         colors_hint_received = state.colors_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
#         ranks_hint_received = state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
#         hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
#         has_unhinted = jnp.any(jnp.logical_not(hint_received))
#         return has_unhinted

#     def get_conv_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
#         return jnp.zeros(N_ACTIONS, dtype=jnp.bool_) # NOTE: Not applicable here since we have two separate actions

#     def get_discard_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:

#         conv_action_idxs_discard = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
#         conv_action_idxs_discard = conv_action_idxs_discard.at[jnp.arange(HAND_SIZE)].set(True)

#         return conv_action_idxs_discard

#     def get_chop_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
#         cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]

#         colors_hint_received = state.colors_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
#         ranks_hint_received = state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
#         hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)

#         unhinted = jnp.logical_not(hint_received)
#         # jax.debug.print("unhinted={}", unhinted)
#         # jax.debug.print("colors_hint_received={}", colors_hint_received)
#         # jax.debug.print("ranks_hint_received={}", ranks_hint_received)
#         has_unhinted = jnp.any(unhinted)
#         # Want the oldest unhinted slot
#         # - `argmax(unhinted)` returns the first True (what we want)
#         chop_idx = jnp.argmax(unhinted)
#         # jax.debug.print("chop_idx={}", chop_idx)

#         conv_action_idxs_chop = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
#         conv_action_idxs_chop = conv_action_idxs_chop.at[chop_idx].set(True)

#         return jax.lax.cond( # Return zeros if no unhinted card, then chop has no meaning
#             has_unhinted,
#             lambda _: conv_action_idxs_chop,
#             lambda _: jnp.zeros(N_ACTIONS, dtype=jnp.bool_),
#             operand=None,
#         ), chop_idx

#     def convention_action_taken(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
#         # `UnionConventionVerifier.verify()` expects scalar booleans per verifier.
#         # `actions` is shape (num_agents,), so index the acting player's action first.
#         cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
#         a = actions[cur_player_idx]

#         convention_actions_discard_mask = self.get_discard_action_idxs(state, **kwargs)
#         return convention_actions_discard_mask[a]

#     def verify(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
#         convention_applies = self.check_convention_applies(state, **kwargs)

#         # `UnionConventionVerifier.verify()` expects scalar booleans per verifier.
#         # `actions` is shape (num_agents,), so index the acting player's action first.
#         cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
#         a = actions[cur_player_idx]

#         convention_actions_discard_mask = self.get_discard_action_idxs(state, **kwargs)
#         convention_actions_discard_taken = convention_actions_discard_mask[a] # scalar: did acting player discard?

#         # convention played if discard action taken and chop action taken
#         convention_actions_chop_mask, _ = self.get_chop_action_idxs(state, **kwargs)
#         convention_actions_chop_taken = convention_actions_chop_mask[a] # scalar: did acting player discard chop slot?
#         convention_played = jnp.logical_and(convention_actions_discard_taken, convention_actions_chop_taken).astype(jnp.bool_)  # scalar

#         # convention broken if discard action taken but chop action not taken
#         convention_broken = jnp.logical_and(convention_actions_discard_taken, jnp.logical_not(convention_actions_chop_taken)).astype(jnp.bool_)  # scalar

#         # convention action taken if discard action taken
#         convention_action_taken = convention_actions_discard_taken

#         return convention_applies, convention_played, convention_broken, convention_action_taken, {}

#     def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
#         def _unset_discard_for_non_chop_idxs(avail_actions):
#             chop_action_idxs, _ = self.get_chop_action_idxs(state, **kwargs)
#             discard_action_idxs = self.get_discard_action_idxs(state, **kwargs)
#             conv_action_idxs = discard_action_idxs.copy()
#             conv_action_idxs = conv_action_idxs.at[jnp.arange(HAND_SIZE)].set(
#                 jnp.logical_and(
#                     discard_action_idxs[jnp.arange(HAND_SIZE)],
#                     jnp.logical_not(chop_action_idxs[jnp.arange(HAND_SIZE)])
#                 )
#             )

#             new_avail_actions = {}
#             for agent in agents:
#                 new_avail_actions[agent] = jnp.logical_and(avail_actions[agent], jnp.logical_not(conv_action_idxs)).astype(jnp.float32)
#             return new_avail_actions

#         def _set_chop_action_only_if_conv_applies(avail_actions):
#             chop_action_idxs, chop_idx = self.get_chop_action_idxs(state, **kwargs)

#             new_avail_actions = {}
#             for agent in agents:
#                 new_avail_actions[agent] = jnp.zeros_like(avail_actions[agent], dtype=jnp.float32) # set all actions to False
#                 new_avail_actions[agent] = jnp.logical_or(new_avail_actions[agent], chop_action_idxs).astype(jnp.float32)
#             return new_avail_actions

#         convention_applies = self.check_convention_applies(state, **kwargs)
#         if "IF" in mask_type:
#             avail_actions = _unset_discard_for_non_chop_idxs(avail_actions) # NOTE: restrict discard of non-chop cards, period.
#         if "FI" in mask_type:
#             avail_actions = jax.lax.cond(convention_applies, lambda: _set_chop_action_only_if_conv_applies(avail_actions), lambda: avail_actions) # NOTE: set chop discard only if convention applies.

#         return avail_actions
