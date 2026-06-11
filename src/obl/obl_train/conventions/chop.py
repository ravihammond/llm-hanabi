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
NUM_CARDS_OF_RANK=jnp.array([3, 2, 2, 2, 1])
NUM_COLORS = 5
NUM_RANKS = 5

class ChopConventionVerifier(BaseConventionVerifier):
    def __init__(self):
        super().__init__()

    def check_convention_applies(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
        # check if chop exists
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        
        colors_hint_received = state.colors_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        ranks_hint_received = state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_) # (HAND_SIZE, )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        chop_exists = jnp.any(jnp.logical_not(hint_received))
        chop_idx = jnp.argmax(jnp.logical_not(hint_received))
        cur_player_card_knowledge = state.card_knowledge.at[cur_player_idx].get() # (HAND_SIZE, NUM_COLORS, NUM_RANKS)

        def discardable_cards_in_hand() -> bool:
            
            # check if there is a discardable card
            def is_card_discardable(color, rank) -> bool:
                color_fireworks = state.fireworks.at[color].get()

                # card has already been played
                is_already_played = rank < jnp.sum(color_fireworks)

                # there is a card of lesser rank for which all cards have been discarded
                def is_card_unplayable(color, rank) -> bool:
                    def get_discard_sums(color, rank) -> int:
                        discard_sums = jnp.sum(state.discard_pile.at[:, color, rank].get())
                        return discard_sums

                    # get sums for all ranks
                    discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, jnp.arange(5)) # for all ranks (0-4)
                    
                    # check if cards of ranks have been discarded
                    ranks_discarded = jnp.equal(discard_sums, NUM_CARDS_OF_RANK)
                    
                    rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0   # rank-1? both work imo
                    return rank_unplayable

                is_card_discardable = jnp.logical_or(is_card_unplayable(color, rank), is_already_played)
                return is_card_discardable

            # check if every possible card is discardable
            cc, rr = jnp.meshgrid(jnp.arange(NUM_COLORS), jnp.arange(NUM_RANKS), indexing='ij') # shape (NUM_COLORS, NUM_RANKS)
            discardable_cardtype_mask = (
                jax.vmap(is_card_discardable, in_axes=[0, 0])(cc.reshape(-1), rr.reshape(-1))
                .reshape(1, NUM_COLORS, NUM_RANKS)
                .repeat(HAND_SIZE, axis=0)
            ).reshape(HAND_SIZE, NUM_COLORS*NUM_RANKS)  # shape (HAND_SIZE, NUM_COLORS*NUM_RANKS)

            def is_card_known_to_be_discardable(card_knowledge, discard_knowledge_mask) -> bool:
                # Check that all *possible* card-types under `card_knowledge` are discardable.
                # Formally: (possible -> discardable) for every (color, rank).
                possible = card_knowledge.reshape(-1).astype(jnp.bool_)
                discardable = discard_knowledge_mask.astype(jnp.bool_)
                return jnp.all(jnp.logical_or(jnp.logical_not(possible), discardable))

            return jax.vmap(is_card_known_to_be_discardable, in_axes=[0, 0])(cur_player_card_knowledge, discardable_cardtype_mask)
        
        _discardable_cards_in_hand = discardable_cards_in_hand()
        # jax.debug.print("discardable_cards_in_hand={}", _discardable_cards_in_hand)
        # jax.debug.print("hint_received={}", hint_received)
        # jax.debug.print("chop_exists={}", chop_exists)
        # jax.debug.print("chop_idx={}", chop_idx)
        return jnp.logical_or(chop_exists, jnp.any(_discardable_cards_in_hand)).astype(jnp.bool_)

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
        has_unhinted = jnp.any(unhinted)
        chop_idx = jnp.argmax(unhinted)

        conv_action_idxs_chop = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs_chop = conv_action_idxs_chop.at[chop_idx].set(True)

        return jax.lax.cond( # Return zeros if no unhinted card, then chop has no meaning
            has_unhinted,
            lambda _: conv_action_idxs_chop,
            lambda _: jnp.zeros(N_ACTIONS, dtype=jnp.bool_),
            operand=None,
        ), chop_idx

    def get_discardable_cards_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        cur_player_card_knowledge = state.card_knowledge.at[cur_player_idx].get()  # (HAND_SIZE, NUM_COLORS, NUM_RANKS)

        def is_card_discardable(color, rank) -> bool:
            color_fireworks = state.fireworks.at[color].get()
            is_already_played = rank < jnp.sum(color_fireworks)

            def is_card_unplayable(color, rank) -> bool:
                def get_discard_sums(color, rank) -> int:
                    discard_sums = jnp.sum(state.discard_pile.at[:, color, rank].get())
                    return discard_sums

                discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, jnp.arange(NUM_RANKS))
                ranks_discarded = jnp.equal(discard_sums, NUM_CARDS_OF_RANK)
                return jnp.cumsum(ranks_discarded).at[rank].get() > 0

            return jnp.logical_or(is_card_unplayable(color, rank), is_already_played)

        # For each (slot, color, rank): whether this card type is discardable.
        cc, rr = jnp.meshgrid(jnp.arange(NUM_COLORS), jnp.arange(NUM_RANKS), indexing='ij')
        discardable_cardtype_mask = (
            jax.vmap(is_card_discardable, in_axes=[0, 0])(cc.reshape(-1), rr.reshape(-1))
            .reshape(1, NUM_COLORS, NUM_RANKS)
            .repeat(HAND_SIZE, axis=0)
        ).reshape(HAND_SIZE, NUM_COLORS*NUM_RANKS)  # (HAND_SIZE, NUM_COLORS*NUM_RANKS)

        def is_card_known_to_be_discardable(card_knowledge, discard_knowledge_mask) -> bool:
            # Check that all possible card-types under card_knowledge are discardable.
            possible = card_knowledge.reshape(-1).astype(jnp.bool_)
            discardable = discard_knowledge_mask.astype(jnp.bool_)
            return jnp.all(jnp.logical_or(jnp.logical_not(possible), discardable))

        discardable_slots = jax.vmap(is_card_known_to_be_discardable, in_axes=[0, 0])(
            cur_player_card_knowledge,
            discardable_cardtype_mask,
        )  # (HAND_SIZE,)

        discardable_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        discardable_action_idxs = discardable_action_idxs.at[jnp.arange(HAND_SIZE)].set(discardable_slots)
        return discardable_action_idxs

    def get_convention_action_idxs(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> jnp.ndarray:
        conv_action_idxs_discardable_cards = self.get_discardable_cards_action_idxs(state, **kwargs)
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

        legal_action_mask = kwargs.get(
            "legal_action_mask",
            jnp.ones(N_ACTIONS, dtype=jnp.bool_),
        ).astype(jnp.bool_)
        action_domain = self.get_discard_action_idxs(state, **kwargs)
        legal_discards = jnp.logical_and(action_domain, legal_action_mask)
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        colors_hint_received = (
            state.colors_revealed.at[cur_player_idx]
            .get()
            .sum(axis=-1)
            .astype(jnp.bool_)
        )
        ranks_hint_received = (
            state.ranks_revealed.at[cur_player_idx]
            .get()
            .sum(axis=-1)
            .astype(jnp.bool_)
        )
        hint_received = jnp.logical_or(colors_hint_received, ranks_hint_received)
        clued_actions = jnp.zeros(N_ACTIONS, dtype=jnp.bool_).at[
            jnp.arange(HAND_SIZE)
        ].set(hint_received)
        known_trash_actions = jnp.logical_and(
            legal_discards,
            jnp.logical_and(
                clued_actions,
                self.get_discardable_cards_action_idxs(state, **kwargs),
            ),
        )
        known_trash_available = jnp.any(known_trash_actions)

        chop_actions, chop_index = self.get_chop_action_idxs(state, **kwargs)
        chop_actions = jnp.logical_and(legal_discards, chop_actions)
        chop_available = jnp.logical_and(
            self.check_convention_applies(state, **kwargs),
            jnp.any(chop_actions),
        )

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
        
        discard_action_idxs = self.get_discard_action_idxs(state, **kwargs)
        discard_action_taken = discard_action_idxs[a] # scalar: did acting player discard?

        # convention played if discard action taken and convention action taken
        chop_or_known_discard_action_idxs = self.get_convention_action_idxs(state, **kwargs)
        chop_or_known_discard_action_selected = chop_or_known_discard_action_idxs[a]
        convention_played = jnp.logical_and(discard_action_taken, chop_or_known_discard_action_selected).astype(jnp.bool_)  # scalar

        # convention broken if discard action taken but convention action not taken
        convention_broken = jnp.logical_and(discard_action_taken, jnp.logical_not(chop_or_known_discard_action_selected)).astype(jnp.bool_)  # scalar

        # convention action taken if discard action taken 
        convention_action_taken = discard_action_taken

        return convention_applies, convention_played, convention_broken, convention_action_taken, {}

    def get_available_actions(self, agents: List[str], state: jaxmarl.environments.hanabi.hanabi_game.State, avail_actions: dict, mask_type: str, **kwargs) -> dict:
        def _unset_discard_for_non_chop_idxs(avail_actions):
            new_avail_actions = {}
            allowed_discard = self.get_convention_action_idxs(state, **kwargs)[:HAND_SIZE].astype(jnp.bool_)
            for agent in agents:
                # Keep non-discard actions as-is; restrict discard slots to allowed convention discards.
                _avail_actions = avail_actions[agent].astype(jnp.bool_)
                _avail_actions = _avail_actions.at[:HAND_SIZE].set(
                    jnp.logical_and(_avail_actions[:HAND_SIZE], allowed_discard)
                )
                new_avail_actions[agent] = _avail_actions.astype(jnp.float32)
            return new_avail_actions
        
        def _set_chop_action_only_if_conv_applies(avail_actions):
            new_avail_actions = {}
            allowed_discard = self.get_convention_action_idxs(state, **kwargs)[:HAND_SIZE].astype(jnp.float32)
            for agent in agents:
                _avail_actions = jnp.zeros_like(avail_actions[agent], dtype=jnp.float32)
                _avail_actions = _avail_actions.at[:HAND_SIZE].set(allowed_discard)
                new_avail_actions[agent] = _avail_actions
            return new_avail_actions

        def _set_chop_actions(avail_actions):
            chop_action_idxs = self.get_convention_action_idxs(state, **kwargs)[:HAND_SIZE].astype(jnp.float32)
            new_avail_actions = {}
            for agent in agents:
                new_avail_actions[agent] = avail_actions[agent].at[:HAND_SIZE].set(jnp.logical_or(avail_actions[agent][:HAND_SIZE].astype(jnp.bool_), chop_action_idxs[:HAND_SIZE])).astype(jnp.float32)
            return avail_actions

        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            # avail_actions = _set_chop_actions(avail_actions)
            avail_actions = _unset_discard_for_non_chop_idxs(avail_actions) # NOTE: restrict discard of non-chop cards. If all cards are hinted, then no discard is allowed.
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_chop_action_only_if_conv_applies(avail_actions), lambda: avail_actions) # NOTE: set chop discard only if convention applies.
        if mask_type == "IN":
            avail_actions = jax.lax.cond(convention_applies, lambda: _set_chop_actions(avail_actions), lambda: avail_actions)
        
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
