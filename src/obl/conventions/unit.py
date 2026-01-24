"""
conventions/unit.py

UnitConventionVerifier implements a single *atom type* ("unit"):

Atom format
----------
["C"|"R", hint_slot, "P"|"D", action_slot]

This file contains NO union logic.

Union behavior is handled by ConventionLibraryVerifier (library.py) which:
- takes a list of atoms per convention_index
- dispatches each atom via registry
- ORs applicability and action masks across atoms
"""

from __future__ import annotations

from typing import Any, Sequence, Tuple

import jax
import jax.numpy as jnp
import jaxmarl

from constants import COLOUR_TO_INDEX, INDEX_TO_COLOUR, HINT_TYPE_MAP, ACTION_TYPE_MAP
from conventions.base import BaseConventionVerifier, N_ACTIONS
from conventions.registry import register_convention

# Cards per rank in standard Hanabi (rank 0..4).
NUM_CARDS_OF_RANK = jnp.array([3, 2, 2, 2, 1], dtype=jnp.int32)


def encode_convention(convention: Sequence[Any]) -> jnp.ndarray:
    """Encodes ["C"/"R", slot, "P"/"D", action_slot] into int32 shape (4,)."""
    hint_type = HINT_TYPE_MAP[convention[0]]
    hint_slot = COLOUR_TO_INDEX[convention[1]] if hint_type == 0 else int(convention[1])
    action_type = ACTION_TYPE_MAP[convention[2]]
    action_slot = int(convention[3])

    enc = jnp.zeros((4,), dtype=jnp.int32)
    enc = enc.at[0].set(hint_type)
    enc = enc.at[1].set(hint_slot)
    enc = enc.at[2].set(action_type)
    enc = enc.at[3].set(action_slot)
    return enc


def decode_convention(encoding: jnp.ndarray) -> Tuple[str, Any, str, int]:
    """Decodes int32 (4,) back to ("C"/"R", slot, "P"/"D", action_slot)."""
    ht = int(encoding[0])
    hint_type = "C" if ht == 0 else "R"
    hint_slot_idx = int(encoding[1])
    hint_slot = INDEX_TO_COLOUR[hint_slot_idx] if ht == 0 else hint_slot_idx
    action_type = "P" if int(encoding[2]) == 0 else "D"
    action_slot = int(encoding[3])
    return (hint_type, hint_slot, action_type, action_slot)


@register_convention("unit")
class UnitConventionVerifier(BaseConventionVerifier):
    """
    Implements the "unit" atom type and also supports selecting among multiple unit atoms
    via convention_index (useful outside the library verifier if you ever need it).

    Registration
    ------------
    The @register_convention("unit") decorator allows ConventionLibraryVerifier to route
    any unit atom to this implementation without hard-coding it anywhere else.

    For the library verifier we expose three class-level hooks:
      - PARAM_SIZE
      - encode_params(atom_spec) -> (PARAM_SIZE,) int32
      - atom_applies(state, params) -> bool
      - atom_action_mask(state, params) -> (N_ACTIONS,) bool
    """

    PARAM_SIZE: int = 4

    def __init__(self, conventions: Sequence[Sequence[Any]]):
        self.conventions = jnp.stack([encode_convention(c) for c in conventions]).astype(jnp.int32)
        self.num_conventions = int(self.conventions.shape[0])

    # --------------------------
    # Registry / atom hooks
    # --------------------------

    @classmethod
    def encode_params(cls, atom_spec: Any) -> jnp.ndarray:
        """
        Encodes a single unit atom spec into int params.

        atom_spec should be like ["C","R","P",4]. (Same format as encode_convention input.)
        """
        return encode_convention(atom_spec).astype(jnp.int32)

    @classmethod
    def atom_action_mask(
        cls,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        params: jnp.ndarray,  # shape (4,)
    ) -> jnp.ndarray:
        """Action mask for a single unit atom (params shape (4,))."""
        # Convention action is a hint determined by (hint_type, hint_slot):
        # - hint colour c -> 10 + c
        # - hint rank   r -> 15 + r
        hint_type = params[0]
        hint_slot = params[1]

        conv_action_idx = jax.lax.cond(
            hint_type == 0,
            lambda: jnp.int32(10) + hint_slot,
            lambda: jnp.int32(15) + hint_slot,
        )

        mask = jnp.zeros((N_ACTIONS,), dtype=jnp.bool_)
        mask = mask.at[conv_action_idx].set(True)
        return mask

    @classmethod
    def atom_applies(
        cls,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        params: jnp.ndarray,  # shape (4,)
    ) -> jnp.bool_:
        """Applicability for a single unit atom (params shape (4,))."""
        hint_type = params[0]
        hint_slot = params[1]
        action_type = params[2]
        action_slot = params[3]

        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        coplayer = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer].get()

        def hint_applies_check() -> jnp.bool_:
            def is_hintable_color(color: jnp.ndarray) -> jnp.bool_:
                return jnp.sum(player_hand.at[:, color, :].get()) > 0

            def is_hintable_rank(rank: jnp.ndarray) -> jnp.bool_:
                return jnp.sum(player_hand.at[:, :, rank].get()) > 0

            hintable = jax.lax.cond(
                hint_type == 0,
                lambda: is_hintable_color(hint_slot),
                lambda: is_hintable_rank(hint_slot),
            )
            hint_tokens_available = jnp.sum(state.info_tokens) > 0
            return jnp.logical_and(hintable, hint_tokens_available)

        hint_applies = hint_applies_check()

        def play_applies() -> jnp.bool_:
            card = player_hand.at[action_slot].get()
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()
            return rank == jnp.sum(color_fireworks)

        def discard_applies() -> jnp.bool_:
            card = player_hand.at[action_slot].get()
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            color_fireworks = state.fireworks.at[color].get()

            is_already_played = rank < jnp.sum(color_fireworks)

            def get_discard_sums(r: jnp.ndarray) -> jnp.ndarray:
                return jnp.sum(state.discard_pile.at[:, color, r].get())

            discard_sums = jax.vmap(get_discard_sums)(jnp.arange(5))
            ranks_discarded = jnp.equal(discard_sums, NUM_CARDS_OF_RANK)
            rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0

            is_card_discardable = jnp.logical_or(rank_unplayable, is_already_played)
            return is_card_discardable

        return jax.lax.cond(
            action_type == 0,
            lambda: jnp.logical_and(hint_applies, play_applies()),
            lambda: jnp.logical_and(hint_applies, discard_applies()),
        )

    # --------------------------
    # BaseConventionVerifier API
    # --------------------------

    def _get_conv(self, convention_index: jnp.ndarray) -> jnp.ndarray:
        """Selects encoded (4,) convention parameters."""
        return self.conventions[convention_index]

    def get_conv_action_idxs(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        *,
        convention_index: jnp.ndarray,
        **kwargs: Any,
    ) -> jnp.ndarray:
        params = self._get_conv(convention_index)
        return self.atom_action_mask(state, params)

    def check_convention_applies(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        *,
        convention_index: jnp.ndarray,
        **kwargs: Any,
    ) -> jnp.bool_:
        params = self._get_conv(convention_index)
        return self.atom_applies(state, params)


# import jax
# import jaxmarl
# import jax.numpy as jnp
# from typing import Tuple, Any, Sequence
#
# from conventions.base import BaseConventionVerifier
# from constants import (
#     COLOUR_TO_INDEX,
#     INDEX_TO_COLOUR,
#     HINT_TYPE_MAP,
#     ACTION_TYPE_MAP,
# )
#
# # cards per rank
# NUM_CARDS_OF_RANK=jnp.array([3, 2, 2, 2, 1])
# N_ACTIONS = 21
#
#
# def encode_convention(convention: Sequence[Any]) -> jnp.ndarray:
#     hint_type = HINT_TYPE_MAP[convention[0]]
#     hint_slot = COLOUR_TO_INDEX[convention[1]] if hint_type == 0 else convention[1]
#     action_type = ACTION_TYPE_MAP[convention[2]]
#     action_slot = convention[3]
#
#     encoding = jnp.zeros(4, dtype=jnp.int32)
#     encoding = encoding.at[0].set(hint_type)
#     encoding = encoding.at[1].set(hint_slot)
#     encoding = encoding.at[2].set(action_type)
#     encoding = encoding.at[3].set(action_slot)
#     return encoding
#
#
# def decode_convention(encoding: jnp.ndarray) -> Tuple[str, Any, str, int]:
#     ht = int(encoding[0])
#     hint_type = "C" if ht == 0 else "R"
#     hint_slot_idx = int(encoding[1])
#     hint_slot = INDEX_TO_COLOUR[hint_slot_idx] if ht == 0 else hint_slot_idx
#     action_type = "P" if int(encoding[2]) == 0 else "D"
#     action_slot = int(encoding[3])
#     return [hint_type, hint_slot, action_type, action_slot]
#
#
# class UnitConventionVerifier(BaseConventionVerifier):
#     def __init__(self, conventions: Sequence[Sequence[Any]]):
#         # (N, 4) int32 encodings
#         self.conventions = jnp.stack([encode_convention(c) for c in conventions]).astype(jnp.int32)
#
#     def _get_conv(self, convention_index: jnp.ndarray) -> jnp.ndarray:
#         # convention_index is scalar int32
#         return self.conventions[convention_index]
#
#     def get_conv_action_idxs(
#         self,
#         state: jaxmarl.environments.hanabi.hanabi_game.State,
#         *,
#         convention_index: jnp.ndarray,
#         **kwargs,
#     ) -> jnp.ndarray:
#         conv = self._get_conv(convention_index)
#
#         conv_action_idx = jax.lax.cond(
#             conv[0] == 0,  # color
#             lambda: 10 + conv[1],
#             lambda: 15 + conv[1],
#         )
#
#         conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
#         conv_action_idxs = conv_action_idxs.at[conv_action_idx].set(True)
#         return conv_action_idxs
#
#     def check_convention_applies(
#         self,
#         state: jaxmarl.environments.hanabi.hanabi_game.State,
#         *,
#         convention_index: jnp.ndarray,
#         **kwargs,
#     ) -> jnp.bool_:
#         conv = self._get_conv(convention_index)
#         hint_type = conv[0]
#         hint_slot = conv[1]
#         action_type = conv[2]
#         action_slot = conv[3]
#
#         cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
#         coplayer = (cur_player_idx + 1) % 2
#         player_hand = state.player_hands.at[coplayer].get()
#
#         def hint_applies_check() -> jnp.bool_:
#             def is_hintable_color(color) -> jnp.bool_:
#                 return jnp.sum(player_hand.at[:, color, :].get()) > 0
#
#             def is_hintable_rank(rank) -> jnp.bool_:
#                 return jnp.sum(player_hand.at[:, :, rank].get()) > 0
#
#             hintable = jax.lax.cond(
#                 hint_type == 0,
#                 lambda: is_hintable_color(hint_slot),
#                 lambda: is_hintable_rank(hint_slot),
#             )
#             hint_tokens_available = jnp.sum(state.info_tokens) > 0
#             return jnp.logical_and(hintable, hint_tokens_available)
#
#         hint_applies = hint_applies_check()
#
#         def play_convention_applies_check() -> jnp.bool_:
#             card = player_hand.at[action_slot].get()
#             color, rank = jnp.nonzero(card, size=1)
#             color = color[0]
#             rank = rank[0]
#             color_fireworks = state.fireworks.at[color].get()
#             return rank == jnp.sum(color_fireworks)
#
#         def discard_convention_applies_check() -> jnp.bool_:
#             card = player_hand.at[action_slot].get()
#             color, rank = jnp.nonzero(card, size=1)
#             color = color[0]
#             rank = rank[0]
#             color_fireworks = state.fireworks.at[color].get()
#
#             is_already_played = rank < jnp.sum(color_fireworks)
#
#             def get_discard_sums(r):
#                 return jnp.sum(state.discard_pile.at[:, color, r].get())
#
#             discard_sums = jax.vmap(get_discard_sums)(jnp.arange(5))
#             ranks_discarded = jnp.equal(discard_sums, NUM_CARDS_OF_RANK)
#             rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0
#
#             is_card_discardable = jnp.logical_or(rank_unplayable, is_already_played)
#             return is_card_discardable
#
#         return jax.lax.cond(
#             action_type == 0,
#             lambda: jnp.logical_and(hint_applies, play_convention_applies_check()),
#             lambda: jnp.logical_and(hint_applies, discard_convention_applies_check()),
#         )
#
