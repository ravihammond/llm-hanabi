import jax
import jaxmarl
import jax.numpy as jnp
from typing import Tuple
import chex
from functools import partial
from typing import Union
from jaxmarl.wrappers.baselines import JaxMARLWrapper
from flax import struct
from jaxmarl.environments.spaces import Box
from rl.conventions.card_checks import card_is_playable, card_type_is_discardable
from rl.conventions.base import (
    BaseConventionVerifier,
    BaseConventionRewardWrapper,
    BaseConventionEnvState,
)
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

# discard_action_range = (0, 4)
# play_action_range = (5, 9)

# cards per rank
NUM_CARDS_OF_RANK = jnp.array([3, 2, 2, 2, 1])
N_ACTIONS = 21
# NUM_COLORS = 5
# NUM_RANKS = 5
# HAND_SIZE = 5


def encode_convention(convention: Tuple[str, int, str, int]) -> int:
    """Encode one unit convention in its established four-element format.

    Args:
        convention: Ordered clue type, clue slot, response type, and response slot.

    Returns:
        Four-element numeric unit-convention encoding.
    """

    # Validate clue and response kinds before storing their slot values.
    encoding = jnp.zeros(4, dtype=jnp.int32)
    if convention[0] == "C":
        encoding = encoding.at[0].set(0)
    elif convention[0] == "R":
        encoding = encoding.at[0].set(1)
    else:
        raise ValueError(f"Invalid hint type: {convention[0]}")

    encoding = encoding.at[1].set(convention[1])

    if convention[2] == "P":
        encoding = encoding.at[2].set(0)
    elif convention[2] == "D":
        encoding = encoding.at[2].set(1)
    else:
        raise ValueError(f"Invalid action type: {convention[2]}")

    encoding = encoding.at[3].set(convention[3])

    return encoding


def decode_convention(encoding: jnp.ndarray) -> Tuple[str, int, str, int]:
    """Decode the existing numeric unit-convention representation.

    Args:
        encoding: Four-element numeric representation of a unit convention.

    Returns:
        Decoded hint type, hint slot, action type, and action slot.
    """

    # Read the clue fields before reconstructing the response fields.
    hint_type = "C" if encoding[0] == 0 else "R"
    hint_slot = encoding[1].item()
    action_type = "P" if encoding[2] == 0 else "D"
    action_slot = encoding[3].item()
    return [hint_type, hint_slot, action_type, action_slot]


def _hint_applies(state, player_hand, hint_type, hint_slot):
    """Check whether the unit clue touches a card and has a token available.

    Args:
        state: Pre-action Hanabi state.
        player_hand: Physical cards in the receiver hand.
        hint_type: Numeric clue kind: zero for color, one for rank.
        hint_slot: Zero-based clue color or rank.

    Returns:
        Whether the unit clue touches a card and has a token available.
    """

    # Choose the configured color or rank check before requiring a clue token.
    def is_hintable_color(color) -> bool:
        """Check whether the receiver holds the candidate color.

        Args:
            color: Zero-based clue color.

        Returns:
            Whether the receiver holds the requested colour.
        """

        # Sum cards of the selected color before deciding whether the clue touches anything.
        color_hintable = jnp.sum(player_hand.at[:, color, :].get()) > 0
        return color_hintable

    def is_hintable_rank(rank) -> bool:
        """Check whether the receiver holds the candidate rank.

        Args:
            rank: Zero-based clue rank.

        Returns:
            Whether the receiver holds the requested rank.
        """

        # Sum cards of the selected rank before deciding whether the clue touches anything.
        rank_hintable = jnp.sum(player_hand.at[:, :, rank].get()) > 0
        return rank_hintable

    def hint_tokens_available_check() -> bool:
        """Return whether a clue token can be spent.

        Returns:
            Whether a clue token can be spent.
        """

        # Count the current tokens before deciding whether a clue is available.
        hint_tokens_available = jnp.sum(state.info_tokens) > 0
        return hint_tokens_available

    hintable = jax.lax.cond(
        hint_type == 0,  # color
        lambda: is_hintable_color(hint_slot),
        lambda: is_hintable_rank(hint_slot),
    )
    return jnp.logical_and(hintable, hint_tokens_available_check())


class UnitConventionVerifier(BaseConventionVerifier):  # NOTE: for 2P Hanabi only

    def __init__(self, convention: Tuple[str, int, str, int]):
        """Retain the encoded clue and response for this unit convention.

        Args:
            convention: Ordered clue type, clue slot, response type, and response slot.
        """

        # Encode the public convention description once during construction.
        self.convention = encode_convention(convention)

    def get_conv_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State
    ) -> jnp.ndarray:
        """Return the clue action specified by this unit convention.

        Args:
            state: Pre-action Hanabi state.

        Returns:
            The clue action specified by this unit convention.
        """

        # Choose the configured clue kind before setting its single action ID.
        conv_action_idx = jax.lax.cond(
            self.convention[0] == 0,  # color
            lambda: 10 + self.convention[1],
            lambda: 15 + self.convention[1],
        )

        conv_action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        conv_action_idxs = conv_action_idxs.at[conv_action_idx].set(True)
        return conv_action_idxs

    def check_convention_applies(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State
    ) -> bool:
        """Check clue availability and the configured response slot.

        Args:
            state: Pre-action Hanabi state.

        Returns:
            Whether the unit clue and configured response are available.
        """

        # Locate the receiver hand before combining clue availability with play or discard checks.
        hint_type = self.convention[0]
        hint_slot = self.convention[1]
        action_type = self.convention[2]
        action_slot = self.convention[3]

        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]

        coplayer = (cur_player_idx + 1) % 2
        player_hand = state.player_hands.at[coplayer].get()

        # check if hint applies
        hint_applies = _hint_applies(state, player_hand, hint_type, hint_slot)

        # check if slot is playable
        def play_convention_applies_check() -> bool:
            # check if the card at slot action_slot is playable
            """Check whether the configured response slot is playable.

            Returns:
                Whether the configured response card is playable.
            """

            # Read the physical card before applying the shared playability check.
            card = player_hand.at[action_slot].get()
            return card_is_playable(state, card)

        # check if discard convention applies
        def discard_convention_applies_check() -> bool:
            # check if card at slot action_slot is discardable
            """Check whether the configured response slot is discardable.

            Returns:
                Whether the configured response card is discardable.
            """

            # Decode the physical card before checking played or blocked ranks.
            card = player_hand.at[action_slot].get()
            color, rank = jnp.nonzero(card, size=1)
            color = color[0]
            rank = rank[0]
            return card_type_is_discardable(state, color, rank, 5)

        convention_applies = jax.lax.cond(
            action_type == 0,  # play
            lambda: jnp.logical_and(hint_applies, play_convention_applies_check()),
            lambda: jnp.logical_and(hint_applies, discard_convention_applies_check()),
        )

        return convention_applies

    # def check_own_hand_sampled_correctly(self, state: jaxmarl.environments.hanabi.hanabi_game.State) -> bool:

    #     action_type = self.convention[2]
    #     action_slot = self.convention[3]

    #     cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
    #     player_hand = state.player_hands.at[cur_player_idx].get()

    #     def play_convention_applies_check() -> bool:
    #         # check if the card at slot action_slot is playable
    #         card = player_hand.at[action_slot].get()
    #         color, rank = jnp.nonzero(card, size=1)
    #         color = color[0]
    #         rank = rank[0]
    #         color_fireworks = state.fireworks.at[color].get()
    #         is_playable = rank == jnp.sum(color_fireworks)

    #         return is_playable

    #     # check if discard convention applies
    #     def discard_convention_applies_check() -> bool:
    #         # check if card at slot action_slot is discardable
    #         card = player_hand.at[action_slot].get()
    #         color, rank = jnp.nonzero(card, size=1)
    #         color = color[0]
    #         rank = rank[0]
    #         color_fireworks = state.fireworks.at[color].get()

    #         # card has already been played
    #         is_already_played = rank < jnp.sum(color_fireworks)

    #         # there is a card of lesser rank for which all cards have been discarded
    #         def is_card_unplayable(color, rank) -> bool:
    #             def get_discard_sums(color, rank) -> int:
    #                 discard_sums = jnp.sum(state.discard_pile.at[:, color, rank].get())
    #                 return discard_sums

    #             # get sums for all ranks
    #             discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(color, jnp.arange(5)) # for all ranks (0-4)

    #             # check if cards of ranks have been discarded
    #             ranks_discarded = jnp.equal(discard_sums, NUM_CARDS_OF_RANK)

    #             rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0   # rank-1? both work imo
    #             return rank_unplayable

    #         is_card_discardable = jnp.logical_or(is_card_unplayable(color, rank), is_already_played)
    #         return is_card_discardable

    #     sampled_correctly = jax.lax.cond(
    #         action_type == 0, # play
    #         lambda: play_convention_applies_check(),
    #         lambda: discard_convention_applies_check(),
    #     )

    #     return sampled_correctly


# class UnitConventionRewardWrapper(BaseConventionRewardWrapper):
#     def __init__(self, env: jaxmarl.environments.hanabi.hanabi.HanabiEnv, r_mix: Tuple[float, float, float] = [0.0, 0.0, 0.0], verifiers: List[BaseConventionVerifier] = None, **kwargs):
#         super().__init__(env, r_mix, verifiers, **kwargs)
#         self.convention = encode_convention(kwargs["convention"])

#     def step(self, key: chex.PRNGKey, state: BaseConventionEnvState, action: jnp.ndarray, **kwargs) -> Tuple[chex.Array, BaseConventionEnvState, float, bool, dict]:
#         kwargs = dict(kwargs)
#         kwargs["convention"] = self.convention
#         return super().step(key, state, action, **kwargs)


# if __name__ == "__main__":
#     import sys
#     sys.path.append("..")
#     ENV_NAME = "hanabi"
#     ENV_KWARGS = {'num_agents': 2}
#     env = jaxmarl.make(ENV_NAME, **ENV_KWARGS)
#     convention = ("R", 4, "D", 4)
#     convention = encode_convention(convention)
#     verifier = UnitConventionVerifier
#     env = UnitConventionRewardWrapper(env=env, verifiers=[verifier], r_mix=[0.0, 0.0, 0.0], convention=convention)
#     obs, state = env.reset(jax.random.key(0))

#     # fake transition
#     actions = {
#         'agent_0': 20,
#         'agent_1': 20,
#     }
#     obs, state, reward, done, info = env.step(jax.random.key(0), state, actions)
#     print(obs)
#     print(reward)
#     print(done)
#     print(info)
