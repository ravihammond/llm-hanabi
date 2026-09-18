"""Physical-card checks shared by ordinary convention verifiers."""

import jax
import jax.numpy as jnp

NUM_CARDS_OF_RANK = jnp.array([3, 2, 2, 2, 1])


def card_is_playable(state, card):
    """Check whether a physical card is the next rank of its color.

    Args:
        state: Pre-action Hanabi state.
        card: One-hot physical card indexed by color and rank.

    Returns:
        Whether the physical card is the next playable rank of its colour.
    """

    # Decode the card before comparing its rank with completed fireworks.
    color, rank = jnp.nonzero(card, size=1)
    color = color[0]
    rank = rank[0]
    color_fireworks = state.fireworks.at[color].get()
    is_playable = rank == jnp.sum(color_fireworks)
    return is_playable


def card_is_already_played(state, card):
    """Check whether a physical card’s rank is already on the fireworks.

    Args:
        state: Pre-action Hanabi state.
        card: One-hot physical card indexed by color and rank.

    Returns:
        Whether the card rank is already on the fireworks.
    """

    # Decode the card before checking whether its color has advanced past it.
    color, rank = jnp.nonzero(card, size=1)
    color = color[0]
    rank = rank[0]
    color_fireworks = state.fireworks.at[color].get()
    return jnp.sum(color_fireworks) > rank


def card_is_critical(state, card):
    """Check whether only one undiscarded copy of the card remains.

    Args:
        state: Pre-action Hanabi state.
        card: One-hot physical card indexed by color and rank.

    Returns:
        Whether exactly one undiscarded copy remains.
    """

    # Subtract discarded copies from the rank’s original multiplicity.
    color, rank = jnp.nonzero(card, size=1)
    color = color[0]
    rank = rank[0]
    n_discarded = jnp.sum(state.discard_pile.at[:, color, rank].get())
    n_remaining = NUM_CARDS_OF_RANK.at[rank].get() - n_discarded
    return n_remaining == 1


def card_is_only_visible_copy(state, player_hand, cur_player_idx, chop_index, card):
    """Check visible duplicates with the existing double-chop exception.

    Args:
        state: Pre-action Hanabi state.
        player_hand: Physical cards in the receiver hand.
        cur_player_idx: Index of the acting clue giver.
        chop_index: Index of the receiver’s first unclued slot.
        card: One-hot physical card indexed by color and rank.

    Returns:
        Whether the card has no disqualifying visible duplicate.
    """

    # Check the receiver’s other slots before inspecting non-chop giver copies.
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
    cur_colors_hinted = (
        state.colors_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)
    )
    cur_ranks_hinted = (
        state.ranks_revealed.at[cur_player_idx].get().sum(axis=-1).astype(jnp.bool_)
    )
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


def card_type_is_discardable(state, color, rank, rank_count):
    """Check whether a card is already played or blocked by discarded ranks.

    Args:
        state: Pre-action Hanabi state.
        color: Zero-based physical card color.
        rank: Zero-based physical card rank.
        rank_count: Existing rank bound supplied by the calling verifier method.

    Returns:
        Whether the identity is already played or blocked by discarded ranks.
    """

    # Read the color’s progress before checking discarded prerequisites.
    color_fireworks = state.fireworks.at[color].get()
    is_already_played = rank < jnp.sum(color_fireworks)

    def is_card_unplayable(color, rank):
        """Check whether discarded copies block this rank or an earlier rank.

        Args:
            color: Zero-based physical card color.
            rank: Zero-based physical card rank.

        Returns:
            Whether missing copies prevent this rank from being played.
        """

        # Count discards at every rank before accumulating exhausted ranks.
        def get_discard_sums(color, rank):
            """Count discarded copies of one physical card identity.

            Args:
                color: Zero-based physical card color.
                rank: Zero-based physical card rank.

            Returns:
                Number of discarded copies of the requested identity.
            """

            # Select the color and rank before summing the discard pile.
            discard_sums = jnp.sum(state.discard_pile.at[:, color, rank].get())
            return discard_sums

        discard_sums = jax.vmap(get_discard_sums, in_axes=[None, 0])(
            color, jnp.arange(rank_count)
        )
        ranks_discarded = jnp.equal(discard_sums, NUM_CARDS_OF_RANK)
        rank_unplayable = jnp.cumsum(ranks_discarded).at[rank].get() > 0
        return rank_unplayable

    is_card_discardable = jnp.logical_or(
        is_card_unplayable(color, rank), is_already_played
    )
    return is_card_discardable
