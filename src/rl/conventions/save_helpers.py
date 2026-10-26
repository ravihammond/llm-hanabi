"""Shared focus and physical-card checks for ordinary save conventions."""

import jax
import jax.numpy as jnp

N_ACTIONS = 21
HAND_SIZE = 5
NUM_COLORS = 5
NUM_RANKS = 5
HINT_2_ACTION_IDX = 16
HINT_5_ACTION_IDX = 19


def _clue_focuses_chop(touched_mask, unhinted, chop_index, has_chop):
    """Check whether a candidate clue focuses the receiver’s chop.

    Args:
        touched_mask: Receiver slots touched by one candidate clue.
        unhinted: Receiver slots that have not received a clue.
        chop_index: Index of the receiver’s first unclued slot.
        has_chop: Whether the receiver has any unclued slot.

    Returns:
        Whether the candidate clue has a touch and focuses the existing chop.
    """

    # Prefer newly touched cards, applying the existing multi-touch chop priority.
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


def chop_focused_hint_action_idxs(state):
    """Return all color and rank clues whose focus is chop.

    Args:
        state: Pre-action Hanabi state.

    Returns:
        All color and rank clues whose focus is chop.
    """

    # Find unclued slots before evaluating color clues and then rank clues.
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

    color_focused = jax.vmap(
        lambda color: _clue_focuses_chop(
            player_hand.at[:, color, :].get().sum(axis=-1).astype(jnp.bool_),
            unhinted,
            chop_index,
            has_chop,
        )
    )(jnp.arange(NUM_COLORS))
    rank_focused = jax.vmap(
        lambda rank: _clue_focuses_chop(
            player_hand.at[:, :, rank].get().sum(axis=-1).astype(jnp.bool_),
            unhinted,
            chop_index,
            has_chop,
        )
    )(jnp.arange(NUM_RANKS))

    focused_actions = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
    focused_actions = focused_actions.at[2 * HAND_SIZE + jnp.arange(NUM_COLORS)].set(
        color_focused
    )
    focused_actions = focused_actions.at[
        2 * HAND_SIZE + NUM_COLORS + jnp.arange(NUM_RANKS)
    ].set(rank_focused)
    return focused_actions


def two_save_compatible_available(chop_metrics, hint_tokens_available):
    """Check rank-two save availability for resolved convention costs.

    Args:
        chop_metrics: Physical chop-card and visible-copy diagnostics.
        hint_tokens_available: Whether the environment has a clue token to spend.

    Returns:
        Whether the chop and copy-count conditions permit a two-save clue.
    """

    # Keep the existing nested order of rank, discard, copy, and token conditions.
    return jnp.logical_and(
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
