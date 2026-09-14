# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Decode canonical action IDs into public authority facts."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import game_topology
from obl.obl_train.conventions.h_group import hsm_types


class ActionFacts(NamedTuple):
    """Store public facts about the requested actions.

    Store the actor, action kind, selected card, and any clue recipient and
    touches. Scalar fields use [B, A]; hand fields add H and Stable Card fields
    add C. Non-clue recipient hands are placeholders and must be ignored.

    Attributes:
        actor: Acting seats repeated across requested actions.
        action_kind: Canonical ActionKind values, or -1 for no-op actions.
        card_id: Selected Stable Card ID, or -1 for clues and no-ops.
        target_player: Recipient seat, or -1 for non-clue actions.
        target_card_ids: Recipient Stable Card IDs shaped [B, A, H].
        clue_value: Zero-based color or rank value, or -1 for non-clues.
        clue_is_color: Boolean color-clue flags.
        touched_slots: Boolean literal clue touches shaped [B, A, H].
        touched_card_mask: Boolean literal clue touches shaped [B, A, C].
    """

    actor: jax.Array
    action_kind: jax.Array
    card_id: jax.Array
    target_player: jax.Array
    target_card_ids: jax.Array
    clue_value: jax.Array
    clue_is_color: jax.Array
    touched_slots: jax.Array
    touched_card_mask: jax.Array


def _clue_touch_facts(
    state: hsm_types.HSMState,
    authority_state: object,
    target: jax.Array,
    clue_value: jax.Array,
    is_color: jax.Array,
    is_clue: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Find the hand slots and Stable Card IDs touched by each clue.

    Read the recipient's actual cards to determine the clue's public touches.
    Compare their color or rank with the clue value, then place those touch
    flags in both hand-slot and Stable Card ID arrays.

    Args:
        state: Batched stable-card registry aligned with authority_state.
        authority_state: Raw physical hands used to determine literal touches.
        target: Recipient seats shaped [B, A], or -1 for non-clues.
        clue_value: Zero-based color or rank values shaped [B, A].
        is_color: Boolean color-clue flags shaped [B, A].
        is_clue: Boolean clue-action flags shaped [B, A].

    Returns:
        A tuple (target_cards, touched_slots, touched_cards) with shapes [B, A,
        H], [B, A, H], and [B, A, C]. Target -1 gathers a placeholder seat-zero
        hand; non-clue touch flags are false. This helper does not apply
        legality or separately remove unoccupied target slots.
    """
    # Public clue touches come from the actual recipient hand and original IDs.
    batch_size, action_width = target.shape
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    target_hands = authority_state.player_hands[batch, jnp.clip(target, 0)]
    identities = jnp.argmax(
        target_hands.reshape(
            target_hands.shape[:-2] + (hsm_types.NUM_IDENTITIES,)
        ),
        axis=-1,
    )
    attributes = jnp.where(
        is_color[..., None], identities // 5, identities % 5
    )
    touched_slots = is_clue[..., None] & (attributes == clue_value[..., None])
    target_cards = state.hand_card_ids[batch, jnp.clip(target, 0)]
    touched = jnp.zeros(
        (batch_size, action_width, hsm_types.MAX_CARDS), dtype=jnp.bool_
    )
    action_axis = jnp.arange(action_width, dtype=jnp.int32)[None, :, None]
    touched = touched.at[batch[..., None], action_axis, target_cards].set(
        touched_slots, mode="drop"
    )
    return target_cards, touched_slots, touched


def _action_kind(
    is_discard: jax.Array,
    is_play: jax.Array,
    is_color: jax.Array,
    is_rank: jax.Array,
) -> jax.Array:
    """Convert action-class flags into ActionKind values.

    Choose discard, play, color clue, or rank clue from the supplied flags. Use
    -1 where none of those flags is set so no-op actions do not receive a
    supported action kind.

    Args:
        is_discard: Boolean discard flags shaped [B, A].
        is_play: Boolean play flags with the same shape.
        is_color: Boolean color-clue flags with the same shape.
        is_rank: Boolean rank-clue flags with the same shape. The four classes
            are expected to be disjoint.

    Returns:
        int8 ActionKind values shaped [B, A], or -1 outside all four classes.
    """
    # Translate the disjoint action ranges while leaving no-op entries absent.
    kind = jnp.where(
        is_discard,
        int(hsm_types.ActionKind.DISCARD),
        jnp.where(
            is_play,
            int(hsm_types.ActionKind.PLAY),
            jnp.where(
                is_color,
                int(hsm_types.ActionKind.REVEAL_COLOR),
                int(hsm_types.ActionKind.REVEAL_RANK),
            ),
        ),
    ).astype(jnp.int8)
    kind = jnp.where(is_discard | is_play | is_color | is_rank, kind, -1)
    return kind


def _selected_card_ids(
    state: hsm_types.HSMState,
    actor: jax.Array,
    action_ids: jax.Array,
    is_discard: jax.Array,
    is_play: jax.Array,
    hand_size: int,
) -> jax.Array:
    """Read the stable card selected by each play or discard.

    Args:
        state: Current stable-card registry shaped [B, P, H].
        actor: Acting seats shaped [B, A].
        action_ids: Canonical requested IDs shaped [B, A].
        is_discard: Boolean discard flags with the same action shape.
        is_play: Boolean play flags with the same action shape.
        hand_size: Number H of canonical hand slots.

    Returns:
        Selected Stable Card IDs [B, A], or -1 for non-card actions.
    """
    # Convert play offsets to current slots before looking up physical cards.
    slot = jnp.where(is_play, action_ids - hand_size, action_ids)
    batch = jnp.arange(action_ids.shape[0], dtype=jnp.int32)[:, None]
    card_id = state.hand_card_ids[
        batch, actor.astype(jnp.int32), jnp.clip(slot, 0, hand_size - 1)
    ]
    return jnp.where(is_discard | is_play, card_id, -1).astype(jnp.int8)


def decode_actions(
    state: hsm_types.HSMState,
    authority_state: object,
    action_ids: jax.Array,
    topology: game_topology.Topology,
) -> ActionFacts:
    """Read the actor, card, recipient, and touches for action IDs.

    Split IDs into discard, play, color-clue, and rank-clue ranges. Read
    selected cards from the actor's current hand, decode relative clue
    recipients and values, and calculate which recipient cards each clue
    touches.

    Args:
        state: Batched stable-card registry aligned with authority_state.
        authority_state: Current authority with acting-player and hand arrays.
        action_ids: Nonnegative canonical action IDs shaped [B, A], including
            the no-op ID if needed; legality is not evaluated here.
        topology: Static action geometry matching the game engine state.

    Returns:
        ActionFacts with [B, A] leading axes. Discard and play IDs refer to the
        actor's current hand order; clues use relative recipient order. No-op
        kinds and non-applicable scalar fields receive -1.
    """
    # Read the actor and fixed action ranges before decoding their card or clue.
    actor_row = jnp.argmax(authority_state.cur_player_idx, axis=1).astype(
        jnp.int8
    )
    actor = jnp.broadcast_to(actor_row[:, None], action_ids.shape)
    color_start = 2 * topology.hand_size
    rank_start = color_start + 5 * (topology.num_players - 1)
    is_discard = action_ids < topology.hand_size
    is_play = (action_ids >= topology.hand_size) & (action_ids < color_start)
    is_color = (action_ids >= color_start) & (action_ids < rank_start)
    is_rank = (action_ids >= rank_start) & (
        action_ids < topology.noop_action_id
    )
    kind = _action_kind(is_discard, is_play, is_color, is_rank)
    card_id = _selected_card_ids(
        state, actor, action_ids, is_discard, is_play, topology.hand_size
    )
    clue_local = jnp.where(
        is_color, action_ids - color_start, action_ids - rank_start
    )
    target = (actor + clue_local // 5 + 1) % topology.num_players
    target = jnp.where(is_color | is_rank, target, -1).astype(jnp.int8)
    clue_value = jnp.where(is_color | is_rank, clue_local % 5, -1).astype(
        jnp.int8
    )
    target_cards, touched_slots, touched = _clue_touch_facts(
        state,
        authority_state,
        target,
        clue_value,
        is_color,
        is_color | is_rank,
    )
    return ActionFacts(
        actor,
        kind,
        card_id,
        target,
        target_cards,
        clue_value,
        is_color,
        touched_slots,
        touched,
    )
