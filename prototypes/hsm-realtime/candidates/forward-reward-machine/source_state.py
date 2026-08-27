"""Bounded accepted-clue Sources and compact card provenance."""

from __future__ import annotations

import jax.numpy as jnp

from reward_types import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    ActionKind,
    PreActionEvidence,
    RewardSummary,
)
from route_state import effective_gotten

MAX_SOURCES = 64
SOURCE_WORDS = 2


def empty_sources(batch_size: int) -> dict[str, jnp.ndarray]:
    """Create empty fixed-capacity Source and card-reference arrays."""

    return {
        "card_source_mask_words": jnp.zeros(
            (batch_size, MAX_CARDS, SOURCE_WORDS), dtype=jnp.uint32
        ),
        "source_active": jnp.zeros((batch_size, MAX_SOURCES), dtype=jnp.bool_),
        "source_turn": jnp.full((batch_size, MAX_SOURCES), -1, dtype=jnp.int16),
        "source_focus_card_id": jnp.full((batch_size, MAX_SOURCES), -1, dtype=jnp.int8),
        "source_recipient": jnp.full((batch_size, MAX_SOURCES), -1, dtype=jnp.int8),
        "source_good_touch_accepted": jnp.zeros(
            (batch_size, MAX_SOURCES), dtype=jnp.bool_
        ),
        "source_note_card_ids": jnp.full(
            (batch_size, MAX_SOURCES, MAX_HAND_SIZE), -1, dtype=jnp.int8
        ),
        "source_recipient_note_masks": jnp.zeros(
            (batch_size, MAX_SOURCES, MAX_HAND_SIZE), dtype=jnp.uint32
        ),
        "source_outside_note_masks": jnp.zeros(
            (batch_size, MAX_SOURCES, MAX_HAND_SIZE), dtype=jnp.uint32
        ),
    }


def source_capacity_available(summary: RewardSummary) -> jnp.ndarray:
    """Return whether one more accepted clue Source can be stored."""

    return jnp.any(~summary.source_active, axis=1)


def allocate_clue_source(
    summary: RewardSummary,
    pre: PreActionEvidence,
    accepted: jnp.ndarray,
    good_touch_accepted: jnp.ndarray,
) -> tuple[RewardSummary, jnp.ndarray, jnp.ndarray]:
    """Allocate one stable Source slot for an accepted focused clue."""

    is_clue = pre.action_kind >= int(ActionKind.REVEAL_COLOR)
    needs_source = (
        accepted
        & pre.active
        & is_clue
        & (pre.focus_card_id >= 0)
        & jnp.any(pre.touched_card_mask, axis=1)
    )
    free = ~summary.source_active
    available = jnp.any(free, axis=1)
    slot = jnp.argmax(free.astype(jnp.int8), axis=1)
    allocate = needs_source & available
    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)
    source_active = summary.source_active.at[batch, slot].set(
        summary.source_active[batch, slot] | allocate
    )
    source_turn = summary.source_turn.at[batch, slot].set(
        jnp.where(allocate, summary.turn, summary.source_turn[batch, slot])
    )
    source_focus = summary.source_focus_card_id.at[batch, slot].set(
        jnp.where(
            allocate,
            pre.focus_card_id,
            summary.source_focus_card_id[batch, slot],
        )
    )
    source_recipient = summary.source_recipient.at[batch, slot].set(
        jnp.where(allocate, pre.target_player, summary.source_recipient[batch, slot])
    )
    source_good_touch = summary.source_good_touch_accepted.at[batch, slot].set(
        jnp.where(
            allocate,
            good_touch_accepted,
            summary.source_good_touch_accepted[batch, slot],
        )
    )
    empty_ids = jnp.full((summary.turn.shape[0], MAX_HAND_SIZE), -1, dtype=jnp.int8)
    empty_masks = jnp.zeros(
        (summary.turn.shape[0], MAX_HAND_SIZE), dtype=jnp.uint32
    )
    note_ids = summary.source_note_card_ids.at[batch, slot].set(
        jnp.where(allocate[:, None], empty_ids, summary.source_note_card_ids[batch, slot])
    )
    recipient_masks = summary.source_recipient_note_masks.at[batch, slot].set(
        jnp.where(
            allocate[:, None],
            empty_masks,
            summary.source_recipient_note_masks[batch, slot],
        )
    )
    outside_masks = summary.source_outside_note_masks.at[batch, slot].set(
        jnp.where(
            allocate[:, None],
            empty_masks,
            summary.source_outside_note_masks[batch, slot],
        )
    )
    source_id = jnp.where(allocate, slot, -1).astype(jnp.int8)
    return (
        summary.replace(
            source_active=source_active,
            source_turn=source_turn,
            source_focus_card_id=source_focus,
            source_recipient=source_recipient,
            source_good_touch_accepted=source_good_touch,
            source_note_card_ids=note_ids,
            source_recipient_note_masks=recipient_masks,
            source_outside_note_masks=outside_masks,
            overflow=summary.overflow | (needs_source & ~available),
        ),
        source_id,
        ~needs_source | allocate,
    )


def write_good_touch_source_notes(
    summary: RewardSummary,
    pre: PreActionEvidence,
    *,
    source_id: jnp.ndarray,
    source_accepted: jnp.ndarray,
    useful_identity_masks: jnp.ndarray,
) -> RewardSummary:
    """Store one accepted Source's focus and side Good Touch notes."""

    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)
    target = jnp.clip(pre.target_player.astype(jnp.int32), 0, MAX_PLAYERS - 1)
    hand_cards = summary.hand_card_ids[batch, target]
    safe_cards = jnp.clip(hand_cards, 0, MAX_CARDS - 1)
    newly_touched = (
        (hand_cards >= 0)
        & pre.touched_card_mask[batch[:, None], safe_cards]
        & ~effective_gotten(summary)[batch[:, None], safe_cards]
    )
    useful = jnp.any(useful_identity_masks != 0, axis=1)
    write = source_accepted[:, None] & newly_touched & useful
    note_ids = jnp.where(write, hand_cards, -1).astype(jnp.int8)
    recipient_masks = jnp.where(write, useful_identity_masks[:, 0], jnp.uint32(0))
    outside_masks = jnp.where(write, useful_identity_masks[:, 1], jnp.uint32(0))
    safe_source = jnp.clip(source_id.astype(jnp.int32), 0, MAX_SOURCES - 1)
    valid_source = source_id >= 0
    current_ids = summary.source_note_card_ids[batch, safe_source]
    current_recipient = summary.source_recipient_note_masks[batch, safe_source]
    current_outside = summary.source_outside_note_masks[batch, safe_source]
    return summary.replace(
        source_note_card_ids=summary.source_note_card_ids.at[batch, safe_source].set(
            jnp.where(valid_source[:, None], note_ids, current_ids)
        ),
        source_recipient_note_masks=summary.source_recipient_note_masks.at[
            batch, safe_source
        ].set(jnp.where(valid_source[:, None], recipient_masks, current_recipient)),
        source_outside_note_masks=summary.source_outside_note_masks.at[
            batch, safe_source
        ].set(jnp.where(valid_source[:, None], outside_masks, current_outside)),
    )


def clear_source_note_cards(
    summary: RewardSummary, clear_card: jnp.ndarray
) -> RewardSummary:
    """Retract source-local notes for Stable Cards that leave or are reborn."""

    safe_cards = jnp.clip(summary.source_note_card_ids, 0, MAX_CARDS - 1)
    batch = jnp.arange(summary.turn.shape[0], dtype=jnp.int32)[:, None, None]
    clear = (summary.source_note_card_ids >= 0) & clear_card[batch, safe_cards]
    return summary.replace(
        source_note_card_ids=jnp.where(clear, -1, summary.source_note_card_ids).astype(
            jnp.int8
        ),
        source_recipient_note_masks=jnp.where(
            clear, jnp.uint32(0), summary.source_recipient_note_masks
        ),
        source_outside_note_masks=jnp.where(
            clear, jnp.uint32(0), summary.source_outside_note_masks
        ),
    )


def add_card_sources(
    source_words: jnp.ndarray,
    *,
    enabled_cards: jnp.ndarray,
    source_id: jnp.ndarray,
) -> jnp.ndarray:
    """Attach one Source to every enabled Stable Card using two uint32 words."""

    safe_source = jnp.clip(source_id.astype(jnp.int32), 0, MAX_SOURCES - 1)
    source_word = safe_source // 32
    source_bit = jnp.left_shift(jnp.uint32(1), (safe_source % 32).astype(jnp.uint32))
    word_axis = jnp.arange(SOURCE_WORDS, dtype=jnp.int32)
    add = jnp.where(
        word_axis[None, None, :] == source_word[:, None, None],
        source_bit[:, None, None],
        jnp.uint32(0),
    )
    valid = enabled_cards & (source_id[:, None] >= 0)
    return source_words | jnp.where(valid[..., None], add, jnp.uint32(0))


def clear_card_sources(
    source_words: jnp.ndarray, clear_card: jnp.ndarray
) -> jnp.ndarray:
    """Clear provenance when a Stable Card leaves or is newly born."""

    return jnp.where(clear_card[..., None], jnp.uint32(0), source_words)


def reclaim_unreferenced_sources(summary: RewardSummary) -> RewardSummary:
    """Release Sources with no active route or retained card meaning."""

    source_axis = jnp.arange(MAX_SOURCES, dtype=jnp.int32)
    route_reference = jnp.any(
        summary.route_active[:, :, None]
        & (summary.route_source_id[:, :, None] == source_axis[None, None, :]),
        axis=1,
    )
    word = source_axis // 32
    bit = jnp.left_shift(jnp.uint32(1), (source_axis % 32).astype(jnp.uint32))
    card_words = jnp.take(summary.card_source_mask_words, word, axis=2)
    card_reference = jnp.any((card_words & bit[None, None, :]) != 0, axis=1)
    note_reference = jnp.any(summary.source_note_card_ids >= 0, axis=2)
    keep = summary.source_active & (route_reference | card_reference | note_reference)
    return summary.replace(
        source_active=keep,
        source_turn=jnp.where(keep, summary.source_turn, -1).astype(jnp.int16),
        source_focus_card_id=jnp.where(keep, summary.source_focus_card_id, -1).astype(
            jnp.int8
        ),
        source_recipient=jnp.where(keep, summary.source_recipient, -1).astype(jnp.int8),
        source_good_touch_accepted=keep & summary.source_good_touch_accepted,
        source_note_card_ids=jnp.where(
            keep[:, :, None], summary.source_note_card_ids, -1
        ).astype(jnp.int8),
        source_recipient_note_masks=jnp.where(
            keep[:, :, None], summary.source_recipient_note_masks, jnp.uint32(0)
        ),
        source_outside_note_masks=jnp.where(
            keep[:, :, None], summary.source_outside_note_masks, jnp.uint32(0)
        ),
    )
