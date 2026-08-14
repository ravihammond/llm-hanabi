"""Project compiled direct/focused clue relationships into profiler Card Notes."""

from __future__ import annotations

import jax.numpy as jnp

from ..evidence import CardNotes
from ..meaning import FocusedMeaning
from ...replay.limits import MAX_CARDS, MAX_TRANSITIONS


def project_compiled_focused_clue_notes(
    card_notes: CardNotes,
    *,
    target_boundary: jnp.ndarray,
    root_valid: jnp.ndarray,
    root_boundary: jnp.ndarray,
    focused_meaning_valid: jnp.ndarray,
    focused_meaning_card_id: jnp.ndarray,
    focused_meaning_identity_mask: jnp.ndarray,
    guarded_two_save_valid: jnp.ndarray,
    guarded_focus_card_id: jnp.ndarray,
    guarded_focus_identity_mask: jnp.ndarray,
    disabled_source_transitions: jnp.ndarray,
) -> CardNotes:
    """Derive direct Play and focused Save notes from compiled clue rows."""

    safe_root_boundary = jnp.clip(root_boundary, 0, MAX_TRANSITIONS - 1)
    historical_root = (
        root_valid
        & (root_boundary >= 0)
        & (root_boundary < target_boundary)
        & ~disabled_source_transitions[safe_root_boundary]
    )
    current_cards = card_notes.stable_card_id
    applies = (
        historical_root[:, None, None, None]
        & focused_meaning_valid[:, :, :, None]
        & (focused_meaning_card_id[:, :, :, None] == current_cards[None, None, None, :])
        & card_notes.valid[None, None, None, :]
    )
    identity_masks = focused_meaning_identity_mask[:, :, :, None]
    by_meaning = jnp.bitwise_or.reduce(
        jnp.bitwise_or.reduce(
            jnp.where(applies, identity_masks, jnp.uint32(0)), axis=0
        ),
        axis=0,
    )
    guarded_two_save_applies = (
        historical_root[:, None, None]
        & guarded_two_save_valid[:, :, None]
        & (guarded_focus_card_id[:, None, None] == current_cards[None, None, :])
        & card_notes.valid[None, None, :]
    )
    guarded_two_save_masks = jnp.bitwise_or.reduce(
        jnp.bitwise_or.reduce(
            jnp.where(
                guarded_two_save_applies,
                guarded_focus_identity_mask[:, :, None],
                jnp.uint32(0),
            ),
            axis=0,
        ),
        axis=0,
    )
    return card_notes.replace(
        play_identity_mask=(
            card_notes.play_identity_mask | by_meaning[int(FocusedMeaning.PLAY)]
        ),
        five_save_identity_mask=(
            card_notes.five_save_identity_mask
            | by_meaning[int(FocusedMeaning.FIVE_SAVE)]
        ),
        two_save_identity_mask=(
            card_notes.two_save_identity_mask
            | by_meaning[int(FocusedMeaning.TWO_SAVE)]
            | guarded_two_save_masks
        ),
        critical_save_identity_mask=(
            card_notes.critical_save_identity_mask
            | by_meaning[int(FocusedMeaning.CRITICAL_SAVE)]
        ),
    )
