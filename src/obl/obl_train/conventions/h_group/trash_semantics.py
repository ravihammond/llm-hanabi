"""Shared bounded Trash facts from public reachability and copy knowledge."""

from __future__ import annotations

import jax.numpy as jnp

from .types import (
    IDENTITY_BITS,
    IDENTITY_COPY_COUNTS,
    NUM_IDENTITIES,
    CardNoteKind,
    _SafeProjection,
)
from .route_state import card_owner_and_slot


def known_trash_by_slot(summary: _SafeProjection) -> jnp.ndarray:
    """Return whether every supported identity of each live card is Trash."""

    support = summary.semantic_identity_masks
    trash = summary.card_notes.masks[..., int(CardNoteKind.TRASH)]
    return (
        (summary.hand_card_ids >= 0)
        & (support != 0)
        & ((support & ~trash) == 0)
    )


def unreachable_identity_mask(
    fireworks: jnp.ndarray,
    discard_counts: jnp.ndarray,
) -> jnp.ndarray:
    """Pack identities already played or blocked by an exhausted predecessor."""

    rank_axis = jnp.arange(5, dtype=jnp.int16)
    discarded = discard_counts.astype(jnp.int16).reshape(
        discard_counts.shape[:-1] + (5, 5)
    )
    copy_counts = IDENTITY_COPY_COUNTS.astype(jnp.int16).reshape(5, 5)
    exhausted = (discarded >= copy_counts) & (rank_axis >= fireworks[..., :, None])
    exhausted_below = jnp.cumsum(
        exhausted.astype(jnp.int8), axis=-1
    ) - exhausted.astype(jnp.int8)
    unreachable = (rank_axis < fireworks[..., :, None]) | (exhausted_below > 0)
    return jnp.bitwise_or.reduce(
        jnp.where(
            unreachable.reshape(unreachable.shape[:-2] + (NUM_IDENTITIES,)),
            IDENTITY_BITS,
            jnp.uint32(0),
        ),
        axis=-1,
    )


def known_duplicate_from_masks(
    hand_card_ids: jnp.ndarray,
    gotten: jnp.ndarray,
    known_masks: jnp.ndarray,
) -> jnp.ndarray:
    """Pack duplicated gotten identities from one observer's current masks."""

    exact = (known_masks != 0) & (known_masks & (known_masks - jnp.uint32(1)) == 0)
    card_owner, _ = card_owner_and_slot(hand_card_ids)
    live_gotten = (card_owner >= 0) & gotten & exact
    copies = jnp.sum(
        live_gotten[:, :, None]
        & (known_masks[:, :, None] == IDENTITY_BITS[None, None, :]),
        axis=1,
        dtype=jnp.int8,
    )
    return jnp.bitwise_or.reduce(
        jnp.where(copies >= 2, IDENTITY_BITS[None, :], jnp.uint32(0)),
        axis=-1,
    )


def current_trash_identity_mask(
    hand_card_ids: jnp.ndarray,
    gotten: jnp.ndarray,
    known_masks: jnp.ndarray,
    fireworks: jnp.ndarray,
    discards: jnp.ndarray,
) -> jnp.ndarray:
    """Return current public-unreachable and observer-known duplicate identities."""

    return unreachable_identity_mask(fireworks, discards) | known_duplicate_from_masks(
        hand_card_ids, gotten, known_masks
    )


def trash_identity_mask(
    summary: _SafeProjection,
) -> jnp.ndarray:
    """Return packed unreachable and observer-known duplicate identities."""

    return current_trash_identity_mask(
        summary.hand_card_ids,
        summary.gotten,
        summary.subject_identity_masks,
        summary.public_fireworks,
        summary.public_discards,
    )


def trash_identity_membership(
    summary: _SafeProjection,
) -> jnp.ndarray:
    """Expand the current observer's complete Trash mask over identities."""

    return (trash_identity_mask(summary)[:, None] & IDENTITY_BITS[None, :]) != 0
