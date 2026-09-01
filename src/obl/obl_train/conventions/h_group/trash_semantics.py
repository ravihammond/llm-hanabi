"""Shared bounded Trash facts from public reachability and copy knowledge."""

from __future__ import annotations

import jax.numpy as jnp

from .types import (
    IDENTITY_BITS,
    IDENTITY_COPY_COUNTS,
    NUM_IDENTITIES,
    _SafeProjection,
)
from .route_state import card_owner_and_slot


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


def known_duplicate_identity_mask(
    summary: _SafeProjection,
) -> jnp.ndarray:
    """Pack identities represented by two exact, positively gotten live copies."""

    return _known_duplicate_from_masks(summary, summary.identity_masks)


def _known_duplicate_from_masks(
    summary: _SafeProjection, known_masks: jnp.ndarray
) -> jnp.ndarray:
    """Pack duplicated gotten identities from one observer's current masks."""

    exact = (known_masks != 0) & (known_masks & (known_masks - jnp.uint32(1)) == 0)
    card_owner, _ = card_owner_and_slot(summary.hand_card_ids)
    live_gotten = (card_owner >= 0) & summary.gotten & exact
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


def trash_identity_mask(
    summary: _SafeProjection,
) -> jnp.ndarray:
    """Return packed unreachable and observer-known duplicate identities."""

    return unreachable_identity_mask(
        summary.public_fireworks,
        summary.public_discards,
    ) | known_duplicate_identity_mask(summary)


def trash_identity_membership(
    summary: _SafeProjection,
) -> jnp.ndarray:
    """Expand the current observer's complete Trash mask over identities."""

    return (trash_identity_mask(summary)[:, None] & IDENTITY_BITS[None, :]) != 0
