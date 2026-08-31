"""Shared bounded Trash facts from public reachability and copy knowledge."""

from __future__ import annotations

import jax.numpy as jnp

from .types import (
    NUM_IDENTITIES,
    _PreAction,
    _SafeProjection,
)
from .route_state import card_owner_and_slot

_COPY_COUNTS = jnp.asarray(
    [3, 2, 2, 2, 1] * 5,
    dtype=jnp.int16,
).reshape(5, 5)


def unreachable_identity_mask(
    fireworks: jnp.ndarray,
    discard_counts: jnp.ndarray,
) -> jnp.ndarray:
    """Pack identities already played or blocked by an exhausted predecessor."""

    rank_axis = jnp.arange(5, dtype=jnp.int16)
    discarded = discard_counts.astype(jnp.int16).reshape(
        discard_counts.shape[:-1] + (5, 5)
    )
    exhausted = (discarded >= _COPY_COUNTS) & (rank_axis >= fireworks[..., :, None])
    exhausted_below = jnp.cumsum(
        exhausted.astype(jnp.int8), axis=-1
    ) - exhausted.astype(jnp.int8)
    unreachable = (rank_axis < fireworks[..., :, None]) | (exhausted_below > 0)
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32))
    return jnp.bitwise_or.reduce(
        jnp.where(
            unreachable.reshape(unreachable.shape[:-2] + (NUM_IDENTITIES,)),
            bits,
            jnp.uint32(0),
        ),
        axis=-1,
    )


def known_duplicate_identity_mask(
    summary: _SafeProjection,
    pre: _PreAction,
) -> jnp.ndarray:
    """Pack identities represented by two exact, literally gotten live copies."""

    known_masks = jnp.where(
        summary.identity_masks != 0,
        summary.identity_masks,
        summary.literal_masks,
    )
    return _known_duplicate_from_masks(summary, known_masks)


def _known_duplicate_from_masks(
    summary: _SafeProjection, known_masks: jnp.ndarray
) -> jnp.ndarray:
    """Pack duplicated gotten identities from one observer's current masks."""

    exact = (known_masks != 0) & (known_masks & (known_masks - jnp.uint32(1)) == 0)
    card_owner, _ = card_owner_and_slot(summary.hand_card_ids)
    live_gotten = (card_owner >= 0) & summary.gotten & exact
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32))
    copies = jnp.sum(
        live_gotten[:, :, None] & (known_masks[:, :, None] == bits[None, None, :]),
        axis=1,
        dtype=jnp.int8,
    )
    return jnp.bitwise_or.reduce(
        jnp.where(copies >= 2, bits[None, :], jnp.uint32(0)),
        axis=-1,
    )


def trash_identity_mask(
    summary: _SafeProjection,
    pre: _PreAction,
) -> jnp.ndarray:
    """Return packed unreachable and observer-known duplicate identities."""

    return unreachable_identity_mask(
        summary.public_fireworks,
        summary.public_discards,
    ) | known_duplicate_identity_mask(summary, pre)


def trash_identity_membership(
    summary: _SafeProjection,
    pre: _PreAction,
) -> jnp.ndarray:
    """Expand the current observer's complete Trash mask over identities."""

    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32))
    return (trash_identity_mask(summary, pre)[:, None] & bits[None, :]) != 0
