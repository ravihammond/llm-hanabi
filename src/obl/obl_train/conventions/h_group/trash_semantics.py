"""Shared bounded Trash facts from public reachability and copy knowledge."""

from __future__ import annotations

import jax.numpy as jnp

from .types import (
    NUM_IDENTITIES,
    CardZone,
    _PreAction,
    HSMState,
)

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


def unreachable_identity_membership(
    fireworks: jnp.ndarray,
    discard_counts: jnp.ndarray,
) -> jnp.ndarray:
    """Expand the packed unreachable mask over the fixed identity axis."""

    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32))
    return (unreachable_identity_mask(fireworks, discard_counts)[..., None] & bits) != 0


def known_duplicate_identity_mask(
    summary: HSMState,
    pre: _PreAction,
) -> jnp.ndarray:
    """Pack identities represented by two exact, literally gotten live copies."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)
    observer = jnp.clip(
        pre.actor.astype(jnp.int32), 0, summary.hand_card_ids.shape[1] - 1
    )
    observer_literal = summary.literal_identity_masks[batch, observer]
    known_masks = jnp.where(
        pre.observer_identity_masks != 0,
        pre.observer_identity_masks,
        observer_literal,
    )
    return _known_duplicate_from_masks(summary, known_masks)


def _known_duplicate_from_masks(
    summary: HSMState, known_masks: jnp.ndarray
) -> jnp.ndarray:
    """Pack duplicated gotten identities from one observer's current masks."""

    exact = (known_masks != 0) & (known_masks & (known_masks - jnp.uint32(1)) == 0)
    live_gotten = (
        summary.card_valid
        & (summary.card_zone == int(CardZone.HAND))
        & summary.literal_gotten
        & exact
    )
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


def observer_trash_identity_mask(
    summary: HSMState, observer: jnp.ndarray
) -> jnp.ndarray:
    """Return current Trash identities for one observer in each game lane."""

    batch = jnp.arange(summary.early_game.shape[0], dtype=jnp.int32)
    observer = jnp.clip(
        observer.astype(jnp.int32), 0, summary.literal_identity_masks.shape[1] - 1
    )
    known_masks = summary.literal_identity_masks[batch, observer]
    return unreachable_identity_mask(
        summary.fireworks, summary.discard_counts
    ) | _known_duplicate_from_masks(summary, known_masks)


def trash_identity_mask(
    summary: HSMState,
    pre: _PreAction,
) -> jnp.ndarray:
    """Return packed unreachable and observer-known duplicate identities."""

    return unreachable_identity_mask(
        summary.fireworks,
        summary.discard_counts,
    ) | known_duplicate_identity_mask(summary, pre)


def trash_identity_membership(
    summary: HSMState,
    pre: _PreAction,
) -> jnp.ndarray:
    """Expand the current observer's complete Trash mask over identities."""

    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32))
    return (trash_identity_mask(summary, pre)[:, None] & bits[None, :]) != 0
