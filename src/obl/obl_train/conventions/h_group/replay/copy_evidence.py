"""Prepare public copy multiplicity and reachability evidence."""

from __future__ import annotations

import jax.numpy as jnp

from ..contract import (
    MAX_CARDS,
    MAX_PLAYERS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from .projection import ObserverReplayProjection

_COPY_COUNTS_BY_COLOR_RANK = jnp.asarray(
    STANDARD_IDENTITY_COPY_COUNTS,
    dtype=jnp.int16,
).reshape(5, 5)


def unreachable_identity_mask(
    fireworks: jnp.ndarray,
    discard_counts: jnp.ndarray,
) -> jnp.ndarray:
    """Return identities already played or blocked by an exhausted predecessor.

    Args:
        fireworks: Next playable rank for each color on a final axis of five.
        discard_counts: Public discarded-copy counts on a final identity axis.

    Returns:
        Packed unreachable-identity mask for every matching leading batch.
    """

    rank_axis = jnp.arange(5, dtype=jnp.int16)
    discarded_by_color_rank = discard_counts.astype(jnp.int16).reshape(
        discard_counts.shape[:-1] + (5, 5)
    )
    predecessor_exhausted = (
        discarded_by_color_rank >= _COPY_COUNTS_BY_COLOR_RANK
    ) & (rank_axis >= fireworks[..., :, None])
    exhausted_at_or_below = jnp.cumsum(
        predecessor_exhausted.astype(jnp.int8),
        axis=-1,
    )
    exhausted_below = exhausted_at_or_below - predecessor_exhausted.astype(jnp.int8)
    already_played = rank_axis < fireworks[..., :, None]
    unreachable = already_played | (exhausted_below > 0)

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    return jnp.bitwise_or.reduce(
        jnp.where(
            unreachable.reshape(unreachable.shape[:-2] + (NUM_IDENTITIES,)),
            identity_bits,
            jnp.uint32(0),
        ),
        axis=-1,
    )


def known_duplicate_identity_mask(
    replay: ObserverReplayProjection,
    boundary: jnp.ndarray,
    observer: jnp.ndarray,
    observer_hand_masks: jnp.ndarray,
    known_identity_masks_by_card: jnp.ndarray,
    already_gotten_by_card: jnp.ndarray,
) -> jnp.ndarray:
    """Return identities represented by two known, literally gotten copies.

    Args:
        replay: Privacy-safe replay containing hand geometry.
        boundary: Replay Boundary whose evidence is inspected.
        observer: Seat whose own hand remains symbolic.
        observer_hand_masks: Candidate masks for that hidden hand.
        known_identity_masks_by_card: Observer-legal masks by Stable Card ID.
        already_gotten_by_card: Literal gotten facts by Stable Card ID.

    Returns:
        Packed identities having at least two known gotten copies.
    """

    hands = replay.hand_card_ids[boundary]
    valid = hands >= 0
    safe_hands = jnp.clip(hands, 0, MAX_CARDS - 1)
    gotten = valid & already_gotten_by_card[safe_hands]
    visible_masks = known_identity_masks_by_card[safe_hands]
    player_axis = jnp.arange(MAX_PLAYERS, dtype=jnp.int8)
    known_masks = jnp.where(
        player_axis[:, None] == observer,
        observer_hand_masks[None, :],
        visible_masks,
    )
    exact = (known_masks != 0) & ((known_masks & (known_masks - 1)) == 0)
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    known_gotten_copies = jnp.sum(
        gotten[:, :, None]
        & exact[:, :, None]
        & (known_masks[:, :, None] == identity_bits[None, None, :]),
        axis=(0, 1),
        dtype=jnp.int8,
    )
    return jnp.bitwise_or.reduce(
        jnp.where(known_gotten_copies >= 2, identity_bits, jnp.uint32(0))
    )
