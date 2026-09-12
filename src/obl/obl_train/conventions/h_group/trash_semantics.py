"""Shared bounded Trash facts from public reachability and copy knowledge."""

from __future__ import annotations

import jax.numpy as jnp

from .route_state import gather_card_values
from .types import (
    IDENTITY_BITS,
    IDENTITY_COPY_COUNTS,
    MAX_CARDS,
    NUM_IDENTITIES,
    CardNoteKind,
    _SafeProjection,
)


def trash_masks(
    grounded: jnp.ndarray,
    established_trash: jnp.ndarray,
    possible: jnp.ndarray,
    useful: jnp.ndarray,
) -> jnp.ndarray:
    """Combine established Trash with possible but unusable target identities."""

    return grounded & (established_trash | (possible & ~useful))


def all_identities_are_trash(support: jnp.ndarray, trash: jnp.ndarray) -> jnp.ndarray:
    """Require nonempty support entirely covered by established Trash."""

    return (support != 0) & ((support & ~trash) == 0)


def known_trash_by_slot(summary: _SafeProjection) -> jnp.ndarray:
    """Return whether every supported identity of each live card is Trash."""

    support = summary.semantic_identity_masks
    trash = summary.card_notes.masks[..., int(CardNoteKind.TRASH)]
    return (summary.hand_card_ids >= 0) & all_identities_are_trash(support, trash)


def known_trash_for_subject(views: _SafeProjection) -> jnp.ndarray:
    """Establish definite card trash before applying hand-wide decisions.

    Args:
        views: Native safe projections indexed by game and observer variant.

    Returns:
        Boolean facts indexed by game, player, and hand slot.
    """
    active = views.variant_active & (views.outer_observer == views.subject_player)
    certain = jnp.all(~active[..., None, None] | known_trash_by_slot(views), axis=1)
    return certain & jnp.any(active, axis=1)[:, None, None]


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


def trash_identity_mask(
    summary: _SafeProjection,
    card_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Gather each card owner's Trash across arbitrary leading query axes."""

    masks = summary.card_notes.masks[..., int(CardNoteKind.TRASH)]
    gathered = gather_card_values(summary.hand_card_ids, masks, card_ids)
    return jnp.where(card_ids < MAX_CARDS, gathered, jnp.uint32(0))


def trash_identity_membership(
    summary: _SafeProjection,
    card_ids: jnp.ndarray,
) -> jnp.ndarray:
    """Expand each queried card's Trash mask over the identity axis."""

    return (trash_identity_mask(summary, card_ids)[..., None] & IDENTITY_BITS) != 0
