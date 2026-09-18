# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Find identities and cards that the player knows are Trash.

Combine Trash from played or blocked ranks with Convention Trash from redundant
copies. Check whether every possible identity of a card is Trash, then require
that knowledge in every active interpretation of the acting player.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import route_state


def trash_masks(
    grounded: jax.Array,
    established_trash: jax.Array,
    possible: jax.Array,
    useful: jax.Array,
) -> jax.Array:
    """Combine established Trash with identities that cannot be useful.

    Start with established Trash and add identities that remain possible but
    cannot supply another useful copy. Keep only identities that also belong to
    the card's literal grounded possibilities.

    Args:
        grounded: Packed uint32 Grounded masks for the queried cards.
        established_trash: Public or literal Trash masks broadcastable to
            grounded.
        possible: Masks supported when each target's own convention restrictions
            are omitted, broadcastable to grounded.
        useful: Additional useful-copy support from the same target-relative
            comparison, broadcastable to grounded.

    Returns:
        Packed masks in the broadcast result shape. Grounded identities are
        Trash if already established or possible without any useful-copy
        support.
    """

    # Start with established Trash and add identities that remain possible but cannot
    # supply another useful copy.
    return grounded & (established_trash | (possible & ~useful))


def all_identities_are_trash(support: jax.Array, trash: jax.Array) -> jax.Array:
    """Check whether all possible identities are Trash.

    Require at least one possible identity, then look for any possibility
    missing from the Trash set. Return true only when there are possibilities
    and none lies outside Trash.

    Args:
        support: Packed uint32 identity support for each query.
        trash: Packed established Trash masks broadcastable to support.

    Returns:
        Boolean flags in the broadcast result shape; empty support is false.
    """

    # Require at least one possible identity, then look for any possibility missing from
    # the Trash set.
    return (support != 0) & ((support & ~trash) == 0)


def known_trash_by_slot(view: hsm_types.SafeProjection) -> jax.Array:
    """Find occupied cards whose possible identities are all Trash.

    Read the possible identities and Trash notes for each hand slot. Mark a slot
    as Known Trash only when it contains a card and every remaining identity is
    Trash.

    Args:
        view: Safe views with semantic support and card notes on matching
            leading axes.

    Returns:
        Boolean flags shaped like view.hand_card_ids. Absent slots and empty
        support are false; no reduction across observer variants is performed.
    """

    # Read the possible identities and Trash notes for each hand slot.
    support = view.semantic_identity_masks
    trash = view.card_notes.masks[..., int(hsm_types.CardNoteKind.TRASH)]
    return (view.hand_card_ids >= 0) & all_identities_are_trash(support, trash)


def known_trash_for_subject(views: hsm_types.SafeProjection) -> jax.Array:
    """Find cards known to be Trash in every actor interpretation.

    Select the active interpretations belonging to the acting player. Check each
    card for Known Trash in all of them, and return false for games with no
    active actor interpretation.

    Args:
        views: Native safe projections indexed by game and observer variant.

    Returns:
        Boolean facts indexed by game, player, and hand slot. Every surviving
        actor interpretation must establish Trash, and at least one such
        interpretation must exist.
    """

    # Select the active interpretations belonging to the acting player.
    active = views.variant_active & (
        views.outer_observer == views.subject_player
    )
    certain = jnp.all(
        ~active[..., None, None] | known_trash_by_slot(views), axis=1
    )
    return certain & jnp.any(active, axis=1)[:, None, None]


def unreachable_identity_mask(
    fireworks: jax.Array,
    discard_counts: jax.Array,
) -> jax.Array:
    """Find played identities and ranks blocked by missing lower cards.

    Compare public discards with the number of copies of each color and rank.
    Mark identities already played and higher ranks whose needed lower rank has
    no copies left. Combine the marked identities into one integer per game.

    Args:
        fireworks: Firework heights shaped [..., 5], counting played ranks per
            color.
        discard_counts: Discarded copy counts shaped [..., 25], in color-major
            order.

    Returns:
        Uint32 masks shaped [...]. An exhausted identity itself is not marked
        solely for exhaustion; higher ranks requiring it are unreachable.
    """

    # Compare public discards with the number of copies of each color and rank.
    rank_axis = jnp.arange(5, dtype=jnp.int16)
    discarded = discard_counts.astype(jnp.int16).reshape(
        discard_counts.shape[:-1] + (5, 5)
    )
    copy_counts = hsm_types.IDENTITY_COPY_COUNTS.astype(jnp.int16).reshape(5, 5)
    exhausted = (discarded >= copy_counts) & (
        rank_axis >= fireworks[..., :, None]
    )
    exhausted_below = jnp.cumsum(
        exhausted.astype(jnp.int8), axis=-1
    ) - exhausted.astype(jnp.int8)
    unreachable = (rank_axis < fireworks[..., :, None]) | (exhausted_below > 0)
    return identity_masks.pack_membership(
        unreachable.reshape(
            unreachable.shape[:-2] + (hsm_types.NUM_IDENTITIES,)
        )
    )


def trash_identity_mask(
    view: hsm_types.SafeProjection,
    card_ids: jax.Array,
) -> jax.Array:
    """Look up the current Trash identities for each requested card.

    Read the Trash notes by owner and hand slot, then find each requested card's
    entry using its card ID. Return zero for card IDs beyond the supported card
    range.

    Args:
        view: Flattened safe views with hand and Trash-note arrays.
        card_ids: Stable Card IDs shaped [rows, ...], with MAX_CARDS as an
            absent-card sentinel.

    Returns:
        Uint32 Trash masks shaped like card_ids. Cards absent from current hands
        and sentinel queries yield zero.
    """

    # Read the Trash notes by owner and hand slot, then find each requested card's entry
    # using its card ID.
    masks = view.card_notes.masks[..., int(hsm_types.CardNoteKind.TRASH)]
    gathered = route_state.gather_card_values(
        view.hand_card_ids, masks, card_ids
    )
    return jnp.where(card_ids < hsm_types.MAX_CARDS, gathered, jnp.uint32(0))


def trash_identity_membership(
    view: hsm_types.SafeProjection,
    card_ids: jax.Array,
) -> jax.Array:
    """List which identities are Trash for each requested card.

    Look up the card's combined Trash bits. Test each of the 25 identity bits
    and return a separate true-or-false flag for each one.

    Args:
        view: Flattened safe views with current card notes.
        card_ids: Stable Card IDs shaped [rows, ...], using MAX_CARDS for
            absence.

    Returns:
        Boolean membership shaped [rows, ..., 25] in color-major order.
    """

    # Look up the card's combined Trash bits.
    return (
        trash_identity_mask(view, card_ids)[..., None] & hsm_types.IDENTITY_BITS
    ) != 0
