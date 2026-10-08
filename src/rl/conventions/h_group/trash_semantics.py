# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Separate public Trash from supported duplicates and shared discardability.

Public progress makes identities permanently Trash. Independent useful copies
make identities Duplicated until that support disappears. Both reasons can
establish discardability without removing convention-supported identity facts.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import identity_masks
from rl.conventions.h_group import route_state


def expendable_masks(
    grounded: jax.Array,
    established_trash: jax.Array,
    possible: jax.Array,
    useful: jax.Array,
) -> jax.Array:
    """Combine permanent Trash and currently supported Duplicated identities.

    Preserve both reasons for expendability without collapsing their diagnostic
    categories. A currently duplicated identity can regain usefulness when its
    independent copy disappears; public Trash cannot.

    Args:
        grounded: Packed uint32 Grounded masks for the queried cards.
        established_trash: Already established expendable masks broadcastable
            to grounded; prospective callers may include existing duplication.
        possible: Masks supported when each target's own convention restrictions
            are omitted, broadcastable to grounded.
        useful: Additional useful-copy support from the same target-relative
            comparison, broadcastable to grounded.

    Returns:
        Packed masks in the broadcast result shape. Grounded identities are
        expendable if publicly dead or duplicated by an independent copy.
    """

    # The same categories drive diagnostics and combined rule eligibility.
    trash, duplicated, _ = identity_categories(
        grounded, established_trash, possible, useful, jnp.uint32(0)
    )
    return trash | duplicated


def identity_categories(grounded, public_trash, possible, absence, positive):
    """Separate permanent Trash, supported duplication, and useful Good Touch.

    Args:
        grounded: Literal diagnostic identity masks.
        public_trash: Permanently played or blocked identities.
        possible: Target-omission physical identity support.
        absence: Target-omission support without an independent useful copy.
        positive: Supported positive convention identities.

    Returns:
        Trash, Duplicated, and Good Touch masks on the broadcast card axes.
    """
    # A disappearing supplier can restore usefulness, but public death cannot.
    trash = grounded & public_trash
    duplicated = grounded & possible & ~absence & ~public_trash
    return trash, duplicated, positive & ~(trash | duplicated)


def expendable_by_slot(view):
    """Read both reasons an identity can be discarded from existing notes.

    Args:
        view: Safe projection containing aligned card-note masks.

    Returns:
        Combined Trash and Duplicated identity masks on hand coordinates.
    """
    # Rules share expendability while diagnostics preserve its two causes.
    notes = view.card_notes.masks
    return notes[..., int(hsm_types.CardNoteKind.TRASH)] | notes[
        ..., int(hsm_types.CardNoteKind.DUPLICATED)
    ]


def all_identities_are_trash(support: jax.Array, trash: jax.Array) -> jax.Array:
    """Check whether every supported identity belongs to the supplied expendable set.

    Keep the historical helper name used by Known Trash classification. Callers
    supply permanent Trash, Duplicated, or their union as appropriate. Empty
    identity support never establishes discardability.

    Args:
        support: Packed uint32 identity support for each query.
        trash: Packed expendable identity masks broadcastable to support.

    Returns:
        Boolean flags in the broadcast result shape; empty support is false.
    """

    # Require actual supported knowledge and exclude every nonexpendable alternative.
    return (support != 0) & ((support & ~trash) == 0)


def known_trash_by_slot(
    view: hsm_types.SafeProjection, *, public_only: bool = False
) -> jax.Array:
    """Find occupied cards whose supported identities are all expendable.

    Preserve the canonical Known Trash flag for shared discardability. Require
    every supported identity to belong to the requested expendable categories,
    ignoring broader diagnostic identities excluded by convention evidence.

    Args:
        view: Safe views with semantic support and card notes on matching
            leading axes.
        public_only: Whether every identity must be permanently public Trash.

    Returns:
        Boolean flags shaped like view.hand_card_ids. Absent slots and empty
        support are false; no reduction across observer variants is performed.
    """

    # Ordinary discard ordering uses public Trash; duplicates remain optional.
    support = view.semantic_identity_masks
    trash = (
        view.card_notes.masks[..., int(hsm_types.CardNoteKind.TRASH)]
        if public_only else expendable_by_slot(view)
    )
    return (view.hand_card_ids >= 0) & all_identities_are_trash(support, trash)


def known_trash_for_subject(
    views: hsm_types.SafeProjection, *, public_only: bool = False
) -> jax.Array:
    """Find cards established as discardable in every actor interpretation.

    Select the active interpretations belonging to the acting player. Check each
    card for Known Trash in all of them, and return false for games with no
    active actor interpretation.

    Args:
        views: Native safe projections indexed by game and observer variant.
        public_only: Whether to exclude duplication from the expendable set.

    Returns:
        Boolean facts indexed by game, player, and hand slot. Every surviving
        actor interpretation must establish discardability, and at least one such
        interpretation must exist.
    """

    # Select the active interpretations belonging to the acting player.
    active = views.variant_active & (
        views.outer_observer == views.subject_player
    )
    certain = jnp.all(
        ~active[..., None, None]
        | known_trash_by_slot(views, public_only=public_only), axis=1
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
    discarded = discard_counts.astype(jnp.int16).reshape(
        discard_counts.shape[:-1] + (5, 5)
    )
    copy_counts = hsm_types.IDENTITY_COPY_COUNTS.astype(jnp.int16).reshape(5, 5)
    played = identity_masks.played_membership(fireworks)
    completed = played.reshape(played.shape[:-1] + (5, 5))
    exhausted = (discarded >= copy_counts) & ~completed
    exhausted_below = jnp.cumsum(
        exhausted.astype(jnp.int8), axis=-1
    ) - exhausted.astype(jnp.int8)
    blocked = (exhausted_below > 0).reshape(exhausted_below.shape[:-2] + (hsm_types.NUM_IDENTITIES,))
    return identity_masks.pack_membership(played | blocked)


def expendable_identity_mask(
    view: hsm_types.SafeProjection,
    card_ids: jax.Array,
) -> jax.Array:
    """Look up Trash or Duplicated identities for each requested card.

    Read both expendable categories by hand slot, then find each requested card's
    entry using its card ID. Return zero for card IDs beyond the supported card
    range.

    Args:
        view: Flattened safe views with hand and diagnostic note arrays.
        card_ids: Stable Card IDs shaped [rows, ...], with MAX_CARDS as an
            absent-card sentinel.

    Returns:
        Uint32 Trash-or-Duplicated masks shaped like card_ids. Cards absent from
        current hands and sentinel queries yield zero.
    """

    # Read both expendable categories, then resolve each requested stable card ID.
    masks = expendable_by_slot(view)
    gathered = route_state.gather_card_values(
        view.hand_card_ids, masks, card_ids
    )
    return jnp.where(card_ids < hsm_types.MAX_CARDS, gathered, jnp.uint32(0))


def expendable_identity_membership(
    view: hsm_types.SafeProjection,
    card_ids: jax.Array,
) -> jax.Array:
    """List which identities are expendable for each requested card.

    Look up the union of permanent Trash and current Duplicated identities.
    Test each of the 25 identity bits and return its membership separately.

    Args:
        view: Flattened safe views with current card notes.
        card_ids: Stable Card IDs shaped [rows, ...], using MAX_CARDS for
            absence.

    Returns:
        Boolean membership shaped [rows, ..., 25] in color-major order.
    """

    # Expand the shared expendability mask without merging the diagnostic categories.
    return (
        expendable_identity_mask(view, card_ids)[..., None] & hsm_types.IDENTITY_BITS
    ) != 0
