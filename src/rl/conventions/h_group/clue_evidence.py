# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve original player knowledge while testing hypothetical clue meanings."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions


class ParentKnowledge(NamedTuple):
    """Keep original giver, focus, and supplier knowledge for each interpretation.

    Attributes:
        card_ids: Original focused Stable Card IDs shaped [games, variants].
        useful_masks: Recipient-compatible useful focus identities on those rows.
        giver_possibilities: Protected giver identities compatible with each
            original interpretation, shaped [games, variants].
        established_play_cards: Packed hand-position permissions on those rows;
            bit player * hand_size + slot represents one independently known play.
        positive_masks: Original owner-compatible identity support shaped
            [games, variants, players, hand_slots], before hypothetical guards.
        connector_eligibility_masks: Original giver-compatible connector
            eligibility on the same hand axes, with independent self-Prompt proof.
    """

    card_ids: object
    useful_masks: object
    giver_possibilities: object
    established_play_cards: object
    positive_masks: object
    connector_eligibility_masks: object


def empty_parent_knowledge(variant_shape, hand_shape):
    """Create empty knowledge for a scheduler that needs no clue refinement.

    Args:
        variant_shape: Game and observer-variant dimensions of the scheduler.
        hand_shape: Actual player and hand-slot dimensions of this game.

    Returns:
        Shape-compatible knowledge with no focused card or identity evidence.
    """
    # Unused scheduler records share zero masks until an actual clue needs them.
    empty_masks = jnp.zeros(variant_shape, dtype=jnp.uint32)
    return ParentKnowledge(
        jnp.full(variant_shape, -1, dtype=jnp.int8),
        empty_masks, empty_masks, empty_masks,
        jnp.zeros(variant_shape + hand_shape, dtype=jnp.uint32),
        jnp.zeros(variant_shape + hand_shape, dtype=jnp.uint32),
    )


def original_parent_knowledge(pre, context, variant_shape):
    """Read original giver uncertainty, focus knowledge, and supplier permissions.

    Args:
        pre: Original selected action with flattened safe hand coordinates.
        context: Original recipient-compatible Good Touch facts.
        variant_shape: Original game and variant dimensions.

    Returns:
        ParentKnowledge preserving each parent's visibility-compatible evidence.
    """
    # Preserve the original visibility-conditioned result without merging parents.
    focused = pre.view.hand_card_ids == pre.focus_card_id[:, None, None]
    useful = mask_reductions.union(mask_reductions.union(
        jnp.where(focused, context.receiver_useful_masks, 0), axis=-1
    ), axis=-1)
    return ParentKnowledge(
        pre.focus_card_id.reshape(variant_shape), useful.reshape(variant_shape),
        protected_giver_possibilities(pre, context, variant_shape[1]).reshape(variant_shape),
        context.established_play_cards.reshape(variant_shape),
        context.receiver_positive_masks.reshape(
            variant_shape + pre.view.hand_card_ids.shape[-2:]
        ),
        context.connector_eligibility_masks.reshape(
            variant_shape + pre.view.hand_card_ids.shape[-2:]
        ),
    )


def inherit_parent_knowledge(original, memberships, origins):
    """Carry original player knowledge to exactly its allocated child rows.

    Args:
        original: ParentKnowledge indexed by original parent variants.
        memberships: Allocated child bits [B, C] in the compact child bank.
        origins: Original parent indices [B, C], or -1 for unused entries.

    Returns:
        ParentKnowledge aligned to new rows, retaining untouched parent rows.
    """
    # Allocation supplies exact ancestry even when a child occupies another row.
    variants = original.card_ids.shape[1]
    bits = jnp.uint32(1) << jnp.arange(variants, dtype=jnp.uint32)
    inherited = (memberships[..., None] & bits) != 0
    parents = jnp.where(
        jnp.any(inherited, axis=1),
        jnp.max(jnp.where(inherited, origins[..., None], -1), axis=1),
        jnp.arange(variants),
    )
    rows = jnp.arange(parents.shape[0])[:, None]
    return jax.tree.map(lambda value: value[rows, parents], original)


def preserve_parent_knowledge(views, context, original, initial):
    """Keep hypothetical hands from rewriting the original clue knowledge.

    Args:
        views: Current clue views with game and variant dimensions.
        context: Fresh giver counts and useful possibilities, with original
            supplier permissions already restored at boundary preparation.
        original: Original giver, focus, and supplier facts aligned to current rows.
        initial: Whether this query establishes original knowledge.

    Returns:
        Good Touch context retaining original giver, focus, and owner possibilities.
    """
    # Only the original focused card retains the side-exception premise. Fresh
    # side-card support still decides whether that independently known focus helps.
    focused = views.hand_card_ids == original.card_ids[..., None, None]
    fresh = context.receiver_useful_masks.reshape(views.hand_card_ids.shape)
    restored = jnp.where(focused, original.useful_masks[..., None, None], fresh)
    # Retain possible duplication without claiming another physical copy.
    possible = original.giver_possibilities.reshape(-1)
    protected = (possible[:, None] & hsm_types.IDENTITY_BITS) != 0
    counts = context.existing_gotten_counts
    retained = jnp.maximum(counts, protected.astype(counts.dtype))
    return context.replace(
        existing_gotten_counts=jnp.where(initial, counts, retained),
        receiver_useful_masks=jnp.where(initial, fresh, restored).reshape(
            context.receiver_useful_masks.shape
        ),
        # A trial B2 assignment cannot erase an earlier eligible W2 attempt.
        # Actual clue restrictions still apply when candidates are selected.
        receiver_positive_masks=jnp.where(
            initial, context.receiver_positive_masks,
            original.positive_masks.reshape(context.receiver_positive_masks.shape),
        ),
        connector_eligibility_masks=jnp.where(
            initial, context.connector_eligibility_masks,
            original.connector_eligibility_masks.reshape(
                context.connector_eligibility_masks.shape
            ),
        ),
    )


def protected_giver_possibilities(pre, context, variant_count):
    """Remember protected giver identities under original visibility constraints.

    Args:
        pre: Original selected action with flattened safe views and giver seats.
        context: Original Good Touch facts on those same rows.
        variant_count: Number of adjacent interpretations per game.

    Returns:
        Packed giver possibilities for each original flattened interpretation.
    """
    # Read protected cards from the same giver hand used by Good Touch.
    view = pre.view
    rows = jnp.arange(pre.actor.size)
    cards = view.hand_card_ids[rows, jnp.maximum(pre.actor, 0)]
    gotten = jnp.take_along_axis(view.gotten, jnp.maximum(cards, 0), axis=-1)
    possible = mask_reductions.union(
        jnp.where(gotten & (cards >= 0), context.actor_identity_domains, 0), axis=-1
    )

    # The giver cannot distinguish its hidden alternatives, but can distinguish
    # disjoint outer hands it sees. Reuse that same rule before refinement.
    return good_touch_semantics._reduce_observer_variants(
        view, possible, variant_count, mask_reductions.union, 0, recipients=pre.actor
    )
