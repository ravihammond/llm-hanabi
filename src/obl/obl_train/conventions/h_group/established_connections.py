# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Recognize conditional suppliers without inventing a response obligation."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import hsm_types
from obl.obl_train.conventions.h_group import play_semantics


def only_established(plan) -> jax.Array:
    """Identify clue rows whose connections require only existing Plays.

    Args:
        plan: ConnectionPlan with leading rows, focus lanes, and stage axes.

    Returns:
        Boolean per row, also true when no connection stage is active.
    """
    # Paired existing Plays live in Route groups, without new observer branches.
    # Mixed response plans still retain their existing Prompt/Finesse handling.
    positions = jnp.arange(plan.prerequisite_kinds.shape[-1])
    active = plan.valid[..., None] & (positions < plan.prerequisite_count[..., None])
    established = plan.prerequisite_kinds == int(hsm_types.RouteKind.PLAY)
    return jnp.all(~active | established, axis=(-2, -1))


def candidate_masks(view, recipient_pre) -> jax.Array:
    """Pair existing Play eligibility with recipient-relative card support.

    Args:
        view: Safe pre-clue boundary supplying existing ordinary Play evidence.
        recipient_pre: Prepared recipient frame after positive and negative
            literal clue conditioning, with complete stable-card visibility.

    Returns:
        Packed conditional supplier identities on the player and hand axes.
        Empty or ungotten slots have no eligibility. These masks express
        possibilities, never the identity guarantees used by Save exclusions.
    """
    # Preserve what the owner knew before this clue narrowed their hand.
    cards = view.hand_card_ids
    rows = jnp.arange(cards.shape[0])[:, None, None]
    safe_cards = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    existing = play_semantics.established_card_masks(view)
    domains = recipient_pre.view.subject_identity_masks[rows, safe_cards]
    eligible = (cards >= 0) & view.gotten[rows, safe_cards]
    return jnp.where(eligible, existing & domains, jnp.uint32(0))


def supplier_options(hands, masks, required_bits, focus_card_ids):
    """Find a unique conditional owner for every missing prerequisite.

    Args:
        hands: Current Stable Card IDs shaped [rows, players, hand_slots].
        masks: Conditional established identity masks with the hand shape.
        required_bits: Required masks shaped [rows, focus_lanes, stages].
        focus_card_ids: Focus IDs broadcast to the prerequisite shape.

    Returns:
        Candidate flags with appended player and slot axes, owner seats, and
        unique-owner flags. Multiple eligible owners remain ambiguous under
        the existing connection rule; no candidate list is silently truncated.
    """
    # Keep each identity paired with the original cards that could supply it.
    shape = (hands.shape[0],) + (1,) * (required_bits.ndim - 1) + hands.shape[1:]
    cards = hands.reshape(shape)
    selected = (masks.reshape(shape) & required_bits[..., None, None]) != 0
    selected &= cards != focus_card_ids[..., None, None]
    owners = jnp.any(selected, axis=-1)
    return selected, jnp.argmax(owners, axis=-1), jnp.sum(owners, axis=-1) == 1
