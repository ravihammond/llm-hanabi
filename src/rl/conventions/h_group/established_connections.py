# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Pair retained supplier possibilities with their original owner permissions."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import play_semantics


class SupplierMasks(NamedTuple):
    """Distinguish existing Play dependencies from possibilities needing a Prompt.

    Attributes:
        established: Existing Play dependencies, conditional in the recipient's
            own hand and independently established in other hands.
        prompt: Retained Play possibilities without independent permission.
        attempts: Original owner-compatible attempts after the complete literal
            clue, before hypothetical assignments narrow the supplier's hand.
        eligibility: Original joint support for the same connecting identities,
            excluding candidates already disproved by the giver's knowledge.
    """

    established: jax.Array
    prompt: jax.Array
    attempts: jax.Array
    eligibility: jax.Array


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


def candidate_masks(view, recipient_pre, context) -> SupplierMasks:
    """Pair original clued possibilities with recipient-relative card support.

    Args:
        view: Safe pre-clue boundary supplying existing ordinary Play evidence.
        recipient_pre: Prepared recipient frame after positive and negative
            literal clue conditioning, with complete stable-card visibility.
        context: Shared clue knowledge retaining original owner permission.

    Returns:
        Established and unresolved possibilities, original Prompt attempts,
        and joint eligibility on hand axes, without proving identity guarantees.
    """
    # Preserve what the owner knew before this clue narrowed their hand.
    cards = view.hand_card_ids
    rows = jnp.arange(cards.shape[0])[:, None, None]
    safe_cards = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    existing = play_semantics.established_card_masks(view, context)
    domains = recipient_pre.view.subject_identity_masks[rows, safe_cards]
    eligible = (cards >= 0) & view.gotten[rows, safe_cards]
    possible = jnp.where(eligible, domains, jnp.uint32(0))
    retained = play_semantics.retained_play_masks(view)
    # Real clue information may exclude an attempt; hypothetical choices may not.
    attempts = jnp.where(
        eligible,
        context.receiver_positive_masks
        & recipient_pre.clue_evidence.literal_hand_restrictions,
        jnp.uint32(0),
    )
    # The recipient can wait for their earlier Play interpretation to resolve.
    # Reusing that possibility does not create a new self-Prompt or prove that
    # the supplier can be played independently of its original alternatives.
    recipient = (
        jnp.arange(cards.shape[1])[None, :, None]
        == recipient_pre.target_player[:, None, None]
    )
    existing |= jnp.where(recipient, retained, jnp.uint32(0))
    eligibility = jnp.where(
        eligible,
        context.connector_eligibility_masks
        & recipient_pre.clue_evidence.literal_hand_restrictions,
        jnp.uint32(0),
    )
    return SupplierMasks(
        existing & possible,
        # Recipient-only fallback preserves an existing relationship. New
        # Save/Good Touch Prompts still require the ordinary giver proof.
        retained & possible & ~existing,
        attempts,
        eligibility,
    )


def recipient_suppliers(hands, masks, required, focus, giver, agreed):
    """Find an established supplier or a retained possibility needing a Prompt.

    Args:
        hands: Original Stable Card IDs on the player and hand axes.
        masks: Recipient-compatible retained meanings and original attempts.
        required: Missing prerequisite identity masks on arbitrary query axes.
        focus: Excluded focus IDs with the prerequisite shape.
        giver: Acting seat for each leading action row.
        agreed: Original giver required, retained, and independent identity proof.

    Returns:
        Candidate flags, owners, unique-owner flags, and established-Play flags.
    """
    # Hidden giver possibilities need independent identity proof in either role.
    giver_hand = jnp.arange(hands.shape[1])[None, :, None] == giver[:, None, None]
    established = masks.established & jnp.where(
        giver_hand, agreed[:, 1, None, None], hsm_types.FULL_IDENTITY_MASK
    )
    unresolved = masks.prompt & jnp.where(
        giver_hand, agreed[:, 0, None, None], hsm_types.FULL_IDENTITY_MASK
    )
    plays, play_owner, has_play = supplier_options(hands, established, required, focus)
    _, prompt_owner, has_prompt = supplier_options(hands, unresolved, required, focus)
    # An ambiguous established supplier cannot be bypassed by another role.
    has_prompt &= ~jnp.any(plays, axis=(-2, -1))
    attempts, _, _ = supplier_options(hands, masks.attempts, required, focus)
    attempts &= (jnp.arange(hands.shape[1]) == prompt_owner[..., None])[..., None]
    # Prompt ordering includes every earlier candidate, even without a Play note.
    return (
        jnp.where(has_play[..., None, None], plays, attempts),
        jnp.where(has_play, play_owner, prompt_owner),
        has_play | has_prompt,
        has_play,
    )


def supplier_options(hands, masks, required_bits, focus_card_ids):
    """Find a unique conditional owner for every missing prerequisite.

    Args:
        hands: Current Stable Card IDs shaped [rows, players, hand_slots].
        masks: Conditional supplier identity masks with the hand shape.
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
