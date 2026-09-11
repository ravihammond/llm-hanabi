"""Packed primitives for trusted cross-card promise constraints."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .types import FULL_IDENTITY_MASK, IDENTITY_BITS, RouteKind


def apply_supplier_group(
    promised: jax.Array,
    eligible: jax.Array,
    minimums: jax.Array,
    frame_cards: jax.Array,
    candidate_cards: jax.Array,
    candidate_valid: jax.Array,
    required_mask: jax.Array,
    active: jax.Array,
    *,
    kinds: jax.Array,
    candidate_promised: jax.Array | None = None,
    omitted_card_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Conjoin a Prompt or already-promised established supplier disjunction.

    Args:
        promised: Existing useful promises for cards in the matching frame.
        eligible: Allowed useful identities for each frame card.
        minimums: Required useful-copy counts for each identity.
        frame_cards: Stable Card IDs in the matching frame.
        candidate_cards: Stable Card IDs of the group's possible suppliers.
        candidate_valid: Which supplier candidates remain eligible.
        required_mask: Identity mask required by the connection stage.
        active: Which connection stages apply to the current variants.
        kinds: Route kind for each connection stage.
        candidate_promised: Existing promises for all candidates, including
            visible suppliers outside the frame; otherwise use frame promises.
        omitted_card_ids: Optional targets whose own meanings are omitted.

    Returns:
        Updated promises, eligibility, minimums, and effective supplier mask.
    """

    candidate = jnp.any(
        (frame_cards[..., :, None] == candidate_cards[..., None, :])
        & candidate_valid[..., None, :],
        axis=-1,
    )
    existing_suppliers = (
        jnp.all(~candidate | promised, axis=-1)
        if candidate_promised is None
        else jnp.all(~candidate_valid | candidate_promised, axis=-1)
    )
    supplier_mask = active & (
        (kinds == int(RouteKind.PROMPT))
        | ((kinds == int(RouteKind.PLAY)) & existing_suppliers)
    )
    omitted = jnp.zeros_like(candidate)
    if omitted_card_ids is not None:
        omitted = (frame_cards == omitted_card_ids[..., None]) & (
            omitted_card_ids[..., None] >= 0
        )
    # Omitting the group's obligation preserves other candidates' usefulness.
    promised |= supplier_mask[..., None] & candidate & ~omitted
    if omitted_card_ids is not None:
        contains_target = jnp.any(
            (candidate_cards == omitted_card_ids[..., None]) & candidate_valid,
            axis=-1,
        )
        supplier_mask &= ~(contains_target & (omitted_card_ids >= 0))
    applies = supplier_mask[..., None]
    allowed = jnp.where(
        candidate,
        FULL_IDENTITY_MASK,
        jnp.bitwise_not(required_mask)[..., None],
    )
    eligible &= jnp.where(applies, allowed, FULL_IDENTITY_MASK)
    required = ((required_mask[..., None] & IDENTITY_BITS) != 0).astype(jnp.int8)
    minimums = jnp.maximum(minimums, jnp.where(applies, required, 0))
    return promised, eligible, minimums, supplier_mask
