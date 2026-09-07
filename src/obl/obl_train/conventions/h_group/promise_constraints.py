"""Packed primitives for trusted cross-card promise constraints."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .types import FULL_IDENTITY_MASK, IDENTITY_BITS


def apply_prompt_group(
    promised: jax.Array,
    eligible: jax.Array,
    minimums: jax.Array,
    frame_cards: jax.Array,
    candidate_cards: jax.Array,
    candidate_valid: jax.Array,
    required_mask: jax.Array,
    active: jax.Array,
    omitted_card_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Conjoin one Prompt group without expanding its candidate disjunction."""

    candidate = jnp.any(
        (frame_cards[..., :, None] == candidate_cards[..., None, :])
        & candidate_valid[..., None, :],
        axis=-1,
    )
    omitted = jnp.zeros_like(candidate)
    if omitted_card_ids is not None:
        omitted = (frame_cards == omitted_card_ids[..., None]) & (
            omitted_card_ids[..., None] >= 0
        )
    # Omitting the group's obligation preserves other candidates' usefulness.
    promised |= active[..., None] & candidate & ~omitted
    if omitted_card_ids is not None:
        contains_target = jnp.any(
            (candidate_cards == omitted_card_ids[..., None]) & candidate_valid,
            axis=-1,
        )
        active &= ~(contains_target & (omitted_card_ids >= 0))
    applies = active[..., None]
    allowed = jnp.where(
        candidate,
        FULL_IDENTITY_MASK,
        jnp.bitwise_not(required_mask)[..., None],
    )
    eligible &= jnp.where(applies, allowed, FULL_IDENTITY_MASK)
    required = ((required_mask[..., None] & IDENTITY_BITS) != 0).astype(jnp.int8)
    minimums = jnp.maximum(minimums, jnp.where(active[..., None], required, 0))
    return promised, eligible, minimums
