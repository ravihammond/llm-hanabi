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
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Conjoin one Prompt group without expanding its candidate disjunction."""

    candidate = jnp.any(
        (frame_cards[..., :, None] == candidate_cards[..., None, :])
        & candidate_valid[..., None, :],
        axis=-1,
    )
    applies = active[..., None]
    promised |= applies & candidate
    allowed = jnp.where(
        candidate,
        FULL_IDENTITY_MASK,
        jnp.bitwise_not(required_mask)[..., None],
    )
    eligible &= jnp.where(applies, allowed, FULL_IDENTITY_MASK)
    required = ((required_mask[..., None] & IDENTITY_BITS) != 0).astype(jnp.int8)
    minimums = jnp.maximum(minimums, jnp.where(active[..., None], required, 0))
    return promised, eligible, minimums
