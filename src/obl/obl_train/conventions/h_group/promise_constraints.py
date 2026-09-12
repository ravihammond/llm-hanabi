# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Apply rules for cards that may supply a required play.

Use apply_supplier_group to mark candidate cards as useful, limit which cards
may supply the required identity, and set the required copy count. It handles
Prompt and established Play groups and returns new arrays. The last card axis
holds the cards being checked; identity counts have 25 entries.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import hsm_types


def _supplier_group_active(
    promised: jax.Array,
    candidate: jax.Array,
    candidate_valid: jax.Array,
    candidate_promised: jax.Array | None,
    kinds: jax.Array,
    active: jax.Array,
) -> jax.Array:
    """Choose which supplier groups add a useful-card requirement.

    Keep active Prompt groups. Keep an active established Play group only when
    every retained candidate already has a useful-card promise. Read those
    promises from the supplied candidate flags when available, or from the cards
    being checked otherwise.

    Args:
        promised: Useful-promise flags with shape [..., frame_cards].
        candidate: Group membership on the same frame-card coordinates.
        candidate_valid: Retained supplier flags with shape [..., candidates].
        candidate_promised: Optional existing promise flags on supplier
            coordinates; when absent, determine existing promises from
            frame-card coordinates.
        kinds: Connection role for each leading coordinate.
        active: Whether each leading coordinate's connection stage applies.

    Returns:
        A Boolean array over leading coordinates. Prompt groups apply directly;
        established Play groups require every retained supplier to be promised.
    """
    existing_suppliers = (
        jnp.all(~candidate | promised, axis=-1)
        if candidate_promised is None
        else jnp.all(~candidate_valid | candidate_promised, axis=-1)
    )
    supplier_mask = active & (
        (kinds == int(hsm_types.RouteKind.PROMPT))
        | ((kinds == int(hsm_types.RouteKind.PLAY)) & existing_suppliers)
    )
    return supplier_mask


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
    """Add the useful-card requirements of one supplier group.

    Find the candidate cards, mark them as useful, and keep the required
    identity out of other useful cards. Raise the required copy count to at
    least one for each required identity. If a candidate is omitted, skip that
    group requirement but keep the other candidates useful.

    Args:
        promised: Useful-promise flags shaped [..., frame_cards].
        eligible: Packed useful identities on the same frame-card coordinates.
        minimums: Required useful-copy counts shaped [..., 25].
        frame_cards: Stable Card IDs shaped [..., frame_cards].
        candidate_cards: Supplier Stable Card IDs shaped [..., candidates].
        candidate_valid: Retained suppliers on candidate_cards coordinates.
        required_mask: Packed prerequisite identity per leading coordinate.
        active: Whether each leading coordinate's connection stage applies.
        kinds: RouteKind value per leading coordinate.
        candidate_promised: Optional existing promise flags for every supplier,
            including visible suppliers outside the frame; otherwise use
            promised.
        omitted_card_ids: Optional target Stable Card ID per leading coordinate;
            a negative value omits nothing.

    Returns:
        A tuple (promised, eligible, minimums, applies) with updated constraints
        and the effective group mask. Omitting a target disables its
        supplier-group lower bound while preserving other candidates' useful
        promises. Inputs retain their values; updates are returned as new JAX
        arrays.
    """
    candidate = jnp.any(
        (frame_cards[..., :, None] == candidate_cards[..., None, :])
        & candidate_valid[..., None, :],
        axis=-1,
    )
    supplier_mask = _supplier_group_active(
        promised, candidate, candidate_valid, candidate_promised, kinds, active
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
        hsm_types.FULL_IDENTITY_MASK,
        jnp.bitwise_not(required_mask)[..., None],
    )
    eligible &= jnp.where(applies, allowed, hsm_types.FULL_IDENTITY_MASK)
    required = (
        (required_mask[..., None] & hsm_types.IDENTITY_BITS) != 0
    ).astype(jnp.int8)
    minimums = jnp.maximum(minimums, jnp.where(applies, required, 0))
    return promised, eligible, minimums, supplier_mask
