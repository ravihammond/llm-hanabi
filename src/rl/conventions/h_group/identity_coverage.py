# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Prove identity coverage using exclusions in the shared assignment solver."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions


def exclusion_domains(domains, source_masks, identity_bits, target=None):
    """Remove queried identities from independent sources, optionally pinning a target.

    Args:
        domains: Card domains with any leading query axes.
        source_masks: Independently supported source identities on card axes.
        identity_bits: One queried identity bit per leading query coordinate.
        target: Optional Boolean target positions on card axes.

    Returns:
        Restricted domains for the same complete assignment question.
    """
    # A target never supplies its own coverage evidence.
    sources = (source_masks & identity_bits[..., None]) != 0
    if target is not None:
        sources &= ~target
        domains &= jnp.where(target, identity_bits[..., None], hsm_types.FULL_IDENTITY_MASK)
    return domains & jnp.where(sources, ~identity_bits[..., None], hsm_types.FULL_IDENTITY_MASK)


def weak_sources(state, grid, raw, physical, owner):
    """Locate weak positive sources in a joint frame and its visible hands.

    Args:
        state: Observer seats and current hands.
        grid: Outer-first joint hand geometry with a singleton modeled owner.
        raw: Positive records compiled for this exact choice and omission.
        physical: Observer-visible physical identities [B, P, H].
        owner: Absolute modeled-owner seat.

    Returns:
        Hidden source masks [B, V, 1, C] and visible source identities [B, V, 1].
    """
    # Strong records already participate in the proven useful-copy shortcut.
    masks = raw.reason_masks[..., int(hsm_types.CardNoteKind.GOOD_TOUCH)]
    masks = jnp.where(raw.promised, jnp.uint32(0), masks)
    outer = state.variant_outer[:, :masks.shape[1]]
    safe_outer = jnp.maximum(outer, 0)
    batch = jnp.arange(masks.shape[0])[:, None]
    variants = jnp.arange(masks.shape[1])[None]
    hidden = jnp.concatenate((
        masks[batch, variants, safe_outer][:, :, None],
        masks[:, :, owner, None],
    ), axis=-1)
    players = jnp.arange(masks.shape[2])
    visible = (players[None, None] != outer[..., None]) & (players != owner)
    visible_masks = jnp.where(visible[..., None], masks & physical[:, None], 0)
    visible_masks = mask_reductions.union(mask_reductions.union(visible_masks, -1), -1)
    return jnp.where(grid.valid, hidden, 0), visible_masks[..., None]


def refine_absence(
    domains, valid, capacities, promised, promise_capacities, minimums,
    feasible, matching, target, baseline, weak_masks, visible_weak,
    publicly_useful_bits,
):
    """Refine strong-copy absence support with exact weak-positive exclusions.

    Args:
        domains: Complete-choice card domains [..., C].
        valid: Occupied positions on the same card axes.
        capacities: Physical-copy bounds [..., 25].
        promised: Strong useful-copy flags [..., C].
        promise_capacities: Remaining strong-copy bounds [..., 25].
        minimums: Required strong-copy counts [..., 25].
        feasible: Complete ordinary frame feasibility [...].
        matching: Ordinary assignment used only as a repair seed [..., C].
        target: Queried card positions [..., C].
        baseline: Absence support proven by the strong-copy residual graph [...].
        weak_masks: Other independent weak-positive source identities [..., C].
        visible_weak: Exact visible weak-positive identities [...].
        publicly_useful_bits: Packed publicly live identities on frame axes.

    Returns:
        Identity support with a complete explanation lacking another positive copy.
    """
    # Visible weak copies refute absence without changing strong-copy capacities.
    baseline &= ~visible_weak
    relevant = baseline & mask_reductions.union(jnp.where(target, 0, weak_masks), -1)
    sources = jnp.where(promised, domains, weak_masks)

    def exclude(identity, result):
        """Solve one identity-conditioned absence question when weak sources matter.

        Args:
            identity: Identity index from the fixed identity universe.
            result: Accumulated absence support on original frame coordinates.

        Returns:
            Support with this identity removed only when no assignment survives.
        """
        # Ask only about identities for which a weak source could change absence.
        bit = hsm_types.IDENTITY_BITS[identity]
        enabled = feasible & ((relevant & bit) != 0)
        bits = jnp.broadcast_to(bit, feasible.shape)
        restricted = exclusion_domains(domains, sources, bits, target)

        def repair():
            """Check the restricted frame with all original copy constraints.

            Returns:
                Whether each restricted frame has a complete assignment.
            """
            # Reuse the original witness, then repair every affected card.
            return copy_grounding.repair_grounding(
                restricted, valid, capacities, enabled, matching,
                max_repairs=domains.shape[-1], promised=promised,
                promise_capacities=promise_capacities, promise_minimums=minimums,
                publicly_useful_bits=publicly_useful_bits,
            ).feasible

        possible = jax.lax.cond(jnp.any(enabled), repair, lambda: jnp.zeros_like(enabled))
        return result & jnp.where(enabled & ~possible, ~bit, hsm_types.FULL_IDENTITY_MASK)

    return jax.lax.cond(
        jnp.any(relevant != 0),
        lambda: jax.lax.fori_loop(0, hsm_types.NUM_IDENTITIES, exclude, baseline),
        lambda: baseline,
    )
