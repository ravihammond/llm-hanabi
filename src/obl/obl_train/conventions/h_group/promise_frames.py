# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Build card restrictions for an observer and a modeled player.

Use conditioned_frames to combine literal card possibilities with stored
convention meanings. Count visible useful cards outside the two hands, then
return the remaining card possibilities and copy limits. Shapes use B games, V
observer variants, P modeled players, and H hand slots.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group import copy_grounding
from obl.obl_train.conventions.h_group import hsm_types


class AssignmentFrames(NamedTuple):
    """Store card possibilities and copy counts for two hands.

    Put the outer observer's cards in the first H positions and the modeled
    player's cards in the next H positions. Leave the second half unused when
    they are the same player. Keep the physical-copy counts remaining after
    accounting for other visible hands.

    Attributes:
        domains: Packed domains shaped [B, observers_or_variants, P, 2H].
        valid: Present-card flags with the same shape as domains.
        capacities: Remaining physical copies shaped [B, observers_or_variants,
            P, 25], excluding visible hands outside each joint frame.
        outer_cards: Outer-hand Stable Card IDs shaped [B,
            observers_or_variants, P, H], repeated across the modeled-owner
            axis.
        owner_cards: Modeled-owner Stable Card IDs with the outer_cards shape.
        distinct: Whether outer and modeled owners differ, shaped [B,
            observers_or_variants, P].
    """

    domains: jax.Array
    valid: jax.Array
    capacities: jax.Array
    outer_cards: jax.Array
    owner_cards: jax.Array
    distinct: jax.Array


def gather_owner(values: jax.Array, owner: jax.Array) -> jax.Array:
    """Read one modeled player from each game and observer variant.

    Use the supplied player indices to select the third array axis. If there is
    one index per game, repeat it for every variant; otherwise use the separate
    index supplied for each variant.

    Args:
        values: Frame data shaped [B, V, P, ...].
        owner: Valid modeled-owner indices shaped [B] or [B, V].

    Returns:
        Data shaped [B, V, ...], selecting owner on the third axis.
    """
    batch_size, variant_count = values.shape[:2]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    variant = jnp.arange(variant_count, dtype=jnp.int32)[None, :]
    selected = (
        jnp.broadcast_to(owner[:, None], (batch_size, variant_count))
        if owner.ndim == 1
        else owner
    )
    return values[batch, variant, selected]


def _promise_capacity(
    raw: hsm_types.PromiseProjection,
    physical_domains: jax.Array,
    outer: jax.Array,
    distinct: jax.Array,
    unreachable: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Count useful-card promises outside the two modeled hands.

    Count the exact visible cards that already promise a useful copy, leaving
    out both modeled hands. Subtract these counts from the one-useful-copy
    limit. Reject cases with visible duplicates or with promised cards that
    disagree with their allowed identities or the public board.

    Args:
        raw: Promise constraints with card fields shaped [B, V, P, H].
        physical_domains: Exact physical identity masks shaped [B, P, H].
        outer: Outer-observer indices shaped [B, V].
        distinct: Different-outer-and-owner flags shaped [B, V, P].
        unreachable: Publicly unusable identity masks shaped [B].

    Returns:
        A tuple (capacity, feasible, visible). Capacity and visible useful-copy
        counts have shape [B, V, P, 25]; feasible has shape [B, V, P] and
        rejects duplicate visible promises or promises contradicting
        physical/public facts.
    """
    exact = physical_domains[..., None] == hsm_types.IDENTITY_BITS
    counts = jnp.sum(
        raw.promised[..., None] & exact[:, None], axis=3, dtype=jnp.int8
    )
    total = jnp.sum(counts, axis=2, dtype=jnp.int8)
    outer_counts = gather_owner(counts, outer)
    visible = total[:, :, None] - outer_counts[:, :, None]
    visible -= jnp.where(distinct[..., None], counts, jnp.int8(0))
    physical_allowed = (raw.local_masks & physical_domains[:, None]) != 0
    useful = (physical_domains[:, None] & unreachable[:, None, None, None]) == 0
    invalid = raw.promised & ~(physical_allowed & useful)
    invalid_by_owner = jnp.any(invalid, axis=3).astype(jnp.int8)
    visible_invalid = jnp.sum(invalid_by_owner, axis=2, dtype=jnp.int8)
    visible_invalid = (
        visible_invalid[:, :, None]
        - gather_owner(invalid_by_owner, outer)[:, :, None]
    )
    visible_invalid -= jnp.where(distinct, invalid_by_owner, jnp.int8(0))
    feasible = jnp.all(visible <= 1, axis=3) & (visible_invalid == 0)
    capacity = jnp.maximum(jnp.int8(1) - visible, jnp.int8(0))
    return capacity, feasible, visible


def conditioned_frames(
    state: hsm_types.HSMState,
    grid: AssignmentFrames,
    literal: copy_grounding.GroundedDomains,
    raw: hsm_types.PromiseProjection,
    trash: jax.Array,
    physical_domains: jax.Array,
    unreachable: jax.Array,
    omitted_card_ids: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Combine literal card possibilities with stored promises.

    Read the outer observer's card restrictions and apply its hand guards,
    except for an omitted target. Join them with the modeled player's
    restrictions and remove Trash identities from promised useful cards. Count
    outside visible promises to update the useful-copy limits and required
    counts.

    Args:
        state: Current state whose first V observer variants match grid.
        grid: Literal joint frames with domains shaped [B, V, P, 2H].
        literal: Exact literal grounding for the same frames.
        raw: Compiled promises with hand fields shaped [B, V, P, H].
        trash: Packed unusable identities broadcastable to [B, V, P].
        physical_domains: Exact physical identity masks shaped [B, P, H].
        unreachable: Publicly unusable identity masks shaped [B].
        omitted_card_ids: Optional Stable Card IDs shaped [B]; remove an omitted
            outer-hand card's guard restriction. Negative IDs omit nothing.

    Returns:
        A tuple (domains, promised, capacities, minimums, visible_feasible).
        Domains and promise flags have shape [B, V, P, 2H]; useful-copy
        capacities and lower bounds have shape [B, V, P, 25]; visible
        feasibility has shape [B, V, P]. Caller-owned state and constraints
        remain unchanged.
    """
    batch_size, variants, owners = grid.owner_cards.shape[:3]
    outer = state.variant_outer[:, :variants]
    batch = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    variant = jnp.arange(variants, dtype=jnp.int32)[None, :]
    safe_outer = jnp.clip(outer.astype(jnp.int32), 0, owners - 1)
    outer_local = raw.local_masks[batch, variant, safe_outer]
    guards = state.variant_guard_masks[:, :variants]
    if omitted_card_ids is not None:
        target = grid.outer_cards[:, :, 0] == omitted_card_ids[:, None, None]
        target &= omitted_card_ids[:, None, None] >= 0
        guards = jnp.where(target, hsm_types.FULL_IDENTITY_MASK, guards)
    outer_local &= guards
    outer_local = jnp.broadcast_to(
        outer_local[:, :, None], grid.outer_cards.shape
    )
    local = jnp.concatenate((outer_local, raw.local_masks), axis=-1)
    outer_promised = raw.promised[batch, variant, safe_outer]
    outer_promised = jnp.broadcast_to(
        outer_promised[:, :, None], grid.outer_cards.shape
    )
    promised = jnp.concatenate((outer_promised, raw.promised), axis=-1)
    eligible = literal.identity_masks & local
    domains = eligible & jnp.where(
        promised, ~trash[..., None], jnp.bitwise_not(jnp.uint32(0))
    )
    promise_capacities, visible_feasible, visible = _promise_capacity(
        raw, physical_domains, safe_outer, grid.distinct, unreachable
    )
    promise_minimums = jnp.maximum(
        raw.promise_minimums[:, :, None] - visible, jnp.int8(0)
    )
    return (
        domains,
        promised,
        promise_capacities,
        promise_minimums,
        visible_feasible,
    )
