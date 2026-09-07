"""Shared construction of trusted useful-copy assignment frames."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .copy_grounding import GroundedDomains
from .types import FULL_IDENTITY_MASK, IDENTITY_BITS, HSMState, _PromiseProjection


class AssignmentFrames(NamedTuple):
    """Physical assignment frames indexed by observer or observer variant."""

    domains: jax.Array
    valid: jax.Array
    capacities: jax.Array
    outer_cards: jax.Array
    owner_cards: jax.Array
    distinct: jax.Array


def _gather_owner(values: jax.Array, owner: jax.Array) -> jax.Array:
    """Gather one modeled-owner frame for each batch/variant coordinate."""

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
    raw: _PromiseProjection,
    physical_domains: jax.Array,
    outer: jax.Array,
    distinct: jax.Array,
    unreachable: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Consume capacity for exact promised cards visible outside each frame."""

    exact = physical_domains[..., None] == IDENTITY_BITS
    counts = jnp.sum(raw.promised[..., None] & exact[:, None], axis=3, dtype=jnp.int8)
    total = jnp.sum(counts, axis=2, dtype=jnp.int8)
    outer_counts = _gather_owner(counts, outer)
    visible = total[:, :, None] - outer_counts[:, :, None]
    visible -= jnp.where(distinct[..., None], counts, jnp.int8(0))
    physical_allowed = (raw.local_masks & physical_domains[:, None]) != 0
    useful = (physical_domains[:, None] & unreachable[:, None, None, None]) == 0
    invalid = raw.promised & ~(physical_allowed & useful)
    invalid_by_owner = jnp.any(invalid, axis=3).astype(jnp.int8)
    visible_invalid = jnp.sum(invalid_by_owner, axis=2, dtype=jnp.int8)
    visible_invalid = (
        visible_invalid[:, :, None] - _gather_owner(invalid_by_owner, outer)[:, :, None]
    )
    visible_invalid -= jnp.where(distinct, invalid_by_owner, jnp.int8(0))
    feasible = jnp.all(visible <= 1, axis=3) & (visible_invalid == 0)
    capacity = jnp.maximum(jnp.int8(1) - visible, jnp.int8(0))
    return capacity, feasible, visible


def _conditioned_frames(
    state: HSMState,
    grid: AssignmentFrames,
    literal: GroundedDomains,
    raw: _PromiseProjection,
    trash: jax.Array,
    physical_domains: jax.Array,
    unreachable: jax.Array,
    omitted_card_ids: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Build local semantic domains and joint useful-promise capacities."""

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
        guards = jnp.where(target, FULL_IDENTITY_MASK, guards)
    outer_local &= guards
    outer_local = jnp.broadcast_to(outer_local[:, :, None], grid.outer_cards.shape)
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
