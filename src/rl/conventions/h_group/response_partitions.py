# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve response correlations using existing observer memberships."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import route_state
from rl.conventions.h_group import observer_state


def parent_rows(memberships, variant_count):
    """Map allocated response children back to their original observer rows.

    Args:
        memberships: Allocated child bits shaped [B, V, G].
        variant_count: Width of the resulting observer table.

    Returns:
        Original parent indices shaped [B, variant_count].
    """
    # Unchanged rows keep their coordinates; each allocated child has one parent.
    slots = jnp.arange(variant_count, dtype=jnp.int32)
    bits = jnp.left_shift(jnp.uint32(1), slots.astype(jnp.uint32))
    original = jnp.broadcast_to(slots, (memberships.shape[0], variant_count))
    children = mask_reductions.union(memberships, axis=-1)

    def assign(parent, rows):
        """Assign one parent's allocated children to its original row.

        Args:
            parent: Original observer row.
            rows: Parent indices accumulated for all resulting slots.

        Returns:
            Parent indices including this parent's allocated children.
        """
        # Membership bits identify children without a parent-by-child tensor.
        belongs = (children[:, parent, None] & bits[None]) != 0
        return jnp.where(belongs, parent, rows)

    return jax.lax.fori_loop(0, memberships.shape[1], assign, original)


def _write_route_memberships(state, memberships, supports, keys, chosen):
    """Require this response group while preserving other groups' alternatives.

    Args:
        state: State after children inherited their parents' memberships.
        memberships: Accepted and residual child bits shaped [B, V, 2].
        supports: Response prescriptions on current parent rows [B, V, R].
        keys: Original clue-group keys shaped [B, R].
        chosen: First remaining witness group for each parent [B, V].

    Returns:
        State containing this sufficient reason and the pending explanations.
    """
    # Clear only newly allocated children, then rebuild their route memberships.
    allocated = mask_reductions.union(
        mask_reductions.union(memberships, axis=2), axis=1
    )
    routes = state.route_variant_bits & ~allocated[:, None]

    def retain(child, bits):
        """Keep this group's response or consider the next sufficient reason.

        Args:
            child: Zero for the accepted witness, one for the residual child.
            bits: Route membership bits accumulated for earlier children.

        Returns:
            Route memberships including this side of the partition.
        """
        # Reasons may overlap. Negating an earlier group's meaning would make a
        # recipient's hidden alternative an observer-world condition instead.
        current = keys[:, None] == chosen[..., None]
        accepted = ~current | supports
        keep = jnp.where(child == 0, accepted, jnp.ones_like(accepted))
        child_bits = memberships[:, :, child]
        # Intersect inherited bits so a route never enters an unrelated child.
        additions = mask_reductions.union(jnp.where(
            keep, child_bits[..., None], jnp.uint32(0)
        ), axis=1)
        return bits | (additions & state.route_variant_bits)

    return state.replace(route_variant_bits=jax.lax.fori_loop(
        0, 2, retain, routes
    ))


def _parents_needing_partitions(state, supporting, witnesses, enabled):
    """Find parents whose response disjunction still needs separate children.

    Args:
        state: State after removing individually unsupported explanations.
        supporting: Original prescriptions of the successful response [B, V, R].
        witnesses: Proven feasible explaining group rows [B, V, R].
        enabled: Complete accepted response proofs shaped [B, V].

    Returns:
        Boolean flags on the original observer rows [B, V].
    """
    # A compulsory group already expresses the event. Otherwise even one witness
    # must exclude its nonresponse alternatives; its sole child reuses the parent.
    membership = observer_state.variant_membership(
        state.route_variant_bits, supporting.shape[1]
    )
    other = route_state.group_membership(
        route_state.group_keys(state), membership & ~supporting
    )
    compulsory = jnp.any(membership & supporting & ~other, axis=-1)
    return enabled & ~compulsory & jnp.any(witnesses, axis=-1)


def _split_pending(carry, supporting, witnesses, keys):
    """Accept one sufficient response reason and carry the remaining reasons.

    Args:
        carry: Current state, original parents, pending rows, and passed keys.
        supporting: Response prescriptions on original rows [B, V, R].
        witnesses: Feasible explaining group rows on those coordinates.
        keys: Original clue-group keys shaped [B, R].

    Returns:
        Updated state and mappings with only unfinished children still pending.
    """
    state, parents, pending, passed = carry
    # Read original proofs through the parent map, never through newly used slots.
    supports = jnp.take_along_axis(supporting, parents[..., None], axis=1)
    remaining = jnp.take_along_axis(witnesses, parents[..., None], axis=1)
    remaining &= keys[:, None] > passed[..., None]
    chosen = jnp.min(jnp.where(
        remaining, keys[:, None], jnp.iinfo(jnp.int32).max
    ), axis=-1)
    valid = jnp.stack((
        jnp.any(remaining, axis=-1),
        jnp.any(remaining & (keys[:, None] > chosen[..., None]), axis=-1),
    ), axis=-1) & pending[..., None]

    # Each accepted child forces one reason. The pending child keeps all original
    # alternatives; only the iteration cursor advances to avoid repeating reasons.
    guards = jnp.broadcast_to(
        state.variant_guard_masks[:, :parents.shape[1], None],
        valid.shape + (state.variant_guard_masks.shape[-1],),
    )
    allocated, memberships = observer_state.split_all_variants_with_membership(
        state, partition_guard_masks=guards, partition_valid=valid,
        selected_parents=pending,
    )
    allocated = _write_route_memberships(
        allocated, memberships, supports, keys, chosen
    )
    origins = parent_rows(memberships, parents.shape[1])
    parents = jnp.take_along_axis(parents, origins, axis=1)
    passed = jnp.take_along_axis(
        jnp.where(pending, chosen, passed), origins, axis=1
    )

    # Accepted children are finished; only the residual children need another pass.
    residual = mask_reductions.union(memberships[..., 1], axis=1)
    bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(parents.shape[1], dtype=jnp.uint32)
    )
    pending = (residual[:, None] & bits[None]) != 0
    pending &= ~allocated.capacity_overflow[:, None]
    return allocated, parents, pending, passed


def preserve_correlations(state, supporting, witnesses, enabled):
    """Retain sufficient response reasons with a bounded two-child working set.

    Args:
        state: State after removing individually unsupported explanations.
        supporting: Original response prescriptions shaped [B, V, R].
        witnesses: Proven feasible explaining group rows [B, V, R].
        enabled: Complete accepted response proofs shaped [B, V].

    Returns:
        Allocated state and original parent indices. Failed games set overflow;
        the caller restores their complete original response state atomically.
    """
    # Overlapping sufficient reasons have exactly the original disjunction. Each
    # owner projection can retain other recipients' alternatives in every reason.
    pending = _parents_needing_partitions(state, supporting, witnesses, enabled)
    pending &= ~state.capacity_overflow[:, None]
    parents = jnp.broadcast_to(jnp.arange(supporting.shape[1]), pending.shape)
    passed = jnp.full(pending.shape, -1, dtype=jnp.int32)
    keys = route_state.group_keys(state)
    result = jax.lax.while_loop(
        lambda carry: jnp.any(carry[2]),
        lambda carry: _split_pending(carry, supporting, witnesses, keys),
        (state, parents, pending, passed),
    )
    return result[0], result[1]
