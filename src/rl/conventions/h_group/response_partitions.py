# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Preserve response correlations using existing observer memberships."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import group_choices
from rl.conventions.h_group import mask_reductions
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
    """Separate the current response witness from the remaining explanations.

    Args:
        state: State after children inherited their parents' memberships.
        memberships: Accepted and residual child bits shaped [B, V, 2].
        supports: Response prescriptions on current parent rows [B, V, R].
        keys: Original clue-group keys shaped [B, R].
        chosen: First remaining witness group for each parent [B, V].

    Returns:
        State separating this witness from the still-pending disjunction.
    """
    # Clear only newly allocated children, then rebuild their route memberships.
    allocated = mask_reductions.union(
        mask_reductions.union(memberships, axis=2), axis=1
    )
    routes = state.route_variant_bits & ~allocated[:, None]

    def retain(child, bits):
        """Keep this group's response or defer to a later witnessing group.

        Args:
            child: Zero for the accepted witness, one for the residual child.
            bits: Route membership bits accumulated for earlier children.

        Returns:
            Route memberships including this side of the partition.
        """
        # Exclude earlier groups even when their first-witness branch was infeasible.
        # Those exclusions must survive after public progress changes constraints.
        current = keys[:, None] == chosen[..., None]
        later = keys[:, None] > chosen[..., None]
        accepted = later | (current & supports) | (~current & ~supports)
        residual = later | ~supports
        keep = jnp.where(child == 0, accepted, residual)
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
        witnesses: Proven feasible first-witness group rows [B, V, R].
        enabled: Complete accepted response proofs shaped [B, V].

    Returns:
        Boolean flags on the original observer rows [B, V].
    """
    # If one whole group already requires this response, marginal pruning is exact.
    membership = observer_state.variant_membership(
        state.route_variant_bits, supporting.shape[1]
    )
    keys = jnp.broadcast_to(group_choices.group_keys(state)[:, None], supporting.shape)
    other = mask_reductions.lookup(
        keys, (membership & ~supporting).astype(jnp.uint32), keys
    )
    compulsory = jnp.any(membership & supporting & (other == 0), axis=-1)
    return enabled & ~compulsory & (jnp.sum(witnesses, axis=-1) > 1)


def _split_pending(carry, supporting, witnesses, keys):
    """Accept the first remaining witness and carry its residual alternatives.

    Args:
        carry: Current state, original parents, pending rows, and passed keys.
        supporting: Response prescriptions on original rows [B, V, R].
        witnesses: Feasible first-witness group rows on those coordinates.
        keys: Original clue-group keys shaped [B, R].

    Returns:
        Updated state and mappings with only residual children still pending.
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

    # Only two children per pending row are materialized, regardless of route count.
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
    """Split response disjunctions with a bounded two-child working set.

    Args:
        state: State after removing individually unsupported explanations.
        supporting: Original response prescriptions shaped [B, V, R].
        witnesses: Proven feasible first-witness group rows [B, V, R].
        enabled: Complete accepted response proofs shaped [B, V].

    Returns:
        Allocated state and original parent indices. Failed games set overflow;
        the caller restores their complete original response state atomically.
    """
    # The original proofs remain shared while each residual accepts its next group.
    pending = _parents_needing_partitions(state, supporting, witnesses, enabled)
    pending &= ~state.capacity_overflow[:, None]
    parents = jnp.broadcast_to(jnp.arange(supporting.shape[1]), pending.shape)
    passed = jnp.full(pending.shape, -1, dtype=jnp.int32)
    keys = group_choices.group_keys(state)
    result = jax.lax.while_loop(
        lambda carry: jnp.any(carry[2]),
        lambda carry: _split_pending(carry, supporting, witnesses, keys),
        (state, parents, pending, passed),
    )
    return result[0], result[1]
