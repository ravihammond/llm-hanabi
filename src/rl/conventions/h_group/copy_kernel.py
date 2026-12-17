# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Read each concealed supplier once for all four targets of an owner."""

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import gpu as plgpu
import jax.numpy as jnp

from . import duplicates
from .matching_kernel import union


def _crowded(room, allowed, committed, members, total, words, identities):
    """Check each distinct and potentially exhausted hidden domain only once.

    Args:
        room: Target and identity pairs passing direct copy limits.
        allowed: Independent hidden positions after charging the suppliers.
        committed: Current physical debt for each target and identity.
        members: Equal-domain membership words for all eight hidden slots.
        total: Number of available copies across each domain.
        words: Supported identity words in hidden hand order.
        identities: One identity bit per lane.

    Returns:
        Target and identity pairs that also satisfy the collective copy limit.
    """
    # Every surviving debt is bounded by the available copies of one identity.
    # No domain can fail if its total covers that debt and every member slot.
    slots = jnp.uint32(1) << jnp.arange(8, dtype=jnp.uint32)
    first = members & (jnp.uint32(0) - members)
    size = jax.lax.population_count(members.astype(jnp.int32))
    limit = jnp.max(jnp.max(jnp.where(room, committed, 0), 1), 0)
    tight = (first == slots) & (words != 0) & ~duplicates.singleton(words)
    pending = union(jnp.where(tight & (total < size + limit), slots, 0), 0)

    def test(_, state):
        """Apply one representative's exact occupancy bound to all targets."""
        # The lowest outstanding position uniquely identifies the member set.
        remaining, eligible = state
        bit = remaining & (jnp.uint32(0) - remaining)
        selected = slots == bit
        affected = union(jnp.where(selected, words, 0), 0)
        group = union(jnp.where(selected, members, 0), 0)
        capacity = jnp.sum(jnp.where(selected, total, 0))
        occupancy = jax.lax.population_count((allowed & group).astype(jnp.int32))
        enough = committed + occupancy <= capacity
        return remaining ^ bit, eligible & (enough | ((identities[None, :] & affected) == 0))

    count = jax.lax.population_count(pending.astype(jnp.int32))
    return jax.lax.fori_loop(0, count, test, (pending, room))[1]


def _kernel(fields, frame, targets, output):
    """Read all four targets and every identity from one original owner scope.

    Args:
        fields: Physical capacity and all independent supplier evidence.
        frame: Concealed slots and their occupancy, in owner-first order.
        targets: Four positions whose duplicate words are requested.
        output: One independently qualified identity mask per target.
    """
    # A warp covers all twenty physical cards and twenty-five identities.
    # The shared rule keeps padded positions out of every decision.
    slots = jnp.arange(4)
    hand = tuple(value[jnp.arange(8)] for value in frame)
    lanes = jnp.arange(32)
    output[slots] = duplicates._coverage(
        fields, targets[slots], hand, lanes, lanes, union, _crowded)


def project(fields, frame, targets):
    """Evaluate four requested owner positions with the same supplier inputs.

    Args:
        fields: Original physical and convention evidence in this scope.
        frame: Concealed positions and occupancy shared with cohort matching.
        targets: Four requested positions in physical hand order.

    Returns:
        All four independent duplicate answers in requested order.
    """
    # The caller maps the original game, observer and owner axes together.
    call = pl.pallas_call(
        _kernel, out_shape=jax.ShapeDtypeStruct((4,), jnp.uint32), grid=(1,),
        compiler_params=plgpu.TritonCompilerParams(num_warps=1, num_stages=1),
        name="hsm_copy_projection")
    return call(fields, frame, targets)
