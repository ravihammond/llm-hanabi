"""Fold selected-card physical worlds for the Boundary-0 tracer.

Each set bit in the packed candidate domain denotes one physical world for the
worked behavior. Worlds with no remaining identity copy are infeasible, and an
empty feasible set never satisfies the universal semantic reduction.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ..contract import NUM_IDENTITIES
from .plan import SolverPlan


@struct.dataclass
class WorldFold:
    """Semantic facts folded directly across feasible physical worlds.

    Attributes:
        feasible: Whether at least one candidate identity has a remaining copy.
        every_world_unlicensed_play: Whether every feasible world is unlicensed.
    """

    feasible: jnp.ndarray
    every_world_unlicensed_play: jnp.ndarray


def fold_feasible_worlds(plan: SolverPlan) -> WorldFold:
    """Fold the selected card's exact feasible identity worlds once."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.asarray(1, dtype=jnp.uint32), identity_axis)
    world_valid = (
        plan.active
        & ((plan.candidate_identity_mask & identity_bits) != 0)
        & (plan.remaining_identity_counts > 0)
    )
    feasible = jnp.any(world_valid)
    return WorldFold(
        feasible=feasible,
        every_world_unlicensed_play=feasible
        & jnp.all(~world_valid | plan.unlicensed_play),
    )
