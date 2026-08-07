"""Physical feasibility enumeration for one private SolverPlan."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ..contract import NUM_IDENTITIES
from .plan import SolverPlan


@struct.dataclass
class WorldFold:
    """Semantic facts folded directly across feasible physical worlds."""

    feasible: jnp.ndarray
    every_world_unlicensed_play: jnp.ndarray


def fold_feasible_worlds(plan: SolverPlan) -> WorldFold:
    """Enumerate the selected card's exact feasible identity worlds once."""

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
