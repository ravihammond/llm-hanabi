"""Action-local lowering into the private shared SolverPlan."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ..contract import HSMEvaluationRequest, MAX_HAND_SIZE
from .boundary import BoundaryPlan


@struct.dataclass
class SolverPlan:
    """Minimal physical and semantic program for one candidate action."""

    active: jnp.ndarray
    candidate_identity_mask: jnp.ndarray
    remaining_identity_counts: jnp.ndarray
    unlicensed_play: jnp.ndarray


def compile_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> SolverPlan:
    """Lower one Boundary-0 candidate without retaining sibling actions."""

    action = action_id.astype(jnp.int32)
    hand_size = boundary.hand_size.astype(jnp.int32)
    slot = action - hand_size
    safe_slot = jnp.clip(slot, 0, MAX_HAND_SIZE - 1)
    is_play = (slot >= 0) & (slot < hand_size)
    action_legal = request.legal_action_mask[
        jnp.clip(action, 0, request.legal_action_mask.size - 1)
    ]
    active = boundary.active & is_play & action_legal & boundary.hand_valid[safe_slot]
    return SolverPlan(
        active=active,
        candidate_identity_mask=jnp.where(
            active,
            boundary.candidate_identity_masks[safe_slot],
            jnp.asarray(0, dtype=jnp.uint32),
        ),
        remaining_identity_counts=boundary.remaining_identity_counts,
        # Boundary 0 has no accepted action that could establish a Play,
        # Prompt, or Finesse response for the actor.
        unlicensed_play=active,
    )
