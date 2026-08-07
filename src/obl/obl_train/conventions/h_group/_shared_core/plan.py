"""Lower one Boundary-0 candidate into the private shared ``SolverPlan``.

Canonical play IDs occupy the hand-sized block after discards. The lowering
keeps one selected packed identity domain and restores its copy when singleton
Observer-Legal Evidence already removed that card from deck multiplicities.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ..contract import HSMEvaluationRequest, MAX_HAND_SIZE, NUM_IDENTITIES
from .boundary import BoundaryPlan


@struct.dataclass
class SolverPlan:
    """Minimal physical and semantic program for one candidate action.

    Attributes:
        active: Whether this legal action is owned by the Boundary-0 tracer.
        candidate_identity_mask: Packed feasible identities for the played card.
        remaining_identity_counts: Copies available to the selected card.
        unlicensed_play: Whether the action lacks a historical play response.
    """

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
    candidate_identity_mask = jnp.where(
        active,
        boundary.candidate_identity_masks[safe_slot],
        jnp.asarray(0, dtype=jnp.uint32),
    )
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.asarray(1, dtype=jnp.uint32), identity_axis)
    # Boundary preparation consumes every singleton domain. Restore the selected
    # card because it is the variable whose feasible worlds this plan enumerates.
    selected_singleton = candidate_identity_mask == identity_bits
    return SolverPlan(
        active=active,
        candidate_identity_mask=candidate_identity_mask,
        remaining_identity_counts=(
            boundary.remaining_identity_counts + selected_singleton.astype(jnp.int8)
        ),
        # Boundary 0 has no accepted action that could establish a Play,
        # Prompt, or Finesse response for the actor.
        unlicensed_play=active,
    )
