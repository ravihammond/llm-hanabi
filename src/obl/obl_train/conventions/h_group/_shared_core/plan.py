"""Lower one literal-history candidate into the private shared ``SolverPlan``.

Canonical play IDs occupy the hand-sized block after discards. The lowering
keeps the boundary's one canonical physical-domain and multiplicity invariant.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ..contract import HSMEvaluationRequest, MAX_HAND_SIZE
from .boundary import BoundaryPlan
from .physical import PhysicalDomains


@struct.dataclass
class SolverPlan:
    """Minimal physical and semantic program for one candidate action.

    Attributes:
        active: Whether this legal action is owned by the clue-free tracer.
        physical: Exact domains and indistinguishable-copy multiplicities for
            every active card cell.
        unlicensed_play: Whether the action lacks a historical play response.
    """

    active: jnp.ndarray
    physical: PhysicalDomains
    unlicensed_play: jnp.ndarray


def compile_action(
    boundary: BoundaryPlan,
    request: HSMEvaluationRequest,
    action_id: jnp.ndarray,
) -> SolverPlan:
    """Lower one candidate without retaining sibling actions."""

    action = action_id.astype(jnp.int32)
    hand_size = boundary.hand_size.astype(jnp.int32)
    slot = action - hand_size
    safe_slot = jnp.clip(slot, 0, MAX_HAND_SIZE - 1)
    is_play = (slot >= 0) & (slot < hand_size)
    action_legal = request.legal_action_mask[
        jnp.clip(action, 0, request.legal_action_mask.size - 1)
    ]
    active = (
        boundary.active
        & is_play
        & action_legal
        & boundary.physical.cell_valid[safe_slot]
    )
    return SolverPlan(
        active=active,
        physical=boundary.physical,
        # Active plans contain no clue transition that could establish a Play,
        # Prompt, or Finesse response for the actor.
        unlicensed_play=active,
    )
