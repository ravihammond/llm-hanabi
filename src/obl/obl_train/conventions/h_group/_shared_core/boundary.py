"""Observer-relative boundary preparation for the private shared analyzer."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ..archive import ObserverReplayProjection
from ..contract import HSMEvaluationRequest, MAX_CARDS, NUM_IDENTITIES


@struct.dataclass
class BoundaryPlan:
    """Action-independent physical input prepared once for one observer."""

    active: jnp.ndarray
    hand_size: jnp.ndarray
    hand_valid: jnp.ndarray
    candidate_identity_masks: jnp.ndarray
    remaining_identity_counts: jnp.ndarray


def prepare_boundary(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
) -> BoundaryPlan:
    """Prepare the Boundary-0 observer view without exposing physical truth."""

    actor = projection.current_player[request.target_boundary]
    hand_card_ids = projection.hand_card_ids[request.target_boundary, actor]
    hand_valid = hand_card_ids >= 0
    safe_card_ids = jnp.clip(hand_card_ids, 0, MAX_CARDS - 1)
    candidate_masks = jnp.where(
        hand_valid,
        projection.card_identity_mask[safe_card_ids],
        jnp.asarray(0, dtype=jnp.uint32),
    )

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.asarray(1, dtype=jnp.uint32), identity_axis)
    domains = projection.card_identity_mask
    singleton = (domains != 0) & ((domains & (domains - 1)) == 0)
    visible_identity = domains[:, None] == identity_bits[None, :]
    visible_counts = jnp.sum(
        singleton[:, None] & visible_identity,
        axis=0,
        dtype=jnp.int8,
    )
    standard_counts = jnp.tile(
        jnp.asarray((3, 2, 2, 2, 1), dtype=jnp.int8),
        5,
    )
    return BoundaryPlan(
        active=(request.target_boundary == 0)
        & (request.evidence_boundary == 0)
        & (actor == request.perspective_player)
        & ~projection.terminal[0],
        hand_size=projection.hand_size,
        hand_valid=hand_valid,
        candidate_identity_masks=candidate_masks,
        remaining_identity_counts=jnp.maximum(standard_counts - visible_counts, 0),
    )
