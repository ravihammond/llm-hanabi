"""Prepare the canonical observer-relative input for shared H-Group semantics."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ..archive import ObserverReplayProjection
from ..contract import (
    HSMEvaluationRequest,
    MAX_BOUNDARIES,
    MAX_CARDS,
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
    ActionKind,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from .physical import CardinalityRelations, PhysicalDomains


@struct.dataclass
class BoundaryPlan:
    """Action-independent literal and grounded input for one observer.

    Attributes:
        replay: Privacy-safe public chronology for the requested evidence prefix,
            including the single prepared representation of clue-touch chronology
            and per-recipient positive/negative clue domains.
        active: Whether the first semantic tracer applies to this coordinate.
        actor: Seat acting at the target Replay Boundary.
        hand_size: Number of live HSM Hand Slots in the selected topology.
        hand_card_ids: Stable Card IDs in the actor's current hand.
        playable_identity_mask: Identities immediately playable at the target
            Replay Boundary.
        physical: Canonical Candidate Identity Masks, structural cell validity,
            and exact remaining copy multiplicities for the actor's hand.
    """

    replay: ObserverReplayProjection
    active: jnp.ndarray
    actor: jnp.ndarray
    hand_size: jnp.ndarray
    hand_card_ids: jnp.ndarray
    playable_identity_mask: jnp.ndarray
    physical: PhysicalDomains


def prepare_boundary(
    projection: ObserverReplayProjection,
    request: HSMEvaluationRequest,
) -> BoundaryPlan:
    """Prepare one fixed-shape plan without exposing hidden authority truth.

    The first semantic tracer is active only when the target actor is the outer
    observer, the target boundary is nonterminal, and no earlier clue could
    license the candidate play. Candidate domains and deck multiplicities use
    only Observer-Legal Evidence from ``projection``.

    Args:
        projection: Privacy-safe replay at the request's evidence coordinate.
        request: Target/evidence boundaries and selected observer perspective.

    Returns:
        Action-independent masks, chronology, and actor hand geometry prepared
        once for either retained workflow.
    """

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
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int16)
    hand_membership = jnp.any(
        hand_valid[None, :]
        & (card_axis[:, None] == safe_card_ids.astype(jnp.int16)[None, :]),
        axis=1,
    )
    visible_counts = jnp.sum(
        singleton[:, None] & ~hand_membership[:, None] & visible_identity,
        axis=0,
        dtype=jnp.int8,
    )
    standard_counts = jnp.asarray(
        STANDARD_IDENTITY_COPY_COUNTS,
        dtype=jnp.int8,
    )
    remaining_counts = standard_counts - visible_counts
    cell_valid = hand_valid & (
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.int8) < projection.hand_size
    )
    playable = (
        projection.fireworks[request.target_boundary, identity_axis // 5]
        == identity_axis % 5
    )
    playable_identity_mask = jnp.bitwise_or.reduce(
        jnp.where(playable, identity_bits, jnp.uint32(0))
    )
    transition_axis = jnp.arange(MAX_BOUNDARIES - 1, dtype=jnp.int16)
    prior_clue = (transition_axis < request.target_boundary) & (
        (projection.transition_action_kind == int(ActionKind.REVEAL_COLOR))
        | (projection.transition_action_kind == int(ActionKind.REVEAL_RANK))
    )
    return BoundaryPlan(
        replay=projection,
        active=(actor == request.perspective_player)
        & ~projection.terminal[request.target_boundary]
        & ~jnp.any(prior_clue),
        actor=actor,
        hand_size=projection.hand_size,
        hand_card_ids=hand_card_ids,
        playable_identity_mask=playable_identity_mask,
        physical=PhysicalDomains(
            identity_masks=candidate_masks,
            cell_valid=cell_valid,
            remaining_identity_counts=remaining_counts,
            cardinalities=CardinalityRelations(
                valid=jnp.ones((NUM_IDENTITIES,), dtype=jnp.bool_),
                cell_membership=jnp.broadcast_to(
                    cell_valid[None, :],
                    (NUM_IDENTITIES, MAX_HAND_SIZE),
                ),
                identity_masks=identity_bits,
                minimum_counts=jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8),
                maximum_counts=remaining_counts,
            ),
            fixed_evidence_feasible=jnp.all(
                (projection.card_birth_boundary < 0) | (domains != 0)
            ),
        ),
    )
