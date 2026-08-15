"""Classify current Prompt/Finesse responses and Play readiness.

This relationship-owned slice turns established connections and obligations
into action-local response facts.  Play/Discard rules may consume those facts,
but do not reproduce the relationship formulas.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ...replay.preparation import PreparedReplayBoundary
from .obligations import current_obligation_candidate_card_ids, effective_gotten
from .schema import ObligationKind, Obligations, PlayConnections


@struct.dataclass
class ActionRelationshipFacts:
    """Relationship-owned facts for current plays and discards.

    Attributes:
        ready_play: Scalar ready-connection flag.
        prompt_follow: Scalar Prompt response flag.
        finesse_follow: Scalar Finesse response flag.
        effective_gotten_by_slot: Fixed-width literal-or-obligated
            gotten state; invalid hand slots are false.
    """

    ready_play: jnp.ndarray
    prompt_follow: jnp.ndarray
    finesse_follow: jnp.ndarray
    effective_gotten_by_slot: jnp.ndarray


def _ready_play_slot(
    boundary: PreparedReplayBoundary,
    connections: PlayConnections,
    slot: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether a ready Play Connection owns the selected card.

    Args:
        boundary: Prepared observer boundary containing public fireworks and
            the current actor's stable hand-card coordinates.
        connections: Durable relationship rows retained by relationship
            projection. Invalid rows and padded prerequisites are ignored.
        slot: Scalar HSM Hand Slot selected by the candidate play.

    Returns:
        Whether at least one retained connection for the selected Stable Card
        has every ordered prerequisite fulfilled by public fireworks.
    """

    identity_axis = jnp.arange(25, dtype=jnp.int16)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    prerequisite_possible = (
        connections.prerequisite_identity_masks[:, :, None]
        & identity_bits[None, None, :]
    ) != 0
    identity_fulfilled = (
        boundary.replay.fireworks[
            boundary.replay.target_boundary,
            identity_axis // 5,
        ]
        > identity_axis % 5
    )
    prerequisite_fulfilled = jnp.all(
        ~prerequisite_possible | identity_fulfilled[None, None, :],
        axis=2,
    )
    prerequisite_axis = jnp.arange(connections.prerequisite_identity_masks.shape[1])
    prerequisite_valid = (
        prerequisite_axis[None, :] < connections.prerequisite_count[:, None]
    )
    ready_connection = connections.valid & jnp.all(
        ~prerequisite_valid | prerequisite_fulfilled,
        axis=1,
    )
    return jnp.any(
        ready_connection & (connections.focus_card_id == boundary.hand_card_ids[slot])
    )


def classify_current_relationships(
    boundary: PreparedReplayBoundary,
    connections: PlayConnections,
    obligations: Obligations,
    *,
    slot: jnp.ndarray,
    active: jnp.ndarray,
    is_play: jnp.ndarray,
) -> ActionRelationshipFacts:
    """Project durable current response and effective-gotten facts once.

    Args:
        boundary: Prepared observer boundary for the current actor. Relationship
            evaluation reads public progress and stable card coordinates, never
            the actor's hidden physical identity.
        connections: Exact-solve-ready Play Connection rows owned by this
            relationship slice.
        obligations: Exact-solve-ready Prompt/Finesse obligation rows owned by
            this relationship slice.
        slot: Scalar HSM Hand Slot selected by the candidate action.
        active: Whether the candidate is authority-legal and owns a valid slot.
        is_play: Whether the candidate is a Play rather than a Discard.

    Returns:
        Relationship facts for one candidate. ``effective_gotten_by_slot`` is
        a fixed ``MAX_HAND_SIZE`` mask; response flags are scalars. Invalid and
        padded relationship rows cannot contribute.
    """

    current_candidate = current_obligation_candidate_card_ids(
        obligation_valid=obligations.valid,
        obligation_candidate_card_ids=obligations.candidate_card_ids,
        obligation_current_candidate_index=obligations.current_candidate_index,
    )
    selected_obligation = (
        active
        & is_play
        & obligations.valid
        & (obligations.owner_player == boundary.actor)
        & (current_candidate == boundary.hand_card_ids[slot])
    )
    effective_gotten_by_card = effective_gotten(
        boundary.replay.literal_gotten_before[boundary.replay.target_boundary],
        obligation_valid=(
            obligations.valid & (obligations.owner_player == boundary.actor)
        ),
        obligation_kind=obligations.kind,
        obligation_candidate_card_ids=obligations.candidate_card_ids,
        obligation_current_candidate_index=obligations.current_candidate_index,
    )
    safe_card_ids = jnp.clip(
        boundary.hand_card_ids,
        0,
        effective_gotten_by_card.size - 1,
    )
    return ActionRelationshipFacts(
        ready_play=active & is_play & _ready_play_slot(boundary, connections, slot),
        prompt_follow=jnp.any(
            selected_obligation & (obligations.kind == int(ObligationKind.PROMPT))
        ),
        finesse_follow=jnp.any(
            selected_obligation & (obligations.kind == int(ObligationKind.FINESSE))
        ),
        effective_gotten_by_slot=(
            effective_gotten_by_card[safe_card_ids] & boundary.cell_valid
        ),
    )
