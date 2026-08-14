"""Current Prompt, Finesse, readiness, and retraction projection.

This relationship-owned slice turns established connections and obligations
into action-local response facts.  Play/Discard rules may consume those facts,
but do not reproduce the relationship formulas.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ...projections.semantic import HSMResult
from ...replay.limits import MAX_HAND_SIZE
from ...replay.preparation import PreparedReplayBoundary
from ..meaning import Classifier
from .connections import current_obligation_candidate_card_ids, effective_gotten
from .state import ObligationKind


@struct.dataclass
class SelectedRelationshipState:
    """Relationship state retained by the selected-action solve."""

    connection_valid: jnp.ndarray
    connection_focus_card_id: jnp.ndarray
    connection_prerequisite_count: jnp.ndarray
    connection_prerequisite_identity_masks: jnp.ndarray
    obligation_valid: jnp.ndarray
    obligation_kind: jnp.ndarray
    obligation_owner_player: jnp.ndarray
    obligation_candidate_card_ids: jnp.ndarray
    obligation_current_candidate_index: jnp.ndarray


@struct.dataclass
class CurrentRelationshipFacts:
    """Relationship-owned facts for one possible current play or discard."""

    ready_play: jnp.ndarray
    prompt_follow: jnp.ndarray
    finesse_follow: jnp.ndarray
    effective_gotten_by_slot: jnp.ndarray


def select_relationship_state(result: HSMResult) -> SelectedRelationshipState:
    """Retain only relationship state needed by a selected action."""

    connections = result.play_connections
    obligations = result.obligations
    return SelectedRelationshipState(
        connection_valid=connections.valid,
        connection_focus_card_id=connections.focus_card_id,
        connection_prerequisite_count=connections.prerequisite_count,
        connection_prerequisite_identity_masks=(
            connections.prerequisite_identity_masks
        ),
        obligation_valid=obligations.valid,
        obligation_kind=obligations.kind,
        obligation_owner_player=obligations.owner_player,
        obligation_candidate_card_ids=obligations.candidate_card_ids,
        obligation_current_candidate_index=obligations.current_candidate_index,
    )


def _ready_play_slot(
    boundary: PreparedReplayBoundary,
    state: SelectedRelationshipState,
    slot: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether a ready Play Connection owns the selected card."""

    identity_axis = jnp.arange(25, dtype=jnp.int16)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
    prerequisite_possible = (
        state.connection_prerequisite_identity_masks[:, :, None]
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
    prerequisite_axis = jnp.arange(
        state.connection_prerequisite_identity_masks.shape[1]
    )
    prerequisite_valid = (
        prerequisite_axis[None, :] < state.connection_prerequisite_count[:, None]
    )
    ready_connection = state.connection_valid & jnp.all(
        ~prerequisite_valid | prerequisite_fulfilled,
        axis=1,
    )
    return jnp.any(
        ready_connection
        & (state.connection_focus_card_id == boundary.hand_card_ids[slot])
    )


def classify_current_relationships(
    boundary: PreparedReplayBoundary,
    state: SelectedRelationshipState,
    *,
    slot: jnp.ndarray,
    active: jnp.ndarray,
    is_play: jnp.ndarray,
) -> CurrentRelationshipFacts:
    """Project current response and effective-gotten facts once."""

    current_candidate = current_obligation_candidate_card_ids(
        obligation_valid=state.obligation_valid,
        obligation_candidate_card_ids=state.obligation_candidate_card_ids,
        obligation_current_candidate_index=state.obligation_current_candidate_index,
    )
    selected_obligation = (
        active
        & is_play
        & state.obligation_valid
        & (state.obligation_owner_player == boundary.actor)
        & (current_candidate == boundary.hand_card_ids[slot])
    )
    effective_gotten_by_card = effective_gotten(
        boundary.replay.literal_gotten_before[boundary.replay.target_boundary],
        obligation_valid=(
            state.obligation_valid & (state.obligation_owner_player == boundary.actor)
        ),
        obligation_kind=state.obligation_kind,
        obligation_candidate_card_ids=state.obligation_candidate_card_ids,
        obligation_current_candidate_index=state.obligation_current_candidate_index,
    )
    safe_card_ids = jnp.clip(
        boundary.hand_card_ids,
        0,
        effective_gotten_by_card.size - 1,
    )
    return CurrentRelationshipFacts(
        ready_play=active & is_play & _ready_play_slot(boundary, state, slot),
        prompt_follow=jnp.any(
            selected_obligation & (state.obligation_kind == int(ObligationKind.PROMPT))
        ),
        finesse_follow=jnp.any(
            selected_obligation & (state.obligation_kind == int(ObligationKind.FINESSE))
        ),
        effective_gotten_by_slot=(
            effective_gotten_by_card[safe_card_ids] & boundary.cell_valid
        ),
    )


def relationship_rule_rows(
    facts: CurrentRelationshipFacts,
) -> tuple[tuple[Classifier, jnp.ndarray, bool], ...]:
    """Return relationship-owned final response rows."""

    return (
        (Classifier.PROMPT_RESPONSE, facts.prompt_follow, False),
        (Classifier.FINESSE_RESPONSE, facts.finesse_follow, False),
    )
