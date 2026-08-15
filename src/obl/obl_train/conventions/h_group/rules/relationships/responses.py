"""Classify current Prompt/Finesse responses and Play readiness.

This relationship-owned slice turns established connections and obligations
into action-local response facts.  Play/Discard rules may consume those facts,
but do not reproduce the relationship formulas.
"""

from __future__ import annotations

import jax.numpy as jnp
import jax
from flax import struct

from ...replay.limits import MAX_ACTIONS, MAX_HAND_SIZE
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ..evidence import ActionClassification
from ..meaning import Classifier
from .obligations import current_obligation_candidate_card_ids, effective_gotten
from .schema import ObligationKind, Obligations, PlayConnections


@struct.dataclass
class CurrentRelationshipFacts:
    """Relationship-owned facts for current plays and discards.

    Attributes:
        ready_play: Scalar or ``[MAX_ACTIONS]`` ready-connection mask.
        prompt_follow: Same-shaped Prompt response mask.
        finesse_follow: Same-shaped Finesse response mask.
        effective_gotten_by_slot: ``[..., MAX_HAND_SIZE]`` literal-or-obligated
            gotten state; invalid hand slots are false.
    """

    ready_play: jnp.ndarray
    prompt_follow: jnp.ndarray
    finesse_follow: jnp.ndarray
    effective_gotten_by_slot: jnp.ndarray


def compile_current_relationship_catalogue(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    connections: PlayConnections,
    obligations: Obligations,
) -> CurrentRelationshipFacts:
    """Compile durable current Prompt/Finesse facts for every action.

    Args:
        boundary: Prepared current actor boundary.
        request: Authority legality and action coordinate.
        connections: Relationship-owned exact-program Play Connections.
        obligations: Relationship-owned Prompt/Finesse obligations.

    Returns:
        Catalogue-width relationship facts. Scalar response fields use shape
        ``[MAX_ACTIONS]`` and gotten state uses
        ``[MAX_ACTIONS, MAX_HAND_SIZE]``. Invalid actions are false padding.
    """

    def compile_action(action_id: jnp.ndarray) -> CurrentRelationshipFacts:
        """Compile one action without exposing relationship internals."""

        action = action_id.astype(jnp.int32)
        hand_size = boundary.hand_size.astype(jnp.int32)
        play_slot = action - hand_size
        is_play = (play_slot >= 0) & (play_slot < hand_size)
        is_discard = (action >= 0) & (action < hand_size)
        slot = jnp.clip(jnp.where(is_play, play_slot, action), 0, MAX_HAND_SIZE - 1)
        active = (
            boundary.active
            & boundary.fixed_evidence_feasible
            & request.legal_action_mask[
                jnp.clip(action, 0, request.legal_action_mask.size - 1)
            ]
            & (is_play | is_discard)
            & boundary.cell_valid[slot]
        )
        return classify_current_relationships(
            boundary,
            connections,
            obligations,
            slot=slot,
            active=active,
            is_play=is_play,
        )

    return jax.vmap(compile_action)(jnp.arange(MAX_ACTIONS, dtype=jnp.int8))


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
) -> CurrentRelationshipFacts:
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
    return CurrentRelationshipFacts(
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


def relationship_rule_rows(
    facts: CurrentRelationshipFacts,
) -> tuple[tuple[Classifier, jnp.ndarray, bool], ...]:
    """Return relationship-owned final response rows."""

    return (
        (Classifier.PROMPT_RESPONSE, facts.prompt_follow, False),
        (Classifier.FINESSE_RESPONSE, facts.finesse_follow, False),
    )


def install_current_relationship_rows(
    classification: ActionClassification,
    facts: CurrentRelationshipFacts,
) -> ActionClassification:
    """Install relationship-owned Prompt/Finesse response rows.

    Args:
        classification: Existing clue-family classification table.
        facts: Catalogue-width durable relationship facts.

    Returns:
        Classification with Prompt and Finesse Follow rows replaced. Neither
        relationship emits a generic Play/Discard Violation row.
    """

    follow = classification.rule_follow_mask
    violation = classification.rule_violation_mask
    for classifier, values, violations in relationship_rule_rows(facts):
        row = int(classifier)
        follow = follow.at[row].set(values)
        violation = violation.at[row].set(violations)
    return classification.replace(
        rule_follow_mask=follow,
        rule_violation_mask=violation,
    )
