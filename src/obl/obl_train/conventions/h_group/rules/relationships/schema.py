"""Relationship-owned executable and replay schemas."""

from __future__ import annotations

from enum import IntEnum

import jax.numpy as jnp
from flax import struct

from ...replay.limits import MAX_CARDS, MAX_HAND_SIZE
from ...solver.vocabulary import NULL_ROW_ID

MAX_REPLAY_RELATIONSHIPS = MAX_CARDS


class ObligationKind(IntEnum):
    """Canonical Connection Obligation kinds."""

    NONE = 0
    PROMPT = 1
    FINESSE = 2


@struct.dataclass
class PlayConnectionTable:
    """Executable Play Connections keyed by stable relationship identity."""

    count: jnp.ndarray
    valid: jnp.ndarray
    relationship_id: jnp.ndarray
    source_id: jnp.ndarray
    focus_card_id: jnp.ndarray
    identity_decision_id: jnp.ndarray
    prerequisite_start: jnp.ndarray
    prerequisite_count: jnp.ndarray
    progress_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray
    physical_predicate_set_count: jnp.ndarray
    physical_predicate_set_ids: jnp.ndarray
    physical_predicate_set_expected: jnp.ndarray
    formula_id: jnp.ndarray
    formula_expected: jnp.ndarray
    focus_identity_mask: jnp.ndarray


@struct.dataclass
class PlayPrerequisiteTable:
    """Ordered prerequisites attached directly to a Play Connection identity."""

    count: jnp.ndarray
    valid: jnp.ndarray
    relationship_id: jnp.ndarray
    connection_id: jnp.ndarray
    order: jnp.ndarray
    card_id: jnp.ndarray
    identity_decision_id: jnp.ndarray
    witness_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    source_id: jnp.ndarray
    kind: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class WitnessTable:
    """Ordered Prompt/Finesse witnesses attached to relationship identities."""

    count: jnp.ndarray
    valid: jnp.ndarray
    relationship_id: jnp.ndarray
    obligation_id: jnp.ndarray
    source_id: jnp.ndarray
    connection_id: jnp.ndarray
    owner_decision_id: jnp.ndarray
    card_id: jnp.ndarray
    identity_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray
    kind: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class ObligationTable:
    """Prompt/Finesse obligations attached to a Play Connection identity."""

    count: jnp.ndarray
    valid: jnp.ndarray
    obligation_id: jnp.ndarray
    relationship_id: jnp.ndarray
    source_id: jnp.ndarray
    connection_id: jnp.ndarray
    owner_decision_id: jnp.ndarray
    progress_decision_id: jnp.ndarray
    witness_start: jnp.ndarray
    witness_count: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray
    kind: jnp.ndarray


@struct.dataclass
class ProgressTable:
    """Replay progress attached to a relationship or ordered obligation."""

    count: jnp.ndarray
    valid: jnp.ndarray
    relationship_id: jnp.ndarray
    obligation_id: jnp.ndarray
    connection_id: jnp.ndarray
    progress_decision_id: jnp.ndarray
    satisfied_prefix: jnp.ndarray
    active_witness_id: jnp.ndarray
    guard_id: jnp.ndarray
    state: jnp.ndarray


def empty_relationship_tables(
    *,
    connection_capacity: int,
    prerequisite_capacity: int,
    witness_capacity: int,
    obligation_capacity: int,
    progress_capacity: int,
) -> tuple[
    PlayConnectionTable,
    PlayPrerequisiteTable,
    WitnessTable,
    ObligationTable,
    ProgressTable,
]:
    """Allocate directly linked relationship tables with empty valid prefixes."""

    def base(capacity: int) -> dict[str, jnp.ndarray]:
        return {
            "count": jnp.asarray(0, dtype=jnp.int32),
            "valid": jnp.zeros((capacity,), dtype=jnp.bool_),
        }

    def refs(capacity: int, amount: int = 1) -> jnp.ndarray:
        shape = (capacity,) if amount == 1 else (capacity, amount)
        return jnp.full(shape, NULL_ROW_ID, dtype=jnp.int32)

    connections = PlayConnectionTable(
        **base(connection_capacity),
        relationship_id=refs(connection_capacity),
        source_id=refs(connection_capacity),
        focus_card_id=refs(connection_capacity),
        identity_decision_id=refs(connection_capacity),
        prerequisite_start=refs(connection_capacity),
        prerequisite_count=jnp.zeros(connection_capacity, jnp.int32),
        progress_decision_id=refs(connection_capacity),
        guard_id=refs(connection_capacity),
        provenance_id=refs(connection_capacity),
        physical_predicate_set_count=jnp.zeros(connection_capacity, jnp.int32),
        physical_predicate_set_ids=refs(connection_capacity, MAX_HAND_SIZE),
        physical_predicate_set_expected=jnp.ones(
            (connection_capacity, MAX_HAND_SIZE), dtype=jnp.bool_
        ),
        formula_id=refs(connection_capacity),
        formula_expected=jnp.ones((connection_capacity,), dtype=jnp.bool_),
        focus_identity_mask=jnp.zeros(connection_capacity, jnp.uint32),
    )
    prerequisites = PlayPrerequisiteTable(
        **base(prerequisite_capacity),
        relationship_id=refs(prerequisite_capacity),
        connection_id=refs(prerequisite_capacity),
        order=refs(prerequisite_capacity),
        card_id=refs(prerequisite_capacity),
        identity_decision_id=refs(prerequisite_capacity),
        witness_decision_id=refs(prerequisite_capacity),
        guard_id=refs(prerequisite_capacity),
        source_id=refs(prerequisite_capacity),
        kind=jnp.zeros(prerequisite_capacity, jnp.uint8),
        identity_mask=jnp.zeros(prerequisite_capacity, jnp.uint32),
    )
    witnesses = WitnessTable(
        **base(witness_capacity),
        relationship_id=refs(witness_capacity),
        obligation_id=refs(witness_capacity),
        source_id=refs(witness_capacity),
        connection_id=refs(witness_capacity),
        owner_decision_id=refs(witness_capacity),
        card_id=refs(witness_capacity),
        identity_decision_id=refs(witness_capacity),
        guard_id=refs(witness_capacity),
        provenance_id=refs(witness_capacity),
        kind=jnp.zeros(witness_capacity, jnp.uint8),
        identity_mask=jnp.zeros(witness_capacity, jnp.uint32),
    )
    obligations = ObligationTable(
        **base(obligation_capacity),
        obligation_id=refs(obligation_capacity),
        relationship_id=refs(obligation_capacity),
        source_id=refs(obligation_capacity),
        connection_id=refs(obligation_capacity),
        owner_decision_id=refs(obligation_capacity),
        progress_decision_id=refs(obligation_capacity),
        witness_start=refs(obligation_capacity),
        witness_count=jnp.zeros(obligation_capacity, jnp.int32),
        guard_id=refs(obligation_capacity),
        provenance_id=refs(obligation_capacity),
        kind=jnp.zeros(obligation_capacity, jnp.uint8),
    )
    progress = ProgressTable(
        **base(progress_capacity),
        relationship_id=refs(progress_capacity),
        obligation_id=refs(progress_capacity),
        connection_id=refs(progress_capacity),
        progress_decision_id=refs(progress_capacity),
        satisfied_prefix=jnp.zeros(progress_capacity, jnp.int32),
        active_witness_id=refs(progress_capacity),
        guard_id=refs(progress_capacity),
        state=jnp.zeros(progress_capacity, jnp.uint8),
    )
    return connections, prerequisites, witnesses, obligations, progress


@struct.dataclass
class CanonicalPlayConnectionProjection:
    """Creation-time Prompt/Finesse facts for candidate focused identities."""

    relationship_id: jnp.ndarray
    prerequisite_count: jnp.ndarray
    prerequisite_identities: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_counts: jnp.ndarray
    prerequisite_card_ids: jnp.ndarray
    prompt_owner_count: jnp.ndarray
    prompt_owner: jnp.ndarray
    finesse_card_by_owner: jnp.ndarray
    finesse_owner: jnp.ndarray
    finesse_found: jnp.ndarray
    waiting_play: jnp.ndarray
    prompt_connection: jnp.ndarray
    finesse_connection: jnp.ndarray


@struct.dataclass
class PlayConnections:
    """Boundary-replayed Play Connections preserving creation identities."""

    valid: jnp.ndarray
    relationship_id: jnp.ndarray
    source_transition_index: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    prerequisite_count: jnp.ndarray
    prerequisite_card_ids: jnp.ndarray
    prerequisite_identity_masks: jnp.ndarray


@struct.dataclass
class Obligations:
    """Boundary-replayed obligations attached to stable relationship IDs."""

    valid: jnp.ndarray
    obligation_id: jnp.ndarray
    relationship_id: jnp.ndarray
    kind: jnp.ndarray
    owner_player: jnp.ndarray
    candidate_count: jnp.ndarray
    current_candidate_index: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_identity_masks: jnp.ndarray


@struct.dataclass
class RelationshipState:
    """Surviving relationships at one Replay Boundary."""

    play_connections: PlayConnections
    obligations: Obligations
    within_capacity: jnp.ndarray


@struct.dataclass
class HistoricalSemanticTimeline:
    """Effective relationship geometry before every represented boundary."""

    focus_card_id: jnp.ndarray
    already_gotten_before: jnp.ndarray
    effective_identity_mask_before: jnp.ndarray
    blocked_finesse_owner_before: jnp.ndarray


@struct.dataclass
class HistoricalSourceFacts:
    """Creation facts for every relationship identity owned by a clue Source."""

    relationship_id: jnp.ndarray
    active: jnp.ndarray
    play_established: jnp.ndarray
    good_touch_accepted: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    prerequisite_count: jnp.ndarray
    prerequisite_identities: jnp.ndarray
    prerequisite_kinds: jnp.ndarray
    prerequisite_owners: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_counts: jnp.ndarray


@struct.dataclass
class HistoricalBoundaryProjection:
    """Surviving relationship lifecycle state at one Replay Boundary."""

    relationship_id: jnp.ndarray
    connection_supported: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    current_prerequisite: jnp.ndarray
    obligation_id: jnp.ndarray
    obligation_valid: jnp.ndarray
    obligation_kind: jnp.ndarray
    obligation_owner: jnp.ndarray
    candidate_card_ids: jnp.ndarray
    candidate_count: jnp.ndarray
    current_candidate_index: jnp.ndarray
    current_candidate_card_id: jnp.ndarray
    current_candidate_card_ids_by_prerequisite: jnp.ndarray


@struct.dataclass
class HistoricalSemanticTape:
    """Root-independent accepted relationship chronology through one boundary."""

    built_through_boundary: jnp.ndarray
    sources: HistoricalSourceFacts
    boundary_projections: HistoricalBoundaryProjection
    timeline: HistoricalSemanticTimeline


@struct.dataclass
class HistoricalSemanticReplay:
    """One boundary view shared by accepted and current semantic consumers."""

    relationships: RelationshipState
    sources: HistoricalSourceFacts
    target: HistoricalBoundaryProjection
    timeline: HistoricalSemanticTimeline
    ready_play_source_by_card: jnp.ndarray
