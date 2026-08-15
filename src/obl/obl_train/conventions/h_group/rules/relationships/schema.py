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
    """Executable Play Connections keyed by stable relationship identity.

    Attributes:
        count: Scalar valid-prefix length.
        valid: ``[capacity]`` row validity.
        relationship_id: Stable relationship keys; invalid rows use ``-1``.
        source_id: Canonical Source row per connection, or ``-1``.
        focus_card_id: Focus Stable Card IDs, or ``-1``.
        identity_decision_id: Focus-identity Decision rows, or ``-1``.
        prerequisite_start: First ordered prerequisite row, or ``-1``.
        prerequisite_count: Number of ordered prerequisite rows.
        progress_decision_id: Progress Decision rows, or ``-1``.
        guard_id: Guard rows controlling the connection, or ``-1``.
        provenance_id: Provenance rows, or ``-1``.
        physical_predicate_set_count: Predicate sets used by each row.
        physical_predicate_set_ids: ``[capacity, MAX_HAND_SIZE]`` set IDs.
        physical_predicate_set_expected: Expected truth for those set IDs.
        formula_id: Optional aggregate formula rows, or ``-1``.
        formula_expected: Expected truth for each formula.
        focus_identity_mask: Candidate focused identities per connection.
    """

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
    """Ordered prerequisites attached directly to a Play Connection identity.

    Attributes:
        count: Scalar valid-prefix length.
        valid: ``[capacity]`` row validity.
        relationship_id: Stable parent relationship keys, or ``-1``.
        connection_id: Parent connection rows, or ``-1``.
        order: Zero-based prerequisite order, or ``-1``.
        card_id: Creation-time prerequisite Stable Card, or ``-1``.
        identity_decision_id: Required-identity Decision row, or ``-1``.
        witness_decision_id: Witness-selection Decision row, or ``-1``.
        guard_id: Guard row, or ``-1``.
        source_id: Canonical Source row, or ``-1``.
        kind: Valid-gated ``ObligationKind`` value.
        identity_mask: Required identity domain; invalid rows use zero.
    """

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
    """Ordered Prompt/Finesse witnesses attached to relationship identities.

    Attributes:
        count: Scalar valid-prefix length.
        valid: ``[capacity]`` row validity.
        relationship_id: Stable relationship keys, or ``-1``.
        obligation_id: Parent obligation keys, or ``-1``.
        source_id: Canonical Source rows, or ``-1``.
        connection_id: Parent connection rows, or ``-1``.
        owner_decision_id: Owner-selection Decision rows, or ``-1``.
        card_id: Witness Stable Card IDs, or ``-1``.
        identity_decision_id: Witness-identity Decision rows, or ``-1``.
        guard_id: Guard rows, or ``-1``.
        provenance_id: Provenance rows, or ``-1``.
        kind: Valid-gated ``ObligationKind`` value.
        identity_mask: Witness identity domains; invalid rows use zero.
    """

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
    """Prompt/Finesse obligations attached to a Play Connection identity.

    Attributes:
        count: Scalar valid-prefix length.
        valid: ``[capacity]`` row validity.
        obligation_id: Stable obligation keys, or ``-1``.
        relationship_id: Stable parent relationship keys, or ``-1``.
        source_id: Canonical Source rows, or ``-1``.
        connection_id: Parent connection rows, or ``-1``.
        owner_decision_id: Owner-selection Decision rows, or ``-1``.
        progress_decision_id: Candidate-progress Decision rows, or ``-1``.
        witness_start: First ordered witness row, or ``-1``.
        witness_count: Number of witness rows.
        guard_id: Guard rows, or ``-1``.
        provenance_id: Provenance rows, or ``-1``.
        kind: Valid-gated ``ObligationKind`` value.
    """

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
    """Replay progress attached to a relationship or ordered obligation.

    Attributes:
        count: Scalar valid-prefix length.
        valid: ``[capacity]`` row validity.
        relationship_id: Stable relationship keys, or ``-1``.
        obligation_id: Stable obligation keys, or ``-1``.
        connection_id: Parent connection rows, or ``-1``.
        progress_decision_id: Progress Decision rows, or ``-1``.
        satisfied_prefix: Count of publicly satisfied prerequisites.
        active_witness_id: Current witness row, or ``-1``.
        guard_id: Guard rows, or ``-1``.
        state: Valid-gated relationship progress enum value.
    """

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
    """Allocate directly linked relationship tables with empty valid prefixes.

    Args:
        connection_capacity: Play Connection row capacity.
        prerequisite_capacity: Ordered prerequisite row capacity.
        witness_capacity: Prompt/Finesse witness row capacity.
        obligation_capacity: Connection Obligation row capacity.
        progress_capacity: Relationship progress row capacity.

    Returns:
        Tables in connection, prerequisite, witness, obligation, and progress
        order. Counts are zero, validity is false, references are ``-1``, masks
        and counts are zero, and expected-truth padding is true. Every leading
        axis equals its supplied capacity; bounded child axes use
        ``MAX_HAND_SIZE``.
    """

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
    """Creation-time Prompt/Finesse facts for candidate focused identities.

    Attributes:
        relationship_id: Stable key per candidate focused identity lane.
        prerequisite_count: Ordered prerequisite count per identity.
        prerequisite_identities: ``[..., MAX_HAND_SIZE]`` identity sequence.
        candidate_card_ids: Prompt candidates by prerequisite and hand slot;
            missing Stable Card IDs use ``-1``.
        candidate_counts: Prompt candidate counts by prerequisite.
        prerequisite_card_ids: Creation-time Stable Cards on the
            ``MAX_CARDS`` public prerequisite axis; missing values use ``-1``.
        prompt_owner_count: Number of owners having a Prompt candidate.
        prompt_owner: Selected Prompt owner, or ``-1``.
        finesse_card_by_owner: ``[..., MAX_PLAYERS]`` Finesse cards, or ``-1``.
        finesse_owner: Selected Finesse owner, or ``-1``.
        finesse_found: Whether a unique observer-legal Finesse exists.
        waiting_play: Whether prerequisites precede the focus.
        prompt_connection: Whether the next prerequisite is a Prompt.
        finesse_connection: Whether the next prerequisite is a Finesse.
    """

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
    """Boundary-replayed Play Connections preserving creation identities.

    Attributes:
        valid: ``[MAX_REPLAY_RELATIONSHIPS]`` row validity.
        relationship_id: Stable relationship keys, or ``-1``.
        source_transition_index: Owning transition, or ``-1``.
        focus_card_id: Focus Stable Card IDs, or ``-1``.
        focus_identity_mask: Surviving focus identity domains.
        prerequisite_count: Ordered prerequisite count per row.
        prerequisite_card_ids: ``[..., MAX_CARDS]`` current Stable Cards.
        prerequisite_identity_masks: Matching prerequisite identity masks.
    """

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
    """Boundary-replayed obligations attached to stable relationship IDs.

    Attributes:
        valid: ``[MAX_REPLAY_RELATIONSHIPS]`` row validity.
        obligation_id: Stable obligation keys, or ``-1``.
        relationship_id: Stable parent relationship keys, or ``-1``.
        kind: Valid-gated ``ObligationKind`` values.
        owner_player: Owning Roster Player, or ``-1``.
        candidate_count: Live candidate count per row.
        current_candidate_index: Ordered live candidate index, or ``-1``.
        candidate_card_ids: ``[..., MAX_HAND_SIZE]`` Stable Cards, or ``-1``.
        candidate_identity_masks: Corresponding identity masks; padding is zero.
    """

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
    """Surviving relationships at one Replay Boundary.

    Attributes:
        play_connections: Compact stable-identity Play Connections.
        obligations: Compact live Prompt/Finesse obligations.
        within_capacity: Scalar proof that both compact tables fit.
    """

    play_connections: PlayConnections
    obligations: Obligations
    within_capacity: jnp.ndarray


@struct.dataclass
class HistoricalSemanticTimeline:
    """Effective relationship geometry before every represented boundary.

    Attributes:
        focus_card_id: ``[boundary]`` canonical focus, or ``-1``.
        already_gotten_before: ``[boundary, MAX_CARDS]`` effective gotten mask.
        effective_identity_mask_before: Identity domains on that same axis.
        blocked_finesse_owner_before: ``[boundary, MAX_PLAYERS]`` owner mask.
    """

    focus_card_id: jnp.ndarray
    already_gotten_before: jnp.ndarray
    effective_identity_mask_before: jnp.ndarray
    blocked_finesse_owner_before: jnp.ndarray


@struct.dataclass
class HistoricalSourceFacts:
    """Creation facts for every relationship identity owned by a clue Source.

    Attributes:
        relationship_id: ``[source, 5]`` stable relationship keys, or ``-1``.
        active: Valid creation lanes on the Source/focus-lane axes.
        play_established: Whether each lane establishes Play meaning.
        good_touch_accepted: Whether each lane survives Good Touch.
        focus_card_id: Focus Stable Card per lane, or ``-1``.
        focus_identity_mask: Creation-time focus identities per lane.
        prerequisite_count: Ordered prerequisite count per lane.
        prerequisite_identities: ``[..., MAX_HAND_SIZE]`` identity sequence.
        prerequisite_kinds: Valid-gated Prompt/Finesse kinds per prerequisite.
        prerequisite_owners: Owning players per prerequisite, or ``-1``.
        candidate_card_ids: Candidate Stable Cards by prerequisite/slot.
        candidate_counts: Candidate counts by prerequisite.
    """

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
    """Surviving relationship lifecycle state at one Replay Boundary.

    Attributes:
        relationship_id: Stable keys on the ``[source, 5]`` lanes.
        connection_supported: Whether each creation relationship survives.
        focus_identity_mask: Boundary-refined focus identities.
        current_prerequisite: Live prerequisite index; ``MAX_HAND_SIZE`` means
            the connection is ready.
        obligation_id: Stable live obligation keys, or ``-1``.
        obligation_valid: Whether an ordered obligation remains unresolved.
        obligation_kind: Valid-gated Prompt/Finesse kinds.
        obligation_owner: Current owner seats, or ``-1``.
        candidate_card_ids: Current candidates; missing IDs use ``-1``.
        candidate_count: Number of current candidates.
        current_candidate_index: Ordered selected candidate, or ``-1``.
        current_candidate_card_id: Selected Stable Card, or ``-1``.
        current_candidate_card_ids_by_prerequisite: Candidate IDs for every
            prerequisite and hand slot, with ``-1`` padding.
    """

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
    """Root-independent accepted relationship chronology through one boundary.

    Attributes:
        built_through_boundary: Greatest materialized Replay Boundary.
        sources: Creation facts on fixed Source/focus-lane axes.
        boundary_projections: Lifecycle state for every represented boundary.
        timeline: Effective gotten, identity, and Finesse-blocking chronology.
    """

    built_through_boundary: jnp.ndarray
    sources: HistoricalSourceFacts
    boundary_projections: HistoricalBoundaryProjection
    timeline: HistoricalSemanticTimeline


@struct.dataclass
class HistoricalSemanticReplay:
    """One boundary view shared by accepted and current semantic consumers.

    Attributes:
        relationships: Compact surviving connections and obligations.
        sources: Original creation facts preserving stable identity.
        target: Unpacked Source-lane projection at the selected boundary.
        timeline: Full effective chronology through the tape boundary.
        ready_play_source_by_card: ``[MAX_CARDS]`` earliest ready Source
            transition per Stable Card, or ``-1``.
    """

    relationships: RelationshipState
    sources: HistoricalSourceFacts
    target: HistoricalBoundaryProjection
    timeline: HistoricalSemanticTimeline
    ready_play_source_by_card: jnp.ndarray
