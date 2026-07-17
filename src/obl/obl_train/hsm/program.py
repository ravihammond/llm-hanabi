"""Typed fixed-shape Guarded Temporal Constraint Program schemas."""

from __future__ import annotations

from dataclasses import fields
from enum import IntEnum
from typing import Any

import jax.numpy as jnp
from flax import struct

from .contract import MAX_CARDS, MAX_TRANSITIONS, NUM_CLASSIFIERS, NUM_FOCUSED_MEANINGS
from .manifests import CapacityManifest

NULL_ROW_ID = -1


class DecisionKind(IntEnum):
    """Shared finite decision-domain kinds."""

    IDENTITY = 0
    BRANCH = 1
    WITNESS = 2
    OWNER = 3
    PROGRESS = 4
    SOURCE_TRUST = 5


class KnowledgeFrameKind(IntEnum):
    """Observer and temporal viewpoints used by exact knowledge queries."""

    ONTIC = 0
    PRE_ACTION = 1
    COUNTERFACTUAL_POST_CLUE = 2
    CURRENT_ACTOR = 3


class KnowledgeQueryKind(IntEnum):
    """Exact assumption/refutation query kinds."""

    POSSIBLE = 0
    KNOWN = 1


class WitnessKind(IntEnum):
    """Connection witness kinds."""

    PROMPT = 0
    FINESSE = 1


class ProgressState(IntEnum):
    """Replay-derived Play-connection progress states."""

    WAITING = 0
    READY = 1
    SATISFIED = 2
    BROKEN = 3


class LicenseKind(IntEnum):
    """Action-license contributions before hierarchy resolution."""

    FOLLOW = 0
    VIOLATION = 1


class OutputKind(IntEnum):
    """Fixed output reducer destinations."""

    CARD_NOTE = 0
    PLAY_CONNECTION = 1
    OBLIGATION = 2
    ACTION_CLASSIFICATION = 3
    FOCUSED_MEANING = 4
    SEMANTIC_EVIDENCE = 5


@struct.dataclass
class DecisionTable:
    """Finite Identity, Branch, Witness, Owner, Progress, and Trust decisions."""

    count: jnp.ndarray
    valid: jnp.ndarray
    kind: jnp.ndarray
    domain_size: jnp.ndarray
    domain_mask: jnp.ndarray
    source_id: jnp.ndarray


@struct.dataclass
class GuardTable:
    """Decision-domain predicates guarding relational rows."""

    count: jnp.ndarray
    valid: jnp.ndarray
    decision_id: jnp.ndarray
    allowed_value_mask: jnp.ndarray
    source_id: jnp.ndarray


@struct.dataclass
class KnowledgeFrameTable:
    """Ontic and observer-relative temporal reasoning frames."""

    count: jnp.ndarray
    valid: jnp.ndarray
    kind: jnp.ndarray
    boundary: jnp.ndarray
    observer_player: jnp.ndarray
    source_id: jnp.ndarray


@struct.dataclass
class IdentityRestrictionTable:
    """Frame-local joint Physical Identity restrictions."""

    count: jnp.ndarray
    valid: jnp.ndarray
    frame_id: jnp.ndarray
    card_id: jnp.ndarray
    guard_id: jnp.ndarray
    evidence_id: jnp.ndarray
    source_id: jnp.ndarray
    allowed_identity_mask: jnp.ndarray


@struct.dataclass
class KnowledgeQueryTable:
    """Exact POSSIBLE and KNOWN query requests."""

    count: jnp.ndarray
    valid: jnp.ndarray
    kind: jnp.ndarray
    frame_id: jnp.ndarray
    card_id: jnp.ndarray
    result_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    source_id: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class CardinalityTable:
    """Joint copy-limit and general cardinality constraints."""

    count: jnp.ndarray
    valid: jnp.ndarray
    frame_id: jnp.ndarray
    guard_id: jnp.ndarray
    source_id: jnp.ndarray
    member_count: jnp.ndarray
    member_card_ids: jnp.ndarray
    minimum_count: jnp.ndarray
    maximum_count: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class FocusedInterpretationTable:
    """Guarded peer focused-meaning packages."""

    count: jnp.ndarray
    valid: jnp.ndarray
    source_id: jnp.ndarray
    action_id: jnp.ndarray
    focus_card_id: jnp.ndarray
    meaning_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray
    output_start: jnp.ndarray
    meaning: jnp.ndarray


@struct.dataclass
class PlayConnectionTable:
    """Complete Play relationships with ordered child slices."""

    count: jnp.ndarray
    valid: jnp.ndarray
    source_id: jnp.ndarray
    focus_card_id: jnp.ndarray
    identity_decision_id: jnp.ndarray
    prerequisite_start: jnp.ndarray
    prerequisite_count: jnp.ndarray
    progress_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray


@struct.dataclass
class PlayPrerequisiteTable:
    """Ordered prerequisite rows owned by Play connections."""

    count: jnp.ndarray
    valid: jnp.ndarray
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
    """Prompt and Finesse witness alternatives."""

    count: jnp.ndarray
    valid: jnp.ndarray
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
    """Prompt and Finesse obligations with ordered witness slices."""

    count: jnp.ndarray
    valid: jnp.ndarray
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
    """Replay-derived connection and obligation progress."""

    count: jnp.ndarray
    valid: jnp.ndarray
    connection_id: jnp.ndarray
    progress_decision_id: jnp.ndarray
    satisfied_prefix: jnp.ndarray
    active_witness_id: jnp.ndarray
    guard_id: jnp.ndarray
    state: jnp.ndarray


@struct.dataclass
class ActionLicenseTable:
    """Guarded follow and violation action licenses."""

    count: jnp.ndarray
    valid: jnp.ndarray
    positive: jnp.ndarray
    action_id: jnp.ndarray
    classifier_id: jnp.ndarray
    decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    source_id: jnp.ndarray
    kind: jnp.ndarray


@struct.dataclass
class SourceTable:
    """Boundary-aware literal and convention sources with Trust decisions."""

    count: jnp.ndarray
    valid: jnp.ndarray
    literal: jnp.ndarray
    source_transition_index: jnp.ndarray
    available_from_boundary: jnp.ndarray
    trust_decision_id: jnp.ndarray
    provenance_id: jnp.ndarray


@struct.dataclass
class EvidenceAvailabilityTable:
    """Frame-specific source-evidence availability."""

    count: jnp.ndarray
    valid: jnp.ndarray
    available: jnp.ndarray
    source_id: jnp.ndarray
    frame_id: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray


@struct.dataclass
class ProvenanceTable:
    """Acyclic source-guarded provenance with bounded parent slices."""

    count: jnp.ndarray
    valid: jnp.ndarray
    source_id: jnp.ndarray
    guard_id: jnp.ndarray
    parent_count: jnp.ndarray
    output_row_id: jnp.ndarray
    inherited_decision_id: jnp.ndarray
    evidence_id: jnp.ndarray
    boundary: jnp.ndarray
    parent_ids: jnp.ndarray


@struct.dataclass
class OutputContributionTable:
    """Guarded contributions to fixed-shape HSM Result reducers."""

    count: jnp.ndarray
    valid: jnp.ndarray
    positive: jnp.ndarray
    kind: jnp.ndarray
    target_index: jnp.ndarray
    identity_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray
    source_id: jnp.ndarray
    auxiliary_index: jnp.ndarray
    identity_mask: jnp.ndarray


@struct.dataclass
class GuardedTemporalConstraintProgram:
    """Complete typed transient program consumed by the exact solver."""

    decisions: DecisionTable
    guards: GuardTable
    knowledge_frames: KnowledgeFrameTable
    identity_restrictions: IdentityRestrictionTable
    knowledge_queries: KnowledgeQueryTable
    cardinalities: CardinalityTable
    focused_interpretations: FocusedInterpretationTable
    play_connections: PlayConnectionTable
    play_prerequisites: PlayPrerequisiteTable
    witnesses: WitnessTable
    obligations: ObligationTable
    progress: ProgressTable
    action_licenses: ActionLicenseTable
    sources: SourceTable
    evidence_availability: EvidenceAvailabilityTable
    provenance: ProvenanceTable
    output_contributions: OutputContributionTable


def _base(capacity: int) -> dict[str, jnp.ndarray]:
    return {
        "count": jnp.asarray(0, dtype=jnp.int32),
        "valid": jnp.zeros((capacity,), dtype=jnp.bool_),
    }


def _refs(capacity: int, amount: int = 1) -> jnp.ndarray:
    shape = (capacity,) if amount == 1 else (capacity, amount)
    return jnp.full(shape, NULL_ROW_ID, dtype=jnp.int32)


def _empty_tables(capacities: tuple[int, ...]) -> GuardedTemporalConstraintProgram:
    c = capacities
    decisions = DecisionTable(
        **_base(c[0]),
        kind=jnp.zeros(c[0], jnp.uint8),
        domain_size=jnp.zeros(c[0], jnp.uint8),
        domain_mask=jnp.zeros(c[0], jnp.uint32),
        source_id=_refs(c[0]),
    )
    guards = GuardTable(
        **_base(c[1]),
        decision_id=_refs(c[1]),
        allowed_value_mask=jnp.zeros(c[1], jnp.uint32),
        source_id=_refs(c[1]),
    )
    frames = KnowledgeFrameTable(
        **_base(c[2]),
        kind=jnp.zeros(c[2], jnp.uint8),
        boundary=jnp.zeros(c[2], jnp.int16),
        observer_player=jnp.zeros(c[2], jnp.int8),
        source_id=_refs(c[2]),
    )
    restrictions = IdentityRestrictionTable(
        **_base(c[3]),
        frame_id=_refs(c[3]),
        card_id=_refs(c[3]),
        guard_id=_refs(c[3]),
        evidence_id=_refs(c[3]),
        source_id=_refs(c[3]),
        allowed_identity_mask=jnp.zeros(c[3], jnp.uint32),
    )
    queries = KnowledgeQueryTable(
        **_base(c[4]),
        kind=jnp.zeros(c[4], jnp.uint8),
        frame_id=_refs(c[4]),
        card_id=_refs(c[4]),
        result_decision_id=_refs(c[4]),
        guard_id=_refs(c[4]),
        source_id=_refs(c[4]),
        identity_mask=jnp.zeros(c[4], jnp.uint32),
    )
    cardinalities = CardinalityTable(
        **_base(c[5]),
        frame_id=_refs(c[5]),
        guard_id=_refs(c[5]),
        source_id=_refs(c[5]),
        member_count=jnp.zeros(c[5], jnp.int32),
        member_card_ids=_refs(c[5], MAX_CARDS),
        minimum_count=jnp.zeros(c[5], jnp.uint8),
        maximum_count=jnp.zeros(c[5], jnp.uint8),
        identity_mask=jnp.zeros(c[5], jnp.uint32),
    )
    focused = FocusedInterpretationTable(
        **_base(c[6]),
        source_id=_refs(c[6]),
        action_id=_refs(c[6]),
        focus_card_id=_refs(c[6]),
        meaning_decision_id=_refs(c[6]),
        guard_id=_refs(c[6]),
        provenance_id=_refs(c[6]),
        output_start=_refs(c[6]),
        meaning=jnp.zeros(c[6], jnp.uint8),
    )
    connections = PlayConnectionTable(
        **_base(c[7]),
        source_id=_refs(c[7]),
        focus_card_id=_refs(c[7]),
        identity_decision_id=_refs(c[7]),
        prerequisite_start=_refs(c[7]),
        prerequisite_count=jnp.zeros(c[7], jnp.int32),
        progress_decision_id=_refs(c[7]),
        guard_id=_refs(c[7]),
        focus_identity_mask=jnp.zeros(c[7], jnp.uint32),
    )
    prerequisites = PlayPrerequisiteTable(
        **_base(c[8]),
        connection_id=_refs(c[8]),
        order=_refs(c[8]),
        card_id=_refs(c[8]),
        identity_decision_id=_refs(c[8]),
        witness_decision_id=_refs(c[8]),
        guard_id=_refs(c[8]),
        source_id=_refs(c[8]),
        kind=jnp.zeros(c[8], jnp.uint8),
        identity_mask=jnp.zeros(c[8], jnp.uint32),
    )
    witnesses = WitnessTable(
        **_base(c[9]),
        source_id=_refs(c[9]),
        connection_id=_refs(c[9]),
        owner_decision_id=_refs(c[9]),
        card_id=_refs(c[9]),
        identity_decision_id=_refs(c[9]),
        guard_id=_refs(c[9]),
        provenance_id=_refs(c[9]),
        kind=jnp.zeros(c[9], jnp.uint8),
        identity_mask=jnp.zeros(c[9], jnp.uint32),
    )
    obligations = ObligationTable(
        **_base(c[10]),
        source_id=_refs(c[10]),
        connection_id=_refs(c[10]),
        owner_decision_id=_refs(c[10]),
        progress_decision_id=_refs(c[10]),
        witness_start=_refs(c[10]),
        witness_count=jnp.zeros(c[10], jnp.int32),
        guard_id=_refs(c[10]),
        provenance_id=_refs(c[10]),
        kind=jnp.zeros(c[10], jnp.uint8),
    )
    progress = ProgressTable(
        **_base(c[11]),
        connection_id=_refs(c[11]),
        progress_decision_id=_refs(c[11]),
        satisfied_prefix=jnp.zeros(c[11], jnp.int32),
        active_witness_id=_refs(c[11]),
        guard_id=_refs(c[11]),
        state=jnp.zeros(c[11], jnp.uint8),
    )
    licenses = ActionLicenseTable(
        **_base(c[12]),
        positive=jnp.zeros(c[12], jnp.bool_),
        action_id=_refs(c[12]),
        classifier_id=_refs(c[12]),
        decision_id=_refs(c[12]),
        guard_id=_refs(c[12]),
        source_id=_refs(c[12]),
        kind=jnp.zeros(c[12], jnp.uint8),
    )
    sources = SourceTable(
        **_base(c[13]),
        literal=jnp.zeros(c[13], jnp.bool_),
        source_transition_index=jnp.zeros(c[13], jnp.int16),
        available_from_boundary=jnp.zeros(c[13], jnp.int16),
        trust_decision_id=_refs(c[13]),
        provenance_id=_refs(c[13]),
    )
    evidence = EvidenceAvailabilityTable(
        **_base(c[14]),
        available=jnp.zeros(c[14], jnp.bool_),
        source_id=_refs(c[14]),
        frame_id=_refs(c[14]),
        guard_id=_refs(c[14]),
        provenance_id=_refs(c[14]),
    )
    provenance = ProvenanceTable(
        **_base(c[15]),
        source_id=_refs(c[15]),
        guard_id=_refs(c[15]),
        parent_count=jnp.zeros(c[15], jnp.int32),
        output_row_id=_refs(c[15]),
        inherited_decision_id=_refs(c[15]),
        evidence_id=_refs(c[15]),
        boundary=jnp.zeros(c[15], jnp.int16),
        parent_ids=_refs(c[15], 4),
    )
    outputs = OutputContributionTable(
        **_base(c[16]),
        positive=jnp.zeros(c[16], jnp.bool_),
        kind=jnp.zeros(c[16], jnp.uint8),
        target_index=_refs(c[16]),
        identity_decision_id=_refs(c[16]),
        guard_id=_refs(c[16]),
        provenance_id=_refs(c[16]),
        source_id=_refs(c[16]),
        auxiliary_index=_refs(c[16]),
        identity_mask=jnp.zeros(c[16], jnp.uint32),
    )
    return GuardedTemporalConstraintProgram(
        decisions,
        guards,
        frames,
        restrictions,
        queries,
        cardinalities,
        focused,
        connections,
        prerequisites,
        witnesses,
        obligations,
        progress,
        licenses,
        sources,
        evidence,
        provenance,
        outputs,
    )


def empty_constraint_program(
    manifest: CapacityManifest,
) -> GuardedTemporalConstraintProgram:
    """Allocate canonical padding for a generated compiler manifest."""

    return _empty_tables(manifest.compiler.table_rows)


def _make_valid(table: Any) -> Any:
    capacity = table.valid.shape[0]
    updates: dict[str, jnp.ndarray] = {
        "count": jnp.asarray(capacity, dtype=jnp.int32),
        "valid": jnp.ones((capacity,), dtype=jnp.bool_),
    }
    for field in fields(table):
        value = getattr(table, field.name)
        if field.name in updates or not hasattr(value, "dtype"):
            continue
        if value.dtype.kind == "i" and field.name not in {
            "boundary",
            "observer_player",
            "source_transition_index",
            "available_from_boundary",
        }:
            updates[field.name] = jnp.zeros_like(value)
    return table.replace(**updates)


def maximum_constraint_program(
    manifest: CapacityManifest,
) -> GuardedTemporalConstraintProgram:
    """Construct a structurally valid program that reaches every final row."""

    program = empty_constraint_program(manifest)
    updates = {
        field.name: _make_valid(getattr(program, field.name))
        for field in fields(program)
    }
    program = program.replace(**updates)
    decision_rows = program.decisions.valid.shape[0]
    connection_count = program.play_connections.valid.shape[0]
    prerequisite_count = program.play_prerequisites.valid.shape[0]
    witness_count = program.witnesses.valid.shape[0]
    source_count = program.sources.valid.shape[0]
    frame_count = program.knowledge_frames.valid.shape[0]
    program = program.replace(
        decisions=program.decisions.replace(
            kind=jnp.arange(decision_rows, dtype=jnp.uint32).astype(jnp.uint8)
            % len(DecisionKind),
            domain_size=jnp.full(decision_rows, 2, dtype=jnp.uint8),
            domain_mask=jnp.full(decision_rows, 3, dtype=jnp.uint32),
        ),
        cardinalities=program.cardinalities.replace(
            member_count=jnp.full(
                program.cardinalities.valid.shape, MAX_CARDS, dtype=jnp.int32
            ),
            member_card_ids=jnp.broadcast_to(
                jnp.arange(MAX_CARDS, dtype=jnp.int32),
                program.cardinalities.member_card_ids.shape,
            ),
            maximum_count=jnp.full(
                program.cardinalities.valid.shape, MAX_CARDS, dtype=jnp.uint8
            ),
        ),
        knowledge_frames=program.knowledge_frames.replace(
            kind=jnp.arange(frame_count, dtype=jnp.uint32).astype(jnp.uint8)
            % len(KnowledgeFrameKind),
            boundary=jnp.arange(frame_count, dtype=jnp.int32).astype(jnp.int16)
            % (MAX_TRANSITIONS + 1),
            observer_player=jnp.arange(frame_count, dtype=jnp.int32).astype(jnp.int8)
            % manifest.topology.num_players,
        ),
        knowledge_queries=program.knowledge_queries.replace(
            kind=jnp.arange(
                program.knowledge_queries.valid.shape[0], dtype=jnp.uint32
            ).astype(jnp.uint8)
            % len(KnowledgeQueryKind),
        ),
        play_connections=program.play_connections.replace(
            prerequisite_start=jnp.arange(connection_count, dtype=jnp.int32) * 4,
            prerequisite_count=jnp.full((connection_count,), 4, dtype=jnp.int32),
        ),
        play_prerequisites=program.play_prerequisites.replace(
            connection_id=jnp.arange(prerequisite_count, dtype=jnp.int32) // 4,
            order=jnp.arange(prerequisite_count, dtype=jnp.int32) % 4,
        ),
        obligations=program.obligations.replace(
            witness_start=jnp.arange(
                program.obligations.valid.shape[0], dtype=jnp.int32
            ),
            witness_count=jnp.ones(program.obligations.valid.shape, dtype=jnp.int32),
        ),
        sources=program.sources.replace(
            source_transition_index=jnp.arange(source_count, dtype=jnp.int32).astype(
                jnp.int16
            )
            % MAX_TRANSITIONS,
            available_from_boundary=(
                jnp.arange(source_count, dtype=jnp.int32).astype(jnp.int16)
                % MAX_TRANSITIONS
            )
            + 1,
        ),
        evidence_availability=program.evidence_availability.replace(
            source_id=jnp.arange(
                program.evidence_availability.valid.shape[0], dtype=jnp.int32
            )
            % source_count,
            frame_id=jnp.arange(
                program.evidence_availability.valid.shape[0], dtype=jnp.int32
            )
            % frame_count,
        ),
        provenance=_maximum_provenance(program.provenance),
    )
    if witness_count < program.obligations.valid.shape[0]:
        raise ValueError("witness capacity cannot cover maximum obligations")
    return program


def _maximum_provenance(table: ProvenanceTable) -> ProvenanceTable:
    capacity = table.valid.shape[0]
    row_ids = jnp.arange(capacity, dtype=jnp.int32)
    parent_count = (row_ids > 0).astype(jnp.int32)
    parents = jnp.full((capacity, 4), NULL_ROW_ID, dtype=jnp.int32)
    parents = parents.at[:, 0].set(jnp.maximum(row_ids - 1, 0))
    parents = parents.at[0, 0].set(NULL_ROW_ID)
    return table.replace(parent_count=parent_count, parent_ids=parents)


_TABLE_NAMES = tuple(field.name for field in fields(GuardedTemporalConstraintProgram))


def _validate_prefix(name: str, table: Any, capacity: int) -> int:
    if table.valid.shape != (capacity,):
        raise ValueError(f"{name} capacity does not match its manifest")
    count = int(table.count)
    if count < 0 or count > capacity:
        raise ValueError(f"{name} count exceeds capacity")
    expected = jnp.arange(capacity, dtype=jnp.int32) < count
    if not bool(jnp.all(table.valid == expected)):
        raise ValueError(f"{name} must have one explicit valid prefix")
    return count


def _validate_reference(
    values: jnp.ndarray,
    count: int,
    target_count: int,
    label: str,
    *,
    required: bool,
) -> None:
    active = values[:count]
    in_range = jnp.logical_and(active >= 0, active < target_count)
    valid = in_range if required else jnp.logical_or(active == NULL_ROW_ID, in_range)
    if not bool(jnp.all(valid)):
        qualifier = "required reference" if required else "reference"
        raise ValueError(f"{label} contains a dangling {qualifier}")


def _validate_enum(values: jnp.ndarray, count: int, size: int, label: str) -> None:
    active = values[:count]
    if not bool(jnp.all(active < size)):
        raise ValueError(f"{label} is not a recognized numeric enum")


def validate_constraint_program(
    program: GuardedTemporalConstraintProgram, manifest: CapacityManifest
) -> None:
    """Reject capacity, prefix, reference, padding, and provenance defects."""

    counts: dict[str, int] = {}
    for index, name in enumerate(_TABLE_NAMES):
        counts[name] = _validate_prefix(
            name, getattr(program, name), manifest.compiler.table_rows[index]
        )

    canonical = empty_constraint_program(manifest)
    for name in _TABLE_NAMES:
        table = getattr(program, name)
        empty_table = getattr(canonical, name)
        count = counts[name]
        for field in fields(table):
            if field.name in {"count", "valid"}:
                continue
            value = getattr(table, field.name)
            expected = getattr(empty_table, field.name)
            if not bool(jnp.array_equal(value[count:], expected[count:])):
                raise ValueError(f"{name}.{field.name} violates canonical padding")

    reference_specs = (
        ("decisions", "source_id", "sources", False),
        ("guards", "decision_id", "decisions", True),
        ("guards", "source_id", "sources", False),
        ("knowledge_frames", "source_id", "sources", False),
        ("identity_restrictions", "frame_id", "knowledge_frames", True),
        ("identity_restrictions", "guard_id", "guards", False),
        ("identity_restrictions", "evidence_id", "evidence_availability", False),
        ("identity_restrictions", "source_id", "sources", False),
        ("knowledge_queries", "frame_id", "knowledge_frames", True),
        ("knowledge_queries", "result_decision_id", "decisions", True),
        ("knowledge_queries", "guard_id", "guards", False),
        ("knowledge_queries", "source_id", "sources", False),
        ("cardinalities", "frame_id", "knowledge_frames", True),
        ("cardinalities", "guard_id", "guards", False),
        ("cardinalities", "source_id", "sources", False),
        ("focused_interpretations", "source_id", "sources", True),
        ("focused_interpretations", "meaning_decision_id", "decisions", True),
        ("focused_interpretations", "guard_id", "guards", False),
        ("focused_interpretations", "provenance_id", "provenance", True),
        (
            "focused_interpretations",
            "output_start",
            "output_contributions",
            True,
        ),
        ("play_connections", "source_id", "sources", True),
        ("play_connections", "identity_decision_id", "decisions", True),
        ("play_connections", "progress_decision_id", "decisions", True),
        ("play_connections", "guard_id", "guards", False),
        ("play_prerequisites", "connection_id", "play_connections", True),
        ("play_prerequisites", "identity_decision_id", "decisions", True),
        ("play_prerequisites", "witness_decision_id", "decisions", True),
        ("play_prerequisites", "guard_id", "guards", False),
        ("play_prerequisites", "source_id", "sources", True),
        ("witnesses", "source_id", "sources", True),
        ("witnesses", "connection_id", "play_connections", True),
        ("witnesses", "owner_decision_id", "decisions", True),
        ("witnesses", "identity_decision_id", "decisions", True),
        ("witnesses", "guard_id", "guards", False),
        ("witnesses", "provenance_id", "provenance", True),
        ("obligations", "source_id", "sources", True),
        ("obligations", "connection_id", "play_connections", True),
        ("obligations", "owner_decision_id", "decisions", True),
        ("obligations", "progress_decision_id", "decisions", True),
        ("obligations", "guard_id", "guards", False),
        ("obligations", "provenance_id", "provenance", True),
        ("progress", "connection_id", "play_connections", True),
        ("progress", "progress_decision_id", "decisions", True),
        ("progress", "active_witness_id", "witnesses", False),
        ("progress", "guard_id", "guards", False),
        ("action_licenses", "decision_id", "decisions", True),
        ("action_licenses", "guard_id", "guards", False),
        ("action_licenses", "source_id", "sources", True),
        ("sources", "trust_decision_id", "decisions", True),
        ("sources", "provenance_id", "provenance", True),
        ("evidence_availability", "source_id", "sources", True),
        ("evidence_availability", "frame_id", "knowledge_frames", True),
        ("evidence_availability", "guard_id", "guards", False),
        ("evidence_availability", "provenance_id", "provenance", True),
        ("provenance", "source_id", "sources", True),
        ("provenance", "guard_id", "guards", False),
        ("provenance", "inherited_decision_id", "decisions", False),
        ("provenance", "evidence_id", "evidence_availability", False),
        ("provenance", "output_row_id", "output_contributions", True),
        ("output_contributions", "identity_decision_id", "decisions", False),
        ("output_contributions", "guard_id", "guards", False),
        ("output_contributions", "provenance_id", "provenance", True),
        ("output_contributions", "source_id", "sources", True),
    )
    for table_name, field_name, target_name, required in reference_specs:
        table = getattr(program, table_name)
        _validate_reference(
            getattr(table, field_name),
            counts[table_name],
            counts[target_name],
            f"{table_name}.{field_name}",
            required=required,
        )

    enum_specs = (
        (
            program.decisions.kind,
            counts["decisions"],
            len(DecisionKind),
            "decision kind",
        ),
        (
            program.knowledge_frames.kind,
            counts["knowledge_frames"],
            len(KnowledgeFrameKind),
            "Knowledge Frame kind",
        ),
        (
            program.knowledge_queries.kind,
            counts["knowledge_queries"],
            len(KnowledgeQueryKind),
            "knowledge query kind",
        ),
        (
            program.focused_interpretations.meaning,
            counts["focused_interpretations"],
            NUM_FOCUSED_MEANINGS,
            "focused meaning",
        ),
        (
            program.play_prerequisites.kind,
            counts["play_prerequisites"],
            len(WitnessKind),
            "prerequisite kind",
        ),
        (program.witnesses.kind, counts["witnesses"], len(WitnessKind), "witness kind"),
        (
            program.obligations.kind,
            counts["obligations"],
            len(WitnessKind),
            "obligation kind",
        ),
        (
            program.progress.state,
            counts["progress"],
            len(ProgressState),
            "progress state",
        ),
        (
            program.action_licenses.kind,
            counts["action_licenses"],
            len(LicenseKind),
            "action license kind",
        ),
        (
            program.output_contributions.kind,
            counts["output_contributions"],
            len(OutputKind),
            "output contribution kind",
        ),
    )
    for values, count, size, label in enum_specs:
        _validate_enum(values, count, size, label)

    licenses = program.action_licenses
    if counts["action_licenses"]:
        if bool(
            jnp.any(
                licenses.action_id[: counts["action_licenses"]]
                >= manifest.topology.action_count
            )
        ) or bool(
            jnp.any(
                licenses.classifier_id[: counts["action_licenses"]] >= NUM_CLASSIFIERS
            )
        ):
            raise ValueError("action license range exceeds the selected topology")

    provenance = program.provenance
    for row in range(counts["provenance"]):
        parent_count = int(provenance.parent_count[row])
        if parent_count < 0 or parent_count > provenance.parent_ids.shape[1]:
            raise ValueError("provenance parent range exceeds fixed arity")
        parents = provenance.parent_ids[row, :parent_count]
        if bool(jnp.any(parents < 0)) or bool(jnp.any(parents >= row)):
            raise ValueError("provenance must be acyclic")
        if bool(jnp.any(provenance.parent_ids[row, parent_count:] != NULL_ROW_ID)):
            raise ValueError("provenance child padding must use the sentinel")
        if (
            int(provenance.boundary[row]) < 0
            or int(provenance.boundary[row]) > MAX_TRANSITIONS
        ):
            raise ValueError("provenance boundary is outside the archive")

    cardinalities = program.cardinalities
    for row in range(counts["cardinalities"]):
        member_count = int(cardinalities.member_count[row])
        if member_count < 0 or member_count > MAX_CARDS:
            raise ValueError("cardinality member range exceeds fixed arity")
        members = cardinalities.member_card_ids[row, :member_count]
        if bool(jnp.any(members < 0)) or bool(jnp.any(members >= MAX_CARDS)):
            raise ValueError("cardinality contains an invalid Stable Card ID")
        if bool(
            jnp.any(cardinalities.member_card_ids[row, member_count:] != NULL_ROW_ID)
        ):
            raise ValueError("cardinality member padding must use the sentinel")

    connections = program.play_connections
    prerequisites = program.play_prerequisites
    for row in range(counts["play_connections"]):
        start = int(connections.prerequisite_start[row])
        child_count = int(connections.prerequisite_count[row])
        if (
            start < 0
            or child_count < 0
            or start + child_count > counts["play_prerequisites"]
        ):
            raise ValueError("Play prerequisite child range exceeds its table")
        child_rows = slice(start, start + child_count)
        if not bool(jnp.all(prerequisites.connection_id[child_rows] == row)):
            raise ValueError("Play prerequisite child range has the wrong parent")
        if not bool(
            jnp.array_equal(
                prerequisites.order[child_rows],
                jnp.arange(child_count, dtype=jnp.int32),
            )
        ):
            raise ValueError("Play prerequisites must retain their complete order")

    obligations = program.obligations
    witnesses = program.witnesses
    for row in range(counts["obligations"]):
        start = int(obligations.witness_start[row])
        child_count = int(obligations.witness_count[row])
        if start < 0 or child_count < 0 or start + child_count > counts["witnesses"]:
            raise ValueError("obligation witness child range exceeds its table")
        if child_count and not bool(
            jnp.all(
                witnesses.connection_id[start : start + child_count]
                == obligations.connection_id[row]
            )
        ):
            raise ValueError("obligation witness child range has the wrong connection")
