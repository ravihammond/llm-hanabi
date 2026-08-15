"""Compose behavioral-owner relations consumed by one exact H-Group solve."""

from __future__ import annotations

from flax import struct

from ..history.source_schema import (
    EvidenceAvailabilityTable,
    ProvenanceTable,
    SourceTable,
)
from .output_schema import OutputContributionTable
from ..rules.clues.schema import FocusedInterpretationTable
from ..rules.relationships.schema import (
    ObligationTable,
    PlayConnectionTable,
    PlayPrerequisiteTable,
    ProgressTable,
    WitnessTable,
)
from .decision_schema import DecisionTable, GuardTable
from .knowledge_schema import (
    CardinalityTable,
    IdentityRestrictionTable,
    KnowledgeFrameTable,
    KnowledgeQueryTable,
)
from .license_schema import ActionLicenseTable
from .predicate_schema import PhysicalPredicateSetTable, PredicateFormulaTable


@struct.dataclass
class GuardedTemporalConstraintProgram:
    """Complete typed transient program consumed by the exact solver.

    Attributes:
        decisions: Shared finite-domain decisions.
        guards: Decision predicates guarding relational rows.
        knowledge_frames: Ontic and observer-relative temporal frames.
        identity_restrictions: Frame-local Physical Card Identity restrictions.
        knowledge_queries: Exact POSSIBLE and KNOWN queries.
        cardinalities: Joint cardinality and copy-limit constraints.
        focused_interpretations: Peer focused-meaning packages.
        play_connections: Complete Play relationships.
        play_prerequisites: Ordered Play prerequisite rows.
        witnesses: Prompt and Finesse witness alternatives.
        obligations: Prompt and Finesse obligations.
        progress: Replay-derived connection progress.
        action_licenses: Guarded follow and violation licenses.
        sources: Boundary-aware literal and convention sources.
        evidence_availability: Frame-specific evidence availability.
        provenance: Acyclic source-guarded provenance.
        output_contributions: Fixed-result reducer contributions.
        physical_predicate_sets: Shared physical DNF predicates.
        predicate_formulas: Shared typed Boolean predicate formulas.
    """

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
    physical_predicate_sets: PhysicalPredicateSetTable
    predicate_formulas: PredicateFormulaTable
