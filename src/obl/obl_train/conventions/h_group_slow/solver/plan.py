"""Own the one canonical executable action-local H-Group plan."""

from __future__ import annotations

from flax import struct

from ..history.source_schema import ProvenanceTable, SourceTable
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
)
from .license_schema import ActionLicenseTable
from .predicate_schema import PhysicalPredicateSetTable, PredicateFormulaTable


@struct.dataclass
class ActionLocalPlan:
    """Complete typed action-local plan consumed by the exact solver.

    Attributes:
        decisions: Shared finite-domain decisions.
        guards: Decision predicates guarding relational rows.
        knowledge_frames: Ontic and observer-relative temporal frames.
        identity_restrictions: Frame-local Physical Card Identity restrictions.
        cardinalities: Joint cardinality and copy-limit constraints.
        focused_interpretations: Peer focused-meaning packages.
        play_connections: Complete Play relationships.
        play_prerequisites: Ordered Play prerequisite rows.
        witnesses: Prompt and Finesse witness alternatives.
        obligations: Prompt and Finesse obligations.
        progress: Replay-derived connection progress.
        action_licenses: Guarded follow and violation licenses.
        sources: Boundary-aware literal and convention sources.
        provenance: Acyclic source-guarded provenance.
        output_contributions: Fixed-result reducer contributions.
        physical_predicate_sets: Shared physical DNF predicates.
        predicate_formulas: Shared typed Boolean predicate formulas.
    """

    decisions: DecisionTable
    guards: GuardTable
    knowledge_frames: KnowledgeFrameTable
    identity_restrictions: IdentityRestrictionTable
    cardinalities: CardinalityTable
    focused_interpretations: FocusedInterpretationTable
    play_connections: PlayConnectionTable
    play_prerequisites: PlayPrerequisiteTable
    witnesses: WitnessTable
    obligations: ObligationTable
    progress: ProgressTable
    action_licenses: ActionLicenseTable
    sources: SourceTable
    provenance: ProvenanceTable
    output_contributions: OutputContributionTable
    physical_predicate_sets: PhysicalPredicateSetTable
    predicate_formulas: PredicateFormulaTable
