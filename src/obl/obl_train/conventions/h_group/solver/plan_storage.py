"""Allocate fixed-capacity canonical action-local plans for one topology.

The constructors allocate every solver-owned table with a fixed JAX shape and
an empty valid prefix. Callers must supply a validated RuntimeShape; no
capacity is inferred from replay data or semantic content.
"""

from __future__ import annotations

import jax.numpy as jnp

from ..replay.limits import MAX_CARDS, MAX_HAND_SIZE
from .capacities import PlanRelation, RuntimeShape
from .limits import MAX_PHYSICAL_PREDICATE_ATOMS, MAX_PHYSICAL_PREDICATE_CLAUSES
from ..history.source_schema import (
    EvidenceAvailabilityTable,
    ProvenanceTable,
    SourceTable,
)
from .output_schema import OutputContributionTable
from ..rules.clues.schema import FocusedInterpretationTable
from ..rules.relationships.schema import (
    empty_relationship_tables,
)
from .decision_schema import (
    DecisionTable,
    GuardTable,
)
from .plan import ActionLocalPlan
from .knowledge_schema import (
    CardinalityTable,
    IdentityRestrictionTable,
    KnowledgeFrameTable,
    KnowledgeQueryTable,
)
from .license_schema import ActionLicenseTable
from .predicate_schema import (
    PhysicalPredicateSetTable,
    PredicateFormulaTable,
)
from .vocabulary import (
    NULL_ROW_ID,
    PhysicalPredicatePolarity,
)


def _base(capacity: int) -> dict[str, jnp.ndarray]:
    """Return empty count and validity axes for one bounded plan table."""

    return {
        "count": jnp.asarray(0, dtype=jnp.int32),
        "valid": jnp.zeros((capacity,), dtype=jnp.bool_),
    }


def _refs(capacity: int, amount: int = 1) -> jnp.ndarray:
    """Return a bounded reference axis filled with the canonical null row."""

    shape = (capacity,) if amount == 1 else (capacity, amount)
    return jnp.full(shape, NULL_ROW_ID, dtype=jnp.int32)


def _empty_tables(capacities: tuple[int, ...]) -> ActionLocalPlan:
    """Allocate owner-local empty plan tables for one static topology."""

    capacity = capacities[PlanRelation.DECISIONS]
    decisions = DecisionTable(
        **_base(capacity),
        kind=jnp.zeros(capacity, jnp.uint8),
        domain_size=jnp.zeros(capacity, jnp.uint8),
        domain_mask=jnp.zeros(capacity, jnp.uint32),
        source_id=_refs(capacity),
    )
    capacity = capacities[PlanRelation.GUARDS]
    guards = GuardTable(
        **_base(capacity),
        decision_id=_refs(capacity),
        allowed_value_mask=jnp.zeros(capacity, jnp.uint32),
        source_id=_refs(capacity),
    )
    capacity = capacities[PlanRelation.KNOWLEDGE_FRAMES]
    frames = KnowledgeFrameTable(
        **_base(capacity),
        kind=jnp.zeros(capacity, jnp.uint8),
        boundary=jnp.zeros(capacity, jnp.int16),
        observer_player=jnp.zeros(capacity, jnp.int8),
        source_id=_refs(capacity),
    )
    capacity = capacities[PlanRelation.IDENTITY_RESTRICTIONS]
    restrictions = IdentityRestrictionTable(
        **_base(capacity),
        frame_id=_refs(capacity),
        card_id=_refs(capacity),
        guard_id=_refs(capacity),
        evidence_id=_refs(capacity),
        source_id=_refs(capacity),
        allowed_identity_mask=jnp.zeros(capacity, jnp.uint32),
    )
    capacity = capacities[PlanRelation.KNOWLEDGE_QUERIES]
    queries = KnowledgeQueryTable(
        **_base(capacity),
        kind=jnp.zeros(capacity, jnp.uint8),
        frame_id=_refs(capacity),
        card_id=_refs(capacity),
        result_decision_id=_refs(capacity),
        guard_id=_refs(capacity),
        source_id=_refs(capacity),
        identity_mask=jnp.zeros(capacity, jnp.uint32),
    )
    capacity = capacities[PlanRelation.CARDINALITIES]
    cardinalities = CardinalityTable(
        **_base(capacity),
        frame_id=_refs(capacity),
        guard_id=_refs(capacity),
        source_id=_refs(capacity),
        member_count=jnp.zeros(capacity, jnp.int32),
        member_card_ids=_refs(capacity, MAX_CARDS),
        minimum_count=jnp.zeros(capacity, jnp.uint8),
        maximum_count=jnp.zeros(capacity, jnp.uint8),
        identity_mask=jnp.zeros(capacity, jnp.uint32),
    )
    capacity = capacities[PlanRelation.FOCUSED_INTERPRETATIONS]
    focused = FocusedInterpretationTable(
        **_base(capacity),
        source_id=_refs(capacity),
        action_id=_refs(capacity),
        focus_card_id=_refs(capacity),
        meaning_decision_id=_refs(capacity),
        guard_id=_refs(capacity),
        provenance_id=_refs(capacity),
        output_start=_refs(capacity),
        meaning=jnp.zeros(capacity, jnp.uint8),
    )
    connections, prerequisites, witnesses, obligations, progress = (
        empty_relationship_tables(
            connection_capacity=capacities[PlanRelation.PLAY_CONNECTIONS],
            prerequisite_capacity=capacities[PlanRelation.PLAY_PREREQUISITES],
            witness_capacity=capacities[PlanRelation.WITNESSES],
            obligation_capacity=capacities[PlanRelation.OBLIGATIONS],
            progress_capacity=capacities[PlanRelation.PROGRESS],
        )
    )
    capacity = capacities[PlanRelation.ACTION_LICENSES]
    licenses = ActionLicenseTable(
        **_base(capacity),
        positive=jnp.zeros(capacity, jnp.bool_),
        root_boundary=jnp.full(capacity, -1, jnp.int16),
        action_id=_refs(capacity),
        classifier_id=_refs(capacity),
        decision_id=_refs(capacity),
        guard_id=_refs(capacity),
        source_id=_refs(capacity),
        required_source_count=jnp.zeros(capacity, jnp.int32),
        required_source_ids=jnp.full(
            (capacity, MAX_HAND_SIZE),
            NULL_ROW_ID,
            jnp.int32,
        ),
        physical_predicate_count=jnp.zeros(capacity, jnp.int32),
        physical_card_ids=jnp.full(
            (capacity, MAX_HAND_SIZE),
            NULL_ROW_ID,
            jnp.int32,
        ),
        physical_identity_masks=jnp.zeros(
            (capacity, MAX_HAND_SIZE),
            jnp.uint32,
        ),
        physical_predicate_set_count=jnp.zeros(capacity, jnp.int32),
        physical_predicate_set_ids=_refs(capacity, MAX_HAND_SIZE),
        physical_predicate_set_expected=jnp.ones(
            (capacity, MAX_HAND_SIZE), dtype=jnp.bool_
        ),
        formula_id=_refs(capacity),
        formula_expected=jnp.ones((capacity,), dtype=jnp.bool_),
        kind=jnp.zeros(capacity, jnp.uint8),
    )
    capacity = capacities[PlanRelation.SOURCES]
    sources = SourceTable(
        **_base(capacity),
        literal=jnp.zeros(capacity, jnp.bool_),
        source_transition_index=jnp.zeros(capacity, jnp.int16),
        available_from_boundary=jnp.zeros(capacity, jnp.int16),
        provenance_id=_refs(capacity),
    )
    capacity = capacities[PlanRelation.EVIDENCE_AVAILABILITY]
    evidence = EvidenceAvailabilityTable(
        **_base(capacity),
        available=jnp.zeros(capacity, jnp.bool_),
        source_id=_refs(capacity),
        frame_id=_refs(capacity),
        guard_id=_refs(capacity),
        provenance_id=_refs(capacity),
    )
    capacity = capacities[PlanRelation.PROVENANCE]
    provenance = ProvenanceTable(
        **_base(capacity),
        source_id=_refs(capacity),
        guard_id=_refs(capacity),
        parent_count=jnp.zeros(capacity, jnp.int32),
        output_row_id=_refs(capacity),
        inherited_decision_id=_refs(capacity),
        evidence_id=_refs(capacity),
        boundary=jnp.zeros(capacity, jnp.int16),
        parent_ids=_refs(capacity, 4),
    )
    capacity = capacities[PlanRelation.OUTPUT_CONTRIBUTIONS]
    outputs = OutputContributionTable(
        **_base(capacity),
        positive=jnp.zeros(capacity, jnp.bool_),
        kind=jnp.zeros(capacity, jnp.uint8),
        target_index=_refs(capacity),
        identity_decision_id=_refs(capacity),
        physical_card_id=_refs(capacity),
        connection_id=_refs(capacity),
        physical_predicate_set_count=jnp.zeros(capacity, jnp.int32),
        physical_predicate_set_ids=_refs(capacity, MAX_HAND_SIZE),
        physical_predicate_set_expected=jnp.ones(
            (capacity, MAX_HAND_SIZE), dtype=jnp.bool_
        ),
        formula_id=_refs(capacity),
        formula_expected=jnp.ones((capacity,), dtype=jnp.bool_),
        guard_id=_refs(capacity),
        provenance_id=_refs(capacity),
        source_id=_refs(capacity),
        auxiliary_index=_refs(capacity),
        identity_mask=jnp.zeros(capacity, jnp.uint32),
        historical_actor=jnp.full((capacity,), -1, dtype=jnp.int8),
        outer_observer=jnp.full((capacity,), -1, dtype=jnp.int8),
        application_rule_id=jnp.full((capacity,), -1, dtype=jnp.int16),
        application_meaning_id=jnp.full((capacity,), -1, dtype=jnp.int16),
        application_subject_kind=jnp.zeros((capacity,), dtype=jnp.uint8),
        application_subject_id=jnp.full((capacity,), -1, dtype=jnp.int32),
        application_provenance_id=jnp.full((capacity,), -1, dtype=jnp.int32),
    )
    capacity = capacities[PlanRelation.PHYSICAL_PREDICATE_SETS]
    physical_predicates = PhysicalPredicateSetTable(
        **_base(capacity),
        clause_count=jnp.zeros((capacity,), dtype=jnp.int32),
        atom_count=jnp.zeros(
            (capacity, MAX_PHYSICAL_PREDICATE_CLAUSES),
            dtype=jnp.int32,
        ),
        physical_card_ids=jnp.full(
            (
                capacity,
                MAX_PHYSICAL_PREDICATE_CLAUSES,
                MAX_PHYSICAL_PREDICATE_ATOMS,
            ),
            NULL_ROW_ID,
            dtype=jnp.int32,
        ),
        identity_masks=jnp.zeros(
            (
                capacity,
                MAX_PHYSICAL_PREDICATE_CLAUSES,
                MAX_PHYSICAL_PREDICATE_ATOMS,
            ),
            dtype=jnp.uint32,
        ),
        polarity=jnp.full(
            (
                capacity,
                MAX_PHYSICAL_PREDICATE_CLAUSES,
                MAX_PHYSICAL_PREDICATE_ATOMS,
            ),
            int(PhysicalPredicatePolarity.MATCH),
            dtype=jnp.uint8,
        ),
    )
    capacity = capacities[PlanRelation.PREDICATE_FORMULAS]
    predicate_formulas = PredicateFormulaTable(
        **_base(capacity),
        kind=jnp.zeros((capacity,), dtype=jnp.uint8),
        physical_predicate_set_id=_refs(capacity),
        source_id=_refs(capacity),
        left_id=_refs(capacity),
        right_id=_refs(capacity),
    )
    return ActionLocalPlan(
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
        physical_predicates,
        predicate_formulas,
    )


def empty_action_local_plan(
    shape: RuntimeShape,
) -> ActionLocalPlan:
    """Allocate canonical padding for a private compiler shape.

    Args:
        shape: Proof-derived compiler capacities for the selected topology.

    Returns:
        An empty numeric plan with invalid, canonically padded rows.
    """

    return _empty_tables(shape.compiler.table_rows)
