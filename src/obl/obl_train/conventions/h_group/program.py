"""Typed fixed-shape Guarded Temporal Constraint Program schemas."""

from __future__ import annotations

from dataclasses import fields
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
from jax import lax
from flax import struct

from .contract import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
    NUM_FOCUSED_MEANINGS,
    NUM_IDENTITIES,
)
from ._runtime_shapes import ProgramTable

if TYPE_CHECKING:
    from .manifests import CapacityManifest

NULL_ROW_ID = -1


class CompiledProgramInvariantDefect(IntEnum):
    """JAX-safe structural validation result for a compiled program."""

    VALID = 0
    QUERY_DEPENDENCY_CYCLE = 1
    MALFORMED_COMPILED_STRUCTURE = 2


class DecisionKind(IntEnum):
    """Shared finite decision-domain kinds."""

    IDENTITY = 0
    BRANCH = 1
    WITNESS = 2
    OWNER = 3
    PROGRESS = 4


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


class PhysicalPredicatePolarity(IntEnum):
    """Whether one physical atom requires membership or non-membership."""

    MATCH = 0
    EXCLUDE = 1


class PredicateFormulaKind(IntEnum):
    """Canonical typed nodes in a topologically ordered predicate formula."""

    PHYSICAL_SET = 0
    SOURCE_ACTIVE = 1
    NOT = 2
    AND = 3
    OR = 4


class OutputKind(IntEnum):
    """Fixed output reducer destinations."""

    CARD_NOTE = 0
    PLAY_CONNECTION = 1
    OBLIGATION = 2
    ACTION_CLASSIFICATION = 3
    FOCUSED_MEANING = 4
    SEMANTIC_EVIDENCE = 5
    CLUE_FOCUS = 6


@struct.dataclass
class DecisionTable:
    """Finite Identity, Branch, Witness, Owner, Progress, and Trust decisions.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        kind: Numeric Decision kind.
        domain_size: Number of values in the finite domain axis.
        domain_mask: Currently allowed values in that axis.
        source_id: Optional owning Source row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    kind: jnp.ndarray
    domain_size: jnp.ndarray
    domain_mask: jnp.ndarray
    source_id: jnp.ndarray


@struct.dataclass
class GuardTable:
    """Decision-domain predicates guarding relational rows.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        decision_id: Referenced Decision row.
        allowed_value_mask: Decision values that activate the guard.
        source_id: Optional owning Source row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    decision_id: jnp.ndarray
    allowed_value_mask: jnp.ndarray
    source_id: jnp.ndarray


@struct.dataclass
class KnowledgeFrameTable:
    """Ontic and observer-relative temporal reasoning frames.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        kind: Numeric Knowledge Frame kind.
        boundary: Replay Boundary interpreted by the frame.
        observer_player: Perspective player for the frame.
        source_id: Optional owning Source row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    kind: jnp.ndarray
    boundary: jnp.ndarray
    observer_player: jnp.ndarray
    source_id: jnp.ndarray


@struct.dataclass
class IdentityRestrictionTable:
    """Frame-local joint Physical Card Identity restrictions.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        frame_id: Owning Knowledge Frame row.
        card_id: Restricted Stable Card ID.
        guard_id: Optional activating Guard row.
        evidence_id: Optional Evidence Availability row.
        source_id: Optional owning Source row.
        allowed_identity_mask: Allowed Physical Card Identities.
    """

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
    """Exact POSSIBLE and KNOWN query requests.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        kind: Numeric exact-query kind.
        frame_id: Queried Knowledge Frame row.
        card_id: Queried Stable Card ID.
        result_decision_id: Decision row receiving the Boolean result.
        guard_id: Optional activating Guard row.
        source_id: Optional owning Source row.
        identity_mask: Physical Card Identities being queried.
    """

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
    """Joint copy-limit and general cardinality constraints.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        frame_id: Owning Knowledge Frame row.
        guard_id: Optional activating Guard row.
        source_id: Optional owning Source row.
        member_count: Length of the member-card prefix.
        member_card_ids: Joint Stable Card ID members.
        minimum_count: Inclusive lower cardinality bound.
        maximum_count: Inclusive upper cardinality bound.
        identity_mask: Physical Card Identities counted jointly.
    """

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
    """Guarded peer focused-meaning packages.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        source_id: Owning Source row.
        action_id: Canonical Action ID being interpreted.
        focus_card_id: Focused Stable Card ID.
        meaning_decision_id: Decision selecting the peer meaning.
        guard_id: Optional activating Guard row.
        provenance_id: Supporting Provenance row.
        output_start: First associated Output Contribution row.
        meaning: Numeric focused meaning.
    """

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
    """Complete Play relationships with ordered child slices.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        source_id: Owning Source row.
        focus_card_id: Promised Stable Card ID.
        identity_decision_id: Decision for the promised identity.
        prerequisite_start: First ordered prerequisite row.
        prerequisite_count: Number of ordered prerequisite rows.
        progress_decision_id: Decision for replay-derived progress.
        guard_id: Optional activating Guard row.
        physical_predicate_set_count: Number of conjunctive physical sets.
        physical_predicate_set_ids: Referenced physical predicate sets.
        physical_predicate_set_expected: Required truth of each referenced set.
        formula_id: Optional shared Predicate Formula row.
        formula_expected: Required truth of the shared Predicate Formula.
        focus_identity_mask: Candidate identities for the focused card.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    source_id: jnp.ndarray
    focus_card_id: jnp.ndarray
    identity_decision_id: jnp.ndarray
    prerequisite_start: jnp.ndarray
    prerequisite_count: jnp.ndarray
    progress_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    physical_predicate_set_count: jnp.ndarray
    physical_predicate_set_ids: jnp.ndarray
    physical_predicate_set_expected: jnp.ndarray
    formula_id: jnp.ndarray
    formula_expected: jnp.ndarray
    focus_identity_mask: jnp.ndarray


@struct.dataclass
class PlayPrerequisiteTable:
    """Ordered prerequisite rows owned by Play connections.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        connection_id: Owning Play Connection row.
        order: Zero-based position in the prerequisite path.
        card_id: Prerequisite Stable Card ID.
        identity_decision_id: Decision for its identity.
        witness_decision_id: Decision selecting a witness.
        guard_id: Optional activating Guard row.
        source_id: Owning Source row.
        kind: Numeric witness kind.
        identity_mask: Candidate identities for the prerequisite.
    """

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
    """Prompt and Finesse witness alternatives.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        source_id: Owning Source row.
        connection_id: Related Play Connection row.
        owner_decision_id: Decision selecting the witness owner.
        card_id: Candidate Stable Card ID.
        identity_decision_id: Decision for its identity.
        guard_id: Optional activating Guard row.
        provenance_id: Supporting Provenance row.
        kind: Numeric witness kind.
        identity_mask: Candidate identities for the witness.
    """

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
    """Prompt and Finesse obligations with ordered witness slices.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        source_id: Owning Source row.
        connection_id: Related Play Connection row.
        owner_decision_id: Decision selecting the obligated player.
        progress_decision_id: Decision for replay-derived progress.
        witness_start: First ordered Witness row.
        witness_count: Number of ordered Witness rows.
        guard_id: Optional activating Guard row.
        provenance_id: Supporting Provenance row.
        kind: Numeric obligation kind.
    """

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
    """Replay-derived connection and obligation progress.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        connection_id: Related Play Connection row.
        progress_decision_id: Decision for the progress state.
        satisfied_prefix: Completed prerequisite prefix length.
        active_witness_id: Optional current Witness row.
        guard_id: Optional activating Guard row.
        state: Numeric progress state.
    """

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
    """Guarded follow and violation action licenses.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        positive: Whether this contribution asserts rather than retracts.
        root_boundary: Replay Boundary whose semantic root owns the row.
        action_id: Canonical Action ID being licensed.
        classifier_id: HSM Classification Row receiving the license.
        decision_id: Optional licensing Decision row. Root-local physical
            predicates may be unconditional.
        guard_id: Optional activating Guard row.
        source_id: Optional owning convention Source row. Root-local
            counterfactual actions have no accepted source transition.
        required_source_count: Number of conjunctive prerequisite Sources.
        required_source_ids: Complete fixed-arity Source conjunction. Every
            referenced Source must be active for the license contribution to
            apply; padding uses the null sentinel.
        physical_predicate_count: Number of conjunctive physical predicates.
        physical_card_ids: Stable Cards owning the physical predicates. Every
            declared predicate must hold for the contribution to apply;
            padding uses the null sentinel.
        physical_identity_masks: Allowed identities for each declared physical
            predicate. Padding uses the empty mask.
        physical_predicate_set_count: Number of conjunctive physical sets.
        physical_predicate_set_ids: Referenced physical predicate sets.
        physical_predicate_set_expected: Required truth of each referenced set.
        formula_id: Optional shared Predicate Formula row.
        formula_expected: Required truth of the shared Predicate Formula.
        kind: Numeric follow or violation license kind.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    positive: jnp.ndarray
    root_boundary: jnp.ndarray
    action_id: jnp.ndarray
    classifier_id: jnp.ndarray
    decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    source_id: jnp.ndarray
    required_source_count: jnp.ndarray
    required_source_ids: jnp.ndarray
    physical_predicate_count: jnp.ndarray
    physical_card_ids: jnp.ndarray
    physical_identity_masks: jnp.ndarray
    physical_predicate_set_count: jnp.ndarray
    physical_predicate_set_ids: jnp.ndarray
    physical_predicate_set_expected: jnp.ndarray
    formula_id: jnp.ndarray
    formula_expected: jnp.ndarray
    kind: jnp.ndarray


@struct.dataclass
class SourceTable:
    """Boundary-aware literal and convention sources.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        literal: Whether the source records immutable literal history.
        source_transition_index: Emitting Canonical Transition index.
        available_from_boundary: First Replay Boundary containing the source.
        provenance_id: Optional supporting Provenance row. Raw accepted
            transition Sources are self-identifying through
            ``source_transition_index``.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    literal: jnp.ndarray
    source_transition_index: jnp.ndarray
    available_from_boundary: jnp.ndarray
    provenance_id: jnp.ndarray


@struct.dataclass
class EvidenceAvailabilityTable:
    """Frame-specific source-evidence availability.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        available: Whether the source is evidence in this frame.
        source_id: Evaluated Source row.
        frame_id: Evaluating Knowledge Frame row.
        guard_id: Optional activating Guard row.
        provenance_id: Supporting Provenance row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    available: jnp.ndarray
    source_id: jnp.ndarray
    frame_id: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray


@struct.dataclass
class ProvenanceTable:
    """Acyclic source-guarded provenance with bounded parent slices.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        source_id: Owning Source row.
        guard_id: Optional activating Guard row.
        parent_count: Length of the parent-ID prefix.
        output_row_id: Derived Output Contribution row.
        inherited_decision_id: Optional inherited Decision row.
        evidence_id: Optional Evidence Availability row.
        boundary: Replay Boundary at which the relation applies.
        parent_ids: Earlier supporting Provenance rows.
    """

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
    """Guarded contributions to fixed-shape HSM Result reducers.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        positive: Whether this contribution asserts rather than retracts.
        kind: Numeric output reducer destination.
        target_index: Primary fixed-result axis index.
        identity_decision_id: Optional contributing Identity Decision row.
        physical_card_id: Optional Stable Card whose exact physical assignment
            controls this contribution's identity-valued semantic application.
        connection_id: Optional associated Play Connection row whose correlated
            semantic package owns this contribution.
        physical_predicate_set_count: Number of conjunctive physical sets.
        physical_predicate_set_ids: Referenced physical predicate sets.
        physical_predicate_set_expected: Required truth of each referenced set.
        formula_id: Optional shared Predicate Formula row.
        formula_expected: Required truth of the shared Predicate Formula.
        guard_id: Optional activating Guard row.
        provenance_id: Optional supporting Provenance row. Root-local physical
            contributions need no derived provenance.
        source_id: Optional owning Source row. Root-local physical
            contributions are not convention-source dependent.
        auxiliary_index: Secondary fixed-result axis index.
        identity_mask: Contributed Physical Card Identity mask.
        source_transition_index: Canonical Transition that declared the application.
        historical_actor: Actor at the originating transition.
        outer_observer: Observer whose convention meaning is compiled.
        application_rule_id: Stable compiler-declared application rule.
        application_meaning_id: Stable compiler-declared application meaning.
        application_subject_kind: Stable kind of the semantic subject.
        application_subject_id: Stable identifier of the semantic subject.
        application_provenance_id: Stable result-level semantic provenance row.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    positive: jnp.ndarray
    kind: jnp.ndarray
    target_index: jnp.ndarray
    identity_decision_id: jnp.ndarray
    physical_card_id: jnp.ndarray
    connection_id: jnp.ndarray
    physical_predicate_set_count: jnp.ndarray
    physical_predicate_set_ids: jnp.ndarray
    physical_predicate_set_expected: jnp.ndarray
    formula_id: jnp.ndarray
    formula_expected: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray
    source_id: jnp.ndarray
    auxiliary_index: jnp.ndarray
    identity_mask: jnp.ndarray
    source_transition_index: jnp.ndarray
    historical_actor: jnp.ndarray
    outer_observer: jnp.ndarray
    application_rule_id: jnp.ndarray
    application_meaning_id: jnp.ndarray
    application_subject_kind: jnp.ndarray
    application_subject_id: jnp.ndarray
    application_provenance_id: jnp.ndarray


@struct.dataclass
class PhysicalPredicateSetTable:
    """Canonical fixed-shape disjunctions of signed physical identity atoms.

    Each valid row is an OR of a nonempty clause prefix. Each active clause is
    an AND of a nonempty atom prefix. A MATCH atom requires its Stable Card to
    belong to ``identity_masks``; an EXCLUDE atom requires non-membership.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        clause_count: Number of disjunctive clauses in each set.
        atom_count: Number of conjunctive atoms in each clause.
        physical_card_ids: Stable Card owning each atom.
        identity_masks: Identity subset tested by each atom.
        polarity: MATCH or EXCLUDE for each atom.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    clause_count: jnp.ndarray
    atom_count: jnp.ndarray
    physical_card_ids: jnp.ndarray
    identity_masks: jnp.ndarray
    polarity: jnp.ndarray


@struct.dataclass
class PredicateFormulaTable:
    """Topologically ordered shared Boolean formulas over semantic leaves.

    Every row uses exactly the operands defined by its ``kind``. Physical-set
    and Source leaves carry one typed reference, NOT carries ``left_id``, and
    AND/OR carry both child IDs. Operator children always precede their parent,
    which makes evaluation fixed-shape and cycle-free.

    Attributes:
        count: Length of the valid row prefix.
        valid: Explicit row-validity prefix.
        kind: Numeric :class:`PredicateFormulaKind`.
        physical_predicate_set_id: Physical-set leaf reference or null.
        source_id: Source-active leaf reference or null.
        left_id: Unary/binary left child or null.
        right_id: Binary right child or null.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    kind: jnp.ndarray
    physical_predicate_set_id: jnp.ndarray
    source_id: jnp.ndarray
    left_id: jnp.ndarray
    right_id: jnp.ndarray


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


def _base(capacity: int) -> dict[str, jnp.ndarray]:
    return {
        "count": jnp.asarray(0, dtype=jnp.int32),
        "valid": jnp.zeros((capacity,), dtype=jnp.bool_),
    }


def _refs(capacity: int, amount: int = 1) -> jnp.ndarray:
    shape = (capacity,) if amount == 1 else (capacity, amount)
    return jnp.full(shape, NULL_ROW_ID, dtype=jnp.int32)


def _empty_tables(capacities: tuple[int, ...]) -> GuardedTemporalConstraintProgram:
    capacity = capacities[ProgramTable.DECISIONS]
    decisions = DecisionTable(
        **_base(capacity),
        kind=jnp.zeros(capacity, jnp.uint8),
        domain_size=jnp.zeros(capacity, jnp.uint8),
        domain_mask=jnp.zeros(capacity, jnp.uint32),
        source_id=_refs(capacity),
    )
    capacity = capacities[ProgramTable.GUARDS]
    guards = GuardTable(
        **_base(capacity),
        decision_id=_refs(capacity),
        allowed_value_mask=jnp.zeros(capacity, jnp.uint32),
        source_id=_refs(capacity),
    )
    capacity = capacities[ProgramTable.KNOWLEDGE_FRAMES]
    frames = KnowledgeFrameTable(
        **_base(capacity),
        kind=jnp.zeros(capacity, jnp.uint8),
        boundary=jnp.zeros(capacity, jnp.int16),
        observer_player=jnp.zeros(capacity, jnp.int8),
        source_id=_refs(capacity),
    )
    capacity = capacities[ProgramTable.IDENTITY_RESTRICTIONS]
    restrictions = IdentityRestrictionTable(
        **_base(capacity),
        frame_id=_refs(capacity),
        card_id=_refs(capacity),
        guard_id=_refs(capacity),
        evidence_id=_refs(capacity),
        source_id=_refs(capacity),
        allowed_identity_mask=jnp.zeros(capacity, jnp.uint32),
    )
    capacity = capacities[ProgramTable.KNOWLEDGE_QUERIES]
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
    capacity = capacities[ProgramTable.CARDINALITIES]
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
    capacity = capacities[ProgramTable.FOCUSED_INTERPRETATIONS]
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
    capacity = capacities[ProgramTable.PLAY_CONNECTIONS]
    connections = PlayConnectionTable(
        **_base(capacity),
        source_id=_refs(capacity),
        focus_card_id=_refs(capacity),
        identity_decision_id=_refs(capacity),
        prerequisite_start=_refs(capacity),
        prerequisite_count=jnp.zeros(capacity, jnp.int32),
        progress_decision_id=_refs(capacity),
        guard_id=_refs(capacity),
        physical_predicate_set_count=jnp.zeros(capacity, jnp.int32),
        physical_predicate_set_ids=_refs(capacity, MAX_HAND_SIZE),
        physical_predicate_set_expected=jnp.ones(
            (capacity, MAX_HAND_SIZE), dtype=jnp.bool_
        ),
        formula_id=_refs(capacity),
        formula_expected=jnp.ones((capacity,), dtype=jnp.bool_),
        focus_identity_mask=jnp.zeros(capacity, jnp.uint32),
    )
    capacity = capacities[ProgramTable.PLAY_PREREQUISITES]
    prerequisites = PlayPrerequisiteTable(
        **_base(capacity),
        connection_id=_refs(capacity),
        order=_refs(capacity),
        card_id=_refs(capacity),
        identity_decision_id=_refs(capacity),
        witness_decision_id=_refs(capacity),
        guard_id=_refs(capacity),
        source_id=_refs(capacity),
        kind=jnp.zeros(capacity, jnp.uint8),
        identity_mask=jnp.zeros(capacity, jnp.uint32),
    )
    capacity = capacities[ProgramTable.WITNESSES]
    witnesses = WitnessTable(
        **_base(capacity),
        source_id=_refs(capacity),
        connection_id=_refs(capacity),
        owner_decision_id=_refs(capacity),
        card_id=_refs(capacity),
        identity_decision_id=_refs(capacity),
        guard_id=_refs(capacity),
        provenance_id=_refs(capacity),
        kind=jnp.zeros(capacity, jnp.uint8),
        identity_mask=jnp.zeros(capacity, jnp.uint32),
    )
    capacity = capacities[ProgramTable.OBLIGATIONS]
    obligations = ObligationTable(
        **_base(capacity),
        source_id=_refs(capacity),
        connection_id=_refs(capacity),
        owner_decision_id=_refs(capacity),
        progress_decision_id=_refs(capacity),
        witness_start=_refs(capacity),
        witness_count=jnp.zeros(capacity, jnp.int32),
        guard_id=_refs(capacity),
        provenance_id=_refs(capacity),
        kind=jnp.zeros(capacity, jnp.uint8),
    )
    capacity = capacities[ProgramTable.PROGRESS]
    progress = ProgressTable(
        **_base(capacity),
        connection_id=_refs(capacity),
        progress_decision_id=_refs(capacity),
        satisfied_prefix=jnp.zeros(capacity, jnp.int32),
        active_witness_id=_refs(capacity),
        guard_id=_refs(capacity),
        state=jnp.zeros(capacity, jnp.uint8),
    )
    capacity = capacities[ProgramTable.ACTION_LICENSES]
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
    capacity = capacities[ProgramTable.SOURCES]
    sources = SourceTable(
        **_base(capacity),
        literal=jnp.zeros(capacity, jnp.bool_),
        source_transition_index=jnp.zeros(capacity, jnp.int16),
        available_from_boundary=jnp.zeros(capacity, jnp.int16),
        provenance_id=_refs(capacity),
    )
    capacity = capacities[ProgramTable.EVIDENCE_AVAILABILITY]
    evidence = EvidenceAvailabilityTable(
        **_base(capacity),
        available=jnp.zeros(capacity, jnp.bool_),
        source_id=_refs(capacity),
        frame_id=_refs(capacity),
        guard_id=_refs(capacity),
        provenance_id=_refs(capacity),
    )
    capacity = capacities[ProgramTable.PROVENANCE]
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
    capacity = capacities[ProgramTable.OUTPUT_CONTRIBUTIONS]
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
        source_transition_index=jnp.full((capacity,), -1, dtype=jnp.int16),
        historical_actor=jnp.full((capacity,), -1, dtype=jnp.int8),
        outer_observer=jnp.full((capacity,), -1, dtype=jnp.int8),
        application_rule_id=jnp.full((capacity,), -1, dtype=jnp.int16),
        application_meaning_id=jnp.full((capacity,), -1, dtype=jnp.int16),
        application_subject_kind=jnp.zeros((capacity,), dtype=jnp.uint8),
        application_subject_id=jnp.full((capacity,), -1, dtype=jnp.int16),
        application_provenance_id=jnp.full((capacity,), -1, dtype=jnp.int32),
    )
    capacity = capacities[ProgramTable.PHYSICAL_PREDICATE_SETS]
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
    capacity = capacities[ProgramTable.PREDICATE_FORMULAS]
    predicate_formulas = PredicateFormulaTable(
        **_base(capacity),
        kind=jnp.zeros((capacity,), dtype=jnp.uint8),
        physical_predicate_set_id=_refs(capacity),
        source_id=_refs(capacity),
        left_id=_refs(capacity),
        right_id=_refs(capacity),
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
        physical_predicates,
        predicate_formulas,
    )


def empty_constraint_program(
    manifest: CapacityManifest,
) -> GuardedTemporalConstraintProgram:
    """Allocate canonical padding for a generated compiler manifest.

    Args:
        manifest: Generated compiler capacities for the selected topology.

    Returns:
        An empty numeric program with invalid, canonically padded rows.
    """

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


def _with_one_physical_predicate_set_reference(table: Any) -> Any:
    """Populate the shared optional-set conjunction with one canonical ref."""

    capacity = table.valid.shape[0]
    return table.replace(
        physical_predicate_set_count=jnp.ones((capacity,), dtype=jnp.int32),
        physical_predicate_set_ids=(
            jnp.full(
                (capacity, MAX_HAND_SIZE),
                NULL_ROW_ID,
                dtype=jnp.int32,
            ).at[:, 0].set(0)
        ),
        physical_predicate_set_expected=jnp.ones(
            (capacity, MAX_HAND_SIZE), dtype=jnp.bool_
        ),
    )


def _maximum_physical_predicate_sets(
    table: PhysicalPredicateSetTable,
) -> PhysicalPredicateSetTable:
    """Populate every set row with one canonical always-representable atom."""

    capacity = table.valid.shape[0]
    atom_shape = table.physical_card_ids.shape
    return table.replace(
        clause_count=jnp.ones((capacity,), dtype=jnp.int32),
        atom_count=(
            jnp.zeros(
                (capacity, MAX_PHYSICAL_PREDICATE_CLAUSES),
                dtype=jnp.int32,
            ).at[:, 0].set(1)
        ),
        physical_card_ids=(
            jnp.full(atom_shape, NULL_ROW_ID, dtype=jnp.int32).at[:, 0, 0].set(0)
        ),
        identity_masks=(
            jnp.zeros(atom_shape, dtype=jnp.uint32).at[:, 0, 0].set(
                jnp.uint32((1 << NUM_IDENTITIES) - 1)
            )
        ),
        polarity=jnp.full(
            atom_shape,
            int(PhysicalPredicatePolarity.MATCH),
            dtype=jnp.uint8,
        ),
    )


def _maximum_predicate_formulas(
    table: PredicateFormulaTable,
) -> PredicateFormulaTable:
    """Populate every formula row as one canonical physical-set leaf."""

    capacity = table.valid.shape[0]
    return table.replace(
        kind=jnp.full(
            (capacity,),
            int(PredicateFormulaKind.PHYSICAL_SET),
            dtype=jnp.uint8,
        ),
        physical_predicate_set_id=jnp.zeros((capacity,), dtype=jnp.int32),
        source_id=_refs(capacity),
        left_id=_refs(capacity),
        right_id=_refs(capacity),
    )


def maximum_constraint_program(
    manifest: CapacityManifest,
) -> GuardedTemporalConstraintProgram:
    """Construct a structurally valid program that reaches every final row.

    Args:
        manifest: Generated compiler capacities for the selected topology.

    Returns:
        A valid program whose explicit prefixes fill every table.

    Raises:
        ValueError: If a generated child capacity cannot cover its parents.
    """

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
            identity_mask=jnp.full(
                program.cardinalities.valid.shape,
                (1 << NUM_IDENTITIES) - 1,
                dtype=jnp.uint32,
            ),
        ),
        identity_restrictions=program.identity_restrictions.replace(
            allowed_identity_mask=jnp.full(
                program.identity_restrictions.valid.shape,
                (1 << NUM_IDENTITIES) - 1,
                dtype=jnp.uint32,
            )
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
            identity_mask=jnp.full(
                program.knowledge_queries.valid.shape,
                (1 << NUM_IDENTITIES) - 1,
                dtype=jnp.uint32,
            ),
        ),
        play_connections=_with_one_physical_predicate_set_reference(
            program.play_connections
        ).replace(
            prerequisite_start=jnp.arange(connection_count, dtype=jnp.int32) * 4,
            prerequisite_count=jnp.full((connection_count,), 4, dtype=jnp.int32),
            focus_identity_mask=jnp.full(
                (connection_count,), (1 << NUM_IDENTITIES) - 1, dtype=jnp.uint32
            ),
        ),
        play_prerequisites=program.play_prerequisites.replace(
            connection_id=jnp.arange(prerequisite_count, dtype=jnp.int32) // 4,
            order=jnp.arange(prerequisite_count, dtype=jnp.int32) % 4,
            identity_mask=jnp.full(
                (prerequisite_count,), (1 << NUM_IDENTITIES) - 1, dtype=jnp.uint32
            ),
        ),
        witnesses=program.witnesses.replace(
            identity_mask=jnp.full(
                program.witnesses.valid.shape,
                (1 << NUM_IDENTITIES) - 1,
                dtype=jnp.uint32,
            )
        ),
        obligations=program.obligations.replace(
            # Selected-action manifests intentionally retain one sentinel
            # witness. Reuse it across maximum-shape obligation rows; child
            # ranges need to be representable, not globally disjoint.
            witness_start=(
                jnp.arange(program.obligations.valid.shape[0], dtype=jnp.int32)
                % witness_count
            ),
            witness_count=jnp.ones(program.obligations.valid.shape, dtype=jnp.int32),
        ),
        action_licenses=_with_one_physical_predicate_set_reference(
            program.action_licenses
        ).replace(
            source_id=jnp.full_like(program.action_licenses.source_id, NULL_ROW_ID),
            required_source_count=jnp.zeros_like(
                program.action_licenses.required_source_count,
            ),
            required_source_ids=jnp.full_like(
                program.action_licenses.required_source_ids,
                NULL_ROW_ID,
            ),
            physical_predicate_count=jnp.zeros_like(
                program.action_licenses.physical_predicate_count,
            ),
            physical_card_ids=jnp.full_like(
                program.action_licenses.physical_card_ids,
                NULL_ROW_ID,
            ),
            physical_identity_masks=jnp.zeros_like(
                program.action_licenses.physical_identity_masks,
            ),
        ),
        output_contributions=_with_one_physical_predicate_set_reference(
            program.output_contributions
        ),
        physical_predicate_sets=_maximum_physical_predicate_sets(
            program.physical_predicate_sets
        ),
        predicate_formulas=_maximum_predicate_formulas(
            program.predicate_formulas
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


def _validate_integer_range(
    values: jnp.ndarray, count: int, upper_bound: int, label: str
) -> None:
    active = values[:count]
    if not bool(jnp.all(jnp.logical_and(active >= 0, active < upper_bound))):
        raise ValueError(f"{label} is outside its declared range")


def _validate_nonempty_mask(
    values: jnp.ndarray, count: int, width: int, label: str
) -> None:
    active = values[:count]
    valid_bits = (1 << width) - 1
    if not bool(jnp.all(jnp.logical_and(active != 0, (active & ~valid_bits) == 0))):
        raise ValueError(f"{label} is empty or exceeds its declared axis")


def _predicate_formula_reference_malformed(
    table: Any,
    row_count: jnp.ndarray,
    formula_count: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether one consumer has a malformed optional formula gate."""

    row_axis = jnp.arange(table.valid.shape[0], dtype=jnp.int32)
    row_active = row_axis < row_count
    formula_id = table.formula_id.astype(jnp.int32)
    in_range = (formula_id >= 0) & (formula_id < formula_count)
    absent = formula_id == NULL_ROW_ID
    return jnp.any(
        row_active
        & (
            (~absent & ~in_range)
            | (absent & ~table.formula_expected.astype(jnp.bool_))
        )
    )


def _predicate_formulas_malformed(
    table: PredicateFormulaTable,
    formula_count: jnp.ndarray,
    predicate_set_count: jnp.ndarray,
    source_count: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether typed formula operands violate their canonical shape."""

    row_axis = jnp.arange(table.valid.shape[0], dtype=jnp.int32)
    active = row_axis < formula_count
    kind = table.kind.astype(jnp.int32)
    physical = kind == int(PredicateFormulaKind.PHYSICAL_SET)
    source = kind == int(PredicateFormulaKind.SOURCE_ACTIVE)
    unary = kind == int(PredicateFormulaKind.NOT)
    binary = (kind == int(PredicateFormulaKind.AND)) | (
        kind == int(PredicateFormulaKind.OR)
    )
    known_kind = physical | source | unary | binary
    physical_id = table.physical_predicate_set_id.astype(jnp.int32)
    source_id = table.source_id.astype(jnp.int32)
    left_id = table.left_id.astype(jnp.int32)
    right_id = table.right_id.astype(jnp.int32)
    null_physical = physical_id == NULL_ROW_ID
    null_source = source_id == NULL_ROW_ID
    null_left = left_id == NULL_ROW_ID
    null_right = right_id == NULL_ROW_ID
    physical_valid = (physical_id >= 0) & (physical_id < predicate_set_count)
    source_valid = (source_id >= 0) & (source_id < source_count)
    left_precedes = (left_id >= 0) & (left_id < row_axis)
    right_precedes = (right_id >= 0) & (right_id < row_axis)
    typed_operands_valid = (
        (
            physical
            & physical_valid
            & null_source
            & null_left
            & null_right
        )
        | (
            source
            & null_physical
            & source_valid
            & null_left
            & null_right
        )
        | (
            unary
            & null_physical
            & null_source
            & left_precedes
            & null_right
        )
        | (
            binary
            & null_physical
            & null_source
            & left_precedes
            & right_precedes
        )
    )
    return jnp.any(active & (~known_kind | ~typed_operands_valid))


def _validate_predicate_formula_references(
    table: Any,
    row_count: int,
    formula_count: int,
    label: str,
) -> None:
    """Validate one consumer's optional shared Predicate Formula gate."""

    formula_ids = table.formula_id[:row_count].astype(jnp.int32)
    expected = table.formula_expected[:row_count].astype(jnp.bool_)
    in_range = (formula_ids >= 0) & (formula_ids < formula_count)
    absent = formula_ids == NULL_ROW_ID
    if bool(jnp.any(~absent & ~in_range)):
        raise ValueError(f"{label} contains a dangling predicate formula")
    if bool(jnp.any(absent & ~expected)):
        raise ValueError(f"{label} absent predicate formula must expect true")


def _validate_predicate_formulas(
    table: PredicateFormulaTable,
    formula_count: int,
    predicate_set_count: int,
    source_count: int,
) -> None:
    """Validate typed, canonical, backward-only Predicate Formula rows."""

    for row in range(formula_count):
        kind = int(table.kind[row])
        physical_id = int(table.physical_predicate_set_id[row])
        source_id = int(table.source_id[row])
        left_id = int(table.left_id[row])
        right_id = int(table.right_id[row])
        if kind == int(PredicateFormulaKind.PHYSICAL_SET):
            valid = (
                0 <= physical_id < predicate_set_count
                and source_id == NULL_ROW_ID
                and left_id == NULL_ROW_ID
                and right_id == NULL_ROW_ID
            )
        elif kind == int(PredicateFormulaKind.SOURCE_ACTIVE):
            valid = (
                physical_id == NULL_ROW_ID
                and 0 <= source_id < source_count
                and left_id == NULL_ROW_ID
                and right_id == NULL_ROW_ID
            )
        elif kind == int(PredicateFormulaKind.NOT):
            valid = (
                physical_id == NULL_ROW_ID
                and source_id == NULL_ROW_ID
                and 0 <= left_id < row
                and right_id == NULL_ROW_ID
            )
        elif kind in (
            int(PredicateFormulaKind.AND),
            int(PredicateFormulaKind.OR),
        ):
            valid = (
                physical_id == NULL_ROW_ID
                and source_id == NULL_ROW_ID
                and 0 <= left_id < row
                and 0 <= right_id < row
            )
        else:
            valid = False
        if not valid:
            raise ValueError(
                f"predicate formula row {row} has malformed typed operands"
            )


def _physical_predicate_reference_malformed(
    table: Any,
    row_count: jnp.ndarray,
    predicate_set_count: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether one table has malformed predicate-set conjunctions."""

    row_axis = jnp.arange(table.valid.shape[0], dtype=jnp.int32)
    row_active = row_axis < row_count
    reference_count = table.physical_predicate_set_count.astype(jnp.int32)
    reference_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    declared = reference_axis[None, :] < reference_count[:, None]
    reference_ids = table.physical_predicate_set_ids.astype(jnp.int32)
    expected = table.physical_predicate_set_expected.astype(jnp.bool_)
    sorted_references = jnp.sort(
        jnp.where(declared, reference_ids, predicate_set_count),
        axis=-1,
    )
    duplicate_reference = jnp.any(
        (sorted_references[:, 1:] == sorted_references[:, :-1])
        & (sorted_references[:, 1:] < predicate_set_count),
        axis=-1,
    )
    return (
        jnp.any(
            row_active
            & ((reference_count < 0) | (reference_count > MAX_HAND_SIZE))
        )
        | jnp.any(
            row_active[:, None]
            & declared
            & ((reference_ids < 0) | (reference_ids >= predicate_set_count))
        )
        | jnp.any(
            row_active[:, None]
            & ~declared
            & ((reference_ids != NULL_ROW_ID) | ~expected)
        )
        | jnp.any(row_active & duplicate_reference)
    )


def _physical_predicate_sets_malformed(
    table: PhysicalPredicateSetTable,
    set_count: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether physical DNF rows violate fixed-shape invariants."""

    set_axis = jnp.arange(table.valid.shape[0], dtype=jnp.int32)
    set_active = set_axis < set_count
    clause_count = table.clause_count.astype(jnp.int32)
    clause_axis = jnp.arange(
        MAX_PHYSICAL_PREDICATE_CLAUSES,
        dtype=jnp.int32,
    )
    clause_active = clause_axis[None, :] < clause_count[:, None]
    atom_count = table.atom_count.astype(jnp.int32)
    atom_axis = jnp.arange(MAX_PHYSICAL_PREDICATE_ATOMS, dtype=jnp.int32)
    atom_active = clause_active[:, :, None] & (
        atom_axis[None, None, :] < atom_count[:, :, None]
    )
    card_ids = table.physical_card_ids.astype(jnp.int32)
    identity_masks = table.identity_masks.astype(jnp.uint32)
    polarity = table.polarity.astype(jnp.uint8)
    declared_identity_mask = jnp.uint32((1 << NUM_IDENTITIES) - 1)
    canonical_padding = (
        (card_ids == NULL_ROW_ID)
        & (identity_masks == jnp.uint32(0))
        & (polarity == int(PhysicalPredicatePolarity.MATCH))
    )
    sorted_cards = jnp.sort(
        jnp.where(atom_active, card_ids, MAX_CARDS),
        axis=-1,
    )
    duplicate_card = jnp.any(
        (sorted_cards[..., 1:] == sorted_cards[..., :-1])
        & (sorted_cards[..., 1:] < MAX_CARDS),
        axis=-1,
    )
    return (
        jnp.any(
            set_active
            & (
                (clause_count < 1)
                | (clause_count > MAX_PHYSICAL_PREDICATE_CLAUSES)
            )
        )
        | jnp.any(
            set_active[:, None]
            & clause_active
            & ((atom_count < 1) | (atom_count > MAX_PHYSICAL_PREDICATE_ATOMS))
        )
        | jnp.any(set_active[:, None] & ~clause_active & (atom_count != 0))
        | jnp.any(
            set_active[:, None, None]
            & atom_active
            & (
                (card_ids < 0)
                | (card_ids >= MAX_CARDS)
                | (identity_masks == 0)
                | ((identity_masks & ~declared_identity_mask) != 0)
                | (polarity >= len(PhysicalPredicatePolarity))
            )
        )
        | jnp.any(
            set_active[:, None, None] & ~atom_active & ~canonical_padding
        )
        | jnp.any(set_active[:, None] & clause_active & duplicate_card)
    )


def _validate_physical_predicate_references(
    table: Any,
    row_count: int,
    predicate_set_count: int,
    label: str,
) -> None:
    """Validate one fixed-width conjunction of physical predicate sets."""

    counts = table.physical_predicate_set_count[:row_count].astype(jnp.int32)
    if bool(jnp.any((counts < 0) | (counts > MAX_HAND_SIZE))):
        raise ValueError(f"{label} predicate set count exceeds fixed arity")
    axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    declared = axis[None, :] < counts[:, None]
    reference_ids = table.physical_predicate_set_ids[:row_count].astype(jnp.int32)
    expected = table.physical_predicate_set_expected[:row_count].astype(jnp.bool_)
    if bool(
        jnp.any(
            declared
            & ((reference_ids < 0) | (reference_ids >= predicate_set_count))
        )
    ):
        raise ValueError(f"{label} contains a dangling physical predicate set")
    if bool(jnp.any(~declared & ((reference_ids != NULL_ROW_ID) | ~expected))):
        raise ValueError(f"{label} predicate set padding must be canonical")
    for row in range(row_count):
        count = int(counts[row])
        if len(set(int(value) for value in reference_ids[row, :count])) != count:
            raise ValueError(
                f"{label} predicate set references must use distinct rows"
            )


def _validate_physical_predicate_sets(
    table: PhysicalPredicateSetTable,
    set_count: int,
) -> None:
    """Validate canonical fixed-shape DNF storage with precise host errors."""

    declared_identity_mask = jnp.uint32((1 << NUM_IDENTITIES) - 1)
    for set_id in range(set_count):
        clause_count = int(table.clause_count[set_id])
        if clause_count < 1 or clause_count > MAX_PHYSICAL_PREDICATE_CLAUSES:
            raise ValueError("physical predicate set clause count exceeds fixed arity")
        for clause_id in range(MAX_PHYSICAL_PREDICATE_CLAUSES):
            atom_count = int(table.atom_count[set_id, clause_id])
            clause_active = clause_id < clause_count
            if clause_active and (
                atom_count < 1 or atom_count > MAX_PHYSICAL_PREDICATE_ATOMS
            ):
                raise ValueError(
                    "physical predicate set atom count exceeds fixed arity"
                )
            if not clause_active and atom_count != 0:
                raise ValueError("physical predicate set clause padding is not empty")
            active_atoms = atom_count if clause_active else 0
            cards = table.physical_card_ids[set_id, clause_id]
            masks = table.identity_masks[set_id, clause_id].astype(jnp.uint32)
            polarity = table.polarity[set_id, clause_id].astype(jnp.uint8)
            if active_atoms:
                if bool(
                    jnp.any(
                        (cards[:active_atoms] < 0)
                        | (cards[:active_atoms] >= MAX_CARDS)
                    )
                ):
                    raise ValueError(
                        "physical predicate set contains an invalid Stable Card"
                    )
                if bool(
                    jnp.any(
                        (masks[:active_atoms] == 0)
                        | ((masks[:active_atoms] & ~declared_identity_mask) != 0)
                    )
                ):
                    raise ValueError(
                        "physical predicate set contains an invalid identity mask"
                    )
                if bool(
                    jnp.any(polarity[:active_atoms] >= len(PhysicalPredicatePolarity))
                ):
                    raise ValueError(
                        "physical predicate set contains an invalid polarity"
                    )
                if len(set(int(card) for card in cards[:active_atoms])) != active_atoms:
                    raise ValueError(
                        "physical predicate set clauses require distinct Stable Cards"
                    )
            if not bool(
                jnp.all(cards[active_atoms:] == NULL_ROW_ID)
                & jnp.all(masks[active_atoms:] == jnp.uint32(0))
                & jnp.all(
                    polarity[active_atoms:]
                    == int(PhysicalPredicatePolarity.MATCH)
                )
            ):
                raise ValueError("physical predicate set atom padding is not canonical")


def compiled_program_invariant_defect(
    program: GuardedTemporalConstraintProgram,
) -> jnp.ndarray:
    """Return a typed structural defect without exceptions or tracer coercion.

    The report is a scalar ``uint8`` and can run under ``jax.jit``. It validates
    dynamic count/prefix structure, solver-critical references and Decision
    domains, then detects exact-query dependency cycles.
    """

    counts: dict[str, jnp.ndarray] = {}
    malformed = jnp.asarray(False, dtype=jnp.bool_)
    for name in _TABLE_NAMES:
        table = getattr(program, name)
        count = table.count.astype(jnp.int32)
        capacity = table.valid.shape[0]
        counts[name] = count
        expected = jnp.arange(capacity, dtype=jnp.int32) < count
        malformed |= (count < 0) | (count > capacity) | jnp.any(table.valid != expected)

    reference_specs = (
        ("guards", "decision_id", "decisions", True),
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
        ("action_licenses", "decision_id", "decisions", False),
        ("action_licenses", "guard_id", "guards", False),
        ("action_licenses", "source_id", "sources", False),
        ("sources", "provenance_id", "provenance", False),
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
        ("output_contributions", "connection_id", "play_connections", False),
        ("output_contributions", "guard_id", "guards", False),
        ("output_contributions", "provenance_id", "provenance", False),
        ("output_contributions", "source_id", "sources", False),
    )
    for table_name, field_name, target_name, required in reference_specs:
        table = getattr(program, table_name)
        values = getattr(table, field_name).astype(jnp.int32)
        active = jnp.arange(values.shape[0], dtype=jnp.int32) < counts[table_name]
        valid_reference = (values >= 0) & (values < counts[target_name])
        if not required:
            valid_reference |= values == NULL_ROW_ID
        malformed |= jnp.any(active & ~valid_reference)

    for table_name in (
        "play_connections",
        "action_licenses",
        "output_contributions",
    ):
        malformed |= _physical_predicate_reference_malformed(
            getattr(program, table_name),
            counts[table_name],
            counts["physical_predicate_sets"],
        )
        malformed |= _predicate_formula_reference_malformed(
            getattr(program, table_name),
            counts[table_name],
            counts["predicate_formulas"],
        )
    malformed |= _physical_predicate_sets_malformed(
        program.physical_predicate_sets,
        counts["physical_predicate_sets"],
    )
    malformed |= _predicate_formulas_malformed(
        program.predicate_formulas,
        counts["predicate_formulas"],
        counts["physical_predicate_sets"],
        counts["sources"],
    )

    licenses = program.action_licenses
    license_active = (
        jnp.arange(licenses.valid.shape[0], dtype=jnp.int32) < counts["action_licenses"]
    )
    malformed |= jnp.any(
        license_active
        & ((licenses.root_boundary < 0) | (licenses.root_boundary > MAX_TRANSITIONS))
    )
    safe_license_sources = jnp.clip(
        licenses.source_id,
        0,
        program.sources.valid.shape[0] - 1,
    )
    sourced_license = license_active & (licenses.source_id >= 0)
    malformed |= jnp.any(
        sourced_license
        & (
            program.sources.source_transition_index[safe_license_sources]
            >= licenses.root_boundary
        )
    )
    required_source_count = licenses.required_source_count.astype(jnp.int32)
    required_slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    required_slot = required_slot_axis[None, :] < required_source_count[:, None]
    required_source_ids = licenses.required_source_ids.astype(jnp.int32)
    safe_required_sources = jnp.clip(
        required_source_ids,
        0,
        program.sources.valid.shape[0] - 1,
    )
    malformed |= jnp.any(
        license_active
        & ((required_source_count < 0) | (required_source_count > MAX_HAND_SIZE))
    )
    malformed |= jnp.any(
        license_active[:, None]
        & required_slot
        & ((required_source_ids < 0) | (required_source_ids >= counts["sources"]))
    )
    malformed |= jnp.any(
        license_active[:, None] & ~required_slot & (required_source_ids != NULL_ROW_ID)
    )
    malformed |= jnp.any(
        license_active[:, None]
        & required_slot
        & (
            program.sources.source_transition_index[safe_required_sources]
            >= licenses.root_boundary[:, None]
        )
    )
    physical_predicate_count = licenses.physical_predicate_count.astype(jnp.int32)
    physical_slot_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    physical_slot = physical_slot_axis[None, :] < physical_predicate_count[:, None]
    physical_card_ids = licenses.physical_card_ids.astype(jnp.int32)
    physical_identity_masks = licenses.physical_identity_masks.astype(jnp.uint32)
    declared_identity_mask = jnp.uint32((1 << NUM_IDENTITIES) - 1)
    malformed |= jnp.any(
        license_active
        & ((physical_predicate_count < 0) | (physical_predicate_count > MAX_HAND_SIZE))
    )
    malformed |= jnp.any(
        license_active[:, None]
        & physical_slot
        & (
            (physical_card_ids < 0)
            | (physical_card_ids >= MAX_CARDS)
            | (physical_identity_masks == 0)
            | ((physical_identity_masks & ~declared_identity_mask) != 0)
        )
    )
    malformed |= jnp.any(
        license_active[:, None]
        & ~physical_slot
        & (
            (physical_card_ids != NULL_ROW_ID)
            | (physical_identity_masks != jnp.uint32(0))
        )
    )
    physical_pair_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    duplicate_physical_card = (
        physical_slot[:, :, None]
        & physical_slot[:, None, :]
        & (physical_pair_axis[:, None] < physical_pair_axis[None, :])[None, :, :]
        & (physical_card_ids[:, :, None] == physical_card_ids[:, None, :])
    )
    malformed |= jnp.any(license_active[:, None, None] & duplicate_physical_card)

    decisions = program.decisions
    decision_active = (
        jnp.arange(decisions.valid.shape[0], dtype=jnp.int32) < counts["decisions"]
    )
    domain_size = decisions.domain_size.astype(jnp.int32)
    shift = jnp.clip(domain_size, 0, 31).astype(jnp.uint32)
    declared_bits = jnp.where(
        domain_size == 32,
        jnp.uint32(0xFFFFFFFF),
        jnp.left_shift(jnp.uint32(1), shift) - jnp.uint32(1),
    )
    malformed |= jnp.any(
        decision_active
        & (
            (domain_size < 1)
            | (domain_size > 32)
            | (decisions.domain_mask == 0)
            | ((decisions.domain_mask & ~declared_bits) != 0)
        )
    )

    queries = program.knowledge_queries
    query_axis = jnp.arange(queries.valid.shape[0], dtype=jnp.int32)
    query_valid = query_axis < counts["knowledge_queries"]
    safe_guard = jnp.clip(queries.guard_id, 0, program.guards.valid.shape[0] - 1)
    guard_decision = jnp.where(
        queries.guard_id >= 0,
        program.guards.decision_id[safe_guard],
        NULL_ROW_ID,
    )
    decision_capacity = decisions.valid.shape[0]
    decision_axis = jnp.arange(decision_capacity, dtype=jnp.int32)
    safe_result_decision = jnp.clip(
        queries.result_decision_id,
        0,
        decision_capacity - 1,
    )
    producer_row = jnp.where(
        query_valid,
        safe_result_decision,
        decision_capacity,
    )
    producer_count = (
        jnp.zeros((decision_capacity,), dtype=jnp.int32)
        .at[producer_row]
        .add(query_valid.astype(jnp.int32), mode="drop")
    )
    malformed |= jnp.any(producer_count > 1)
    query_produced = producer_count == 1
    producer_query_id = (
        jnp.full((decision_capacity,), NULL_ROW_ID, dtype=jnp.int32)
        .at[producer_row]
        .set(query_axis, mode="drop")
    )
    safe_guard_decision = jnp.clip(guard_decision, 0, decision_capacity - 1)
    guard_producer_query_id = producer_query_id[safe_guard_decision]
    forward_query_dependency = (
        query_valid & (guard_decision >= 0) & (guard_producer_query_id >= query_axis)
    )
    next_decision = (
        jnp.full((decision_capacity,), NULL_ROW_ID, dtype=jnp.int32)
        .at[producer_row]
        .set(
            jnp.where(
                query_valid
                & (guard_decision >= 0)
                & query_produced[safe_guard_decision],
                guard_decision,
                NULL_ROW_ID,
            ),
            mode="drop",
        )
    )

    def advance_query_dependency(
        _: jnp.ndarray,
        cursor: jnp.ndarray,
    ) -> jnp.ndarray:
        safe_cursor = jnp.clip(cursor, 0, decision_capacity - 1)
        return jnp.where(
            cursor >= 0,
            next_decision[safe_cursor],
            NULL_ROW_ID,
        )

    # Each query result Decision has at most one producer and each query has at
    # most one direct guard Decision. The resulting dependency graph is
    # therefore a functional graph. Advancing every live cursor D times leaves
    # only cursors trapped in cycles, using O(D) memory rather than the former
    # O(Q²) dense transitive-closure matrix.
    remaining = lax.fori_loop(
        0,
        decision_capacity,
        advance_query_dependency,
        jnp.where(query_produced, decision_axis, NULL_ROW_ID),
    )
    cycle = jnp.any(remaining >= 0)
    malformed |= jnp.any(forward_query_dependency) & ~cycle
    return jnp.where(
        malformed,
        jnp.asarray(
            CompiledProgramInvariantDefect.MALFORMED_COMPILED_STRUCTURE,
            dtype=jnp.uint8,
        ),
        jnp.where(
            cycle,
            jnp.asarray(
                CompiledProgramInvariantDefect.QUERY_DEPENDENCY_CYCLE,
                dtype=jnp.uint8,
            ),
            jnp.asarray(CompiledProgramInvariantDefect.VALID, dtype=jnp.uint8),
        ),
    )


def validate_constraint_program(
    program: GuardedTemporalConstraintProgram, manifest: CapacityManifest
) -> None:
    """Reject capacity, prefix, range, padding, and provenance defects.

    Args:
        program: Guarded Temporal Constraint Program to validate.
        manifest: Generated capacities and topology bounds for the program.

    Raises:
        ValueError: If any structural invariant is violated.
    """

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
        ("action_licenses", "decision_id", "decisions", False),
        ("action_licenses", "guard_id", "guards", False),
        ("action_licenses", "source_id", "sources", False),
        ("sources", "provenance_id", "provenance", False),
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
        ("output_contributions", "connection_id", "play_connections", False),
        ("output_contributions", "guard_id", "guards", False),
        ("output_contributions", "provenance_id", "provenance", False),
        ("output_contributions", "source_id", "sources", False),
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

    for table_name in (
        "play_connections",
        "action_licenses",
        "output_contributions",
    ):
        _validate_physical_predicate_references(
            getattr(program, table_name),
            counts[table_name],
            counts["physical_predicate_sets"],
            table_name,
        )
        _validate_predicate_formula_references(
            getattr(program, table_name),
            counts[table_name],
            counts["predicate_formulas"],
            table_name,
        )
    _validate_physical_predicate_sets(
        program.physical_predicate_sets,
        counts["physical_predicate_sets"],
    )
    _validate_predicate_formulas(
        program.predicate_formulas,
        counts["predicate_formulas"],
        counts["physical_predicate_sets"],
        counts["sources"],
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

    decisions = program.decisions
    for row in range(counts["decisions"]):
        domain_size = int(decisions.domain_size[row])
        domain_mask = int(decisions.domain_mask[row])
        if (
            domain_size < 1
            or domain_size > 32
            or domain_mask == 0
            or domain_mask >= 1 << domain_size
        ):
            raise ValueError("decision domain mask is inconsistent with its size")

    guards = program.guards
    guard_count = counts["guards"]
    guarded_domain_masks = decisions.domain_mask[guards.decision_id[:guard_count]]
    if not bool(
        jnp.all((guards.allowed_value_mask[:guard_count] & ~guarded_domain_masks) == 0)
    ):
        raise ValueError("guard value mask exceeds its decision domain")

    card_reference_specs = (
        (program.identity_restrictions.card_id, counts["identity_restrictions"]),
        (program.knowledge_queries.card_id, counts["knowledge_queries"]),
        (
            program.focused_interpretations.focus_card_id,
            counts["focused_interpretations"],
        ),
        (program.play_connections.focus_card_id, counts["play_connections"]),
        (program.play_prerequisites.card_id, counts["play_prerequisites"]),
        (program.witnesses.card_id, counts["witnesses"]),
    )
    for values, count in card_reference_specs:
        _validate_integer_range(values, count, MAX_CARDS, "Stable Card ID")

    identity_mask_specs = (
        (
            program.identity_restrictions.allowed_identity_mask,
            counts["identity_restrictions"],
        ),
        (program.knowledge_queries.identity_mask, counts["knowledge_queries"]),
        (program.cardinalities.identity_mask, counts["cardinalities"]),
        (program.play_connections.focus_identity_mask, counts["play_connections"]),
        (program.play_prerequisites.identity_mask, counts["play_prerequisites"]),
        (program.witnesses.identity_mask, counts["witnesses"]),
    )
    for values, count in identity_mask_specs:
        _validate_nonempty_mask(values, count, NUM_IDENTITIES, "identity mask")

    _validate_integer_range(
        program.focused_interpretations.action_id,
        counts["focused_interpretations"],
        manifest.topology.action_count,
        "focused action",
    )

    _validate_integer_range(
        program.knowledge_frames.boundary,
        counts["knowledge_frames"],
        MAX_TRANSITIONS + 1,
        "Knowledge Frame boundary",
    )
    _validate_integer_range(
        program.knowledge_frames.observer_player,
        counts["knowledge_frames"],
        manifest.topology.num_players,
        "Knowledge Frame observer player",
    )

    sources = program.sources
    source_count = counts["sources"]
    _validate_integer_range(
        sources.source_transition_index,
        source_count,
        MAX_TRANSITIONS,
        "source transition index",
    )
    _validate_integer_range(
        sources.available_from_boundary,
        source_count,
        MAX_TRANSITIONS + 1,
        "source availability boundary",
    )
    if not bool(
        jnp.all(
            sources.available_from_boundary[:source_count]
            > sources.source_transition_index[:source_count]
        )
    ):
        raise ValueError("source availability must follow its emitting transition")

    licenses = program.action_licenses
    if counts["action_licenses"]:
        root_boundaries = licenses.root_boundary[: counts["action_licenses"]]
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
        if bool(jnp.any((root_boundaries < 0) | (root_boundaries > MAX_TRANSITIONS))):
            raise ValueError("action license root exceeds the Replay Boundary axis")
        source_ids = licenses.source_id[: counts["action_licenses"]]
        sourced = source_ids >= 0
        safe_sources = jnp.clip(
            source_ids,
            0,
            program.sources.valid.shape[0] - 1,
        )
        if bool(
            jnp.any(
                sourced
                & (
                    program.sources.source_transition_index[safe_sources]
                    >= root_boundaries
                )
            )
        ):
            raise ValueError("action license source must precede its semantic root")
        required_counts = licenses.required_source_count[
            : counts["action_licenses"]
        ].astype(jnp.int32)
        if bool(
            jnp.any(
                (required_counts < 0)
                | (required_counts > licenses.required_source_ids.shape[1])
            )
        ):
            raise ValueError("action license required Source count exceeds fixed arity")
        required_axis = jnp.arange(
            licenses.required_source_ids.shape[1],
            dtype=jnp.int32,
        )
        required_slots = required_axis[None, :] < required_counts[:, None]
        required_ids = licenses.required_source_ids[: counts["action_licenses"]]
        if bool(
            jnp.any(
                required_slots & ((required_ids < 0) | (required_ids >= source_count))
            )
        ):
            raise ValueError("action license contains a dangling required Source")
        if bool(jnp.any(~required_slots & (required_ids != NULL_ROW_ID))):
            raise ValueError(
                "action license required Source padding must use the sentinel"
            )
        safe_required_sources = jnp.clip(
            required_ids,
            0,
            program.sources.valid.shape[0] - 1,
        )
        if bool(
            jnp.any(
                required_slots
                & (
                    program.sources.source_transition_index[safe_required_sources]
                    >= root_boundaries[:, None]
                )
            )
        ):
            raise ValueError(
                "action license required Sources must precede its semantic root"
            )
        physical_counts = licenses.physical_predicate_count[
            : counts["action_licenses"]
        ].astype(jnp.int32)
        if bool(
            jnp.any(
                (physical_counts < 0)
                | (physical_counts > licenses.physical_card_ids.shape[1])
            )
        ):
            raise ValueError(
                "action license physical predicate count exceeds fixed arity"
            )
        physical_axis = jnp.arange(
            licenses.physical_card_ids.shape[1],
            dtype=jnp.int32,
        )
        physical_slots = physical_axis[None, :] < physical_counts[:, None]
        physical_cards = licenses.physical_card_ids[: counts["action_licenses"]]
        physical_masks = licenses.physical_identity_masks[
            : counts["action_licenses"]
        ].astype(jnp.uint32)
        declared_identity_mask = jnp.uint32((1 << NUM_IDENTITIES) - 1)
        if bool(
            jnp.any(
                physical_slots
                & (
                    (physical_cards < 0)
                    | (physical_cards >= MAX_CARDS)
                    | (physical_masks == 0)
                    | ((physical_masks & ~declared_identity_mask) != 0)
                )
            )
        ):
            raise ValueError("action license contains an invalid physical predicate")
        if bool(
            jnp.any(
                ~physical_slots
                & ((physical_cards != NULL_ROW_ID) | (physical_masks != jnp.uint32(0)))
            )
        ):
            raise ValueError(
                "action license physical predicate padding must be canonical"
            )
        duplicate_physical_card = (
            physical_slots[:, :, None]
            & physical_slots[:, None, :]
            & (physical_axis[:, None] < physical_axis[None, :])[None, :, :]
            & (physical_cards[:, :, None] == physical_cards[:, None, :])
        )
        if bool(jnp.any(duplicate_physical_card)):
            raise ValueError(
                "action license physical predicates must use distinct Stable Cards"
            )

    outputs = program.output_contributions
    result_row_output_kinds = {
        OutputKind.CARD_NOTE,
        OutputKind.PLAY_CONNECTION,
        OutputKind.OBLIGATION,
    }
    for row in range(counts["output_contributions"]):
        kind = OutputKind(int(outputs.kind[row]))
        target_limit = (
            MAX_CARDS
            if kind in result_row_output_kinds
            else manifest.topology.action_count
        )
        target_index = int(outputs.target_index[row])
        if target_index < 0 or target_index >= target_limit:
            raise ValueError("output target is outside its fixed result axis")
        physical_card_id = int(outputs.physical_card_id[row])
        if physical_card_id < -1 or physical_card_id >= MAX_CARDS:
            raise ValueError("output physical card is outside the Stable Card axis")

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
        minimum_count = int(cardinalities.minimum_count[row])
        maximum_count = int(cardinalities.maximum_count[row])
        if minimum_count > maximum_count or maximum_count > member_count:
            raise ValueError("cardinality bounds must fit their member range")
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
