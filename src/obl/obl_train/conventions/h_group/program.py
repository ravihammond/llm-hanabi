"""Typed fixed-shape Guarded Temporal Constraint Program schemas."""

from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING

import jax.numpy as jnp
from flax import struct

from .replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
)
from .solver.limits import (
    MAX_PHYSICAL_PREDICATE_ATOMS,
    MAX_PHYSICAL_PREDICATE_CLAUSES,
)
from ._runtime_shapes import ProgramTable

if TYPE_CHECKING:
    from ._runtime_shapes import RuntimeShape

NULL_ROW_ID = -1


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
    shape: RuntimeShape,
) -> GuardedTemporalConstraintProgram:
    """Allocate canonical padding for a private compiler shape.

    Args:
        shape: Proof-derived compiler capacities for the selected topology.

    Returns:
        An empty numeric program with invalid, canonically padded rows.
    """

    return _empty_tables(shape.compiler.table_rows)
