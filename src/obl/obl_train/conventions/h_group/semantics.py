"""Canonical Convention Application and justification compilation.

The records in this module are transient deterministic compiler products.  The
physical archive remains the sole replay input; convention interpretation never
becomes a new source of physical truth.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType
from typing import ClassVar, FrozenSet, Mapping, Optional, Tuple


class ApplicationState(IntEnum):
    """Exact state of a structurally valid Convention Application."""

    FALSE = 0
    UNRESOLVED = 1
    TRUE = 2


class FormulaKind(IntEnum):
    """Kinds in the canonical Justification Formula DAG."""

    LITERAL_FACT = 0
    GROUNDED_FACT = 1
    APPLICATION = 2
    MEANING_CONSTRAINT = 3
    ALL = 4
    ANY = 5
    TRUE = 6
    FALSE = 7


class RecordKind(IntEnum):
    """Disjoint compiler record kinds with different persistence rules."""

    LITERAL_FACT = 0
    GROUNDED_FACT = 1
    CONVENTION_APPLICATION = 2
    DERIVED_BELIEF = 3
    MISTAKEN_ACTION = 4


class DerivedBeliefKind(IntEnum):
    """Diagnosis-visible kinds supported by a Justification Formula."""

    CARD_BELIEF = 0
    PLAY_CONNECTION = 1
    CONNECTION_OBLIGATION = 2


class ClassificationKind(IntEnum):
    """Compiler-declared classification identities retained in diagnoses."""

    HIERARCHY_RESOLVED = 0
    RULE_LEVEL = 1


class _ExactQueryMode(IntEnum):
    """Semantics-equivalent exact proposition query strategies."""

    FUSED = 0
    SEPARATE = 1


@dataclass(frozen=True)
class _ExactSolverPolicy:
    """Non-semantic exact-solver choices used by bounded parity checks.

    Attributes:
        branch_order: Optional exact permutation of surviving physical worlds.
        query_mode: Fused or separate two-sided proposition queries.
    """

    branch_order: Optional[Tuple[int, ...]] = None
    query_mode: _ExactQueryMode = _ExactQueryMode.FUSED

    def __post_init__(self) -> None:
        if not isinstance(self.query_mode, _ExactQueryMode):
            raise ValueError("exact solver requires a known query mode")


@dataclass(frozen=True)
class SymbolicGuard:
    """A stable symbolic predicate over correlated physical worlds.

    ``worlds`` is the exact set of world identifiers in which the predicate is
    true. The human-readable ``name`` is provenance, not a solver preference.

    Attributes:
        name: Human-readable predicate provenance.
        worlds: Correlated physical worlds in which the predicate is true.
    """

    name: str
    worlds: FrozenSet[int]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a symbolic guard requires a nonempty name")
        if any(world < 0 for world in self.worlds):
            raise ValueError("symbolic guard world identifiers must be nonnegative")


@dataclass(frozen=True)
class ConventionApplicationCoordinate:
    """Stable identity of one observer-relative convention claim.

    The evidence Replay Boundary is deliberately absent. Later evidence
    re-evaluates this coordinate instead of manufacturing a new application.

    Attributes:
        source_transition: Originating Canonical Transition index.
        historical_actor: Player who acted at the originating transition.
        outer_observer: Selected observer whose meaning is compiled.
        rule: Named H-Group rule proposing the application.
        meaning: Meaning proposed by the named rule.
        subject_kind: Kind of affected semantic subject.
        subject_id: Stable identifier of the affected subject.
        guard: Exact symbolic world guard for the proposed meaning.
    """

    source_transition: int
    historical_actor: int
    outer_observer: int
    rule: str
    meaning: str
    subject_kind: str
    subject_id: int
    guard: SymbolicGuard

    def __post_init__(self) -> None:
        if self.source_transition < 0:
            raise ValueError("application source transition must be nonnegative")
        if self.historical_actor < 0 or self.outer_observer < 0:
            raise ValueError("application players must be nonnegative")
        if not self.rule or not self.meaning or not self.subject_kind:
            raise ValueError("application rule, meaning, and subject kind are required")
        if self.subject_id < 0:
            raise ValueError("application subject ID must be nonnegative")


@dataclass(frozen=True)
class ConventionApplicationSpec:
    """One structurally proposed Convention Application.

    Attributes:
        coordinate: Stable coordinate of the proposed application.
    """

    record_kind: ClassVar[RecordKind] = RecordKind.CONVENTION_APPLICATION
    coordinate: ConventionApplicationCoordinate


@dataclass(frozen=True)
class ConventionApplication:
    """One evaluated Convention Application at an evidence boundary.

    Attributes:
        coordinate: Stable coordinate shared across evidence boundaries.
        state: Exact three-valued state under the current evidence.
    """

    record_kind: ClassVar[RecordKind] = RecordKind.CONVENTION_APPLICATION
    coordinate: ConventionApplicationCoordinate
    state: ApplicationState


@dataclass(frozen=True)
class MeaningConstraint:
    """Explicit inclusive true-count requirement over peer meanings.

    Attributes:
        constraint_id: Stable identifier for the rule-owned constraint.
        applications: Distinct peer meanings constrained together.
        minimum_true: Inclusive minimum number of true peer meanings.
        maximum_true: Inclusive maximum number of true peer meanings.
    """

    constraint_id: str
    applications: Tuple[ConventionApplicationCoordinate, ...]
    minimum_true: int
    maximum_true: int

    def __post_init__(self) -> None:
        if not self.constraint_id:
            raise ValueError("a Meaning Constraint requires a nonempty identifier")
        if not self.applications:
            raise ValueError("a Meaning Constraint requires peer applications")
        if len(set(self.applications)) != len(self.applications):
            raise ValueError("a Meaning Constraint cannot repeat an application")
        if (
            self.minimum_true < 0
            or self.maximum_true < self.minimum_true
            or self.maximum_true > len(self.applications)
        ):
            raise ValueError("invalid Meaning Constraint inclusive bounds")


@dataclass(frozen=True)
class LiteralFact:
    """Observer-independent fact reconstructed from immutable replay.

    Attributes:
        fact_id: Stable fact identifier.
        subject_kind: Kind of physical subject described by the fact.
        subject_id: Stable identifier of the physical subject.
    """

    record_kind: ClassVar[RecordKind] = RecordKind.LITERAL_FACT
    fact_id: str
    subject_kind: str
    subject_id: int

    def __post_init__(self) -> None:
        _validate_named_record(self.fact_id, self.subject_kind, self.subject_id)


@dataclass(frozen=True)
class GroundedFact:
    """Authority-validated physical restriction independent of convention.

    Attributes:
        fact_id: Stable fact identifier.
        subject_kind: Kind of physical subject described by the fact.
        subject_id: Stable identifier of the physical subject.
    """

    record_kind: ClassVar[RecordKind] = RecordKind.GROUNDED_FACT
    fact_id: str
    subject_kind: str
    subject_id: int

    def __post_init__(self) -> None:
        _validate_named_record(self.fact_id, self.subject_kind, self.subject_id)


@dataclass(frozen=True)
class FormulaNode:
    """One canonical hash-consed node in a Justification Formula DAG.

    Attributes:
        formula_id: SHA-256 identifier derived from canonical node content.
        kind: Fact, application, constraint, constant, or logical node kind.
        reference: Stable referenced record identifier for referenced leaves.
        application: Stable application coordinate for application leaves.
        children: Canonically ordered child formula identifiers.
    """

    formula_id: str
    kind: FormulaKind
    reference: str = ""
    application: Optional[ConventionApplicationCoordinate] = None
    children: Tuple[str, ...] = ()


@dataclass(frozen=True)
class DerivedBelief:
    """Convention-dependent semantic record supported by one formula root.

    Attributes:
        belief_id: Stable derived-belief identifier.
        subject_kind: Kind of semantic subject described by the belief.
        subject_id: Stable identifier of the semantic subject.
        formula_id: Canonical complete-justification root.
        belief_kind: Diagnosis-visible semantic output kind.
    """

    record_kind: ClassVar[RecordKind] = RecordKind.DERIVED_BELIEF
    belief_id: str
    subject_kind: str
    subject_id: int
    formula_id: str
    belief_kind: DerivedBeliefKind = DerivedBeliefKind.CARD_BELIEF

    def __post_init__(self) -> None:
        _validate_named_record(self.belief_id, self.subject_kind, self.subject_id)
        if not self.formula_id:
            raise ValueError("a Derived Belief requires a Justification Formula")
        if not isinstance(self.belief_kind, DerivedBeliefKind):
            raise ValueError("a Derived Belief requires a known semantic output kind")


@dataclass(frozen=True)
class SemanticValueSpec:
    """One additional compiler-declared Boolean semantic output.

    Attributes:
        value_id: Stable identity of the declared semantic value.
        formula_id: Formula deciding the value in each complete diagnosis.
    """

    value_id: str
    formula_id: str

    def __post_init__(self) -> None:
        if not self.value_id or not self.formula_id:
            raise ValueError("a Semantic Value Spec requires complete identifiers")


@dataclass(frozen=True)
class DiagnosisOutputSpec:
    """Compiler-owned roots that define the full-diagnostic signature.

    A ``None`` field requests every declaration of that kind. An empty tuple
    explicitly requests none.

    Attributes:
        applications: Requested Convention Application coordinates.
        beliefs: Requested reason-separated Derived Belief identifiers.
        classifications: Requested classification row identifiers.
        semantic_values: Requested additional semantic value identifiers.
    """

    applications: Optional[Tuple[ConventionApplicationCoordinate, ...]] = None
    beliefs: Optional[Tuple[str, ...]] = None
    classifications: Optional[Tuple[str, ...]] = None
    semantic_values: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
        for requested in (
            self.applications,
            self.beliefs,
            self.classifications,
            self.semantic_values,
        ):
            if requested is not None and len(set(requested)) != len(requested):
                raise ValueError("diagnosis outputs cannot contain duplicate roots")


@dataclass(frozen=True)
class ClassificationSpec:
    """One compiler-declared hierarchy-resolved classification output.

    Attributes:
        classification_id: Stable rule-and-action row identifier.
        follow_formula_id: Formula proving Follow in a complete diagnosis.
        violation_formula_id: Formula proving Violation in a complete diagnosis.
        classification_kind: Hierarchy-resolved or rule-level row identity.
    """

    classification_id: str
    follow_formula_id: str
    violation_formula_id: str
    classification_kind: ClassificationKind = ClassificationKind.HIERARCHY_RESOLVED

    def __post_init__(self) -> None:
        if (
            not self.classification_id
            or not self.follow_formula_id
            or not self.violation_formula_id
        ):
            raise ValueError("a Classification Spec requires complete identifiers")
        if not isinstance(self.classification_kind, ClassificationKind):
            raise ValueError("a Classification Spec requires a known row kind")


@dataclass(frozen=True)
class HSMClassification:
    """One exact Follow/Violation row in a diagnosis or aggregate projection.

    Attributes:
        follow: Whether this complete world follows the declared row.
        violation: Whether this complete world violates the declared row.
        classification_kind: Hierarchy-resolved or rule-level row identity.
    """

    follow: bool
    violation: bool
    classification_kind: ClassificationKind = ClassificationKind.HIERARCHY_RESOLVED


@dataclass(frozen=True)
class _SelectedWitnesses:
    """Minimal exact state retained by selected-action solving.

    Attributes:
        diagnosis_exists: Whether physical feasibility has a surviving world.
        non_follow_exists: Whether any surviving world does not Follow.
        violation_exists: Whether any surviving world Violates.
    """

    diagnosis_exists: bool
    non_follow_exists: bool
    violation_exists: bool


def _beliefs_of_kind(
    beliefs: Mapping[str, DerivedBelief],
    belief_kind: DerivedBeliefKind,
) -> Mapping[str, DerivedBelief]:
    """Return an immutable projection of one diagnosis-visible belief kind."""

    return MappingProxyType(
        {
            belief_id: belief
            for belief_id, belief in beliefs.items()
            if belief.belief_kind is belief_kind
        }
    )


@dataclass(frozen=True)
class HSMDiagnosis:
    """One complete correlated semantic signature and its Physical Guard.

    Attributes:
        physical_guard: Symbolic guard shared by exactly equivalent worlds.
        applications: Requested Convention Application values.
        active_beliefs: Requested beliefs true in this diagnosis.
        classifications: Requested hierarchy-resolved and rule-level rows.
        semantic_values: Requested additional compiler-declared values.
    """

    physical_guard: SymbolicGuard
    applications: Mapping[ConventionApplicationCoordinate, ConventionApplication]
    active_beliefs: Mapping[str, DerivedBelief]
    classifications: Mapping[str, HSMClassification]
    semantic_values: Mapping[str, bool]

    @property
    def play_connections(self) -> Mapping[str, DerivedBelief]:
        """Return reason-separated Play Connections in this diagnosis."""

        return _beliefs_of_kind(
            self.active_beliefs,
            DerivedBeliefKind.PLAY_CONNECTION,
        )

    @property
    def connection_obligations(self) -> Mapping[str, DerivedBelief]:
        """Return reason-separated Connection Obligations in this diagnosis."""

        return _beliefs_of_kind(
            self.active_beliefs,
            DerivedBeliefKind.CONNECTION_OBLIGATION,
        )


@dataclass(frozen=True)
class HSMConsensus:
    """Semantic claims that are true in every surviving HSM Diagnosis.

    Attributes:
        applications: Requested applications true in every diagnosis.
        active_beliefs: Requested beliefs active in every diagnosis.
        classifications: Universal Follow and universal Violation row values.
        semantic_values: Additional values true in every diagnosis.
    """

    applications: Mapping[ConventionApplicationCoordinate, ConventionApplication]
    active_beliefs: Mapping[str, DerivedBelief]
    classifications: Mapping[str, HSMClassification]
    semantic_values: Mapping[str, bool]

    @property
    def play_connections(self) -> Mapping[str, DerivedBelief]:
        """Return Play Connections shared by every diagnosis."""

        return _beliefs_of_kind(
            self.active_beliefs,
            DerivedBeliefKind.PLAY_CONNECTION,
        )

    @property
    def connection_obligations(self) -> Mapping[str, DerivedBelief]:
        """Return Connection Obligations shared by every diagnosis."""

        return _beliefs_of_kind(
            self.active_beliefs,
            DerivedBeliefKind.CONNECTION_OBLIGATION,
        )


@dataclass(frozen=True)
class MistakenActionCandidate:
    """A compiler-owned candidate for universal mistaken-action proof.

    Attributes:
        transition: Canonical Transition whose violation must be proven.
        formula_id: Canonical universal-proof formula root.
    """

    transition: int
    formula_id: str

    def __post_init__(self) -> None:
        if self.transition < 0:
            raise ValueError("a Mistaken Action candidate must be nonnegative")
        if not self.formula_id:
            raise ValueError(
                "a Mistaken Action candidate requires a Justification Formula"
            )


@dataclass(frozen=True)
class MistakenAction:
    """A separately typed universally proven convention violation record.

    Attributes:
        transition: Canonical Transition proven mistaken.
        formula_id: Canonical universal-proof formula root.
    """

    record_kind: ClassVar[RecordKind] = RecordKind.MISTAKEN_ACTION
    transition: int
    formula_id: str

    def __post_init__(self) -> None:
        if self.transition < 0:
            raise ValueError("a Mistaken Action transition must be nonnegative")
        if not self.formula_id:
            raise ValueError("a Mistaken Action requires a Justification Formula")


def _validate_named_record(record_id: str, subject_kind: str, subject_id: int) -> None:
    if not record_id or not subject_kind:
        raise ValueError("record and subject identifiers must be nonempty")
    if subject_id < 0:
        raise ValueError("record subject ID must be nonnegative")


def _application_payload(
    coordinate: ConventionApplicationCoordinate,
) -> Mapping[str, object]:
    return {
        "source_transition": coordinate.source_transition,
        "historical_actor": coordinate.historical_actor,
        "outer_observer": coordinate.outer_observer,
        "rule": coordinate.rule,
        "meaning": coordinate.meaning,
        "subject_kind": coordinate.subject_kind,
        "subject_id": coordinate.subject_id,
        "guard": {
            "name": coordinate.guard.name,
            "worlds": sorted(coordinate.guard.worlds),
        },
    }


def _meaning_peer_key(
    coordinate: ConventionApplicationCoordinate,
) -> tuple[int, int, int, str, str, int]:
    return (
        coordinate.source_transition,
        coordinate.historical_actor,
        coordinate.outer_observer,
        coordinate.rule,
        coordinate.subject_kind,
        coordinate.subject_id,
    )


def canonical_formula(
    kind: FormulaKind,
    *,
    reference: str = "",
    application: Optional[ConventionApplicationCoordinate] = None,
    children: Tuple[FormulaNode, ...] = (),
) -> FormulaNode:
    """Construct one canonically identified Justification Formula node.

    Args:
        kind: Fact, application-state, constraint, or logical node kind.
        reference: Stable fact or Meaning Constraint identifier for a leaf.
        application: Stable Convention Application coordinate for a leaf.
        children: Complete child nodes for an ``ALL`` or ``ANY`` node.

    Returns:
        A node whose SHA-256 identifier is derived from canonical content.

    Raises:
        ValueError: If the payload is malformed or not a complete formula node.
    """

    if kind in (FormulaKind.ALL, FormulaKind.ANY):
        if reference or application is not None:
            raise ValueError("ALL and ANY formula nodes accept only children")
        if any(not isinstance(child, FormulaNode) for child in children):
            raise ValueError("ALL and ANY require complete child formula nodes")
        decisive_kind = (
            FormulaKind.FALSE if kind is FormulaKind.ALL else FormulaKind.TRUE
        )
        identity_kind = (
            FormulaKind.TRUE if kind is FormulaKind.ALL else FormulaKind.FALSE
        )
        if any(child.kind is decisive_kind for child in children):
            return canonical_formula(decisive_kind)
        child_by_id = {
            child.formula_id: child
            for child in children
            if child.kind is not identity_kind
        }
        child_ids = []
        for child in child_by_id.values():
            if child.kind is kind:
                child_ids.extend(child.children)
            else:
                child_ids.append(child.formula_id)
        canonical_children = tuple(sorted(set(child_ids)))
        if not canonical_children:
            return canonical_formula(identity_kind)
        if len(canonical_children) == 1:
            only_child = child_by_id.get(canonical_children[0])
            if only_child is None:
                raise ValueError(
                    "safe formula reduction requires a complete child node"
                )
            return only_child
    else:
        if children:
            raise ValueError("formula leaves cannot contain children")
        canonical_children = ()
        if kind in (FormulaKind.TRUE, FormulaKind.FALSE):
            if reference or application is not None:
                raise ValueError("constant formula nodes accept no payload")
        elif kind is FormulaKind.APPLICATION:
            if application is None or reference:
                raise ValueError("an application formula leaf requires one application")
        elif application is not None or not reference:
            raise ValueError("a referenced formula leaf requires one record reference")

    payload = {
        "kind": int(kind),
        "reference": reference,
        "application": (
            _application_payload(application) if application is not None else None
        ),
        "children": canonical_children,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    formula_id = hashlib.sha256(encoded).hexdigest()
    return FormulaNode(
        formula_id=formula_id,
        kind=kind,
        reference=reference,
        application=application,
        children=canonical_children,
    )


@dataclass(frozen=True)
class ConventionProgram:
    """Canonical semantic inputs emitted by H-Group rules.

    Attributes:
        literal_facts: Immutable physical facts reconstructed from replay.
        grounded_facts: Authority-validated physical facts.
        applications: Structurally proposed convention meanings.
        meaning_constraints: Rule-owned constraints over peer meanings.
        formulas: Canonical shared Justification Formula nodes.
        derived_beliefs: Convention-dependent semantic output declarations.
        classifications: Compiler-declared hierarchy-resolved output rows.
        semantic_values: Additional compiler-declared Boolean outputs.
        outputs: Roots defining the exact full-diagnostic signature.
        mistaken_action_candidates: Actions with compiler-owned universal proofs.
    """

    literal_facts: Tuple[LiteralFact, ...] = ()
    grounded_facts: Tuple[GroundedFact, ...] = ()
    applications: Tuple[ConventionApplicationSpec, ...] = ()
    meaning_constraints: Tuple[MeaningConstraint, ...] = ()
    formulas: Tuple[FormulaNode, ...] = ()
    derived_beliefs: Tuple[DerivedBelief, ...] = ()
    classifications: Tuple[ClassificationSpec, ...] = ()
    semantic_values: Tuple[SemanticValueSpec, ...] = ()
    outputs: DiagnosisOutputSpec = DiagnosisOutputSpec()
    mistaken_action_candidates: Tuple[MistakenActionCandidate, ...] = ()


def _application_state(
    guard: SymbolicGuard, surviving_worlds: FrozenSet[int]
) -> ApplicationState:
    return _state_from_true_worlds(guard.worlds & surviving_worlds, surviving_worlds)


def _state_from_true_worlds(
    true_worlds: FrozenSet[int], surviving_worlds: FrozenSet[int]
) -> ApplicationState:
    if not true_worlds:
        return ApplicationState.FALSE
    if true_worlds == surviving_worlds:
        return ApplicationState.TRUE
    return ApplicationState.UNRESOLVED


@dataclass(frozen=True)
class ConventionCompilation:
    """Evaluated semantic products and their current evidence coordinate.

    Attributes:
        program: Canonical rule-owned semantic program.
        evidence_boundary: Replay Boundary supplying current evidence.
        surviving_worlds: Exact correlated worlds surviving that evidence.
        applications: Evaluated applications keyed by stable coordinate.
        literal_facts: Immutable literal facts keyed by stable identifier.
        grounded_facts: Immutable grounded facts keyed by stable identifier.
        meaning_constraints: Rule-owned constraints keyed by identifier.
        constraint_states: Exact states of Meaning Constraints.
        formula_states: Exact states of canonical formula nodes.
        active_beliefs: Beliefs with at least one possible justification.
        diagnoses: Complete correlated semantic signatures.
        consensus: Claims true in every diagnosis.
        aggregate_classifications: Universal Follow and existential Violation.
        mistaken_actions: Universally proven mistaken actions by transition.
        reevaluated_formula_ids: Reverse dependency closure affected by evidence.
    """

    program: ConventionProgram
    evidence_boundary: int
    surviving_worlds: FrozenSet[int]
    applications: Mapping[ConventionApplicationCoordinate, ConventionApplication]
    literal_facts: Mapping[str, LiteralFact]
    grounded_facts: Mapping[str, GroundedFact]
    meaning_constraints: Mapping[str, MeaningConstraint]
    constraint_states: Mapping[str, ApplicationState]
    formula_states: Mapping[str, ApplicationState]
    active_beliefs: Mapping[str, DerivedBelief]
    diagnoses: Tuple[HSMDiagnosis, ...]
    consensus: HSMConsensus
    aggregate_classifications: Mapping[str, HSMClassification]
    mistaken_actions: Mapping[int, MistakenAction]
    reevaluated_formula_ids: FrozenSet[str]

    def with_evidence(
        self,
        *,
        evidence_boundary: int,
        surviving_worlds: FrozenSet[int],
    ) -> "ConventionCompilation":
        """Re-evaluate stable applications under later Observer-Legal Evidence.

        Args:
            evidence_boundary: Equal-or-later Replay Boundary supplying evidence.
            surviving_worlds: Exact monotone subset of still-compatible worlds.

        Returns:
            A new transient compilation at the later evidence coordinate.

        Raises:
            ValueError: If evidence moves backward, restores a world, eliminates
                every world, or reverses an already proven Boolean application.
        """

        if evidence_boundary < self.evidence_boundary:
            raise ValueError("later evidence cannot move the Replay Boundary backward")
        if not surviving_worlds:
            raise ValueError("Observer-Legal Evidence leaves no surviving world")
        if not surviving_worlds <= self.surviving_worlds:
            raise ValueError("later evidence cannot restore eliminated physical worlds")

        updated = _compile_convention_program(
            self.program,
            evidence_boundary=evidence_boundary,
            surviving_worlds=surviving_worlds,
            previous=self,
        )
        for coordinate, prior in self.applications.items():
            current = updated.applications[coordinate]
            if (
                prior.state is not ApplicationState.UNRESOLVED
                and current.state is not prior.state
            ):
                raise ValueError(
                    "later evidence reversed a proven Convention Application"
                )
        return updated


def _unique_records(records, *, name: str) -> dict:
    unique = {}
    for record in records:
        record_id = getattr(record, name)
        if record_id in unique:
            raise ValueError(f"duplicate {type(record).__name__} identifier")
        unique[record_id] = record
    return unique


def _validate_formulas(
    program: ConventionProgram,
    literal_facts: Mapping[str, LiteralFact],
    grounded_facts: Mapping[str, GroundedFact],
    applications: Mapping[ConventionApplicationCoordinate, ConventionApplication],
    meaning_constraints: Mapping[str, MeaningConstraint],
) -> tuple[dict[str, FormulaNode], dict[str, set[str]]]:
    formulas: dict[str, FormulaNode] = {}
    for node in program.formulas:
        if node.formula_id in formulas:
            raise ValueError("duplicate noncanonical Justification Formula node")
        formulas[node.formula_id] = node

    parents = {formula_id: set() for formula_id in formulas}
    for node in formulas.values():
        if node.kind in (FormulaKind.ALL, FormulaKind.ANY):
            if any(child not in formulas for child in node.children):
                raise ValueError("dangling child Justification Formula reference")
            for child in node.children:
                parents[child].add(node.formula_id)

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(formula_id: str) -> None:
        if formula_id in visiting:
            raise ValueError("Justification Formula cycle")
        if formula_id in visited:
            return
        visiting.add(formula_id)
        for child in formulas[formula_id].children:
            if child in formulas:
                visit(child)
        visiting.remove(formula_id)
        visited.add(formula_id)

    for formula_id in formulas:
        visit(formula_id)

    for node in formulas.values():
        canonical = canonical_formula(
            node.kind,
            reference=node.reference,
            application=node.application,
            children=tuple(formulas[child] for child in node.children),
        )
        if canonical != node:
            raise ValueError("noncanonical Justification Formula node")
        if node.kind is FormulaKind.LITERAL_FACT:
            if node.reference not in literal_facts:
                raise ValueError("dangling Literal Fact formula reference")
        elif node.kind is FormulaKind.GROUNDED_FACT:
            if node.reference not in grounded_facts:
                raise ValueError("dangling Grounded Fact formula reference")
        elif node.kind is FormulaKind.APPLICATION:
            if node.application not in applications:
                raise ValueError("dangling Convention Application formula reference")
        elif node.kind is FormulaKind.MEANING_CONSTRAINT:
            if node.reference not in meaning_constraints:
                raise ValueError("dangling Meaning Constraint formula reference")
    return formulas, parents


def _formula_true_worlds(
    formula_id: str,
    formulas: Mapping[str, FormulaNode],
    constraint_true_worlds: Mapping[str, FrozenSet[int]],
    true_worlds: Mapping[str, FrozenSet[int]],
    surviving_worlds: FrozenSet[int],
    disabled_source_transitions: FrozenSet[int] = frozenset(),
) -> FrozenSet[int]:
    node = formulas[formula_id]
    if node.kind in (
        FormulaKind.LITERAL_FACT,
        FormulaKind.GROUNDED_FACT,
        FormulaKind.TRUE,
    ):
        return surviving_worlds
    if node.kind is FormulaKind.FALSE:
        return frozenset()
    if node.kind is FormulaKind.APPLICATION:
        assert node.application is not None
        if node.application.source_transition in disabled_source_transitions:
            return frozenset()
        return node.application.guard.worlds & surviving_worlds
    if node.kind is FormulaKind.MEANING_CONSTRAINT:
        return constraint_true_worlds[node.reference]
    child_true_worlds = tuple(true_worlds[child] for child in node.children)
    if node.kind is FormulaKind.ALL:
        return frozenset.intersection(*child_true_worlds)
    if node.kind is FormulaKind.ANY:
        return frozenset.union(*child_true_worlds)
    raise AssertionError(f"unsupported formula kind: {node.kind}")


def _affected_formula_closure(
    parents: Mapping[str, set[str]],
    changed_formulas: set[str],
) -> set[str]:
    affected = set(changed_formulas)
    pending = list(affected)
    while pending:
        for parent in parents[pending.pop()]:
            if parent not in affected:
                affected.add(parent)
                pending.append(parent)
    return affected


def _formula_source_transitions(
    formulas: Mapping[str, FormulaNode],
    meaning_constraints: Mapping[str, MeaningConstraint],
) -> Mapping[str, FrozenSet[int]]:
    """Return Convention Application provenance for every canonical formula."""

    sources: dict[str, FrozenSet[int]] = {}

    def collect(formula_id: str) -> FrozenSet[int]:
        if formula_id in sources:
            return sources[formula_id]
        node = formulas[formula_id]
        if node.kind is FormulaKind.APPLICATION:
            assert node.application is not None
            result = frozenset({node.application.source_transition})
        elif node.kind is FormulaKind.MEANING_CONSTRAINT:
            result = frozenset(
                application.source_transition
                for application in meaning_constraints[node.reference].applications
            )
        else:
            result = frozenset().union(*(collect(child) for child in node.children))
        sources[formula_id] = result
        return result

    for formula_id in formulas:
        collect(formula_id)
    return MappingProxyType(sources)


def _semantic_signature_hash(signature: tuple) -> str:
    """Return the non-authoritative shortlist hash for a semantic signature."""

    encoded = json.dumps(signature, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def _requested_items(
    records: Mapping,
    requested: Optional[tuple],
    *,
    description: str,
) -> tuple:
    """Resolve and canonically order compiler-declared output roots."""

    requested_keys = tuple(records) if requested is None else requested
    if any(key not in records for key in requested_keys):
        raise ValueError(f"diagnosis output has a dangling {description} reference")

    def canonical_key(item: tuple) -> str:
        key, _ = item
        if isinstance(key, ConventionApplicationCoordinate):
            return json.dumps(
                _application_payload(key),
                sort_keys=True,
                separators=(",", ":"),
            )
        return str(key)

    return tuple(
        sorted(
            ((key, records[key]) for key in requested_keys),
            key=canonical_key,
        )
    )


def _semantic_signature_label(
    signature: tuple,
    application_items: tuple,
    belief_items: tuple,
    classification_items: tuple,
    semantic_value_items: tuple,
) -> str:
    """Return a stable label derived from the complete declared signature."""

    payload = {
        "applications": [
            _application_payload(coordinate) for coordinate, _ in application_items
        ],
        "beliefs": [
            {
                "belief_id": belief_id,
                "subject_kind": belief.subject_kind,
                "subject_id": belief.subject_id,
                "formula_id": belief.formula_id,
                "belief_kind": int(belief.belief_kind),
            }
            for belief_id, belief in belief_items
        ],
        "classifications": [
            {
                "classification_id": classification_id,
                "follow_formula_id": specification.follow_formula_id,
                "violation_formula_id": specification.violation_formula_id,
                "classification_kind": int(specification.classification_kind),
            }
            for classification_id, specification in classification_items
        ],
        "semantic_values": [
            {
                "value_id": value_id,
                "formula_id": specification.formula_id,
            }
            for value_id, specification in semantic_value_items
        ],
        "values": signature,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return f"diagnosis-{hashlib.sha256(encoded).hexdigest()}"


def _classification_value_in_world(
    specification: ClassificationSpec,
    world: int,
    formula_true_worlds: Mapping[str, FrozenSet[int]],
    query_mode: _ExactQueryMode,
) -> tuple[bool, bool]:
    """Evaluate exact two-sided classification possibilities in one world."""

    if query_mode is _ExactQueryMode.FUSED:
        follow = world in formula_true_worlds[specification.follow_formula_id]
        violation = world in formula_true_worlds[specification.violation_formula_id]
    else:
        # Separate assumption/refutation queries deliberately share no result
        # other than their final Booleans.
        follow = any(
            candidate == world
            for candidate in formula_true_worlds[specification.follow_formula_id]
        )
        violation = any(
            candidate == world
            for candidate in formula_true_worlds[specification.violation_formula_id]
        )
    if follow and violation:
        raise ValueError(
            "a complete semantic world cannot both Follow and Violate one "
            "classification row"
        )
    return follow, violation


def _solve_correlated_diagnoses(
    *,
    surviving_worlds: FrozenSet[int],
    applications: Mapping[ConventionApplicationCoordinate, ConventionApplication],
    beliefs: Mapping[str, DerivedBelief],
    classifications: Mapping[str, ClassificationSpec],
    semantic_values: Mapping[str, SemanticValueSpec],
    outputs: DiagnosisOutputSpec,
    formula_true_worlds: Mapping[str, FrozenSet[int]],
    application_true_worlds: Mapping[ConventionApplicationCoordinate, FrozenSet[int]],
    solver_policy: _ExactSolverPolicy,
) -> tuple[
    Tuple[HSMDiagnosis, ...],
    HSMConsensus,
    Mapping[str, HSMClassification],
]:
    """Partition physical worlds by complete compiler-requested semantics.

    The SHA-256 digest only shortlists candidate groups. Every candidate still
    requires complete canonical signature equality, so a digest collision
    cannot merge incompatible diagnoses.
    """

    all_application_items = tuple(
        sorted(
            applications.items(),
            key=lambda item: json.dumps(
                _application_payload(item[0]),
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    )
    application_by_coordinate = dict(all_application_items)
    application_items = _requested_items(
        application_by_coordinate,
        outputs.applications,
        description="Convention Application",
    )
    belief_items = _requested_items(
        beliefs,
        outputs.beliefs,
        description="Derived Belief",
    )
    classification_items = _requested_items(
        classifications,
        outputs.classifications,
        description="classification",
    )
    semantic_value_items = _requested_items(
        semantic_values,
        outputs.semantic_values,
        description="semantic value",
    )
    signature_buckets: dict[str, list[int]] = {}
    grouped_signatures: list[tuple[tuple, set[int], str]] = []
    if solver_policy.branch_order is None:
        branch_order = tuple(sorted(surviving_worlds))
    else:
        branch_order = solver_policy.branch_order
        if (
            len(branch_order) != len(surviving_worlds)
            or frozenset(branch_order) != surviving_worlds
        ):
            raise ValueError(
                "exact solver branch order must permute every surviving world"
            )
    for world in branch_order:
        application_values = tuple(
            world in application_true_worlds[coordinate]
            for coordinate, _ in application_items
        )
        belief_values = tuple(
            world in formula_true_worlds[belief.formula_id]
            for _, belief in belief_items
        )
        classification_values = tuple(
            _classification_value_in_world(
                spec,
                world,
                formula_true_worlds,
                solver_policy.query_mode,
            )
            for _, spec in classification_items
        )
        semantic_values_for_world = tuple(
            world in formula_true_worlds[spec.formula_id]
            for _, spec in semantic_value_items
        )
        signature = (
            application_values,
            belief_values,
            classification_values,
            semantic_values_for_world,
        )
        signature_hash = _semantic_signature_hash(signature)
        matching_group = None
        for group_index in signature_buckets.get(signature_hash, ()):
            if grouped_signatures[group_index][0] == signature:
                matching_group = group_index
                break
        if matching_group is None:
            matching_group = len(grouped_signatures)
            grouped_signatures.append((signature, set(), signature_hash))
            signature_buckets.setdefault(signature_hash, []).append(matching_group)
        grouped_signatures[matching_group][1].add(world)

    # Branch order affects discovery only. The stable physical-world order is
    # presentation ordering and never removes or prefers a diagnosis.
    grouped_signatures.sort(key=lambda group: min(group[1]))
    diagnoses = []
    for signature, worlds, _ in grouped_signatures:
        (
            application_values,
            belief_values,
            classification_values,
            semantic_values_for_world,
        ) = signature
        label = _semantic_signature_label(
            signature,
            application_items,
            belief_items,
            classification_items,
            semantic_value_items,
        )
        diagnosis_applications = {
            coordinate: ConventionApplication(
                coordinate,
                (ApplicationState.TRUE if value else ApplicationState.FALSE),
            )
            for (coordinate, _), value in zip(
                application_items, application_values, strict=True
            )
        }
        diagnosis_beliefs = {
            belief_id: belief
            for (belief_id, belief), value in zip(
                belief_items, belief_values, strict=True
            )
            if value
        }
        diagnosis_classifications = {
            classification_id: HSMClassification(
                follow=value[0],
                violation=value[1],
                classification_kind=specification.classification_kind,
            )
            for (classification_id, specification), value in zip(
                classification_items, classification_values, strict=True
            )
        }
        diagnosis_semantic_values = {
            value_id: value
            for (value_id, _), value in zip(
                semantic_value_items,
                semantic_values_for_world,
                strict=True,
            )
        }
        diagnoses.append(
            HSMDiagnosis(
                physical_guard=SymbolicGuard(label, frozenset(worlds)),
                applications=MappingProxyType(diagnosis_applications),
                active_beliefs=MappingProxyType(diagnosis_beliefs),
                classifications=MappingProxyType(diagnosis_classifications),
                semantic_values=MappingProxyType(diagnosis_semantic_values),
            )
        )

    unanimous_applications = {
        coordinate: diagnoses[0].applications[coordinate]
        for coordinate, _ in application_items
        if all(
            diagnosis.applications[coordinate].state is ApplicationState.TRUE
            for diagnosis in diagnoses
        )
    }
    unanimous_beliefs = {
        belief_id: belief
        for belief_id, belief in belief_items
        if all(belief_id in diagnosis.active_beliefs for diagnosis in diagnoses)
    }
    consensus_classifications = {
        classification_id: HSMClassification(
            follow=all(
                diagnosis.classifications[classification_id].follow
                for diagnosis in diagnoses
            ),
            violation=all(
                diagnosis.classifications[classification_id].violation
                for diagnosis in diagnoses
            ),
            classification_kind=specification.classification_kind,
        )
        for classification_id, specification in classification_items
    }
    consensus_semantic_values = {
        value_id: True
        for value_id, _ in semantic_value_items
        if all(diagnosis.semantic_values[value_id] for diagnosis in diagnoses)
    }
    aggregate_classifications = {
        classification_id: HSMClassification(
            follow=consensus_classifications[classification_id].follow,
            violation=any(
                diagnosis.classifications[classification_id].violation
                for diagnosis in diagnoses
            ),
            classification_kind=specification.classification_kind,
        )
        for classification_id, specification in classification_items
    }
    return (
        tuple(diagnoses),
        HSMConsensus(
            applications=MappingProxyType(unanimous_applications),
            active_beliefs=MappingProxyType(unanimous_beliefs),
            classifications=MappingProxyType(consensus_classifications),
            semantic_values=MappingProxyType(consensus_semantic_values),
        ),
        MappingProxyType(aggregate_classifications),
    )


def _project_classifications(
    classifications: Mapping[str, ClassificationSpec],
    formula_true_worlds: Mapping[str, FrozenSet[int]],
    surviving_worlds: FrozenSet[int],
) -> Mapping[str, HSMClassification]:
    """Project universal Follow and existential Violation without diagnoses."""

    projected = {}
    for classification_id, spec in classifications.items():
        if (
            formula_true_worlds[spec.follow_formula_id]
            & formula_true_worlds[spec.violation_formula_id]
        ):
            raise ValueError(
                "a complete semantic world cannot both Follow and Violate one "
                "classification row"
            )
        diagnosis_exists = False
        non_follow_exists = False
        violation_exists = False
        for world in sorted(surviving_worlds):
            follow, violation = _classification_value_in_world(
                spec,
                world,
                formula_true_worlds,
                _ExactQueryMode.FUSED,
            )
            diagnosis_exists = True
            non_follow_exists |= not follow
            violation_exists |= violation
            if non_follow_exists and violation_exists:
                break
        witnesses = _SelectedWitnesses(
            diagnosis_exists=diagnosis_exists,
            non_follow_exists=non_follow_exists,
            violation_exists=violation_exists,
        )
        projected[classification_id] = HSMClassification(
            follow=witnesses.diagnosis_exists and not witnesses.non_follow_exists,
            violation=witnesses.violation_exists,
            classification_kind=spec.classification_kind,
        )
    return MappingProxyType(projected)


def _compile_convention_program(
    program: ConventionProgram,
    *,
    evidence_boundary: int,
    surviving_worlds: FrozenSet[int],
    previous: Optional[ConventionCompilation],
    materialize_diagnoses: bool = True,
    selected_classification_id: Optional[str] = None,
    solver_policy: Optional[_ExactSolverPolicy] = None,
) -> ConventionCompilation:
    if evidence_boundary < 0:
        raise ValueError("evidence Replay Boundary must be nonnegative")
    if not surviving_worlds:
        raise ValueError("Observer-Legal Evidence leaves no surviving world")
    if any(world < 0 for world in surviving_worlds):
        raise ValueError("surviving world identifiers must be nonnegative")

    literal_facts = _unique_records(program.literal_facts, name="fact_id")
    grounded_facts = _unique_records(program.grounded_facts, name="fact_id")
    applications = {}
    for spec in program.applications:
        coordinate = spec.coordinate
        if coordinate in applications:
            raise ValueError("duplicate Convention Application coordinate")
        applications[coordinate] = ConventionApplication(
            coordinate=coordinate,
            state=_application_state(coordinate.guard, surviving_worlds),
        )

    meaning_constraints = _unique_records(
        program.meaning_constraints, name="constraint_id"
    )
    for constraint in meaning_constraints.values():
        if any(
            coordinate not in applications for coordinate in constraint.applications
        ):
            raise ValueError("Meaning Constraint has a dangling application reference")
        if len(
            {_meaning_peer_key(coordinate) for coordinate in constraint.applications}
        ) != 1 or len(
            {coordinate.meaning for coordinate in constraint.applications}
        ) != len(
            constraint.applications
        ):
            raise ValueError(
                "Meaning Constraint applications must be distinct peer meanings"
            )

    def evaluate_constraint(
        constraint: MeaningConstraint,
        disabled_transitions: FrozenSet[int],
    ) -> FrozenSet[int]:
        return frozenset(
            world
            for world in surviving_worlds
            if constraint.minimum_true
            <= sum(
                coordinate.source_transition not in disabled_transitions
                and world in coordinate.guard.worlds
                for coordinate in constraint.applications
            )
            <= constraint.maximum_true
        )

    constraint_true_worlds = {
        constraint_id: evaluate_constraint(constraint, frozenset())
        for constraint_id, constraint in meaning_constraints.items()
    }
    constraint_states = {
        constraint_id: _state_from_true_worlds(true_worlds, surviving_worlds)
        for constraint_id, true_worlds in constraint_true_worlds.items()
    }

    formulas, parents = _validate_formulas(
        program,
        literal_facts,
        grounded_facts,
        applications,
        meaning_constraints,
    )
    application_formulas_by_source: dict[int, set[str]] = {}
    constraint_formulas_by_reference: dict[str, set[str]] = {}
    for formula_id, node in formulas.items():
        if node.kind is FormulaKind.APPLICATION:
            assert node.application is not None
            application_formulas_by_source.setdefault(
                node.application.source_transition, set()
            ).add(formula_id)
        elif node.kind is FormulaKind.MEANING_CONSTRAINT:
            constraint_formulas_by_reference.setdefault(node.reference, set()).add(
                formula_id
            )
    constraints_by_source: dict[int, set[str]] = {}
    for constraint_id, constraint in meaning_constraints.items():
        for coordinate in constraint.applications:
            constraints_by_source.setdefault(coordinate.source_transition, set()).add(
                constraint_id
            )
    beliefs = _unique_records(program.derived_beliefs, name="belief_id")
    for belief in beliefs.values():
        if belief.formula_id not in formulas:
            raise ValueError("Derived Belief has a dangling formula reference")
    classifications = _unique_records(program.classifications, name="classification_id")
    for classification in classifications.values():
        if (
            classification.follow_formula_id not in formulas
            or classification.violation_formula_id not in formulas
        ):
            raise ValueError("Classification Spec has a dangling formula reference")
    semantic_values = _unique_records(program.semantic_values, name="value_id")
    for semantic_value in semantic_values.values():
        if semantic_value.formula_id not in formulas:
            raise ValueError("Semantic Value Spec has a dangling formula reference")
    mistaken_action_candidates = _unique_records(
        program.mistaken_action_candidates, name="transition"
    )
    formula_sources = _formula_source_transitions(formulas, meaning_constraints)
    hierarchy_violation_formula_ids = {
        classification.violation_formula_id
        for classification in classifications.values()
        if classification.classification_kind is ClassificationKind.HIERARCHY_RESOLVED
    }
    for action in mistaken_action_candidates.values():
        if not isinstance(action, MistakenActionCandidate):
            raise ValueError(
                "Mistaken Action proof requires a candidate declaration"
            )
        if action.formula_id not in formulas:
            raise ValueError("Mistaken Action has a dangling formula reference")
        if action.formula_id not in hierarchy_violation_formula_ids:
            raise ValueError(
                "Mistaken Action proof must reference a hierarchy-resolved "
                "violation formula"
            )
        if action.transition not in formula_sources[action.formula_id]:
            raise ValueError(
                "Mistaken Action proof must reference its candidate transition"
            )
    for records, requested, description in (
        (applications, program.outputs.applications, "Convention Application"),
        (beliefs, program.outputs.beliefs, "Derived Belief"),
        (classifications, program.outputs.classifications, "classification"),
        (semantic_values, program.outputs.semantic_values, "semantic value"),
    ):
        _requested_items(records, requested, description=description)
    if selected_classification_id is not None:
        if selected_classification_id not in classifications:
            raise ValueError("selected classification is not declared by the compiler")
        selected_specification = classifications[selected_classification_id]
        formula_roots = tuple(
            dict.fromkeys(
                (
                    selected_specification.follow_formula_id,
                    selected_specification.violation_formula_id,
                    *(
                        action.formula_id
                        for action in mistaken_action_candidates.values()
                    ),
                )
            )
        )
    else:
        formula_roots = tuple(formulas)

    formula_states: dict[str, ApplicationState] = {}
    formula_true_worlds: dict[str, FrozenSet[int]] = {}
    visiting: set[str] = set()
    disabled_source_transitions: FrozenSet[int] = frozenset()

    def evaluate(formula_id: str) -> FrozenSet[int]:
        if formula_id in formula_true_worlds:
            return formula_true_worlds[formula_id]
        if formula_id in visiting:
            raise ValueError("Justification Formula cycle")
        visiting.add(formula_id)
        for child in formulas[formula_id].children:
            evaluate(child)
        true_worlds = _formula_true_worlds(
            formula_id,
            formulas,
            constraint_true_worlds,
            formula_true_worlds,
            surviving_worlds,
            disabled_source_transitions,
        )
        visiting.remove(formula_id)
        formula_true_worlds[formula_id] = true_worlds
        formula_states[formula_id] = _state_from_true_worlds(
            true_worlds, surviving_worlds
        )
        return true_worlds

    # Structural preflight validates and canonicalizes the complete DAG above.
    # Exact evaluation slices backward from this mode's roots. Each newly proven
    # mistake then disables its source applications and follows only indexed
    # constraint/formula reverse dependencies until no further proof is exposed.
    for formula_id in formula_roots:
        evaluate(formula_id)

    mistaken_actions: dict[int, MistakenAction] = {}
    cascade_affected: set[str] = set()
    while True:
        newly_proven = {
            transition: MistakenAction(transition, candidate.formula_id)
            for transition, candidate in mistaken_action_candidates.items()
            if transition not in mistaken_actions
            and formula_true_worlds.get(candidate.formula_id) == surviving_worlds
        }
        if not newly_proven:
            break
        mistaken_actions.update(newly_proven)
        disabled_source_transitions = frozenset(mistaken_actions)
        applications = {
            coordinate: (
                ConventionApplication(coordinate, ApplicationState.FALSE)
                if coordinate.source_transition in disabled_source_transitions
                else application
            )
            for coordinate, application in applications.items()
        }
        affected_constraint_ids = set().union(
            *(
                constraints_by_source.get(transition, set())
                for transition in newly_proven
            )
        )
        changed_constraint_ids = set()
        for constraint_id in affected_constraint_ids:
            true_worlds = evaluate_constraint(
                meaning_constraints[constraint_id],
                disabled_source_transitions,
            )
            if true_worlds != constraint_true_worlds[constraint_id]:
                changed_constraint_ids.add(constraint_id)
                constraint_true_worlds[constraint_id] = true_worlds
                constraint_states[constraint_id] = _state_from_true_worlds(
                    true_worlds, surviving_worlds
                )
        changed_formula_ids = set().union(
            *(
                application_formulas_by_source.get(transition, set())
                for transition in newly_proven
            ),
            *(
                constraint_formulas_by_reference.get(constraint_id, set())
                for constraint_id in changed_constraint_ids
            ),
        )
        materialized_formula_ids = set(formula_true_worlds)
        affected_by_cascade = (
            _affected_formula_closure(parents, changed_formula_ids)
            & materialized_formula_ids
        )
        cascade_affected.update(affected_by_cascade)
        for formula_id in affected_by_cascade:
            formula_states.pop(formula_id)
            formula_true_worlds.pop(formula_id)
        for formula_id in sorted(affected_by_cascade):
            evaluate(formula_id)

    application_true_worlds = {
        coordinate: (
            frozenset()
            if coordinate.source_transition in disabled_source_transitions
            else coordinate.guard.worlds & surviving_worlds
        )
        for coordinate in applications
    }
    if previous is None:
        affected = set(formula_true_worlds)
    else:
        changed_formulas = {
            formula_id
            for formula_id, state in formula_states.items()
            if previous.formula_states[formula_id] is not state
        }
        affected = _affected_formula_closure(parents, changed_formulas)
    affected.update(cascade_affected)

    active_beliefs = (
        {
            belief_id: belief
            for belief_id, belief in beliefs.items()
            if formula_true_worlds[belief.formula_id]
        }
        if selected_classification_id is None
        else {}
    )
    if materialize_diagnoses:
        (
            diagnoses,
            consensus,
            aggregate_classifications,
        ) = _solve_correlated_diagnoses(
            surviving_worlds=surviving_worlds,
            applications=applications,
            beliefs=beliefs,
            classifications=classifications,
            semantic_values=semantic_values,
            outputs=program.outputs,
            formula_true_worlds=formula_true_worlds,
            application_true_worlds=application_true_worlds,
            solver_policy=solver_policy or _ExactSolverPolicy(),
        )
    else:
        diagnoses = ()
        consensus = HSMConsensus(
            applications=MappingProxyType({}),
            active_beliefs=MappingProxyType({}),
            classifications=MappingProxyType({}),
            semantic_values=MappingProxyType({}),
        )
        projected_classifications = (
            classifications
            if selected_classification_id is None
            else {
                selected_classification_id: classifications[selected_classification_id]
            }
        )
        aggregate_classifications = _project_classifications(
            projected_classifications,
            formula_true_worlds,
            surviving_worlds,
        )

    return ConventionCompilation(
        program=program,
        evidence_boundary=evidence_boundary,
        surviving_worlds=surviving_worlds,
        applications=MappingProxyType(applications),
        literal_facts=MappingProxyType(literal_facts),
        grounded_facts=MappingProxyType(grounded_facts),
        meaning_constraints=MappingProxyType(meaning_constraints),
        constraint_states=MappingProxyType(constraint_states),
        formula_states=MappingProxyType(formula_states),
        active_beliefs=MappingProxyType(active_beliefs),
        diagnoses=diagnoses,
        consensus=consensus,
        aggregate_classifications=aggregate_classifications,
        mistaken_actions=MappingProxyType(mistaken_actions),
        reevaluated_formula_ids=frozenset(affected),
    )


def compile_convention_program(
    program: ConventionProgram,
    *,
    evidence_boundary: int,
    surviving_worlds: FrozenSet[int],
) -> ConventionCompilation:
    """Compile exact Convention Applications and justification dependencies.

    Args:
        program: Canonical facts, rule applications, constraints, formulas, and
            convention-derived output declarations.
        evidence_boundary: Replay Boundary supplying Observer-Legal Evidence.
        surviving_worlds: Nonempty correlated physical worlds at that boundary.

    Returns:
        A transient deterministic compilation with exact three-valued states.

    Raises:
        ValueError: If evidence or any semantic record, reference, constraint,
            formula node, or dependency is structurally invalid.
    """

    return _compile_convention_program(
        program,
        evidence_boundary=evidence_boundary,
        surviving_worlds=surviving_worlds,
        previous=None,
    )


def compile_selected_classification(
    program: ConventionProgram,
    *,
    evidence_boundary: int,
    surviving_worlds: FrozenSet[int],
    classification_id: str,
) -> HSMClassification:
    """Compile one exact classification without diagnostic materialization.

    Follow is proven only when no non-Follow witness survives. Violation is true
    when at least one Violation witness survives. The path evaluates the same
    compiler-owned formulas as full diagnostic mode but does not construct a
    semantic signature, HSM Diagnosis, consensus, or Physical Guard.

    Args:
        program: Canonical compiler-owned semantic program.
        evidence_boundary: Replay Boundary supplying Observer-Legal Evidence.
        surviving_worlds: Nonempty correlated physical worlds.
        classification_id: Requested hierarchy-resolved classification row.

    Returns:
        Universal Follow and existential Violation for the requested row.

    Raises:
        ValueError: If the program is invalid or the row is not declared.
    """

    compilation = _compile_convention_program(
        program,
        evidence_boundary=evidence_boundary,
        surviving_worlds=surviving_worlds,
        previous=None,
        materialize_diagnoses=False,
        selected_classification_id=classification_id,
    )
    return compilation.aggregate_classifications[classification_id]
