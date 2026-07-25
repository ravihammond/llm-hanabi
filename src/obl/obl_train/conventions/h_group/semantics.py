"""Canonical Convention Application and justification compilation.

The records in this module are transient deterministic compiler products.  The
physical archive remains the sole replay input; convention interpretation never
becomes a new source of physical truth.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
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


class RecordKind(IntEnum):
    """Disjoint compiler record kinds with different persistence rules."""

    LITERAL_FACT = 0
    GROUNDED_FACT = 1
    CONVENTION_APPLICATION = 2
    DERIVED_BELIEF = 3
    MISTAKEN_ACTION = 4


@dataclass(frozen=True)
class SymbolicGuard:
    """A stable symbolic predicate over correlated physical worlds.

    ``worlds`` is the exact set of world identifiers in which the predicate is
    true. The human-readable ``name`` is provenance, not a solver preference.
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
    """One structurally proposed Convention Application."""

    record_kind: ClassVar[RecordKind] = RecordKind.CONVENTION_APPLICATION
    coordinate: ConventionApplicationCoordinate


@dataclass(frozen=True)
class ConventionApplication:
    """One evaluated Convention Application at an evidence boundary."""

    record_kind: ClassVar[RecordKind] = RecordKind.CONVENTION_APPLICATION
    coordinate: ConventionApplicationCoordinate
    state: ApplicationState


@dataclass(frozen=True)
class MeaningConstraint:
    """Explicit inclusive true-count requirement over peer meanings."""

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
    """Observer-independent fact reconstructed from immutable replay."""

    record_kind: ClassVar[RecordKind] = RecordKind.LITERAL_FACT
    fact_id: str
    subject_kind: str
    subject_id: int

    def __post_init__(self) -> None:
        _validate_named_record(self.fact_id, self.subject_kind, self.subject_id)


@dataclass(frozen=True)
class GroundedFact:
    """Authority-validated physical restriction independent of convention."""

    record_kind: ClassVar[RecordKind] = RecordKind.GROUNDED_FACT
    fact_id: str
    subject_kind: str
    subject_id: int

    def __post_init__(self) -> None:
        _validate_named_record(self.fact_id, self.subject_kind, self.subject_id)


@dataclass(frozen=True)
class FormulaNode:
    """One canonical hash-consed node in a Justification Formula DAG."""

    formula_id: str
    kind: FormulaKind
    reference: str = ""
    application: Optional[ConventionApplicationCoordinate] = None
    children: Tuple[str, ...] = ()


@dataclass(frozen=True)
class DerivedBelief:
    """Convention-dependent semantic record supported by one formula root."""

    record_kind: ClassVar[RecordKind] = RecordKind.DERIVED_BELIEF
    belief_id: str
    subject_kind: str
    subject_id: int
    formula_id: str

    def __post_init__(self) -> None:
        _validate_named_record(self.belief_id, self.subject_kind, self.subject_id)
        if not self.formula_id:
            raise ValueError("a Derived Belief requires a Justification Formula")


@dataclass(frozen=True)
class MistakenAction:
    """A separately typed universally proven convention violation record."""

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


def canonical_formula(
    kind: FormulaKind,
    *,
    reference: str = "",
    application: Optional[ConventionApplicationCoordinate] = None,
    children: Tuple[str, ...] = (),
) -> FormulaNode:
    """Construct one canonically identified Justification Formula node.

    Args:
        kind: Fact, application-state, constraint, or logical node kind.
        reference: Stable fact or Meaning Constraint identifier for a leaf.
        application: Stable Convention Application coordinate for a leaf.
        children: Child formula identifiers for an ``ALL`` or ``ANY`` node.

    Returns:
        A node whose SHA-256 identifier is derived from canonical content.

    Raises:
        ValueError: If the payload is malformed or not a complete formula node.
    """

    if kind in (FormulaKind.ALL, FormulaKind.ANY):
        if reference or application is not None:
            raise ValueError("ALL and ANY formula nodes accept only children")
        if len(children) < 2:
            raise ValueError("ALL and ANY require at least two complete justifications")
        canonical_children = tuple(sorted(set(children)))
        if len(canonical_children) != len(children) or any(
            not child for child in canonical_children
        ):
            raise ValueError("formula children must be distinct canonical references")
    else:
        if children:
            raise ValueError("formula leaves cannot contain children")
        canonical_children = ()
        if kind is FormulaKind.APPLICATION:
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
    """Canonical semantic inputs emitted by H-Group rules."""

    literal_facts: Tuple[LiteralFact, ...] = ()
    grounded_facts: Tuple[GroundedFact, ...] = ()
    applications: Tuple[ConventionApplicationSpec, ...] = ()
    meaning_constraints: Tuple[MeaningConstraint, ...] = ()
    formulas: Tuple[FormulaNode, ...] = ()
    derived_beliefs: Tuple[DerivedBelief, ...] = ()
    mistaken_actions: Tuple[MistakenAction, ...] = ()


def _application_state(
    guard: SymbolicGuard, surviving_worlds: FrozenSet[int]
) -> ApplicationState:
    true_worlds = guard.worlds & surviving_worlds
    if not true_worlds:
        return ApplicationState.FALSE
    if true_worlds == surviving_worlds:
        return ApplicationState.TRUE
    return ApplicationState.UNRESOLVED


@dataclass(frozen=True)
class ConventionCompilation:
    """Evaluated semantic products and their current evidence coordinate."""

    program: ConventionProgram
    evidence_boundary: int
    surviving_worlds: FrozenSet[int]
    applications: Mapping[
        ConventionApplicationCoordinate, ConventionApplication
    ] = field(compare=True)
    literal_facts: Mapping[str, LiteralFact] = field(compare=True)
    grounded_facts: Mapping[str, GroundedFact] = field(compare=True)
    meaning_constraints: Mapping[str, MeaningConstraint] = field(compare=True)
    constraint_states: Mapping[str, ApplicationState] = field(compare=True)
    formula_states: Mapping[str, ApplicationState] = field(compare=True)
    active_beliefs: Mapping[str, DerivedBelief] = field(compare=True)
    mistaken_actions: Mapping[int, MistakenAction] = field(compare=True)
    reevaluated_formula_ids: FrozenSet[str] = field(compare=True)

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
            children=node.children,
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


def _formula_state(
    formula_id: str,
    formulas: Mapping[str, FormulaNode],
    applications: Mapping[ConventionApplicationCoordinate, ConventionApplication],
    constraint_states: Mapping[str, ApplicationState],
    states: Mapping[str, ApplicationState],
) -> ApplicationState:
    node = formulas[formula_id]
    if node.kind in (FormulaKind.LITERAL_FACT, FormulaKind.GROUNDED_FACT):
        return ApplicationState.TRUE
    if node.kind is FormulaKind.APPLICATION:
        assert node.application is not None
        return applications[node.application].state
    if node.kind is FormulaKind.MEANING_CONSTRAINT:
        return constraint_states[node.reference]
    child_states = tuple(states[child] for child in node.children)
    if node.kind is FormulaKind.ALL:
        if ApplicationState.FALSE in child_states:
            return ApplicationState.FALSE
        if all(state is ApplicationState.TRUE for state in child_states):
            return ApplicationState.TRUE
        return ApplicationState.UNRESOLVED
    if node.kind is FormulaKind.ANY:
        if ApplicationState.TRUE in child_states:
            return ApplicationState.TRUE
        if all(state is ApplicationState.FALSE for state in child_states):
            return ApplicationState.FALSE
        return ApplicationState.UNRESOLVED
    raise AssertionError(f"unsupported formula kind: {node.kind}")


def _affected_formula_closure(
    formulas: Mapping[str, FormulaNode],
    parents: Mapping[str, set[str]],
    changed_applications: set[ConventionApplicationCoordinate],
    changed_constraints: set[str],
) -> set[str]:
    affected = {
        formula_id
        for formula_id, node in formulas.items()
        if node.kind is FormulaKind.APPLICATION
        and node.application in changed_applications
    }
    affected.update(
        formula_id
        for formula_id, node in formulas.items()
        if node.kind is FormulaKind.MEANING_CONSTRAINT
        and node.reference in changed_constraints
    )
    pending = list(affected)
    while pending:
        for parent in parents[pending.pop()]:
            if parent not in affected:
                affected.add(parent)
                pending.append(parent)
    return affected


def _compile_convention_program(
    program: ConventionProgram,
    *,
    evidence_boundary: int,
    surviving_worlds: FrozenSet[int],
    previous: Optional[ConventionCompilation],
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
    constraint_states = {}
    for constraint_id, constraint in meaning_constraints.items():
        if any(
            coordinate not in applications for coordinate in constraint.applications
        ):
            raise ValueError("Meaning Constraint has a dangling application reference")
        states = tuple(
            applications[coordinate].state for coordinate in constraint.applications
        )
        proven_true = sum(state is ApplicationState.TRUE for state in states)
        unresolved = sum(state is ApplicationState.UNRESOLVED for state in states)
        if (
            proven_true > constraint.maximum_true
            or proven_true + unresolved < constraint.minimum_true
        ):
            constraint_states[constraint_id] = ApplicationState.FALSE
        elif (
            proven_true >= constraint.minimum_true
            and proven_true + unresolved <= constraint.maximum_true
        ):
            constraint_states[constraint_id] = ApplicationState.TRUE
        else:
            constraint_states[constraint_id] = ApplicationState.UNRESOLVED

    formulas, parents = _validate_formulas(
        program,
        literal_facts,
        grounded_facts,
        applications,
        meaning_constraints,
    )
    if previous is None:
        affected = set(formulas)
        formula_states: dict[str, ApplicationState] = {}
    else:
        changed = {
            coordinate
            for coordinate, application in applications.items()
            if application.state is not previous.applications[coordinate].state
        }
        changed_constraints = {
            constraint_id
            for constraint_id, state in constraint_states.items()
            if previous.constraint_states[constraint_id] is not state
        }
        affected = _affected_formula_closure(
            formulas, parents, changed, changed_constraints
        )
        formula_states = dict(previous.formula_states)
        for formula_id in affected:
            formula_states.pop(formula_id)

    visiting: set[str] = set()

    def evaluate(formula_id: str) -> ApplicationState:
        if formula_id in formula_states:
            return formula_states[formula_id]
        if formula_id in visiting:
            raise ValueError("Justification Formula cycle")
        visiting.add(formula_id)
        for child in formulas[formula_id].children:
            evaluate(child)
        state = _formula_state(
            formula_id,
            formulas,
            applications,
            constraint_states,
            formula_states,
        )
        visiting.remove(formula_id)
        formula_states[formula_id] = state
        return state

    for formula_id in formulas:
        if formula_id in affected:
            evaluate(formula_id)

    beliefs = _unique_records(program.derived_beliefs, name="belief_id")
    for belief in beliefs.values():
        if belief.formula_id not in formulas:
            raise ValueError("Derived Belief has a dangling formula reference")
    active_beliefs = {
        belief_id: belief
        for belief_id, belief in beliefs.items()
        if formula_states[belief.formula_id] is not ApplicationState.FALSE
    }
    mistaken_actions = _unique_records(program.mistaken_actions, name="transition")
    for action in mistaken_actions.values():
        if action.formula_id not in formulas:
            raise ValueError("Mistaken Action has a dangling formula reference")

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
