"""Test-owned exhaustive reference for tiny physical card CSPs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product


Assignment = tuple[int, ...]


@dataclass(frozen=True)
class SignedRestriction:
    """Positive or negative identity restriction on one symbolic card cell.

    Attributes:
        cell: Zero-based symbolic cell index.
        identities: Physical identities selected by the restriction.
        positive: Whether the cell must belong to, rather than avoid, the set.
    """

    cell: int
    identities: tuple[int, ...]
    positive: bool


@dataclass(frozen=True)
class CardinalityRelation:
    """Inclusive identity-count bounds over a named set of card cells.

    Attributes:
        cells: Symbolic cells participating in the relation.
        identities: Physical identities counted across those cells.
        minimum: Inclusive lower bound on matching cells.
        maximum: Inclusive upper bound on matching cells.
    """

    cells: tuple[int, ...]
    identities: tuple[int, ...]
    minimum: int
    maximum: int


@dataclass(frozen=True)
class KnowledgeQuery:
    """Independently specified possible/known expectation for one cell.

    Attributes:
        cell: Symbolic cell whose knowledge is queried.
        identities: Physical identities satisfying the query.
        possible: Expected existential result across complete assignments.
        known: Expected non-vacuous universal result across assignments.
    """

    cell: int
    identities: tuple[int, ...]
    possible: bool
    known: bool


@dataclass(frozen=True)
class PhysicalCSPCase:
    """One deliberately tiny physical feasibility problem and its literals.

    Attributes:
        name: Stable descriptive identifier used for parametrized tests.
        identity_copy_counts: Available multiplicity indexed by identity.
        cell_domains: Ordered identities locally available to each symbolic cell.
        expected_assignments: Complete feasible assignments in product order.
        restrictions: Signed cell-local physical restrictions.
        cardinalities: Inclusive relations over named cell sets.
        queries: Independently specified possible/known expectations.
        expected_supported_identities: Exact supported identities aligned with
            cells and their local domain order.
    """

    name: str
    identity_copy_counts: tuple[int, ...]
    cell_domains: tuple[tuple[int, ...], ...]
    expected_assignments: tuple[Assignment, ...]
    restrictions: tuple[SignedRestriction, ...] = ()
    cardinalities: tuple[CardinalityRelation, ...] = ()
    queries: tuple[KnowledgeQuery, ...] = ()
    expected_supported_identities: tuple[tuple[int, ...], ...] | None = None


def enumerate_feasible_assignments(case: PhysicalCSPCase) -> tuple[Assignment, ...]:
    """Enumerate complete assignments without using production search logic.

    Assignments retain Cartesian-product order induced by the ordered cell
    domains so literal expected worlds remain deterministic.
    """

    return tuple(
        assignment
        for assignment in product(*case.cell_domains)
        if _respects_copy_counts(case, assignment)
        and _respects_signed_restrictions(case, assignment)
        and _respects_cardinalities(case, assignment)
    )


def supported_identities(
    case: PhysicalCSPCase,
    assignments: tuple[Assignment, ...],
) -> tuple[tuple[int, ...], ...]:
    """Return cell edges having a witness in a complete feasible assignment.

    The outer tuple aligns with symbolic cells, and each inner tuple preserves
    the corresponding local domain order.
    """

    return tuple(
        tuple(
            identity
            for identity in domain
            if any(assignment[cell] == identity for assignment in assignments)
        )
        for cell, domain in enumerate(case.cell_domains)
    )


def evaluate_query(
    assignments: tuple[Assignment, ...],
    query: KnowledgeQuery,
) -> tuple[bool, bool]:
    """Evaluate existential possible and non-vacuous universal known.

    Returns:
        A `(possible, known)` pair. Both values are false when no complete
        assignment exists, preventing vacuous knowledge.
    """

    identities = frozenset(query.identities)
    matches = tuple(
        assignment[query.cell] in identities for assignment in assignments
    )
    return any(matches), bool(matches) and all(matches)


def _respects_copy_counts(case: PhysicalCSPCase, assignment: Assignment) -> bool:
    """Return whether an assignment respects available copy multiplicities."""

    used = Counter(assignment)
    return all(
        used[identity] <= copies
        for identity, copies in enumerate(case.identity_copy_counts)
    )


def _respects_signed_restrictions(
    case: PhysicalCSPCase,
    assignment: Assignment,
) -> bool:
    """Return whether every signed membership restriction is satisfied."""

    return all(
        (assignment[restriction.cell] in restriction.identities)
        is restriction.positive
        for restriction in case.restrictions
    )


def _respects_cardinalities(
    case: PhysicalCSPCase,
    assignment: Assignment,
) -> bool:
    """Return whether all named-set counts lie within inclusive bounds."""

    for relation in case.cardinalities:
        count = sum(
            assignment[cell] in relation.identities for cell in relation.cells
        )
        if count < relation.minimum or count > relation.maximum:
            return False
    return True
