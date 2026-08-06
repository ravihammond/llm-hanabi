"""Test-owned exhaustive reference for tiny physical card CSPs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product


Assignment = tuple[int, ...]


@dataclass(frozen=True)
class SignedRestriction:
    """Positive or negative identity restriction on one symbolic card cell."""

    cell: int
    identities: tuple[int, ...]
    positive: bool


@dataclass(frozen=True)
class CardinalityRelation:
    """Inclusive identity-count bounds over a named set of card cells."""

    cells: tuple[int, ...]
    identities: tuple[int, ...]
    minimum: int
    maximum: int


@dataclass(frozen=True)
class KnowledgeQuery:
    """Independently specified possible/known expectation for one cell."""

    cell: int
    identities: tuple[int, ...]
    possible: bool
    known: bool


@dataclass(frozen=True)
class PhysicalCSPCase:
    """One deliberately tiny physical feasibility problem and its literals."""

    name: str
    identity_copy_counts: tuple[int, ...]
    cell_domains: tuple[tuple[int, ...], ...]
    expected_assignments: tuple[Assignment, ...]
    restrictions: tuple[SignedRestriction, ...] = ()
    cardinalities: tuple[CardinalityRelation, ...] = ()
    queries: tuple[KnowledgeQuery, ...] = ()
    expected_supported_identities: tuple[tuple[int, ...], ...] | None = None
    exact_copy_usage: bool = False


def enumerate_feasible_assignments(case: PhysicalCSPCase) -> tuple[Assignment, ...]:
    """Enumerate complete assignments without using production search logic."""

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
    """Return cell edges having a witness in a complete feasible assignment."""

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
    """Evaluate existential possible and non-vacuous universal known."""

    identities = frozenset(query.identities)
    matches = tuple(
        assignment[query.cell] in identities for assignment in assignments
    )
    return any(matches), bool(matches) and all(matches)


def _respects_copy_counts(case: PhysicalCSPCase, assignment: Assignment) -> bool:
    used = Counter(assignment)
    if case.exact_copy_usage:
        return all(
            used[identity] == copies
            for identity, copies in enumerate(case.identity_copy_counts)
        )
    return all(
        used[identity] <= copies
        for identity, copies in enumerate(case.identity_copy_counts)
    )


def _respects_signed_restrictions(
    case: PhysicalCSPCase,
    assignment: Assignment,
) -> bool:
    return all(
        (assignment[restriction.cell] in restriction.identities)
        is restriction.positive
        for restriction in case.restrictions
    )


def _respects_cardinalities(
    case: PhysicalCSPCase,
    assignment: Assignment,
) -> bool:
    for relation in case.cardinalities:
        count = sum(
            assignment[cell] in relation.identities for cell in relation.cells
        )
        if count < relation.minimum or count > relation.maximum:
            return False
    return True
