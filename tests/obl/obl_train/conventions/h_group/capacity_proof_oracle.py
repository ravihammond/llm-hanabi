"""Independent offline row proofs for retained H-Group compiler shapes.

This test-only oracle records the reviewed compiler emission factorisations. It
deliberately does not import runtime shape constants, manifest identities,
allocators, or artifact-generation machinery.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod

_TABLES = (
    "decisions",
    "guards",
    "knowledge_frames",
    "identity_restrictions",
    "knowledge_queries",
    "cardinalities",
    "focused_interpretations",
    "play_connections",
    "play_prerequisites",
    "witnesses",
    "obligations",
    "progress",
    "action_licenses",
    "sources",
    "evidence_availability",
    "provenance",
    "output_contributions",
    "physical_predicate_sets",
    "predicate_formulas",
)


@dataclass(frozen=True)
class _EmissionTerm:
    """One reviewed maximum compiler-emission factorisation."""

    site: str
    table: str
    domains: tuple[str, ...]
    rows_per_iteration: int = 1
    child_reference_arity: int = 0


@dataclass(frozen=True)
class MistakenActionFixedPointBounds:
    """Independent topology bounds for monotone historical trust reduction."""

    accepted_action_bound: int
    retractable_source_bound: int
    fixed_point_pass_bound: int
    dependency_propagation_bound: int


def _term(
    site: str,
    table: str,
    *domains: str,
    rows: int = 1,
    children: int = 0,
) -> _EmissionTerm:
    """Create one compact proof term."""

    return _EmissionTerm(site, table, domains, rows, children)


_EMISSION_TERMS = (
    _term("latent_identity_decision", "decisions", "cards"),
    _term(
        "interpretation_branch_decision", "decisions", "transitions", "focused_meanings"
    ),
    _term("connection_witness_decision", "decisions", "transitions", "hand_slots"),
    _term("unique_owner_decision", "decisions", "transitions"),
    _term("replay_progress_decision", "decisions", "transitions", "hand_slots"),
    _term("source_applicability_decision", "decisions", "transitions"),
    _term("decision_guard", "guards", "transitions", "hand_slots", "focused_meanings"),
    _term(
        "knowledge_frame",
        "knowledge_frames",
        "boundaries",
        "players",
        "knowledge_frame_kinds",
    ),
    _term("ontic_identity_restriction", "identity_restrictions", "boundaries", "cards"),
    _term(
        "observer_identity_restriction",
        "identity_restrictions",
        "boundaries",
        "players",
        "knowledge_frame_kinds",
        "cards",
    ),
    _term(
        "clue_branch_identity_restriction",
        "identity_restrictions",
        "compiled_clue_roots",
        "hand_slots",
    ),
    _term(
        "exact_knowledge_query",
        "knowledge_queries",
        "boundaries",
        "players",
        "knowledge_frame_kinds",
        "cards",
        "knowledge_query_kinds",
    ),
    _term(
        "identity_copy_cardinality",
        "cardinalities",
        "boundaries",
        "identities",
        children=50,
    ),
    _term(
        "focused_interpretation",
        "focused_interpretations",
        "transitions",
        "focused_meanings",
    ),
    _term(
        "play_connection", "play_connections", "transitions", "hand_slots", children=4
    ),
    _term(
        "ordered_play_prerequisite",
        "play_prerequisites",
        "transitions",
        "hand_slots",
        "play_prerequisites",
    ),
    _term(
        "prompt_finesse_witness",
        "witnesses",
        "transitions",
        "hand_slots",
        "witness_kinds",
    ),
    _term(
        "prompt_finesse_obligation",
        "obligations",
        "transitions",
        "hand_slots",
        "witness_kinds",
        children=5,
    ),
    _term("replay_derived_progress", "progress", "transitions", "hand_slots"),
    _term(
        "action_license",
        "action_licenses",
        "semantic_root_actions",
        "classifiers",
        "license_contributions",
    ),
    _term(
        "good_touch_correlated_duplicate_license",
        "action_licenses",
        "compiled_clue_roots",
        "correlated_duplicate_predicates",
    ),
    _term("convention_source", "sources", "transitions"),
    _term(
        "evidence_availability",
        "evidence_availability",
        "transitions",
        "boundaries",
        "players",
        "knowledge_frame_kinds",
    ),
    _term("source_provenance", "provenance", "transitions", "cards", children=4),
    _term(
        "action_output_contribution",
        "output_contributions",
        "semantic_root_actions",
        "classifiers",
    ),
    _term(
        "direct_clue_focus_output_contribution",
        "output_contributions",
        "compiled_clue_roots",
    ),
    _term(
        "card_output_contribution", "output_contributions", "cards", "card_note_kinds"
    ),
    _term(
        "connection_output_contribution",
        "output_contributions",
        "transitions",
        "hand_slots",
    ),
    _term(
        "obligation_output_contribution",
        "output_contributions",
        "transitions",
        "hand_slots",
        "witness_kinds",
    ),
    _term(
        "clue_physical_predicate_set",
        "physical_predicate_sets",
        "compiled_clue_roots",
        "clue_identity_lanes",
        "clue_physical_variants",
    ),
    _term(
        "predicate_formula",
        "predicate_formulas",
        "result_relation_rows",
        rows=4,
        children=2,
    ),
    _term(
        "predicate_formula_conjunction",
        "predicate_formulas",
        "result_relation_rows",
        "predicate_conjunction_stages",
        children=2,
    ),
    _term(
        "clue_physical_set_action_license",
        "action_licenses",
        "compiled_clue_roots",
        "clue_identity_lanes",
        "clue_physical_variants",
        rows=3,
    ),
    _term(
        "clue_physical_set_output_contribution",
        "output_contributions",
        "clue_identity_lanes",
        "clue_physical_variants",
        rows=4,
    ),
)

REVIEWED_EMISSION_SITE_COUNT = len(_EMISSION_TERMS)

_SELECTED_INACTIVE_TABLES = {
    "knowledge_queries",
    "evidence_availability",
}

# Both retained runtime compositions compile chronological and exact work with
# ``knowledge_queries_enabled=False``. These former profiler-only tables own no
# emission site; one invalid sentinel row remains for fixed-schema indexing.
_RETAINED_INACTIVE_TABLES = {
    "knowledge_queries",
    "evidence_availability",
}


def _selected_term(term: _EmissionTerm) -> _EmissionTerm:
    """Return the width-one projection of one complete-catalogue proof term."""

    if term.table in _SELECTED_INACTIVE_TABLES:
        return replace(term, domains=("selected_sentinels",))
    overrides = {
        "decision_guard": ("selected_compiled_clue_roots",),
        "clue_branch_identity_restriction": (
            "selected_compiled_clue_roots",
            "hand_slots",
        ),
        "action_license": (
            "boundaries",
            "selected_actions",
            "classifiers",
            "license_contributions",
        ),
        "good_touch_correlated_duplicate_license": (
            "boundaries",
            "selected_actions",
            "correlated_duplicate_predicates",
        ),
        "clue_physical_predicate_set": (
            "selected_compiled_clue_roots",
            "clue_identity_lanes",
            "clue_physical_variants",
        ),
        "clue_physical_set_action_license": (
            "selected_compiled_clue_roots",
            "clue_identity_lanes",
            "clue_physical_variants",
        ),
    }
    return replace(term, domains=overrides.get(term.site, term.domains))


def _domain_sizes(players: int) -> dict[str, int]:
    """Derive independent maximum loop sizes for one standard topology."""

    if players not in range(2, 6):
        raise ValueError("standard Hanabi supports two to five players")
    hand_slots = 5 if players <= 3 else 4
    transitions = {2: 89, 3: 80, 4: 79, 5: 72}[players]
    clue_actions = 10 * (players - 1)
    correlated_duplicates = (
        5 * hand_slots * (hand_slots - 1) // 2
        if players == 2
        else 5 * hand_slots * hand_slots
    )
    return {
        "cards": 50,
        "transitions": transitions,
        "boundaries": transitions + 1,
        "players": players,
        "hand_slots": hand_slots,
        "identities": 25,
        "knowledge_frame_kinds": 4,
        "knowledge_query_kinds": 2,
        "focused_meanings": 4,
        "witness_kinds": 2,
        "classifiers": 9,
        "play_prerequisites": 4,
        "card_note_kinds": 12,
        "license_contributions": 2 + hand_slots,
        "correlated_duplicate_predicates": correlated_duplicates,
        "semantic_root_actions": transitions + 2 * hand_slots + clue_actions + 1,
        "compiled_clue_roots": transitions + clue_actions,
        "clue_identity_lanes": 5,
        "clue_physical_variants": players + 1,
        "result_relation_rows": 50,
        "predicate_conjunction_stages": 4,
        "selected_actions": 1,
        "selected_compiled_clue_roots": transitions + clue_actions,
        "selected_sentinels": 1,
    }


def compiler_row_minima(players: int, *, selected: bool) -> tuple[int, ...]:
    """Derive minimum safe rows for all compiler tables.

    The proof sums every emission opportunity, then preserves at least one
    indexable sentinel row and enough rows for the widest child reference.
    """

    sizes = _domain_sizes(players)
    terms = (
        tuple(_selected_term(term) for term in _EMISSION_TERMS)
        if selected
        else _EMISSION_TERMS
    )
    rows = {table: 0 for table in _TABLES}
    for term in terms:
        if term.table in _RETAINED_INACTIVE_TABLES:
            continue
        rows[term.table] += term.rows_per_iteration * prod(
            sizes[domain] for domain in term.domains
        )
    return tuple(
        max(
            rows[table],
            1,
            max(term.child_reference_arity for term in terms if term.table == table),
        )
        for table in _TABLES
    )


def mistaken_action_fixed_point_bounds(
    players: int,
) -> MistakenActionFixedPointBounds:
    """Prove disabled-Source growth and termination for one topology.

    The bound is deliberately independent of production allocator indices. An
    accepted transition can emit at most one canonical convention Source row,
    every changing fixed-point pass disables at least one previously enabled
    row, one final pass observes equality and supplies the publication proof,
    and the acyclic graph has six ordered semantic node kinds.
    """

    transitions = _domain_sizes(players)["transitions"]
    return MistakenActionFixedPointBounds(
        accepted_action_bound=transitions,
        retractable_source_bound=transitions,
        fixed_point_pass_bound=transitions + 1,
        dependency_propagation_bound=6,
    )
