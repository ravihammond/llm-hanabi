"""Generated compiler and solver capacity proofs for the canonical HSM.

The entries in this module are the reviewed structural inputs to capacity
generation.  Capacities are sums of fixed loop-domain products; they are not
independently selected runtime limits.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, IntEnum
from functools import lru_cache
import hashlib
from math import prod
from collections import Counter
import json

import jax
import jax.numpy as jnp
from flax import struct

from .contract import (
    ConventionApplications,
    HSMDiagnoses,
    HSMConsensusProjection,
    HSMEvaluationFailure,
    HSMEvaluationRequest,
    HSMFullDiagnosticPayload,
    HSMInvariantFailure,
    HSMPhysicalGuard,
    HSMSelectedActionProjection,
    HSMUnsatisfiableCore,
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_CONNECTIONS,
    MAX_DIAGNOSES,
    MAX_DIAGNOSIS_GUARD_CLAUSES,
    MAX_DIAGNOSTIC_OUTPUTS,
    MAX_HAND_SIZE,
    MAX_INVARIANT_FAILURES,
    MAX_UNSATISFIABLE_CORE_ROWS,
    NUM_CLASSIFIERS,
    NUM_EVIDENCE_FLAGS,
    NUM_FOCUSED_MEANINGS,
    NUM_IDENTITIES,
    empty_hsm_result,
)
from .config import SemanticProfile
from .identity import (
    CANONICAL_SEMANTIC_PROGRAM_ID,
    canonical_semantic_program_digest,
)

MANIFEST_SCHEMA_VERSION = 3
MANIFEST_DIGEST_ALGORITHM = "sha256"
UNREACHABLE_HISTORY_SUPERSET_TRANSITIONS = 108


def license_contribution_count(hand_size: int) -> int:
    """Return the ordinary DNF row bound for one action and classifier.

    The rows contain Follow, focus Bad Touch, and one unary side-card Bad Touch
    per slot. Correlated Good Touch duplicate pairs have a separate emission
    domain so they do not multiply every classifier's dense carrier.

    Args:
        hand_size: Static hand size for the selected topology.

    Returns:
        Maximum ordinary action-license contributions per classifier.
    """

    return 2 + hand_size


def correlated_duplicate_predicate_count(
    num_players: int,
    hand_size: int,
) -> int:
    """Return the observer-relative correlated-duplicate clause bound.

    Args:
        num_players: Number of players in the selected topology.
        hand_size: Static hand size for the selected topology.

    Returns:
        Five clue-compatible identities for each canonical uncertain pair.
        In two-player games the outer observer can only be the giver or clue
        recipient, so only unordered same-hand pairs are reachable. With at
        least three players, a recipient card can pair with every card in a
        distinct outer observer's hidden hand.
    """

    if num_players == 2:
        return 5 * hand_size * (hand_size - 1) // 2
    return 5 * hand_size * hand_size


def selected_action_license_count(num_players: int, hand_size: int) -> int:
    """Return every exact license row needed for one selected action.

    Args:
        num_players: Number of players in the selected topology.
        hand_size: Static hand size for the selected topology.

    Returns:
        Ordinary classifier rows, correlated Good Touch pair clauses, and the
        guarded physical-semantic variants for one selected clue root.
    """

    return root_action_license_count(
        num_players,
        hand_size,
    ) + conditional_geometry_action_license_count(hand_size)


def root_action_license_count(num_players: int, hand_size: int) -> int:
    """Return base exact rows compiled independently for one semantic root."""

    return (
        NUM_CLASSIFIERS * license_contribution_count(hand_size)
        + correlated_duplicate_predicate_count(num_players, hand_size)
        + guarded_clue_action_license_count(num_players)
    )


def conditional_geometry_action_license_count(hand_size: int) -> int:
    """Return guarded assertion/retraction rows for one selected clue.

    Each of at most ``hand_size`` surviving conditional obligations can alter
    Follow and Violation truth independently for every classifier.
    """

    return hand_size * NUM_CLASSIFIERS * 2


def guarded_clue_action_license_count(num_players: int) -> int:
    """Return guarded license rows paired with one selected clue root."""

    guarded_contributions = 3
    return (
        guarded_clue_physical_predicate_set_count(num_players)
        * guarded_contributions
    )


def guarded_clue_physical_predicate_set_count(num_players: int) -> int:
    """Return physical-set rows addressable from one selected clue root."""

    clue_identity_lanes = 5
    physical_semantic_variants = num_players + 1
    return clue_identity_lanes * physical_semantic_variants


def full_diagnostic_physical_predicate_set_count(
    num_players: int,
    legal_clue_count: int,
) -> int:
    """Bound physical sets referenced by one full-diagnostic exact solve.

    Current clue actions each own one guarded set plane. Historical connection
    and obligation rows share their package guards, so at most one connection
    carrier's width adds to that current-root plane.
    """

    if legal_clue_count < 0:
        raise ValueError("legal clue count must be non-negative")
    return (
        legal_clue_count
        * guarded_clue_physical_predicate_set_count(num_players)
        + MAX_CONNECTIONS
    )
UNREACHABLE_HISTORY_SUPERSET_BOUNDARIES = 109
# Bound the reviewed family of request-specific full-diagnostic executables;
# later histories retain one topology-wide capacity and executable identity.
MAX_SPECIALIZED_HISTORY_BOUNDARY = 9
# Work Arena width is a static XLA shape, not an unbounded runtime knob.  This
# reviewed ceiling makes every compiled lane array part of capacity generation
# and prevents an executable from allocating storage outside its manifest.
MAX_ACTIVE_WORK_WINDOW = 32


class OutputMode(str, Enum):
    """Static result materialization mode."""

    FULL_DIAGNOSTIC = "full-diagnostic"
    SELECTED_ACTION = "selected-action"


class InstrumentationMode(str, Enum):
    """Static executable instrumentation contract."""

    DISABLED = "disabled"
    COUNTERS = "counters"
    DETAILED = "detailed"


@dataclass(frozen=True)
class WorkloadShape:
    """Static batch workload dimensions."""

    batch_size: int
    lane_count: int

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.lane_count <= 0:
            raise ValueError("workload dimensions must be positive")


@dataclass(frozen=True)
class SchedulerShape:
    """Performance-only exact-work scheduling dimensions."""

    active_work_window: int

    def __post_init__(self) -> None:
        if self.active_work_window <= 0:
            raise ValueError("active-work window must be positive")
        if self.active_work_window > MAX_ACTIVE_WORK_WINDOW:
            raise ValueError(
                "active-work window exceeds the reviewed static ceiling "
                f"of {MAX_ACTIVE_WORK_WINDOW}"
            )


@dataclass(frozen=True)
class StaticExecutableKey:
    """Complete static identity of one compiled HSM executable."""

    topology_id: str
    semantic_program_id: str
    output_mode: OutputMode
    workload: WorkloadShape
    scheduler: SchedulerShape
    instrumentation_mode: InstrumentationMode
    capacity_manifest_id: str


class ProgramTable(IntEnum):
    """Typed Guarded Temporal Constraint Program tables."""

    DECISIONS = 0
    GUARDS = 1
    KNOWLEDGE_FRAMES = 2
    IDENTITY_RESTRICTIONS = 3
    KNOWLEDGE_QUERIES = 4
    CARDINALITIES = 5
    FOCUSED_INTERPRETATIONS = 6
    PLAY_CONNECTIONS = 7
    PLAY_PREREQUISITES = 8
    WITNESSES = 9
    OBLIGATIONS = 10
    PROGRESS = 11
    ACTION_LICENSES = 12
    SOURCES = 13
    EVIDENCE_AVAILABILITY = 14
    PROVENANCE = 15
    OUTPUT_CONTRIBUTIONS = 16
    PHYSICAL_PREDICATE_SETS = 17
    PREDICATE_FORMULAS = 18


class LoopDomain(IntEnum):
    """Fixed compiler loop domains used by reviewed emission sites."""

    CARDS = 0
    TRANSITIONS = 1
    BOUNDARIES = 2
    PLAYERS = 3
    HAND_SLOTS = 4
    ACTIONS = 5
    IDENTITIES = 6
    KNOWLEDGE_FRAME_KINDS = 7
    KNOWLEDGE_QUERY_KINDS = 8
    FOCUSED_MEANINGS = 9
    WITNESS_KINDS = 10
    CLASSIFIERS = 11
    EVIDENCE_FLAGS = 12
    PLAY_PREREQUISITES = 13
    CARD_NOTE_KINDS = 14
    LICENSE_CONTRIBUTIONS = 15
    SELECTED_ACTIONS = 16
    SELECTED_CLUE_BRANCHES = 17
    SELECTED_SENTINELS = 18
    CORRELATED_DUPLICATE_PREDICATES = 19
    SEMANTIC_ROOT_ACTIONS = 20
    CLUE_ROOT_ACTIONS = 21
    CLUE_IDENTITY_LANES = 22
    PHYSICAL_SEMANTIC_VARIANTS = 23
    RESULT_RELATION_ROWS = 24
    PREDICATE_CONJUNCTION_STAGES = 25
    CLUE_ACTIONS = 26


class CompilerEmissionSite(IntEnum):
    """Every reviewed chronological-compiler row-emission opportunity."""

    LATENT_IDENTITY_DECISION = 0
    INTERPRETATION_BRANCH_DECISION = 1
    CONNECTION_WITNESS_DECISION = 2
    UNIQUE_OWNER_DECISION = 3
    REPLAY_PROGRESS_DECISION = 4
    SOURCE_APPLICABILITY_DECISION = 5
    DECISION_GUARD = 6
    KNOWLEDGE_FRAME = 7
    ONTIC_IDENTITY_RESTRICTION = 8
    OBSERVER_IDENTITY_RESTRICTION = 9
    EXACT_KNOWLEDGE_QUERY = 10
    IDENTITY_COPY_CARDINALITY = 11
    FOCUSED_INTERPRETATION = 12
    PLAY_CONNECTION = 13
    ORDERED_PLAY_PREREQUISITE = 14
    PROMPT_FINESSE_WITNESS = 15
    PROMPT_FINESSE_OBLIGATION = 16
    REPLAY_DERIVED_PROGRESS = 17
    ACTION_LICENSE = 18
    CONVENTION_SOURCE = 19
    EVIDENCE_AVAILABILITY = 20
    SOURCE_PROVENANCE = 21
    ACTION_OUTPUT_CONTRIBUTION = 22
    CARD_OUTPUT_CONTRIBUTION = 23
    CONNECTION_OUTPUT_CONTRIBUTION = 24
    OBLIGATION_OUTPUT_CONTRIBUTION = 25
    COUNTERFACTUAL_CLUE_IDENTITY_RESTRICTION = 26
    GOOD_TOUCH_CORRELATED_DUPLICATE_LICENSE = 27
    PHYSICAL_PREDICATE_SET = 28
    PREDICATE_FORMULA = 29
    GUARDED_CLUE_ACTION_LICENSE = 30
    PREDICATE_FORMULA_CONJUNCTION = 31
    GUARDED_CLUE_OUTPUT_CONTRIBUTION = 32
    CONDITIONAL_GEOMETRY_ACTION_LICENSE = 33


class PropagatorSite(IntEnum):
    """Every reviewed exact-solver propagator family."""

    DECISION_DOMAIN = 0
    GUARD = 1
    IDENTITY_RESTRICTION = 2
    EXACT_KNOWLEDGE_QUERY = 3
    COPY_CARDINALITY_GCC = 4
    FOCUSED_INTERPRETATION = 5
    ORDERED_PLAY_CONNECTION = 6
    WITNESS_OWNER = 7
    REPLAY_PROGRESS = 8
    ACTION_LICENSE = 9
    SOURCE_PROVENANCE = 10
    EVIDENCE_AVAILABILITY = 11
    OUTPUT_AGGREGATION = 12
    PHYSICAL_PREDICATE_SET = 13
    PREDICATE_FORMULA = 14


@dataclass(frozen=True)
class TopologyShape:
    """Static standard-Hanabi geometry used during generation.

    Attributes:
        num_players: Number of players in the selected topology.
        hand_size: HSM Hand Slots per player.
        action_count: Canonical Action IDs including NOOP.
        max_transitions: Reachable maximum accepted Canonical Transitions.
        max_boundaries: Reachable maximum Replay Boundaries.
    """

    num_players: int
    hand_size: int
    action_count: int
    max_transitions: int
    max_boundaries: int


@dataclass(frozen=True)
class StaticHistoryClass:
    """Request-derived static bounds for one canonical HSM executable.

    Attributes:
        target_bound: Greatest target Replay Boundary staged by this class.
        evidence_bound: Greatest evidence Replay Boundary staged by this class.
        specialized: Whether unreachable later history is statically omitted.
    """

    target_bound: int
    evidence_bound: int
    specialized: bool

    def __post_init__(self) -> None:
        if self.target_bound < 0:
            raise ValueError("target history bound must be non-negative")
        if self.evidence_bound < self.target_bound:
            raise ValueError("evidence history bound must include the target")


@dataclass(frozen=True)
class CompilerManifestEntry:
    """One compiler emission proof term.

    Attributes:
        site: Reviewed chronological emission site.
        table: Typed table emitted by the site.
        loop_domains: Fixed loop axes covering every emission opportunity.
        rows_per_iteration: Maximum rows emitted per loop iteration.
        child_reference_arity: Maximum referenced children per parent row.
    """

    site: CompilerEmissionSite
    table: ProgramTable
    loop_domains: tuple[LoopDomain, ...]
    rows_per_iteration: int = 1
    child_reference_arity: int = 0


@dataclass(frozen=True)
class PropagatorManifestEntry:
    """One solver storage proof term.

    Attributes:
        site: Reviewed exact-solver propagator site.
        tables: Program tables consumed by the propagator.
        queue_slots_per_row: Propagation queue slots required per covered row.
        mutable_cells_per_row: Reversibly trailed cells per covered row.
    """

    site: PropagatorSite
    tables: tuple[ProgramTable, ...]
    queue_slots_per_row: int
    mutable_cells_per_row: int


@dataclass(frozen=True)
class CompilerCapacityManifest:
    """Generated row capacities indexed by :class:`ProgramTable`.

    Attributes:
        table_rows: Per-table valid-row capacities.
    """

    table_rows: tuple[int, ...]


@dataclass(frozen=True)
class SolverCapacityManifest:
    """Generated correctness-bearing exact-solver storage capacities.

    Attributes:
        decision_domains: Mutable finite Decision domains.
        propagation_queue_slots: Propagator queue capacity.
        dfs_frames: Deterministic streamed-search frames.
        trail_checkpoints: Reversible trail checkpoints.
        trail_entries: Reversible mutable-cell entries.
        gcc_card_slots: Copy-feasibility card nodes.
        gcc_identity_slots: Copy-feasibility identity nodes.
        gcc_edge_slots: Copy-feasibility graph edges.
        verification_rows: Reusable exact-verification row arena.
        aggregation_rows: Reusable output aggregation rows.
    """

    decision_domains: int
    propagation_queue_slots: int
    dfs_frames: int
    trail_checkpoints: int
    trail_entries: int
    gcc_card_slots: int
    gcc_identity_slots: int
    gcc_edge_slots: int
    verification_rows: int
    aggregation_rows: int


@dataclass(frozen=True)
class DTypeBytes:
    """Element and byte counts for one numeric dtype.

    Attributes:
        dtype: Canonical dtype name.
        elements: Number of fixed-shape elements.
        bytes: Total bytes occupied by those elements.
    """

    dtype: str
    elements: int
    bytes: int


@dataclass(frozen=True)
class ByteAccounting:
    """Deterministic memory accounting grouped by dtype.

    Attributes:
        by_dtype: Per-dtype element and byte counts.
        total: Total bytes across all dtypes.
    """

    by_dtype: tuple[DTypeBytes, ...]
    total: int


@dataclass(frozen=True)
class CacheCapacities:
    """Performance-only cache capacities; zero always enables uncached work.

    Attributes:
        knowledge_queries: Exact-query cache rows.
        merges: Residual-merge cache rows.
        results: HSM Result cache rows.
        indexes: Hash/index cache rows.
    """

    knowledge_queries: int = 0
    merges: int = 0
    results: int = 0
    indexes: int = 0


@dataclass(frozen=True)
class CapacityProof:
    """One reviewed proof expression and its generated value."""

    structure: str
    expression: str
    value: int


@dataclass(frozen=True)
class DTypeRange:
    """Required representation range for a correctness dtype."""

    dtype: str
    minimum: int
    maximum: int


@dataclass(frozen=True)
class CorrectnessCapacities:
    """Proof-derived capacities for every correctness-bearing structure.

    ``diagnoses`` remains the complete worst-case proof bound.
    ``materialized_diagnoses`` and ``guard_clauses_per_diagnosis`` are the
    static executable publication capacities. Exceeding either is a typed
    correctness failure; successful results are never truncated.
    """

    formula_rows: int
    formula_edges: int
    provenance_edges: int
    dependency_edges: int
    slice_rows: int
    propagation_rows: int
    mutable_state_cells: int
    trail_entries: int
    query_rows: int
    continuation_frames: int
    work_arena_active: int
    work_arena_base_depth: int
    work_arena_depth: int
    work_arena_decision_domains: int
    work_arena_guard_status: int
    work_arena_consistent: int
    work_arena_cursor: int
    work_arena_trail_domain: int
    work_arena_peak_active: int
    work_arena_fork_count: int
    work_arena_backpressure_count: int
    solver_rows: int
    guard_rows: int
    symbolic_diagnosis_guards: int
    full_signatures: int
    diagnoses: int
    materialized_diagnoses: int
    guard_clauses_per_diagnosis: int
    consensus_rows: int
    diagnostic_payload_rows: int
    result_rows: int
    core_rows: int
    invariant_rows: int


REQUIRED_CORRECTNESS_STRUCTURES = (
    "formula_rows",
    "formula_edges",
    "provenance_edges",
    "dependency_edges",
    "slice_rows",
    "propagation_rows",
    "mutable_state_cells",
    "trail_entries",
    "query_rows",
    "continuation_frames",
    "work_arena_active",
    "work_arena_base_depth",
    "work_arena_depth",
    "work_arena_decision_domains",
    "work_arena_guard_status",
    "work_arena_consistent",
    "work_arena_cursor",
    "work_arena_trail_domain",
    "work_arena_peak_active",
    "work_arena_fork_count",
    "work_arena_backpressure_count",
    "solver_rows",
    "guard_rows",
    "symbolic_diagnosis_guards",
    "full_signatures",
    "diagnoses",
    "materialized_diagnoses",
    "guard_clauses_per_diagnosis",
    "consensus_rows",
    "diagnostic_payload_rows",
    "result_rows",
    "core_rows",
    "invariant_rows",
)


@dataclass(frozen=True)
class CapacityManifest:
    """Complete generated compiler, solver, and memory manifest.

    Attributes:
        topology: Standard-Hanabi geometry represented by the manifest.
        history: Request-derived target and evidence history bounds.
        output_mode: Static result materialization mode.
        compiler: Generated typed-table row capacities.
        solver: Generated correctness-bearing solver capacities.
        correctness: All remaining correctness-bearing fixed-shape capacities.
        proofs: Reviewed expressions from which capacities were generated.
        dtype_ranges: Required integer representations and ranges.
        program_bytes: Fixed program storage accounting.
        solver_bytes: Fixed solver storage accounting.
        correctness_bytes: Fixed non-program correctness storage accounting.
        caches: Optional performance-only cache capacities.
        cache_bytes: Optional cache storage accounting.
        fixed_device_feasible: Whether all correctness IDs fit generated int32
            indexing. False exposes a requirement decision and is never
            converted into a smaller inexact cap.
        manifest_id: Versioned digest of the canonical manifest serialization.
    """

    topology: TopologyShape
    history: StaticHistoryClass
    output_mode: OutputMode
    compiler: CompilerCapacityManifest
    solver: SolverCapacityManifest
    correctness: CorrectnessCapacities
    proofs: tuple[CapacityProof, ...]
    dtype_ranges: tuple[DTypeRange, ...]
    program_bytes: ByteAccounting
    solver_bytes: ByteAccounting
    correctness_bytes: ByteAccounting
    caches: CacheCapacities
    cache_bytes: ByteAccounting
    fixed_device_feasible: bool
    manifest_id: str


@struct.dataclass
class SolverStorage:
    """Fixed correctness-bearing storage whose shape is solver-generated.

    Attributes:
        decision_domains: Current finite-domain masks.
        propagation_queue: Queued propagator row IDs.
        propagation_queue_active: Queue-slot validity flags.
        dfs_decision_id: Decision selected at each DFS frame.
        dfs_next_value: Next decision value at each DFS frame.
        dfs_trail_checkpoint: Trail checkpoint owned by each DFS frame.
        trail_checkpoints: Reversible trail boundaries.
        trail_cell_id: Mutated cell IDs in the trail.
        trail_owner_decision: Decision responsible for each mutation.
        trail_previous_value: Previous mutable-cell values.
        gcc_card_nodes: Copy-feasibility card scratch.
        gcc_identity_nodes: Copy-feasibility identity scratch.
        gcc_edges: Copy-feasibility graph scratch.
        verification_rows: Reusable exact-verification arena.
        aggregation_rows: Reusable output aggregation arena.
    """

    decision_domains: jnp.ndarray
    propagation_queue: jnp.ndarray
    propagation_queue_active: jnp.ndarray
    dfs_decision_id: jnp.ndarray
    dfs_next_value: jnp.ndarray
    dfs_trail_checkpoint: jnp.ndarray
    trail_checkpoints: jnp.ndarray
    trail_cell_id: jnp.ndarray
    trail_owner_decision: jnp.ndarray
    trail_previous_value: jnp.ndarray
    gcc_card_nodes: jnp.ndarray
    gcc_identity_nodes: jnp.ndarray
    gcc_edges: jnp.ndarray
    verification_rows: jnp.ndarray
    aggregation_rows: jnp.ndarray


@struct.dataclass
class CorrectnessStorage:
    """Actually allocated non-program correctness and publication storage.

    The output leaf is the real full-diagnostic or selected-action contract
    type, and ``failure`` is the real typed-failure contract.  The remaining
    leaves are fixed-shape internal correctness arenas.  Byte accounting is
    measured from this pytree; no theoretical search-space cardinality is
    misreported as allocated memory.
    """

    formula_valid: jnp.ndarray
    formula_edges: jnp.ndarray
    provenance_edges: jnp.ndarray
    dependency_edges: jnp.ndarray
    slice_rows: jnp.ndarray
    propagation_rows: jnp.ndarray
    mutable_state_cells: jnp.ndarray
    trail_entries: jnp.ndarray
    query_rows: jnp.ndarray
    continuation_frames: jnp.ndarray
    work_arena_active: jnp.ndarray
    work_arena_base_depth: jnp.ndarray
    work_arena_depth: jnp.ndarray
    work_arena_decision_domains: jnp.ndarray
    work_arena_guard_status: jnp.ndarray
    work_arena_consistent: jnp.ndarray
    work_arena_cursor: jnp.ndarray
    work_arena_trail_domain: jnp.ndarray
    work_arena_peak_active: jnp.ndarray
    work_arena_fork_count: jnp.ndarray
    work_arena_backpressure_count: jnp.ndarray
    output: object
    failure: HSMEvaluationFailure
    success_valid: jnp.ndarray
    failure_valid: jnp.ndarray
    capacity_exceeded: jnp.ndarray


COMPILER_MANIFEST: tuple[CompilerManifestEntry, ...] = (
    CompilerManifestEntry(
        CompilerEmissionSite.LATENT_IDENTITY_DECISION,
        ProgramTable.DECISIONS,
        (LoopDomain.CARDS,),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.INTERPRETATION_BRANCH_DECISION,
        ProgramTable.DECISIONS,
        (LoopDomain.TRANSITIONS, LoopDomain.FOCUSED_MEANINGS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.CONNECTION_WITNESS_DECISION,
        ProgramTable.DECISIONS,
        (LoopDomain.TRANSITIONS, LoopDomain.HAND_SLOTS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.UNIQUE_OWNER_DECISION,
        ProgramTable.DECISIONS,
        (LoopDomain.TRANSITIONS,),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.REPLAY_PROGRESS_DECISION,
        ProgramTable.DECISIONS,
        (LoopDomain.TRANSITIONS, LoopDomain.HAND_SLOTS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.SOURCE_APPLICABILITY_DECISION,
        ProgramTable.DECISIONS,
        (LoopDomain.TRANSITIONS,),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.DECISION_GUARD,
        ProgramTable.GUARDS,
        (LoopDomain.TRANSITIONS, LoopDomain.HAND_SLOTS, LoopDomain.FOCUSED_MEANINGS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.KNOWLEDGE_FRAME,
        ProgramTable.KNOWLEDGE_FRAMES,
        (LoopDomain.BOUNDARIES, LoopDomain.PLAYERS, LoopDomain.KNOWLEDGE_FRAME_KINDS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.ONTIC_IDENTITY_RESTRICTION,
        ProgramTable.IDENTITY_RESTRICTIONS,
        (LoopDomain.BOUNDARIES, LoopDomain.CARDS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.OBSERVER_IDENTITY_RESTRICTION,
        ProgramTable.IDENTITY_RESTRICTIONS,
        (
            LoopDomain.BOUNDARIES,
            LoopDomain.PLAYERS,
            LoopDomain.KNOWLEDGE_FRAME_KINDS,
            LoopDomain.CARDS,
        ),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.COUNTERFACTUAL_CLUE_IDENTITY_RESTRICTION,
        ProgramTable.IDENTITY_RESTRICTIONS,
        (LoopDomain.CLUE_ROOT_ACTIONS, LoopDomain.HAND_SLOTS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.EXACT_KNOWLEDGE_QUERY,
        ProgramTable.KNOWLEDGE_QUERIES,
        (
            LoopDomain.BOUNDARIES,
            LoopDomain.PLAYERS,
            LoopDomain.KNOWLEDGE_FRAME_KINDS,
            LoopDomain.CARDS,
            LoopDomain.KNOWLEDGE_QUERY_KINDS,
        ),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.IDENTITY_COPY_CARDINALITY,
        ProgramTable.CARDINALITIES,
        (LoopDomain.BOUNDARIES, LoopDomain.IDENTITIES),
        child_reference_arity=MAX_CARDS,
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.FOCUSED_INTERPRETATION,
        ProgramTable.FOCUSED_INTERPRETATIONS,
        (LoopDomain.TRANSITIONS, LoopDomain.FOCUSED_MEANINGS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.PLAY_CONNECTION,
        ProgramTable.PLAY_CONNECTIONS,
        (LoopDomain.TRANSITIONS, LoopDomain.HAND_SLOTS),
        child_reference_arity=4,
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.ORDERED_PLAY_PREREQUISITE,
        ProgramTable.PLAY_PREREQUISITES,
        (LoopDomain.TRANSITIONS, LoopDomain.HAND_SLOTS, LoopDomain.PLAY_PREREQUISITES),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.PROMPT_FINESSE_WITNESS,
        ProgramTable.WITNESSES,
        (LoopDomain.TRANSITIONS, LoopDomain.HAND_SLOTS, LoopDomain.WITNESS_KINDS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.PROMPT_FINESSE_OBLIGATION,
        ProgramTable.OBLIGATIONS,
        (LoopDomain.TRANSITIONS, LoopDomain.HAND_SLOTS, LoopDomain.WITNESS_KINDS),
        child_reference_arity=MAX_HAND_SIZE,
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.REPLAY_DERIVED_PROGRESS,
        ProgramTable.PROGRESS,
        (LoopDomain.TRANSITIONS, LoopDomain.HAND_SLOTS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.ACTION_LICENSE,
        ProgramTable.ACTION_LICENSES,
        (
            LoopDomain.SEMANTIC_ROOT_ACTIONS,
            LoopDomain.CLASSIFIERS,
            LoopDomain.LICENSE_CONTRIBUTIONS,
        ),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.GOOD_TOUCH_CORRELATED_DUPLICATE_LICENSE,
        ProgramTable.ACTION_LICENSES,
        (
            LoopDomain.CLUE_ROOT_ACTIONS,
            LoopDomain.CORRELATED_DUPLICATE_PREDICATES,
        ),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.CONVENTION_SOURCE,
        ProgramTable.SOURCES,
        (LoopDomain.TRANSITIONS,),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.EVIDENCE_AVAILABILITY,
        ProgramTable.EVIDENCE_AVAILABILITY,
        (
            LoopDomain.TRANSITIONS,
            LoopDomain.BOUNDARIES,
            LoopDomain.PLAYERS,
            LoopDomain.KNOWLEDGE_FRAME_KINDS,
        ),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.SOURCE_PROVENANCE,
        ProgramTable.PROVENANCE,
        (LoopDomain.TRANSITIONS, LoopDomain.CARDS),
        child_reference_arity=4,
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.ACTION_OUTPUT_CONTRIBUTION,
        ProgramTable.OUTPUT_CONTRIBUTIONS,
        (LoopDomain.SEMANTIC_ROOT_ACTIONS, LoopDomain.CLASSIFIERS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.CARD_OUTPUT_CONTRIBUTION,
        ProgramTable.OUTPUT_CONTRIBUTIONS,
        (LoopDomain.CARDS, LoopDomain.CARD_NOTE_KINDS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.CONNECTION_OUTPUT_CONTRIBUTION,
        ProgramTable.OUTPUT_CONTRIBUTIONS,
        (LoopDomain.TRANSITIONS, LoopDomain.HAND_SLOTS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.OBLIGATION_OUTPUT_CONTRIBUTION,
        ProgramTable.OUTPUT_CONTRIBUTIONS,
        (LoopDomain.TRANSITIONS, LoopDomain.HAND_SLOTS, LoopDomain.WITNESS_KINDS),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.PHYSICAL_PREDICATE_SET,
        ProgramTable.PHYSICAL_PREDICATE_SETS,
        (
            LoopDomain.CLUE_ROOT_ACTIONS,
            LoopDomain.CLUE_IDENTITY_LANES,
            LoopDomain.PHYSICAL_SEMANTIC_VARIANTS,
        ),
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.PREDICATE_FORMULA,
        ProgramTable.PREDICATE_FORMULAS,
        (LoopDomain.RESULT_RELATION_ROWS,),
        rows_per_iteration=4,
        child_reference_arity=2,
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.PREDICATE_FORMULA_CONJUNCTION,
        ProgramTable.PREDICATE_FORMULAS,
        (
            LoopDomain.RESULT_RELATION_ROWS,
            LoopDomain.PREDICATE_CONJUNCTION_STAGES,
        ),
        child_reference_arity=2,
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.GUARDED_CLUE_ACTION_LICENSE,
        ProgramTable.ACTION_LICENSES,
        (
            LoopDomain.CLUE_ROOT_ACTIONS,
            LoopDomain.CLUE_IDENTITY_LANES,
            LoopDomain.PHYSICAL_SEMANTIC_VARIANTS,
        ),
        rows_per_iteration=3,
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.CONDITIONAL_GEOMETRY_ACTION_LICENSE,
        ProgramTable.ACTION_LICENSES,
        (
            LoopDomain.CLUE_ACTIONS,
            LoopDomain.HAND_SLOTS,
            LoopDomain.CLASSIFIERS,
        ),
        rows_per_iteration=2,
    ),
    CompilerManifestEntry(
        CompilerEmissionSite.GUARDED_CLUE_OUTPUT_CONTRIBUTION,
        ProgramTable.OUTPUT_CONTRIBUTIONS,
        (
            LoopDomain.CLUE_IDENTITY_LANES,
            LoopDomain.PHYSICAL_SEMANTIC_VARIANTS,
        ),
        rows_per_iteration=4,
    ),
)


_SELECTED_ACTION_INACTIVE_TABLES = frozenset(
    {
        ProgramTable.KNOWLEDGE_QUERIES,
        ProgramTable.FOCUSED_INTERPRETATIONS,
        ProgramTable.WITNESSES,
        ProgramTable.OBLIGATIONS,
        ProgramTable.PROGRESS,
        ProgramTable.EVIDENCE_AVAILABILITY,
        ProgramTable.PROVENANCE,
        ProgramTable.OUTPUT_CONTRIBUTIONS,
    }
)


def _selected_action_manifest_entry(
    entry: CompilerManifestEntry,
) -> CompilerManifestEntry:
    """Return the selected-output proof term for one compiler emission site."""

    if entry.table in _SELECTED_ACTION_INACTIVE_TABLES:
        return replace(entry, loop_domains=(LoopDomain.SELECTED_SENTINELS,))
    if entry.site is CompilerEmissionSite.DECISION_GUARD:
        return replace(entry, loop_domains=(LoopDomain.SELECTED_CLUE_BRANCHES,))
    if entry.site is CompilerEmissionSite.COUNTERFACTUAL_CLUE_IDENTITY_RESTRICTION:
        return replace(
            entry,
            loop_domains=(
                LoopDomain.SELECTED_CLUE_BRANCHES,
                LoopDomain.HAND_SLOTS,
            ),
        )
    if entry.site is CompilerEmissionSite.ACTION_LICENSE:
        return replace(
            entry,
            loop_domains=(
                LoopDomain.BOUNDARIES,
                LoopDomain.SELECTED_ACTIONS,
                LoopDomain.CLASSIFIERS,
                LoopDomain.LICENSE_CONTRIBUTIONS,
            ),
        )
    if entry.site is CompilerEmissionSite.GOOD_TOUCH_CORRELATED_DUPLICATE_LICENSE:
        return replace(
            entry,
            loop_domains=(
                LoopDomain.BOUNDARIES,
                LoopDomain.SELECTED_ACTIONS,
                LoopDomain.CORRELATED_DUPLICATE_PREDICATES,
            ),
        )
    if entry.site is CompilerEmissionSite.PHYSICAL_PREDICATE_SET:
        return replace(
            entry,
            loop_domains=(
                LoopDomain.SELECTED_CLUE_BRANCHES,
                LoopDomain.CLUE_IDENTITY_LANES,
                LoopDomain.PHYSICAL_SEMANTIC_VARIANTS,
            ),
        )
    if entry.site is CompilerEmissionSite.GUARDED_CLUE_ACTION_LICENSE:
        return replace(
            entry,
            loop_domains=(
                LoopDomain.SELECTED_CLUE_BRANCHES,
                LoopDomain.CLUE_IDENTITY_LANES,
                LoopDomain.PHYSICAL_SEMANTIC_VARIANTS,
            ),
        )
    if entry.site is CompilerEmissionSite.CONDITIONAL_GEOMETRY_ACTION_LICENSE:
        return replace(
            entry,
            loop_domains=(
                LoopDomain.SELECTED_ACTIONS,
                LoopDomain.HAND_SLOTS,
                LoopDomain.CLASSIFIERS,
            ),
        )
    return entry


SELECTED_ACTION_COMPILER_MANIFEST: tuple[CompilerManifestEntry, ...] = tuple(
    _selected_action_manifest_entry(entry) for entry in COMPILER_MANIFEST
)


PROPAGATOR_MANIFEST: tuple[PropagatorManifestEntry, ...] = (
    PropagatorManifestEntry(
        PropagatorSite.DECISION_DOMAIN, (ProgramTable.DECISIONS,), 1, 1
    ),
    PropagatorManifestEntry(PropagatorSite.GUARD, (ProgramTable.GUARDS,), 1, 1),
    PropagatorManifestEntry(
        PropagatorSite.IDENTITY_RESTRICTION, (ProgramTable.IDENTITY_RESTRICTIONS,), 1, 1
    ),
    PropagatorManifestEntry(
        PropagatorSite.EXACT_KNOWLEDGE_QUERY, (ProgramTable.KNOWLEDGE_QUERIES,), 2, 1
    ),
    PropagatorManifestEntry(
        PropagatorSite.COPY_CARDINALITY_GCC, (ProgramTable.CARDINALITIES,), 1, 1
    ),
    PropagatorManifestEntry(
        PropagatorSite.FOCUSED_INTERPRETATION,
        (ProgramTable.FOCUSED_INTERPRETATIONS,),
        1,
        1,
    ),
    PropagatorManifestEntry(
        PropagatorSite.ORDERED_PLAY_CONNECTION,
        (ProgramTable.PLAY_CONNECTIONS, ProgramTable.PLAY_PREREQUISITES),
        1,
        1,
    ),
    PropagatorManifestEntry(
        PropagatorSite.WITNESS_OWNER,
        (ProgramTable.WITNESSES, ProgramTable.OBLIGATIONS),
        1,
        1,
    ),
    PropagatorManifestEntry(
        PropagatorSite.REPLAY_PROGRESS, (ProgramTable.PROGRESS,), 1, 1
    ),
    PropagatorManifestEntry(
        PropagatorSite.ACTION_LICENSE, (ProgramTable.ACTION_LICENSES,), 1, 1
    ),
    PropagatorManifestEntry(
        PropagatorSite.SOURCE_PROVENANCE,
        (ProgramTable.SOURCES, ProgramTable.PROVENANCE),
        1,
        1,
    ),
    PropagatorManifestEntry(
        PropagatorSite.EVIDENCE_AVAILABILITY,
        (ProgramTable.EVIDENCE_AVAILABILITY, ProgramTable.KNOWLEDGE_FRAMES),
        1,
        0,
    ),
    PropagatorManifestEntry(
        PropagatorSite.OUTPUT_AGGREGATION, (ProgramTable.OUTPUT_CONTRIBUTIONS,), 1, 0
    ),
    PropagatorManifestEntry(
        PropagatorSite.PHYSICAL_PREDICATE_SET,
        (ProgramTable.PHYSICAL_PREDICATE_SETS,),
        1,
        0,
    ),
    PropagatorManifestEntry(
        PropagatorSite.PREDICATE_FORMULA,
        (ProgramTable.PREDICATE_FORMULAS,),
        1,
        0,
    ),
)


_DTYPE_SIZES = {"bool": 1, "uint8": 1, "int8": 1, "int16": 2, "uint32": 4, "int32": 4}


def _domain_sizes(topology: TopologyShape) -> dict[LoopDomain, int]:
    clue_action_count = (topology.num_players - 1) * 10
    return {
        LoopDomain.CARDS: MAX_CARDS,
        LoopDomain.TRANSITIONS: topology.max_transitions,
        LoopDomain.BOUNDARIES: topology.max_boundaries,
        LoopDomain.PLAYERS: topology.num_players,
        LoopDomain.HAND_SLOTS: topology.hand_size,
        LoopDomain.ACTIONS: topology.action_count,
        LoopDomain.IDENTITIES: NUM_IDENTITIES,
        LoopDomain.KNOWLEDGE_FRAME_KINDS: 4,
        LoopDomain.KNOWLEDGE_QUERY_KINDS: 2,
        LoopDomain.FOCUSED_MEANINGS: NUM_FOCUSED_MEANINGS,
        LoopDomain.WITNESS_KINDS: 2,
        LoopDomain.CLASSIFIERS: NUM_CLASSIFIERS,
        LoopDomain.EVIDENCE_FLAGS: NUM_EVIDENCE_FLAGS,
        LoopDomain.PLAY_PREREQUISITES: 4,
        LoopDomain.CARD_NOTE_KINDS: 12,
        LoopDomain.LICENSE_CONTRIBUTIONS: license_contribution_count(
            topology.hand_size
        ),
        LoopDomain.CORRELATED_DUPLICATE_PREDICATES: (
            correlated_duplicate_predicate_count(
                topology.num_players,
                topology.hand_size,
            )
        ),
        # Every prior root retains its one accepted action. Only the current
        # root exposes the complete authority action plane.
        LoopDomain.SEMANTIC_ROOT_ACTIONS: (
            topology.max_transitions + topology.action_count
        ),
        # Duplicate-pair and counterfactual-clue rows exist only for clues.
        LoopDomain.CLUE_ROOT_ACTIONS: (
            topology.max_transitions + clue_action_count
        ),
        # Every clue has five color/rank identity lanes.
        LoopDomain.CLUE_IDENTITY_LANES: 5,
        # One observer-relative variant per player plus the ontic variant.
        LoopDomain.PHYSICAL_SEMANTIC_VARIANTS: topology.num_players + 1,
        # Every guarded obligation shares its connection's physical package.
        # Conditional geometry adds guards only to connection rows, so unique
        # source-linked packages and conjunction chains are both bounded by one
        # connection carrier.
        LoopDomain.RESULT_RELATION_ROWS: MAX_CONNECTIONS,
        LoopDomain.PREDICATE_CONJUNCTION_STAGES: MAX_HAND_SIZE - 1,
        LoopDomain.CLUE_ACTIONS: 10 * (topology.num_players - 1),
        # Each historical root and the current root packs at most one retained
        # action into the selected-action license table.
        LoopDomain.SELECTED_ACTIONS: 1,
        # Base compilation retains every historical accepted clue plus every
        # authority-legal clue at the current root. Current candidates occupy
        # separate counterfactual rows; catalogue solving never joins them.
        LoopDomain.SELECTED_CLUE_BRANCHES: (
            topology.max_transitions + clue_action_count
        ),
        # Inactive selected-output tables retain one structurally indexable row.
        LoopDomain.SELECTED_SENTINELS: 1,
    }


_SOURCE_HISTORY_SITES = frozenset(
    {
        CompilerEmissionSite.SOURCE_APPLICABILITY_DECISION,
        CompilerEmissionSite.CONVENTION_SOURCE,
        CompilerEmissionSite.EVIDENCE_AVAILABILITY,
        CompilerEmissionSite.SOURCE_PROVENANCE,
        CompilerEmissionSite.PREDICATE_FORMULA,
    }
)


def _emission_domain_sizes(
    topology: TopologyShape,
    history: StaticHistoryClass,
    entry: CompilerManifestEntry,
) -> dict[LoopDomain, int]:
    """Return request-relevant loop bounds for one reviewed emission site."""

    sizes = _domain_sizes(topology)
    clue_actions = (topology.num_players - 1) * 10
    sizes[LoopDomain.SEMANTIC_ROOT_ACTIONS] = (
        history.target_bound + topology.action_count
    )
    sizes[LoopDomain.CLUE_ROOT_ACTIONS] = history.target_bound + clue_actions
    if entry.site in {
        CompilerEmissionSite.PREDICATE_FORMULA,
        CompilerEmissionSite.PREDICATE_FORMULA_CONJUNCTION,
    }:
        sizes[LoopDomain.RESULT_RELATION_ROWS] = (
            0 if history.target_bound == 0 else MAX_CONNECTIONS
        )
    if not history.specialized or LoopDomain.TRANSITIONS not in entry.loop_domains:
        return sizes
    current_root_units = (
        clue_actions + topology.hand_size * NUM_FOCUSED_MEANINGS - 1
    ) // (topology.hand_size * NUM_FOCUSED_MEANINGS)
    sizes[LoopDomain.TRANSITIONS] = (
        history.target_bound
        if entry.site in _SOURCE_HISTORY_SITES
        else history.target_bound + current_root_units
    )
    return sizes


def _compiler_capacities(
    topology: TopologyShape,
    history: StaticHistoryClass,
    compiler_entries: tuple[CompilerManifestEntry, ...] = COMPILER_MANIFEST,
) -> CompilerCapacityManifest:
    rows = [0] * len(ProgramTable)
    for entry in compiler_entries:
        sizes = _emission_domain_sizes(topology, history, entry)
        rows[entry.table] += entry.rows_per_iteration * prod(
            sizes[domain] for domain in entry.loop_domains
        )
    # A single invalid sentinel row keeps generic table reducers structurally
    # indexable at Boundary 0 without representing historical semantic work.
    rows = [
        max(
            row_count,
            1,
            max(
                entry.child_reference_arity
                for entry in compiler_entries
                if entry.table == table
            ),
        )
        for table, row_count in zip(ProgramTable, rows, strict=True)
    ]
    return CompilerCapacityManifest(table_rows=tuple(rows))


def _solver_capacities(compiler: CompilerCapacityManifest) -> SolverCapacityManifest:
    queue_slots = 0
    mutable_cells = 0
    for entry in PROPAGATOR_MANIFEST:
        covered_rows = sum(compiler.table_rows[table] for table in entry.tables)
        queue_slots += covered_rows * entry.queue_slots_per_row
        mutable_cells += covered_rows * entry.mutable_cells_per_row
    decisions = compiler.table_rows[ProgramTable.DECISIONS]
    return SolverCapacityManifest(
        decision_domains=decisions,
        propagation_queue_slots=queue_slots,
        dfs_frames=decisions + 1,
        trail_checkpoints=decisions + 1,
        trail_entries=mutable_cells,
        gcc_card_slots=MAX_CARDS,
        gcc_identity_slots=NUM_IDENTITIES,
        gcc_edge_slots=MAX_CARDS * NUM_IDENTITIES,
        verification_rows=sum(compiler.table_rows),
        aggregation_rows=compiler.table_rows[ProgramTable.OUTPUT_CONTRIBUTIONS],
    )


def _correctness_capacities(
    compiler: CompilerCapacityManifest,
    solver: SolverCapacityManifest,
    output_mode: OutputMode,
) -> CorrectnessCapacities:
    table_rows = compiler.table_rows
    formula_rows = table_rows[ProgramTable.PREDICATE_FORMULAS]
    formula_edges = 2 * formula_rows
    provenance_edges = table_rows[ProgramTable.PROVENANCE] * 4
    dependency_edges = (
        table_rows[ProgramTable.KNOWLEDGE_QUERIES] * 2
        + formula_edges
        + provenance_edges
    )
    slice_rows = sum(table_rows)
    query_rows = table_rows[ProgramTable.KNOWLEDGE_QUERIES] * 2
    continuation_frames = (
        solver.dfs_frames + query_rows + table_rows[ProgramTable.PLAY_CONNECTIONS]
    )
    source_assignments = 2 ** table_rows[ProgramTable.SOURCES]
    diagnostic = output_mode is OutputMode.FULL_DIAGNOSTIC
    diagnoses = source_assignments if diagnostic else 0
    materialized_diagnoses = MAX_DIAGNOSES if diagnostic else 0
    guard_clauses_per_diagnosis = MAX_DIAGNOSIS_GUARD_CLAUSES if diagnostic else 0
    # ``diagnoses`` is the mathematical worst case.  Device storage is the
    # separately reviewed all-or-nothing publication bound from ADR-0013.
    # Never report the mathematical search space as though an array of that
    # size were allocated.
    full_signatures = materialized_diagnoses
    symbolic_diagnosis_guards = (
        materialized_diagnoses * guard_clauses_per_diagnosis * MAX_CARDS
    )
    consensus_rows = table_rows[ProgramTable.OUTPUT_CONTRIBUTIONS] if diagnostic else 0
    diagnostic_payload_rows = (
        materialized_diagnoses
        * (
            table_rows[ProgramTable.OUTPUT_CONTRIBUTIONS]
            + table_rows[ProgramTable.PLAY_CONNECTIONS]
            + table_rows[ProgramTable.OBLIGATIONS]
        )
        if diagnostic
        else 0
    )
    result_rows = (
        table_rows[ProgramTable.ACTION_LICENSES]
        + table_rows[ProgramTable.OUTPUT_CONTRIBUTIONS]
    )
    core_rows = slice_rows + formula_edges + provenance_edges
    invariant_rows = len(CompilerEmissionSite) + len(PropagatorSite) + len(ProgramTable)
    return CorrectnessCapacities(
        formula_rows=formula_rows,
        formula_edges=formula_edges,
        provenance_edges=provenance_edges,
        dependency_edges=dependency_edges,
        slice_rows=slice_rows,
        propagation_rows=solver.propagation_queue_slots,
        mutable_state_cells=solver.trail_entries,
        trail_entries=solver.trail_entries,
        query_rows=query_rows,
        continuation_frames=continuation_frames,
        work_arena_active=MAX_ACTIVE_WORK_WINDOW,
        work_arena_base_depth=MAX_ACTIVE_WORK_WINDOW,
        work_arena_depth=MAX_ACTIVE_WORK_WINDOW,
        work_arena_decision_domains=(MAX_ACTIVE_WORK_WINDOW * solver.decision_domains),
        work_arena_guard_status=(
            MAX_ACTIVE_WORK_WINDOW * table_rows[ProgramTable.GUARDS]
        ),
        work_arena_consistent=MAX_ACTIVE_WORK_WINDOW,
        work_arena_cursor=MAX_ACTIVE_WORK_WINDOW * solver.decision_domains,
        work_arena_trail_domain=(MAX_ACTIVE_WORK_WINDOW * solver.decision_domains),
        work_arena_peak_active=1,
        work_arena_fork_count=1,
        work_arena_backpressure_count=1,
        solver_rows=sum(
            (
                solver.decision_domains,
                solver.propagation_queue_slots,
                solver.dfs_frames,
                solver.trail_checkpoints,
                solver.trail_entries,
                solver.gcc_card_slots,
                solver.gcc_identity_slots,
                solver.gcc_edge_slots,
                solver.verification_rows,
                solver.aggregation_rows,
            )
        ),
        guard_rows=table_rows[ProgramTable.GUARDS],
        symbolic_diagnosis_guards=symbolic_diagnosis_guards,
        full_signatures=full_signatures,
        diagnoses=diagnoses,
        materialized_diagnoses=materialized_diagnoses,
        guard_clauses_per_diagnosis=guard_clauses_per_diagnosis,
        consensus_rows=consensus_rows,
        diagnostic_payload_rows=diagnostic_payload_rows,
        result_rows=result_rows,
        core_rows=core_rows,
        invariant_rows=invariant_rows,
    )


def _capacity_proofs(
    topology: TopologyShape,
    history: StaticHistoryClass,
    compiler: CompilerCapacityManifest,
    solver: SolverCapacityManifest,
    correctness: CorrectnessCapacities,
    compiler_entries: tuple[CompilerManifestEntry, ...] = COMPILER_MANIFEST,
) -> tuple[CapacityProof, ...]:
    proofs = [
        CapacityProof(
            "reachable_transitions",
            "card_actions + token_restoring_rank_five_plays + final_round_actions",
            topology.max_transitions,
        ),
        CapacityProof(
            "reachable_boundaries",
            "reachable_transitions + boundary_zero",
            topology.max_boundaries,
        ),
    ]
    for entry in compiler_entries:
        sizes = _emission_domain_sizes(topology, history, entry)
        factors = " * ".join(domain.name.lower() for domain in entry.loop_domains)
        proofs.append(
            CapacityProof(
                f"compiler.{entry.site.name.lower()}",
                f"{entry.rows_per_iteration} * {factors}",
                entry.rows_per_iteration
                * prod(sizes[domain] for domain in entry.loop_domains),
            )
        )
    proofs.extend(
        (
            CapacityProof(
                "formula.edges",
                "sum(compiler_rows_at_site * reviewed_child_reference_arity)",
                correctness.formula_edges,
            ),
            CapacityProof(
                "dependency.edges",
                "two_sided_queries + formula_edges + provenance_edges",
                correctness.dependency_edges,
            ),
            CapacityProof(
                "propagation.queue",
                "sum(propagated_rows * simultaneous_slots_per_row)",
                solver.propagation_queue_slots,
            ),
            CapacityProof(
                "continuation.frames",
                "dfs_frames + two_sided_queries + play_connections",
                correctness.continuation_frames,
            ),
            CapacityProof(
                "work_arena.active",
                "reviewed_static_active_work_window_ceiling",
                correctness.work_arena_active,
            ),
            CapacityProof(
                "work_arena.base_depth",
                "reviewed_static_active_work_window_ceiling",
                correctness.work_arena_base_depth,
            ),
            CapacityProof(
                "work_arena.depth",
                "reviewed_static_active_work_window_ceiling",
                correctness.work_arena_depth,
            ),
            CapacityProof(
                "work_arena.decision_domains",
                "reviewed_static_active_work_window_ceiling * decision_domains",
                correctness.work_arena_decision_domains,
            ),
            CapacityProof(
                "work_arena.guard_status",
                "reviewed_static_active_work_window_ceiling * guard_rows",
                correctness.work_arena_guard_status,
            ),
            CapacityProof(
                "work_arena.consistent",
                "reviewed_static_active_work_window_ceiling",
                correctness.work_arena_consistent,
            ),
            CapacityProof(
                "work_arena.cursor",
                "reviewed_static_active_work_window_ceiling * decision_domains",
                correctness.work_arena_cursor,
            ),
            CapacityProof(
                "work_arena.trail_domain",
                "reviewed_static_active_work_window_ceiling * decision_domains",
                correctness.work_arena_trail_domain,
            ),
            CapacityProof(
                "work_arena.peak_active",
                "one_saturating_scheduler_measurement",
                correctness.work_arena_peak_active,
            ),
            CapacityProof(
                "work_arena.fork_count",
                "one_saturating_scheduler_measurement",
                correctness.work_arena_fork_count,
            ),
            CapacityProof(
                "work_arena.backpressure_count",
                "one_saturating_scheduler_measurement",
                correctness.work_arena_backpressure_count,
            ),
            CapacityProof(
                "diagnoses",
                "binary_convention_source_applicability_assignments",
                correctness.diagnoses,
            ),
            CapacityProof(
                "core.rows",
                "program_rows + formula_edges + provenance_edges",
                correctness.core_rows,
            ),
            CapacityProof(
                "invariant.rows",
                "compiler_sites + propagator_sites + program_tables",
                correctness.invariant_rows,
            ),
        )
    )
    return tuple(proofs)


_REQUIRED_DTYPE_RANGES = (
    DTypeRange("bool", 0, 1),
    DTypeRange("uint8", 0, 255),
    DTypeRange("int8", -128, 127),
    DTypeRange("int16", -32_768, 32_767),
    DTypeRange("uint32", 0, 4_294_967_295),
    DTypeRange("int32", -2_147_483_648, 2_147_483_647),
)


def _account(elements: dict[str, int]) -> ByteAccounting:
    by_dtype = tuple(
        DTypeBytes(dtype=dtype, elements=count, bytes=count * _DTYPE_SIZES[dtype])
        for dtype, count in sorted(elements.items())
        if count
    )
    return ByteAccounting(by_dtype=by_dtype, total=sum(item.bytes for item in by_dtype))


def _program_bytes(manifest: CapacityManifest) -> ByteAccounting:
    """Measure the allocated compiled-program pytree.

    The import is intentionally local: ``program`` depends on the manifest
    schema, while byte generation happens only after this module is fully
    imported and a provisional manifest exists.
    """

    from .program import empty_constraint_program

    return account_pytree_bytes(empty_constraint_program(manifest))


def _solver_bytes(solver: SolverCapacityManifest) -> ByteAccounting:
    return _account(
        {
            "bool": solver.propagation_queue_slots + solver.gcc_edge_slots,
            "uint32": solver.decision_domains + solver.trail_entries,
            "int32": (
                solver.propagation_queue_slots
                + solver.dfs_frames * 3
                + solver.trail_checkpoints
                + solver.trail_entries * 2
                + solver.gcc_card_slots
                + solver.gcc_identity_slots
                + solver.verification_rows
                + solver.aggregation_rows
            ),
        }
    )


def _cache_bytes(caches: CacheCapacities) -> ByteAccounting:
    # Each optional row has a validity bit, two integer key words, and one value.
    rows = caches.knowledge_queries + caches.merges + caches.results + caches.indexes
    return _account({"bool": rows, "int32": rows * 2, "uint32": rows})


def _accounting_request(topology: TopologyShape) -> HSMEvaluationRequest:
    """Construct one canonical request solely for fixed-shape allocation."""

    return HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(topology.action_count, dtype=jnp.int8),
        noop_action_id=jnp.asarray(topology.action_count - 1, dtype=jnp.int8),
        legal_action_mask=(
            jnp.arange(MAX_ACTIONS, dtype=jnp.int16) < topology.action_count
        ),
        semantic_profile=SemanticProfile(
            mcvp_enabled=jnp.asarray(False, dtype=jnp.bool_)
        ),
    )


def _accounting_full_payload(
    topology: TopologyShape,
) -> HSMFullDiagnosticPayload:
    """Allocate the actual bounded full-diagnostic public payload."""

    request = _accounting_request(topology)
    result = empty_hsm_result(
        generation_id=jnp.asarray(1, dtype=jnp.uint32),
        request=request,
    )

    def add_diagnosis_axis(tree):
        return jax.tree_util.tree_map(
            lambda value: jnp.broadcast_to(
                value,
                (MAX_DIAGNOSES,) + value.shape,
            ),
            tree,
        )

    diagnoses = HSMDiagnoses(
        count=jnp.asarray(0, dtype=jnp.int32),
        valid=jnp.zeros((MAX_DIAGNOSES,), dtype=jnp.bool_),
        convention_applications=ConventionApplications(
            count=jnp.zeros((MAX_DIAGNOSES,), dtype=jnp.int16),
            valid=jnp.zeros(
                (MAX_DIAGNOSES, MAX_DIAGNOSTIC_OUTPUTS),
                dtype=jnp.bool_,
            ),
            applicable=jnp.zeros(
                (MAX_DIAGNOSES, MAX_DIAGNOSTIC_OUTPUTS),
                dtype=jnp.bool_,
            ),
            source_transition_index=jnp.full(
                (MAX_DIAGNOSES, MAX_DIAGNOSTIC_OUTPUTS),
                -1,
                dtype=jnp.int16,
            ),
            historical_actor=jnp.full(
                (MAX_DIAGNOSES, MAX_DIAGNOSTIC_OUTPUTS),
                -1,
                dtype=jnp.int8,
            ),
            outer_observer=jnp.full(
                (MAX_DIAGNOSES, MAX_DIAGNOSTIC_OUTPUTS),
                -1,
                dtype=jnp.int8,
            ),
            rule_id=jnp.full(
                (MAX_DIAGNOSES, MAX_DIAGNOSTIC_OUTPUTS),
                -1,
                dtype=jnp.int16,
            ),
            meaning_id=jnp.full(
                (MAX_DIAGNOSES, MAX_DIAGNOSTIC_OUTPUTS),
                -1,
                dtype=jnp.int16,
            ),
            subject_kind=jnp.zeros(
                (MAX_DIAGNOSES, MAX_DIAGNOSTIC_OUTPUTS),
                dtype=jnp.uint8,
            ),
            subject_id=jnp.full(
                (MAX_DIAGNOSES, MAX_DIAGNOSTIC_OUTPUTS),
                -1,
                dtype=jnp.int16,
            ),
            provenance_id=jnp.full(
                (MAX_DIAGNOSES, MAX_DIAGNOSTIC_OUTPUTS),
                -1,
                dtype=jnp.int32,
            ),
        ),
        physical_guard=HSMPhysicalGuard(
            count=jnp.zeros((MAX_DIAGNOSES,), dtype=jnp.int32),
            valid=jnp.zeros(
                (MAX_DIAGNOSES, MAX_DIAGNOSIS_GUARD_CLAUSES),
                dtype=jnp.bool_,
            ),
            application_valid=jnp.zeros(
                (
                    MAX_DIAGNOSES,
                    MAX_DIAGNOSIS_GUARD_CLAUSES,
                    MAX_DIAGNOSTIC_OUTPUTS,
                ),
                dtype=jnp.bool_,
            ),
            application_applicable=jnp.zeros(
                (
                    MAX_DIAGNOSES,
                    MAX_DIAGNOSIS_GUARD_CLAUSES,
                    MAX_DIAGNOSTIC_OUTPUTS,
                ),
                dtype=jnp.bool_,
            ),
            card_valid=jnp.zeros(
                (
                    MAX_DIAGNOSES,
                    MAX_DIAGNOSIS_GUARD_CLAUSES,
                    MAX_CARDS,
                ),
                dtype=jnp.bool_,
            ),
            identity_domain_mask=jnp.zeros(
                (
                    MAX_DIAGNOSES,
                    MAX_DIAGNOSIS_GUARD_CLAUSES,
                    MAX_CARDS,
                ),
                dtype=jnp.uint32,
            ),
            physical_feasibility_proven=jnp.zeros(
                (MAX_DIAGNOSES, MAX_DIAGNOSIS_GUARD_CLAUSES),
                dtype=jnp.bool_,
            ),
            evidence_boundary=jnp.full(
                (MAX_DIAGNOSES, MAX_DIAGNOSIS_GUARD_CLAUSES),
                -1,
                dtype=jnp.int16,
            ),
            semantic_profile_id=jnp.zeros(
                (MAX_DIAGNOSES, MAX_DIAGNOSIS_GUARD_CLAUSES),
                dtype=jnp.uint32,
            ),
        ),
        card_notes=add_diagnosis_axis(result.card_notes),
        play_connections=add_diagnosis_axis(result.play_connections),
        obligations=add_diagnosis_axis(result.obligations),
        action_classification=add_diagnosis_axis(result.action_classification),
    )
    return HSMFullDiagnosticPayload(
        result=result,
        diagnoses=diagnoses,
        consensus=HSMConsensusProjection(
            card_notes=result.card_notes,
            play_connections=result.play_connections,
            obligations=result.obligations,
            action_classification=result.action_classification,
        ),
    )


def _accounting_selected_projection(
    topology: TopologyShape,
) -> HSMSelectedActionProjection:
    """Allocate the actual selected-action public projection."""

    request = _accounting_request(topology)
    result = empty_hsm_result(
        generation_id=jnp.asarray(1, dtype=jnp.uint32),
        request=request,
    )
    return HSMSelectedActionProjection(
        generation_id=result.generation_id,
        target_boundary=result.target_boundary,
        evidence_boundary=result.evidence_boundary,
        perspective_player=result.perspective_player,
        semantic_program_id=result.semantic_program_id,
        semantic_profile_id=result.semantic_profile_id,
        selected_action_id=jnp.asarray(0, dtype=jnp.int8),
        mistaken_actions=result.mistaken_actions,
        final_follow=jnp.asarray(False, dtype=jnp.bool_),
        final_violation=jnp.asarray(False, dtype=jnp.bool_),
        rule_follow_mask=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_),
        rule_violation_mask=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_),
    )


def _accounting_failure(topology: TopologyShape) -> HSMEvaluationFailure:
    """Allocate the actual shared typed-failure public payload."""

    request = _accounting_request(topology)
    int16_padding = jnp.full(
        (MAX_UNSATISFIABLE_CORE_ROWS,),
        -1,
        dtype=jnp.int16,
    )
    invariant_padding = jnp.full(
        (MAX_INVARIANT_FAILURES,),
        -1,
        dtype=jnp.int16,
    )
    return HSMEvaluationFailure(
        category=jnp.asarray(0, dtype=jnp.uint8),
        phase=jnp.asarray(0, dtype=jnp.uint8),
        generation_id=jnp.asarray(1, dtype=jnp.uint32),
        target_boundary=request.target_boundary,
        evidence_boundary=request.evidence_boundary,
        perspective_player=request.perspective_player,
        topology_id=jnp.asarray(topology.num_players, dtype=jnp.uint8),
        capacity_manifest_id=jnp.zeros((32,), dtype=jnp.uint8),
        semantic_program_id=canonical_semantic_program_digest(),
        semantic_profile_id=request.semantic_profile.profile_id,
        legal_action_mask=request.legal_action_mask,
        unsatisfiable_core=HSMUnsatisfiableCore(
            count=jnp.asarray(0, dtype=jnp.int16),
            valid=jnp.zeros(
                (MAX_UNSATISFIABLE_CORE_ROWS,),
                dtype=jnp.bool_,
            ),
            coordinate_kind=jnp.zeros(
                (MAX_UNSATISFIABLE_CORE_ROWS,),
                dtype=jnp.uint8,
            ),
            transition_index=int16_padding,
            rule_index=int16_padding,
            subject_index=int16_padding,
            evidence_boundary=int16_padding,
            provenance_id=jnp.full(
                (MAX_UNSATISFIABLE_CORE_ROWS,),
                -1,
                dtype=jnp.int32,
            ),
            subset_minimal=jnp.asarray(False, dtype=jnp.bool_),
        ),
        invariant_failure=HSMInvariantFailure(
            primary_defect=jnp.asarray(0, dtype=jnp.uint8),
            count=jnp.asarray(0, dtype=jnp.int16),
            valid=jnp.zeros((MAX_INVARIANT_FAILURES,), dtype=jnp.bool_),
            defect=jnp.zeros((MAX_INVARIANT_FAILURES,), dtype=jnp.uint8),
            transition_index=invariant_padding,
            rule_index=invariant_padding,
            subject_index=invariant_padding,
            evidence_boundary=invariant_padding,
            provenance_id=jnp.full(
                (MAX_INVARIANT_FAILURES,),
                -1,
                dtype=jnp.int32,
            ),
        ),
    )


def allocate_correctness_storage(
    topology: TopologyShape,
    output_mode: OutputMode,
    correctness: CorrectnessCapacities,
) -> CorrectnessStorage:
    """Allocate the exact pytree measured as non-program correctness storage."""

    output = (
        _accounting_full_payload(topology)
        if output_mode is OutputMode.FULL_DIAGNOSTIC
        else _accounting_selected_projection(topology)
    )
    return CorrectnessStorage(
        formula_valid=jnp.zeros((correctness.formula_rows,), dtype=jnp.bool_),
        formula_edges=jnp.zeros((correctness.formula_edges,), dtype=jnp.int32),
        provenance_edges=jnp.zeros(
            (correctness.provenance_edges,),
            dtype=jnp.int32,
        ),
        dependency_edges=jnp.zeros(
            (correctness.dependency_edges,),
            dtype=jnp.int32,
        ),
        slice_rows=jnp.zeros((correctness.slice_rows,), dtype=jnp.int32),
        propagation_rows=jnp.zeros(
            (correctness.propagation_rows,),
            dtype=jnp.bool_,
        ),
        mutable_state_cells=jnp.zeros(
            (correctness.mutable_state_cells,),
            dtype=jnp.uint32,
        ),
        trail_entries=jnp.zeros(
            (correctness.trail_entries,),
            dtype=jnp.int32,
        ),
        query_rows=jnp.zeros((correctness.query_rows,), dtype=jnp.int32),
        continuation_frames=jnp.zeros(
            (correctness.continuation_frames,),
            dtype=jnp.int32,
        ),
        work_arena_active=jnp.zeros(
            (correctness.work_arena_active,),
            dtype=jnp.bool_,
        ),
        work_arena_base_depth=jnp.zeros(
            (correctness.work_arena_base_depth,),
            dtype=jnp.int32,
        ),
        work_arena_depth=jnp.zeros(
            (correctness.work_arena_depth,),
            dtype=jnp.int32,
        ),
        work_arena_decision_domains=jnp.zeros(
            (
                MAX_ACTIVE_WORK_WINDOW,
                correctness.work_arena_decision_domains // MAX_ACTIVE_WORK_WINDOW,
            ),
            dtype=jnp.uint32,
        ),
        work_arena_guard_status=jnp.zeros(
            (
                MAX_ACTIVE_WORK_WINDOW,
                correctness.work_arena_guard_status // MAX_ACTIVE_WORK_WINDOW,
            ),
            dtype=jnp.int8,
        ),
        work_arena_consistent=jnp.zeros(
            (correctness.work_arena_consistent,),
            dtype=jnp.bool_,
        ),
        work_arena_cursor=jnp.zeros(
            (
                MAX_ACTIVE_WORK_WINDOW,
                correctness.work_arena_cursor // MAX_ACTIVE_WORK_WINDOW,
            ),
            dtype=jnp.int8,
        ),
        work_arena_trail_domain=jnp.zeros(
            (
                MAX_ACTIVE_WORK_WINDOW,
                correctness.work_arena_trail_domain // MAX_ACTIVE_WORK_WINDOW,
            ),
            dtype=jnp.uint32,
        ),
        work_arena_peak_active=jnp.asarray(0, dtype=jnp.int32),
        work_arena_fork_count=jnp.asarray(0, dtype=jnp.int32),
        work_arena_backpressure_count=jnp.asarray(0, dtype=jnp.int32),
        output=output,
        failure=_accounting_failure(topology),
        success_valid=jnp.asarray(False, dtype=jnp.bool_),
        failure_valid=jnp.asarray(False, dtype=jnp.bool_),
        capacity_exceeded=jnp.asarray(False, dtype=jnp.bool_),
    )


def _correctness_bytes(
    topology: TopologyShape,
    output_mode: OutputMode,
    correctness: CorrectnessCapacities,
) -> ByteAccounting:
    """Measure actual fixed-shape correctness and public outcome pytrees."""

    return account_pytree_bytes(
        allocate_correctness_storage(topology, output_mode, correctness)
    )


def standard_topology_shape(num_players: int) -> TopologyShape:
    """Return generated geometry for one standard Hanabi player count."""

    if num_players < 2 or num_players > 5:
        raise ValueError("standard Hanabi supports two to five players")
    hand_size = 5 if num_players <= 3 else 4
    action_count = 2 * hand_size + 10 * (num_players - 1) + 1
    max_transitions = {2: 89, 3: 80, 4: 79, 5: 72}[num_players]
    return TopologyShape(
        num_players,
        hand_size,
        action_count,
        max_transitions,
        max_transitions + 1,
    )


def _manifest_digest_payload(manifest: CapacityManifest) -> dict[str, object]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "topology": {
            "num_players": manifest.topology.num_players,
            "hand_size": manifest.topology.hand_size,
            "action_count": manifest.topology.action_count,
            "max_transitions": manifest.topology.max_transitions,
            "max_boundaries": manifest.topology.max_boundaries,
        },
        "history": {
            "target_bound": manifest.history.target_bound,
            "evidence_bound": manifest.history.evidence_bound,
            "specialized": manifest.history.specialized,
        },
        "output_mode": manifest.output_mode.value,
        "compiler_rows": {
            table.name: manifest.compiler.table_rows[table] for table in ProgramTable
        },
        "solver": manifest.solver.__dict__,
        "correctness": manifest.correctness.__dict__,
        "proofs": [
            {
                "structure": proof.structure,
                "expression": proof.expression,
                "value": proof.value,
            }
            for proof in manifest.proofs
        ],
        "dtype_ranges": [
            {
                "dtype": dtype.dtype,
                "minimum": dtype.minimum,
                "maximum": dtype.maximum,
            }
            for dtype in manifest.dtype_ranges
        ],
        "program_bytes": _bytes_artifact(manifest.program_bytes),
        "solver_bytes": _bytes_artifact(manifest.solver_bytes),
        "correctness_bytes": _bytes_artifact(manifest.correctness_bytes),
        "caches": manifest.caches.__dict__,
        "cache_bytes": _bytes_artifact(manifest.cache_bytes),
        "fixed_device_feasible": manifest.fixed_device_feasible,
    }


def _with_manifest_identity(manifest: CapacityManifest) -> CapacityManifest:
    canonical = json.dumps(
        _manifest_digest_payload(manifest),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return replace(
        manifest,
        manifest_id=(
            f"hsm-capacity-v{MANIFEST_SCHEMA_VERSION}:"
            f"{MANIFEST_DIGEST_ALGORITHM}:{digest}"
        ),
    )


def _generate_manifest(
    topology: TopologyShape,
    *,
    history: StaticHistoryClass,
    output_mode: OutputMode,
    caches: CacheCapacities,
    compiler_entries: tuple[CompilerManifestEntry, ...] | None = None,
) -> CapacityManifest:
    if compiler_entries is None:
        compiler_entries = (
            SELECTED_ACTION_COMPILER_MANIFEST
            if output_mode is OutputMode.SELECTED_ACTION
            else COMPILER_MANIFEST
        )
    compiler = _compiler_capacities(topology, history, compiler_entries)
    solver = _solver_capacities(compiler)
    correctness = _correctness_capacities(compiler, solver, output_mode)
    manifest = CapacityManifest(
        topology=topology,
        history=history,
        output_mode=output_mode,
        compiler=compiler,
        solver=solver,
        correctness=correctness,
        proofs=_capacity_proofs(
            topology,
            history,
            compiler,
            solver,
            correctness,
            compiler_entries,
        ),
        dtype_ranges=_REQUIRED_DTYPE_RANGES,
        program_bytes=_account({}),
        solver_bytes=_solver_bytes(solver),
        correctness_bytes=_correctness_bytes(
            topology,
            output_mode,
            correctness,
        ),
        caches=caches,
        cache_bytes=_cache_bytes(caches),
        fixed_device_feasible=(max(correctness.__dict__.values()) <= 2_147_483_647),
        manifest_id="",
    )
    manifest = replace(manifest, program_bytes=_program_bytes(manifest))
    validate_manifest_registry(compiler_entries, PROPAGATOR_MANIFEST, manifest)
    return _with_manifest_identity(manifest)


def generate_capacity_manifest(
    num_players: int,
    *,
    output_mode: OutputMode = OutputMode.FULL_DIAGNOSTIC,
    caches: CacheCapacities = CacheCapacities(),
    target_boundary: int | None = None,
    evidence_boundary: int | None = None,
) -> CapacityManifest:
    """Generate the exact reviewed structural manifest for one topology.

    Args:
        num_players: Supported standard-Hanabi player count.
        output_mode: Static result materialization mode.
        caches: Optional performance-only cache capacities.
        target_boundary: Optional concrete target Replay Boundary used for
            automatic short-history specialization.
        evidence_boundary: Optional concrete evidence Replay Boundary used for
            automatic short-history specialization.

    Returns:
        Generated compiler, solver, cache, and byte capacities.

    Raises:
        ValueError: If the topology, output mode, cache capacity, or supplied
            target/evidence coordinate pair is unsupported or invalid.
    """

    if any(
        value < 0
        for value in (
            caches.knowledge_queries,
            caches.merges,
            caches.results,
            caches.indexes,
        )
    ):
        raise ValueError("cache capacities must be non-negative")
    if not isinstance(output_mode, OutputMode):
        raise ValueError("output_mode must be a generated OutputMode")
    if (target_boundary is None) != (evidence_boundary is None):
        raise ValueError("target and evidence boundaries must be supplied together")
    topology = standard_topology_shape(num_players)
    if target_boundary is None:
        history = StaticHistoryClass(
            target_bound=topology.max_transitions,
            evidence_bound=topology.max_transitions,
            specialized=False,
        )
    else:
        assert evidence_boundary is not None
        if target_boundary < 0 or evidence_boundary < target_boundary:
            raise ValueError("history coordinates are invalid")
        if evidence_boundary > topology.max_transitions:
            raise ValueError("evidence boundary exceeds the topology")
        specialized = (
            output_mode is OutputMode.FULL_DIAGNOSTIC
            and evidence_boundary <= MAX_SPECIALIZED_HISTORY_BOUNDARY
        )
        history = StaticHistoryClass(
            target_bound=(
                target_boundary if specialized else topology.max_transitions
            ),
            evidence_bound=(
                evidence_boundary if specialized else topology.max_transitions
            ),
            specialized=specialized,
        )
        if specialized:
            topology = replace(
                topology,
                max_transitions=history.evidence_bound,
                max_boundaries=history.evidence_bound + 1,
            )
    return _generate_manifest(
        topology,
        history=history,
        output_mode=output_mode,
        caches=caches,
    )


@lru_cache(maxsize=None)
def generate_fixed_selected_action_manifest(
    num_players: int,
) -> CapacityManifest:
    """Return one fixed-history, selected-output manifest for a topology."""

    return generate_capacity_manifest(
        num_players,
        output_mode=OutputMode.SELECTED_ACTION,
    )


@lru_cache(maxsize=None)
def generate_fixed_profile_catalogue_manifest(
    num_players: int,
) -> CapacityManifest:
    """Return selected output storage with complete action-program capacity."""

    topology = standard_topology_shape(num_players)
    history = StaticHistoryClass(
        target_bound=topology.max_transitions,
        evidence_bound=topology.max_transitions,
        specialized=False,
    )
    return _generate_manifest(
        topology,
        history=history,
        output_mode=OutputMode.SELECTED_ACTION,
        caches=CacheCapacities(),
        compiler_entries=COMPILER_MANIFEST,
    )


def generate_shared_capacity_manifest() -> CapacityManifest:
    """Generate the elementwise maximum layout shared across topologies.

    Returns:
        A manifest whose correctness-bearing shapes cover every topology.
    """

    manifests = tuple(
        generate_capacity_manifest(
            players,
            output_mode=OutputMode.SELECTED_ACTION,
        )
        for players in range(2, 6)
    )
    compiler = CompilerCapacityManifest(
        table_rows=tuple(
            max(manifest.compiler.table_rows[index] for manifest in manifests)
            for index in range(len(ProgramTable))
        )
    )
    topology = TopologyShape(
        MAX_CARDS // 10,
        MAX_HAND_SIZE,
        MAX_ACTIONS,
        max(manifest.topology.max_transitions for manifest in manifests),
        max(manifest.topology.max_boundaries for manifest in manifests),
    )
    solver = _solver_capacities(compiler)
    correctness = _correctness_capacities(
        compiler,
        solver,
        OutputMode.SELECTED_ACTION,
    )
    history = StaticHistoryClass(
        target_bound=topology.max_transitions,
        evidence_bound=topology.max_transitions,
        specialized=False,
    )
    manifest = CapacityManifest(
        topology=topology,
        history=history,
        output_mode=OutputMode.SELECTED_ACTION,
        compiler=compiler,
        solver=solver,
        correctness=correctness,
        proofs=_capacity_proofs(
            topology,
            history,
            compiler,
            solver,
            correctness,
            SELECTED_ACTION_COMPILER_MANIFEST,
        ),
        dtype_ranges=_REQUIRED_DTYPE_RANGES,
        program_bytes=_account({}),
        solver_bytes=_solver_bytes(solver),
        correctness_bytes=_correctness_bytes(
            topology,
            OutputMode.SELECTED_ACTION,
            correctness,
        ),
        caches=CacheCapacities(),
        cache_bytes=_cache_bytes(CacheCapacities()),
        fixed_device_feasible=(max(correctness.__dict__.values()) <= 2_147_483_647),
        manifest_id="",
    )
    manifest = replace(manifest, program_bytes=_program_bytes(manifest))
    return _with_manifest_identity(manifest)


def generate_unreachable_history_superset_capacity_manifest() -> CapacityManifest:
    """Generate the explicitly named legacy 108/109 history superset.

    This shape is for structurally valid synthetic histories that cannot be
    reached under standard Hanabi termination rules. Runtime evaluation uses
    :func:`generate_capacity_manifest`.

    Returns:
        A shared-topology manifest with 108 transition and 109 boundary slots.
    """

    topology = TopologyShape(
        MAX_CARDS // 10,
        MAX_HAND_SIZE,
        MAX_ACTIONS,
        UNREACHABLE_HISTORY_SUPERSET_TRANSITIONS,
        UNREACHABLE_HISTORY_SUPERSET_BOUNDARIES,
    )
    return _generate_manifest(
        topology,
        history=StaticHistoryClass(
            target_bound=topology.max_transitions,
            evidence_bound=topology.max_transitions,
            specialized=False,
        ),
        output_mode=OutputMode.FULL_DIAGNOSTIC,
        caches=CacheCapacities(),
    )


def build_static_executable_key(
    manifest: CapacityManifest,
    *,
    semantic_program_id: str = CANONICAL_SEMANTIC_PROGRAM_ID,
    workload: WorkloadShape,
    scheduler: SchedulerShape,
    instrumentation_mode: InstrumentationMode,
) -> StaticExecutableKey:
    """Build the complete static executable identity.

    Args:
        manifest: Capacity and output-mode identity for the executable.
        semantic_program_id: Canonical semantic program identity.
        workload: Static batch workload dimensions.
        scheduler: Performance-only exact-work scheduler dimensions.
        instrumentation_mode: Static instrumentation selection.

    Returns:
        A hashable key covering every compilation-sensitive dimension.

    Raises:
        ValueError: If a supplied identity or mode is invalid.
    """

    if semantic_program_id != CANONICAL_SEMANTIC_PROGRAM_ID:
        raise ValueError(
            "semantic_program_id must be the canonical SHA-256 program identity"
        )
    if not isinstance(instrumentation_mode, InstrumentationMode):
        raise ValueError("instrumentation_mode must be generated")
    return StaticExecutableKey(
        topology_id=f"standard-hanabi-{manifest.topology.num_players}p",
        semantic_program_id=semantic_program_id,
        output_mode=manifest.output_mode,
        workload=workload,
        scheduler=scheduler,
        instrumentation_mode=instrumentation_mode,
        capacity_manifest_id=manifest.manifest_id,
    )


def allocate_solver_storage(manifest: CapacityManifest) -> SolverStorage:
    """Allocate canonical exact-solver storage from its generated manifest.

    Args:
        manifest: Generated capacities that determine every storage shape.

    Returns:
        Canonically zero-initialized fixed-shape solver storage.
    """

    solver = manifest.solver
    return SolverStorage(
        decision_domains=jnp.zeros((solver.decision_domains,), dtype=jnp.uint32),
        propagation_queue=jnp.zeros((solver.propagation_queue_slots,), dtype=jnp.int32),
        propagation_queue_active=jnp.zeros(
            (solver.propagation_queue_slots,), dtype=jnp.bool_
        ),
        dfs_decision_id=jnp.zeros((solver.dfs_frames,), dtype=jnp.int32),
        dfs_next_value=jnp.zeros((solver.dfs_frames,), dtype=jnp.int32),
        dfs_trail_checkpoint=jnp.zeros((solver.dfs_frames,), dtype=jnp.int32),
        trail_checkpoints=jnp.zeros((solver.trail_checkpoints,), dtype=jnp.int32),
        trail_cell_id=jnp.zeros((solver.trail_entries,), dtype=jnp.int32),
        trail_owner_decision=jnp.zeros((solver.trail_entries,), dtype=jnp.int32),
        trail_previous_value=jnp.zeros((solver.trail_entries,), dtype=jnp.uint32),
        gcc_card_nodes=jnp.zeros((solver.gcc_card_slots,), dtype=jnp.int32),
        gcc_identity_nodes=jnp.zeros((solver.gcc_identity_slots,), dtype=jnp.int32),
        gcc_edges=jnp.zeros((solver.gcc_edge_slots,), dtype=jnp.bool_),
        verification_rows=jnp.zeros((solver.verification_rows,), dtype=jnp.int32),
        aggregation_rows=jnp.zeros((solver.aggregation_rows,), dtype=jnp.int32),
    )


def account_pytree_bytes(pytree: object) -> ByteAccounting:
    """Measure exact leaf elements and bytes in a fixed-shape numeric pytree.

    Args:
        pytree: Numeric pytree whose leaves have dtype and size attributes.

    Returns:
        Element and byte totals grouped by dtype.
    """

    elements: dict[str, int] = {}
    for leaf in jax.tree_util.tree_leaves(pytree):
        dtype = str(leaf.dtype)
        elements[dtype] = elements.get(dtype, 0) + int(leaf.size)
    return _account(elements)


def validate_manifest_registry(
    compiler_entries: tuple[CompilerManifestEntry, ...],
    propagator_entries: tuple[PropagatorManifestEntry, ...],
    manifest: CapacityManifest,
) -> None:
    """Statically validate reviewed-site coverage and representable ranges.

    Args:
        compiler_entries: Reviewed chronological compiler emission entries.
        propagator_entries: Reviewed solver propagator entries.
        manifest: Generated capacities against which ranges are checked.

    Raises:
        ValueError: If site coverage, multiplicity, or an integer range is invalid.
    """

    compiler_counts = Counter(entry.site for entry in compiler_entries)
    if set(compiler_counts) != set(CompilerEmissionSite) or any(
        count != 1 for count in compiler_counts.values()
    ):
        raise ValueError(
            "every emission site requires exactly one compiler manifest entry"
        )
    propagator_counts = Counter(entry.site for entry in propagator_entries)
    if set(propagator_counts) != set(PropagatorSite) or any(
        count != 1 for count in propagator_counts.values()
    ):
        raise ValueError(
            "every solver site requires exactly one propagator manifest entry"
        )

    table_emissions = Counter(entry.table for entry in compiler_entries)
    if set(table_emissions) != set(ProgramTable):
        raise ValueError("every typed program table requires an emission entry")
    propagated_tables = {
        table for entry in propagator_entries for table in entry.tables
    }
    if propagated_tables != set(ProgramTable):
        raise ValueError("every typed program table requires a propagator entry")

    for entry in compiler_entries:
        capacity = manifest.compiler.table_rows[entry.table]
        if entry.rows_per_iteration <= 0 or not entry.loop_domains:
            raise ValueError("compiler emission multiplicities must be positive")
        if entry.child_reference_arity < 0 or entry.child_reference_arity > capacity:
            raise ValueError(
                "compiler reference multiplicity cannot fit its declared range"
            )
    if any(rows <= 0 or rows > 2_147_483_647 for rows in manifest.compiler.table_rows):
        raise ValueError("generated table range cannot fit its int32 references")


def _bytes_artifact(accounting: ByteAccounting) -> dict[str, object]:
    return {
        "total": accounting.total,
        "by_dtype": {item.dtype: item.bytes for item in accounting.by_dtype},
        "elements_by_dtype": {
            item.dtype: item.elements for item in accounting.by_dtype
        },
    }


def capacity_manifest_artifact() -> dict[str, object]:
    """Return the reproducible, human-reviewable generated artifact payload.

    Returns:
        JSON-compatible compiler, solver, and byte manifests for each topology.
    """

    topologies: dict[str, object] = {}
    for players in range(2, 6):
        topologies[str(players)] = {
            mode.value: {
                **_manifest_digest_payload(
                    generate_capacity_manifest(players, output_mode=mode)
                ),
                "manifest_id": generate_capacity_manifest(
                    players,
                    output_mode=mode,
                ).manifest_id,
            }
            for mode in OutputMode
        }
    superset = generate_unreachable_history_superset_capacity_manifest()
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "digest_algorithm": MANIFEST_DIGEST_ALGORITHM,
        "compiler_emission_sites": [
            {
                "site": entry.site.name,
                "table": entry.table.name,
                "loop_domains": [domain.name for domain in entry.loop_domains],
                "rows_per_iteration": entry.rows_per_iteration,
                "child_reference_arity": entry.child_reference_arity,
            }
            for entry in COMPILER_MANIFEST
        ],
        "solver_propagator_sites": [
            {
                "site": entry.site.name,
                "tables": [table.name for table in entry.tables],
                "queue_slots_per_row": entry.queue_slots_per_row,
                "mutable_cells_per_row": entry.mutable_cells_per_row,
            }
            for entry in PROPAGATOR_MANIFEST
        ],
        "topologies": topologies,
        "unreachable_history_superset": {
            **_manifest_digest_payload(superset),
            "manifest_id": superset.manifest_id,
        },
    }


def render_capacity_manifest_artifact() -> str:
    """Render generated manifests deterministically as checked-in JSON.

    Returns:
        Compact JSON with a trailing newline.
    """

    return (
        json.dumps(
            capacity_manifest_artifact(),
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )


def capacity_manifest_coverage_report() -> dict[str, object]:
    """Return generated proof-registry coverage for human review."""

    compiler_sites = [entry.site.name for entry in COMPILER_MANIFEST]
    propagator_sites = [entry.site.name for entry in PROPAGATOR_MANIFEST]
    correctness_structures = list(CorrectnessCapacities.__dataclass_fields__)
    complete = (
        set(compiler_sites) == {site.name for site in CompilerEmissionSite}
        and set(propagator_sites) == {site.name for site in PropagatorSite}
        and tuple(correctness_structures) == REQUIRED_CORRECTNESS_STRUCTURES
    )
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "complete": complete,
        "compiler_emission_sites": compiler_sites,
        "solver_propagator_sites": propagator_sites,
        "correctness_structures": correctness_structures,
    }


def render_capacity_manifest_coverage_report() -> str:
    """Render the generated coverage report as canonical checked-in JSON."""

    return (
        json.dumps(
            capacity_manifest_coverage_report(),
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )
