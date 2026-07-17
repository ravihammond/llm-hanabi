"""Generated compiler and solver capacity proofs for the production HSM.

The entries in this module are the reviewed structural inputs to capacity
generation.  Capacities are sums of fixed loop-domain products; they are not
independently selected runtime limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from math import prod
from collections import Counter
import json

import jax
import jax.numpy as jnp
from flax import struct

from .contract import (
    MAX_ACTIONS,
    MAX_BOUNDARIES,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
    NUM_EVIDENCE_FLAGS,
    NUM_FOCUSED_MEANINGS,
    NUM_IDENTITIES,
)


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


class CompilerEmissionSite(IntEnum):
    """Every reviewed chronological-compiler row-emission opportunity."""

    LATENT_IDENTITY_DECISION = 0
    INTERPRETATION_BRANCH_DECISION = 1
    CONNECTION_WITNESS_DECISION = 2
    UNIQUE_OWNER_DECISION = 3
    REPLAY_PROGRESS_DECISION = 4
    SOURCE_TRUST_DECISION = 5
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
    SOURCE_TRUST_PROVENANCE = 10
    EVIDENCE_AVAILABILITY = 11
    OUTPUT_AGGREGATION = 12


@dataclass(frozen=True)
class TopologyShape:
    """Static standard-Hanabi geometry used during generation.

    Attributes:
        num_players: Number of players in the selected topology.
        hand_size: HSM Hand Slots per player.
        action_count: Canonical Action IDs including NOOP.
    """

    num_players: int
    hand_size: int
    action_count: int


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
class CapacityManifest:
    """Complete generated compiler, solver, and memory manifest.

    Attributes:
        topology: Standard-Hanabi geometry represented by the manifest.
        compiler: Generated typed-table row capacities.
        solver: Generated correctness-bearing solver capacities.
        program_bytes: Fixed program storage accounting.
        solver_bytes: Fixed solver storage accounting.
        caches: Optional performance-only cache capacities.
        cache_bytes: Optional cache storage accounting.
    """

    topology: TopologyShape
    compiler: CompilerCapacityManifest
    solver: SolverCapacityManifest
    program_bytes: ByteAccounting
    solver_bytes: ByteAccounting
    caches: CacheCapacities
    cache_bytes: ByteAccounting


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
        CompilerEmissionSite.SOURCE_TRUST_DECISION,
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
        (LoopDomain.ACTIONS, LoopDomain.HAND_SLOTS),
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
        (LoopDomain.ACTIONS, LoopDomain.CLASSIFIERS),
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
        (LoopDomain.ACTIONS, LoopDomain.CLASSIFIERS),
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
        PropagatorSite.SOURCE_TRUST_PROVENANCE,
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
)


_DTYPE_SIZES = {"bool": 1, "uint8": 1, "int8": 1, "int16": 2, "uint32": 4, "int32": 4}

# Per-row fixed-shape leaves. Multipliers account for bounded child arrays.
_PROGRAM_ROW_LAYOUT: dict[ProgramTable, tuple[tuple[str, int], ...]] = {
    ProgramTable.DECISIONS: (("bool", 1), ("uint8", 2), ("uint32", 1), ("int32", 1)),
    ProgramTable.GUARDS: (("bool", 1), ("int32", 2), ("uint32", 1)),
    ProgramTable.KNOWLEDGE_FRAMES: (
        ("bool", 1),
        ("uint8", 1),
        ("int16", 1),
        ("int8", 1),
        ("int32", 1),
    ),
    ProgramTable.IDENTITY_RESTRICTIONS: (
        ("bool", 1),
        ("int32", 5),
        ("uint32", 1),
    ),
    ProgramTable.KNOWLEDGE_QUERIES: (
        ("bool", 1),
        ("uint8", 1),
        ("int32", 5),
        ("uint32", 1),
    ),
    ProgramTable.CARDINALITIES: (
        ("bool", 1),
        ("int32", 4 + MAX_CARDS),
        ("uint8", 2),
        ("uint32", 1),
    ),
    ProgramTable.FOCUSED_INTERPRETATIONS: (
        ("bool", 1),
        ("int32", 7),
        ("uint8", 1),
    ),
    ProgramTable.PLAY_CONNECTIONS: (
        ("bool", 1),
        ("int32", 7),
        ("uint32", 1),
    ),
    ProgramTable.PLAY_PREREQUISITES: (
        ("bool", 1),
        ("int32", 7),
        ("uint8", 1),
        ("uint32", 1),
    ),
    ProgramTable.WITNESSES: (
        ("bool", 1),
        ("int32", 7),
        ("uint8", 1),
        ("uint32", 1),
    ),
    ProgramTable.OBLIGATIONS: (("bool", 1), ("int32", 8), ("uint8", 1)),
    ProgramTable.PROGRESS: (("bool", 1), ("int32", 5), ("uint8", 1)),
    ProgramTable.ACTION_LICENSES: (
        ("bool", 2),
        ("int32", 5),
        ("uint8", 1),
    ),
    ProgramTable.SOURCES: (("bool", 2), ("int16", 2), ("int32", 2)),
    ProgramTable.EVIDENCE_AVAILABILITY: (("bool", 2), ("int32", 4)),
    ProgramTable.PROVENANCE: (("bool", 1), ("int32", 6 + 4), ("int16", 1)),
    ProgramTable.OUTPUT_CONTRIBUTIONS: (
        ("bool", 2),
        ("uint8", 1),
        ("int32", 6),
        ("uint32", 1),
    ),
}


def _domain_sizes(topology: TopologyShape) -> dict[LoopDomain, int]:
    return {
        LoopDomain.CARDS: MAX_CARDS,
        LoopDomain.TRANSITIONS: MAX_TRANSITIONS,
        LoopDomain.BOUNDARIES: MAX_BOUNDARIES,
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
    }


def _compiler_capacities(topology: TopologyShape) -> CompilerCapacityManifest:
    sizes = _domain_sizes(topology)
    rows = [0] * len(ProgramTable)
    for entry in COMPILER_MANIFEST:
        rows[entry.table] += entry.rows_per_iteration * prod(
            sizes[domain] for domain in entry.loop_domains
        )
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


def _account(elements: dict[str, int]) -> ByteAccounting:
    by_dtype = tuple(
        DTypeBytes(dtype=dtype, elements=count, bytes=count * _DTYPE_SIZES[dtype])
        for dtype, count in sorted(elements.items())
        if count
    )
    return ByteAccounting(by_dtype=by_dtype, total=sum(item.bytes for item in by_dtype))


def _program_bytes(compiler: CompilerCapacityManifest) -> ByteAccounting:
    elements: dict[str, int] = {"int32": len(ProgramTable)}
    for table in ProgramTable:
        rows = compiler.table_rows[table]
        for dtype, multiplier in _PROGRAM_ROW_LAYOUT[table]:
            elements[dtype] = elements.get(dtype, 0) + rows * multiplier
    return _account(elements)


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


def _topology(num_players: int) -> TopologyShape:
    if num_players < 2 or num_players > 5:
        raise ValueError("standard Hanabi supports two to five players")
    hand_size = 5 if num_players <= 3 else 4
    action_count = 2 * hand_size + 10 * (num_players - 1) + 1
    return TopologyShape(num_players, hand_size, action_count)


def generate_capacity_manifest(
    num_players: int,
    *,
    caches: CacheCapacities = CacheCapacities(),
) -> CapacityManifest:
    """Generate the exact reviewed structural manifest for one topology.

    Args:
        num_players: Supported standard-Hanabi player count.
        caches: Optional performance-only cache capacities.

    Returns:
        Generated compiler, solver, cache, and byte capacities.

    Raises:
        ValueError: If the topology or a cache capacity is unsupported.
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
    topology = _topology(num_players)
    compiler = _compiler_capacities(topology)
    solver = _solver_capacities(compiler)
    manifest = CapacityManifest(
        topology=topology,
        compiler=compiler,
        solver=solver,
        program_bytes=_program_bytes(compiler),
        solver_bytes=_solver_bytes(solver),
        caches=caches,
        cache_bytes=_cache_bytes(caches),
    )
    validate_manifest_registry(COMPILER_MANIFEST, PROPAGATOR_MANIFEST, manifest)
    return manifest


def generate_shared_capacity_manifest() -> CapacityManifest:
    """Generate the elementwise maximum layout shared across topologies.

    Returns:
        A manifest whose correctness-bearing shapes cover every topology.
    """

    manifests = tuple(generate_capacity_manifest(players) for players in range(2, 6))
    compiler = CompilerCapacityManifest(
        table_rows=tuple(
            max(manifest.compiler.table_rows[index] for manifest in manifests)
            for index in range(len(ProgramTable))
        )
    )
    solver = _solver_capacities(compiler)
    return CapacityManifest(
        topology=TopologyShape(MAX_CARDS // 10, MAX_HAND_SIZE, MAX_ACTIONS),
        compiler=compiler,
        solver=solver,
        program_bytes=_program_bytes(compiler),
        solver_bytes=_solver_bytes(solver),
        caches=CacheCapacities(),
        cache_bytes=_cache_bytes(CacheCapacities()),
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
        manifest = generate_capacity_manifest(players)
        topologies[str(players)] = {
            "hand_size": manifest.topology.hand_size,
            "action_count": manifest.topology.action_count,
            "compiler_rows": {
                table.name: manifest.compiler.table_rows[table]
                for table in ProgramTable
            },
            "solver": {
                "decision_domains": manifest.solver.decision_domains,
                "propagation_queue_slots": manifest.solver.propagation_queue_slots,
                "dfs_frames": manifest.solver.dfs_frames,
                "trail_checkpoints": manifest.solver.trail_checkpoints,
                "trail_entries": manifest.solver.trail_entries,
                "gcc_card_slots": manifest.solver.gcc_card_slots,
                "gcc_identity_slots": manifest.solver.gcc_identity_slots,
                "gcc_edge_slots": manifest.solver.gcc_edge_slots,
                "verification_rows": manifest.solver.verification_rows,
                "aggregation_rows": manifest.solver.aggregation_rows,
            },
            "program_bytes": _bytes_artifact(manifest.program_bytes),
            "solver_bytes": _bytes_artifact(manifest.solver_bytes),
        }
    return {
        "schema_version": 1,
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
    }


def render_capacity_manifest_artifact() -> str:
    """Render generated manifests deterministically as checked-in JSON.

    Returns:
        Compact JSON with a trailing newline.
    """

    return json.dumps(capacity_manifest_artifact(), separators=(",", ":")) + "\n"
