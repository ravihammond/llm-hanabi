"""Private fixed shapes for the two retained H-Group projections.

The literal rows are generated offline from the reviewed emission-domain
proofs in ``manifests.py``.  Runtime code consumes only these compact numeric
shapes; proof expressions, byte reports, registry validation, and manifest
digests remain offline diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from .manifests import (
    CacheCapacities,
    CompilerCapacityManifest,
    CorrectnessCapacities,
    ProgramTable,
    SolverCapacityManifest,
    StaticHistoryClass,
    TopologyShape,
)


class RetainedProjection(str, Enum):
    """The two compile-time-specialized retained result families."""

    SELECTED = "selected"
    PROFILER = "profiler"


@dataclass(frozen=True)
class RuntimeShape:
    """Correctness-bearing shapes needed by retained execution only."""

    topology: TopologyShape
    history: StaticHistoryClass
    compiler: CompilerCapacityManifest
    solver: SolverCapacityManifest
    correctness: CorrectnessCapacities
    caches: CacheCapacities


_TOPOLOGIES = {
    2: (5, 21, 89),
    3: (5, 31, 80),
    4: (4, 39, 79),
    5: (4, 49, 72),
}

# Generated row constants are ordered by ProgramTable. They contain no proof
# prose or diagnostic payload and are checked against the offline generator.
_COMPILER_ROWS = {
    (2, RetainedProjection.SELECTED): (
        1474, 99, 720, 40995, 1, 2250, 1, 445, 1780, 1, 5, 1, 14715, 89, 1, 4,
        8, 1485, 400,
    ),
    (2, RetainedProjection.PROFILER): (
        1474, 1780, 720, 40995, 72000, 2250, 356, 445, 1780, 890, 890, 445,
        17235, 89, 64080, 4450, 2985, 1485, 400,
    ),
    (3, RetainedProjection.SELECTED): (
        1330, 100, 972, 53150, 1, 2025, 1, 400, 1600, 1, 5, 1, 21318, 80, 1, 4,
        8, 2000, 400,
    ),
    (3, RetainedProjection.PROFILER): (
        1330, 1600, 972, 53150, 97200, 2025, 320, 400, 1600, 800, 800, 400,
        27293, 80, 77760, 4000, 2879, 2000, 400,
    ),
    (4, RetainedProjection.SELECTED): (
        1156, 109, 1280, 68436, 1, 2000, 1, 316, 1264, 1, 5, 1, 18967, 79, 1,
        4, 8, 2725, 400,
    ),
    (4, RetainedProjection.PROFILER): (
        1156, 1264, 1280, 68436, 128000, 2000, 316, 316, 1264, 632, 632, 316,
        25427, 79, 101120, 3950, 2710, 2725, 400,
    ),
    (5, RetainedProjection.SELECTED): (
        1058, 112, 1460, 77098, 1, 1825, 1, 288, 1152, 1, 5, 1, 19934, 72, 1,
        4, 8, 3360, 400,
    ),
    (5, RetainedProjection.PROFILER): (
        1058, 1152, 1460, 77098, 146000, 1825, 288, 288, 1152, 576, 576, 288,
        28454, 72, 105120, 3600, 2673, 3360, 400,
    ),
}

_SOLVER_ROWS = {
    (2, RetainedProjection.SELECTED): (
        1474, 64475, 1475, 1475, 61860, 50, 25, 1250, 64474, 8,
    ),
    (2, RetainedProjection.PROFILER): (
        1474, 286749, 1475, 1475, 145079, 50, 25, 1250, 214749, 2985,
    ),
    (3, RetainedProjection.SELECTED): (
        1330, 83398, 1331, 1331, 80016, 50, 25, 1250, 83397, 8,
    ),
    (3, RetainedProjection.PROFILER): (
        1330, 372209, 1331, 1331, 190998, 50, 25, 1250, 275009, 2879,
    ),
    (4, RetainedProjection.SELECTED): (
        1156, 96755, 1157, 1157, 92340, 50, 25, 1250, 96754, 8,
    ),
    (4, RetainedProjection.PROFILER): (
        1156, 470023, 1157, 1157, 233788, 50, 25, 1250, 342023, 2710,
    ),
    (5, RetainedProjection.SELECTED): (
        1058, 106782, 1059, 1059, 101552, 50, 25, 1250, 106781, 8,
    ),
    (5, RetainedProjection.PROFILER): (
        1058, 521440, 1059, 1059, 262427, 50, 25, 1250, 375440, 2673,
    ),
}


def standard_topology_shape(num_players: int) -> TopologyShape:
    """Derive standard Hanabi geometry without consulting a manifest."""

    try:
        hand_size, action_count, max_transitions = _TOPOLOGIES[num_players]
    except KeyError as error:
        raise ValueError("standard Hanabi supports two to five players") from error
    return TopologyShape(
        num_players=num_players,
        hand_size=hand_size,
        action_count=action_count,
        max_transitions=max_transitions,
        max_boundaries=max_transitions + 1,
    )


def _correctness(
    compiler: CompilerCapacityManifest,
    solver: SolverCapacityManifest,
) -> CorrectnessCapacities:
    """Derive retained storage from fixed program and solver row maxima."""

    rows = compiler.table_rows
    formula_rows = rows[ProgramTable.PREDICATE_FORMULAS]
    formula_edges = 2 * formula_rows
    provenance_edges = 4 * rows[ProgramTable.PROVENANCE]
    query_rows = 2 * rows[ProgramTable.KNOWLEDGE_QUERIES]
    slice_rows = sum(rows)
    work_width = 32
    return CorrectnessCapacities(
        formula_rows=formula_rows,
        formula_edges=formula_edges,
        provenance_edges=provenance_edges,
        dependency_edges=query_rows + formula_edges + provenance_edges,
        slice_rows=slice_rows,
        propagation_rows=solver.propagation_queue_slots,
        mutable_state_cells=solver.trail_entries,
        trail_entries=solver.trail_entries,
        query_rows=query_rows,
        continuation_frames=(
            solver.dfs_frames + query_rows + rows[ProgramTable.PLAY_CONNECTIONS]
        ),
        work_arena_active=work_width,
        work_arena_base_depth=work_width,
        work_arena_depth=work_width,
        work_arena_decision_domains=work_width * solver.decision_domains,
        work_arena_guard_status=work_width * rows[ProgramTable.GUARDS],
        work_arena_consistent=work_width,
        work_arena_cursor=work_width * solver.decision_domains,
        work_arena_trail_domain=work_width * solver.decision_domains,
        work_arena_peak_active=1,
        work_arena_fork_count=1,
        work_arena_backpressure_count=1,
        solver_rows=sum(_solver_rows_by_field(solver)),
        guard_rows=rows[ProgramTable.GUARDS],
        symbolic_diagnosis_guards=0,
        full_signatures=0,
        diagnoses=0,
        materialized_diagnoses=0,
        guard_clauses_per_diagnosis=0,
        consensus_rows=0,
        diagnostic_payload_rows=0,
        result_rows=(
            rows[ProgramTable.ACTION_LICENSES]
            + rows[ProgramTable.OUTPUT_CONTRIBUTIONS]
        ),
        core_rows=slice_rows + formula_edges + provenance_edges,
        invariant_rows=68,
    )


def _solver_rows_by_field(solver: SolverCapacityManifest) -> tuple[int, ...]:
    """Return solver row values in their generated schema order."""

    return tuple(getattr(solver, field) for field in solver.__dataclass_fields__)


@lru_cache(maxsize=8)
def retained_runtime_shape(
    num_players: int,
    projection: RetainedProjection,
) -> RuntimeShape:
    """Return the private generated shape for one retained specialization."""

    if not isinstance(projection, RetainedProjection):
        raise ValueError("projection must be a retained compile-time family")
    topology = standard_topology_shape(num_players)
    key = (num_players, projection)
    compiler = CompilerCapacityManifest(table_rows=_COMPILER_ROWS[key])
    solver = SolverCapacityManifest(*_SOLVER_ROWS[key])
    history = StaticHistoryClass(
        target_bound=topology.max_transitions,
        evidence_bound=topology.max_transitions,
        specialized=False,
    )
    return RuntimeShape(
        topology=topology,
        history=history,
        compiler=compiler,
        solver=solver,
        correctness=_correctness(compiler, solver),
        caches=CacheCapacities(),
    )
