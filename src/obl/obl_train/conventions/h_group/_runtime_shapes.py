"""Private fixed shapes for the two retained H-Group projections.

The literal rows are copied from the reviewed emission-domain proofs. Runtime
code consumes only these compact numeric shapes; proof expressions and report
registries are not part of the executable path.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from functools import lru_cache

from .contract import NUM_CLASSIFIERS

# This is a reviewed static XLA-shape ceiling, not a runtime tuning knob. It
# keeps every compiled lane array inside the proof-derived executable capacity.
MAX_ACTIVE_WORK_WINDOW = 32


class RetainedProjection(str, Enum):
    """The two compile-time-specialized retained result families."""

    SELECTED = "selected"
    PROFILER = "profiler"


class ProgramTable(IntEnum):
    """Typed Guarded Temporal Constraint Program table ordering."""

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


@dataclass(frozen=True)
class TopologyShape:
    """Static standard-Hanabi geometry for one retained executable.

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
class StaticHistoryShape:
    """Topology-wide Replay Boundary bounds for retained execution.

    Attributes:
        target_bound: Greatest target Replay Boundary in the executable.
        evidence_bound: Greatest evidence Replay Boundary in the executable.
    """

    target_bound: int
    evidence_bound: int


@dataclass(frozen=True)
class CompilerShape:
    """Proof-derived compiler row capacities in :class:`ProgramTable` order.

    Attributes:
        table_rows: Per-table row capacities covering every emission domain.
    """

    table_rows: tuple[int, ...]


@dataclass(frozen=True)
class CacheShape:
    """Performance-only caches whose zero widths select exact uncached work.

    Attributes:
        knowledge_queries: Exact-query cache rows.
        merges: Residual-merge cache rows.
    """

    knowledge_queries: int = 0
    merges: int = 0


@dataclass(frozen=True)
class RuntimeShape:
    """Correctness-bearing shapes needed by retained execution only.

    Attributes:
        topology: Static standard-Hanabi geometry.
        history: Topology-wide Replay Boundary bounds.
        compiler: Proof-derived Guarded Temporal Constraint Program capacities.
        caches: Optional exact-work cache widths.
    """

    topology: TopologyShape
    history: StaticHistoryShape
    compiler: CompilerShape
    caches: CacheShape


_TOPOLOGIES = {
    2: (5, 21, 89),
    3: (5, 31, 80),
    4: (4, 39, 79),
    5: (4, 49, 72),
}

# The offline emission-domain proof uses ProgramTable order. Retained constants
# contain no proof prose, byte accounting, or diagnostic payload.
_COMPILER_ROWS = {
    (2, RetainedProjection.SELECTED): (
        1474,
        99,
        720,
        40995,
        1,
        2250,
        1,
        445,
        1780,
        1,
        5,
        1,
        14715,
        89,
        1,
        4,
        8,
        1485,
        400,
    ),
    (2, RetainedProjection.PROFILER): (
        1474,
        1780,
        720,
        40995,
        72000,
        2250,
        356,
        445,
        1780,
        890,
        890,
        445,
        17235,
        89,
        64080,
        4450,
        2985,
        1485,
        400,
    ),
    (3, RetainedProjection.SELECTED): (
        1330,
        100,
        972,
        53150,
        1,
        2025,
        1,
        400,
        1600,
        1,
        5,
        1,
        21318,
        80,
        1,
        4,
        8,
        2000,
        400,
    ),
    (3, RetainedProjection.PROFILER): (
        1330,
        1600,
        972,
        53150,
        97200,
        2025,
        320,
        400,
        1600,
        800,
        800,
        400,
        27293,
        80,
        77760,
        4000,
        2879,
        2000,
        400,
    ),
    (4, RetainedProjection.SELECTED): (
        1156,
        109,
        1280,
        68436,
        1,
        2000,
        1,
        316,
        1264,
        1,
        5,
        1,
        18967,
        79,
        1,
        4,
        8,
        2725,
        400,
    ),
    (4, RetainedProjection.PROFILER): (
        1156,
        1264,
        1280,
        68436,
        128000,
        2000,
        316,
        316,
        1264,
        632,
        632,
        316,
        25427,
        79,
        101120,
        3950,
        2710,
        2725,
        400,
    ),
    (5, RetainedProjection.SELECTED): (
        1058,
        112,
        1460,
        77098,
        1,
        1825,
        1,
        288,
        1152,
        1,
        5,
        1,
        19934,
        72,
        1,
        4,
        8,
        3360,
        400,
    ),
    (5, RetainedProjection.PROFILER): (
        1058,
        1152,
        1460,
        77098,
        146000,
        1825,
        288,
        288,
        1152,
        576,
        576,
        288,
        28454,
        72,
        105120,
        3600,
        2673,
        3360,
        400,
    ),
}


def license_contribution_count(hand_size: int) -> int:
    """Return ordinary action-license rows per classifier and action.

    Args:
        hand_size: Static HSM Hand Slot count for the topology.

    Returns:
        Follow, focus Bad Touch, and one side-card row per HSM Hand Slot.
    """

    return 2 + hand_size


def correlated_duplicate_predicate_count(
    num_players: int,
    hand_size: int,
) -> int:
    """Return the observer-relative correlated-duplicate clause bound.

    Two-player observers can see only unordered same-hand pairs. With three or
    more players, a recipient card can pair with every card in a distinct
    outer observer's hidden hand.

    Args:
        num_players: Static player count for the topology.
        hand_size: Static HSM Hand Slot count for the topology.

    Returns:
        Five clue-compatible identities for each reachable uncertain pair.
    """

    if num_players == 2:
        return 5 * hand_size * (hand_size - 1) // 2
    return 5 * hand_size * hand_size


def guarded_clue_physical_predicate_set_count(num_players: int) -> int:
    """Return physical-set rows addressable from one selected clue root.

    Args:
        num_players: Static player count for the topology.

    Returns:
        Five clue-identity lanes across every physical-semantic variant.
    """

    return 5 * (num_players + 1)


def guarded_clue_action_license_count(num_players: int) -> int:
    """Return guarded license rows paired with one selected clue root.

    Args:
        num_players: Static player count for the topology.

    Returns:
        Three guarded contributions per reachable physical predicate set.
    """

    return guarded_clue_physical_predicate_set_count(num_players) * 3


def conditional_geometry_action_license_count(hand_size: int) -> int:
    """Return guarded assertion and retraction rows for one selected clue.

    Args:
        hand_size: Static HSM Hand Slot count for the topology.

    Returns:
        Two hierarchy outcomes per classifier and surviving obligation.
    """

    return hand_size * NUM_CLASSIFIERS * 2


def root_action_license_count(num_players: int, hand_size: int) -> int:
    """Return base exact rows compiled for one semantic root.

    Args:
        num_players: Static player count for the topology.
        hand_size: Static HSM Hand Slot count for the topology.

    Returns:
        Ordinary, correlated Good Touch, and guarded clue license rows.
    """

    return (
        NUM_CLASSIFIERS * license_contribution_count(hand_size)
        + correlated_duplicate_predicate_count(num_players, hand_size)
        + guarded_clue_action_license_count(num_players)
    )


def selected_action_license_count(num_players: int, hand_size: int) -> int:
    """Return every exact license row needed for one selected action.

    Args:
        num_players: Static player count for the topology.
        hand_size: Static HSM Hand Slot count for the topology.

    Returns:
        Root rows plus conditional geometry assertion and retraction rows.
    """

    return root_action_license_count(
        num_players,
        hand_size,
    ) + conditional_geometry_action_license_count(hand_size)


def standard_topology_shape(num_players: int) -> TopologyShape:
    """Derive standard Hanabi geometry for a retained executable.

    Args:
        num_players: Supported standard-Hanabi player count from two to five.

    Returns:
        Static hand, action, transition, and Replay Boundary geometry.

    Raises:
        ValueError: If ``num_players`` is outside the supported range.
    """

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


@lru_cache(maxsize=8)
def retained_runtime_shape(
    num_players: int,
    projection: RetainedProjection,
) -> RuntimeShape:
    """Return the private proof-derived shape for one retained specialization.

    Args:
        num_players: Supported standard-Hanabi player count from two to five.
        projection: Compile-time selected-action or profiler projection family.

    Returns:
        Compact runtime geometry and proof-derived compiler row capacities.

    Raises:
        ValueError: If the topology or projection family is unsupported.
    """

    if not isinstance(projection, RetainedProjection):
        raise ValueError("projection must be a retained compile-time family")
    topology = standard_topology_shape(num_players)
    key = (num_players, projection)
    compiler = CompilerShape(table_rows=_COMPILER_ROWS[key])
    history = StaticHistoryShape(
        target_bound=topology.max_transitions,
        evidence_bound=topology.max_transitions,
    )
    return RuntimeShape(
        topology=topology,
        history=history,
        compiler=compiler,
        caches=CacheShape(),
    )
