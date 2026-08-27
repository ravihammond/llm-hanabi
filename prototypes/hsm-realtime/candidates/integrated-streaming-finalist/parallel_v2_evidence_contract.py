"""Import-light immutable contract for parallel-v2 timing evidence.

The catalogue deliberately exposes no caller-selected widths, seeds, cases,
warmups, repetitions, or thresholds.  A campaign name selects one reviewed
plan in full; the launcher may either execute that plan or verify its output.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any


SCHEMA_VERSION = 1
CANDIDATE_ID = "integrated-streaming-finalist-parallel-v2"
PROFILES = ("off", "on")
GAME_WIDTHS = ((1, 1), (2, 2), (4, 4), (8, 8), (10, 16))
PRESET_LENGTHS = (53, 51, 55, 56, 55, 54, 52, 53, 54, 54)
MAX_HISTORY_SEEDS = (0, 1, 2, 3)
REPAIR_ROLES = ("q0", "q25", "q46", "ordinary")
REPAIR_CUTS = {"q0": 0, "q25": 25, "q46": 46, "ordinary": None}
REPAIR_ROOTS = {"q0": 52, "q25": 27, "q46": 6, "ordinary": 5}
DEADLINE_SECONDS = 1.0
PREFERRED_SECONDS = 0.5
MEMORY_BUDGET_BYTES = 12 * 1024**3
USEFUL_SPEEDUP_MINIMUM = 1.10
HISTORY_AXIS_SCAN_COST_LIMIT = 512
CURRENT_AXIS_SCAN_COST_LIMIT = 320
SCREEN_WARMUPS = 2
SCREEN_REPETITIONS = 5
QUALIFICATION_WARMUPS = 2
QUALIFICATION_REPETITIONS = 9
SCREEN_COMPLETE = "SCREEN_COMPLETE_NONQUALIFYING"
QUALIFICATION_COMPLETE = (
    "MEASURED_COMPONENT_QUALIFICATION_PENDING_INDEPENDENT_REVIEW"
)
RUNNING = "RUNNING_INCOMPLETE"
FAILED = "FAILED_INVALID_EVIDENCE"
WORKER_COMPLETE = "WORKER_MEASURED_COMPLETE"
WORKER_FAILED = "WORKER_FAILED_INVALID_EVIDENCE"
CAMPAIGNS = ("screen", "qualification")


@dataclass(frozen=True)
class WorkerCoordinate:
    """One fresh static executable coordinate."""

    profile: str
    logical_games: int
    outer_width: int
    lane_chunk_width: int
    semantic_width: int
    history_axis_width: int
    current_axis_width: int


@dataclass(frozen=True)
class CaseSpec:
    """One immutable workload within a compiled worker."""

    case_id: str
    kind: str
    corpus: str
    seeds: tuple[int, ...]
    boundaries: tuple[int, ...]
    repair_roles: tuple[str, ...]
    logical_games: int
    active_lanes: int
    outer_width: int
    selected_call_count: int
    measured: bool
    paired_probe: bool
    synthetic_peer_stress: bool


def canonical_bytes(value: Any) -> bytes:
    """Encode one JSON-compatible value using the evidence hash domain."""

    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def canonical_sha256(value: Any) -> str:
    """Return the canonical evidence digest for one JSON value."""

    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def json_exact(left: Any, right: Any) -> bool:
    """Compare two JSON values recursively with exact container/scalar types."""

    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return set(left) == set(right) and all(
            isinstance(key, str) and json_exact(left[key], right[key])
            for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            json_exact(first, second)
            for first, second in zip(left, right, strict=True)
        )
    if type(left) is float:
        return math.isfinite(left) and math.isfinite(right) and left == right
    if left is None or type(left) in (str, int, bool):
        return left == right
    return False


def _worker(profile: str, logical_games: int, outer_width: int) -> WorkerCoordinate:
    """Choose the one reviewed bounded schedule for an outer width."""

    chunk = min(outer_width, 8)
    semantic = min(chunk, 2)
    return WorkerCoordinate(
        profile=profile,
        logical_games=logical_games,
        outer_width=outer_width,
        lane_chunk_width=chunk,
        semantic_width=semantic,
        history_axis_width=min(semantic, 4),
        current_axis_width=semantic,
    )


def worker_coordinates() -> tuple[WorkerCoordinate, ...]:
    """Return both profiles in fixed order over the supported workflow widths."""

    return tuple(
        _worker(profile, games, width)
        for profile in PROFILES
        for games, width in GAME_WIDTHS
    )


def _snapshot(
    case_id: str,
    corpus: str,
    seeds: tuple[int, ...],
    boundary: int,
    games: int,
    width: int,
    *,
    repairs: tuple[str, ...] = (),
    measured: bool = True,
    synthetic_peer_stress: bool = False,
) -> CaseSpec:
    """Build one fixed snapshot description with explicit inactive padding."""

    boundaries = (boundary,) * len(seeds)
    return CaseSpec(
        case_id,
        "snapshot",
        corpus,
        seeds,
        boundaries,
        repairs,
        games,
        len(seeds) if not repairs else len(repairs),
        width,
        1,
        measured,
        True,
        synthetic_peer_stress,
    )


def _screen_cases(games: int, width: int) -> tuple[CaseSpec, ...]:
    """Return the bounded seven-family screen for one static width."""

    preset = tuple(range(games))
    b51 = tuple(seed for seed in preset if PRESET_LENGTHS[seed] > 51)
    maximum = MAX_HISTORY_SEEDS[: min(games, len(MAX_HISTORY_SEEDS))]
    repairs = tuple(REPAIR_ROLES[index % 4] for index in range(games))
    return (
        _snapshot("preset-b0", "preset", preset, 0, games, width),
        _snapshot("preset-b18", "preset", preset, 18, games, width),
        _snapshot("preset-b42-axis", "preset", preset, 42, games, width),
        _snapshot("preset-b46", "preset", preset, 46, games, width),
        _snapshot("preset-b51-two-pass", "preset", b51, 51, games, width),
        _snapshot("max-history-b71", "max_history", maximum, 71, games, width),
        _snapshot(
            "repair-mix-r0",
            "repair",
            (0,) * games,
            51,
            games,
            width,
            repairs=repairs,
        ),
    )


def _rollout(
    case_id: str,
    corpus: str,
    seeds: tuple[int, ...],
    games: int,
    width: int,
) -> CaseSpec:
    """Build one complete corpus rollout with frozen inactive remainder."""

    return CaseSpec(
        case_id,
        "rollout",
        corpus,
        seeds,
        (),
        (),
        games,
        len(seeds),
        width,
        (
            max(PRESET_LENGTHS[seed] for seed in seeds)
            if corpus == "preset"
            else 72
        ),
        True,
        True,
        False,
    )


def _qualification_cases(games: int, width: int) -> tuple[CaseSpec, ...]:
    """Return the case families yielding 430 selected calls per profile."""

    preset = tuple(range(games))
    cases = [
        _rollout("preset-complete-rollout", "preset", preset, games, width),
    ]
    if games in (1, 4):
        maximum = MAX_HISTORY_SEEDS[:games]
        cases.append(
            _rollout(
                "max-history-complete-rollout",
                "max_history",
                maximum,
                games,
                width,
            )
        )
    if games == 1:
        for role in REPAIR_ROLES[:3]:
            cases.append(
                _snapshot(
                    f"repair-isolated-{role}",
                    "repair",
                    (0,),
                    51,
                    games,
                    width,
                    repairs=(role,),
                )
            )
    if games == 4:
        for rotation in range(4):
            roles = tuple(
                REPAIR_ROLES[(index + rotation) % 4]
                for index in range(games)
            )
            cases.append(
                _snapshot(
                    f"repair-mix-r{rotation}",
                    "repair",
                    (0,) * games,
                    51,
                    games,
                    width,
                    repairs=roles,
                )
            )
        cases.append(
            _snapshot(
                "repair-q0-burst",
                "repair",
                (0,) * games,
                51,
                games,
                width,
                repairs=("q0",) * games,
            )
        )
    if games == 10:
        roles = tuple(REPAIR_ROLES[index % 4] for index in range(games))
        cases.append(
            _snapshot(
                "repair-mix-r0",
                "repair",
                (0,) * games,
                51,
                games,
                width,
                repairs=roles,
            )
        )
        cases.append(
            _snapshot(
                "repair-q0-burst",
                "repair",
                (0,) * games,
                51,
                games,
                width,
                repairs=("q0",) * games,
            )
        )
    if games in (8, 10):
        seeds = tuple(MAX_HISTORY_SEEDS[index % 4] for index in range(games))
        cases.append(
            _snapshot(
                f"max-history-b71-{games}-live-peer-stress",
                "max_history",
                seeds,
                71,
                games,
                width,
                synthetic_peer_stress=True,
            )
        )
    return tuple(cases)


def cases_for(campaign: str, coordinate: WorkerCoordinate) -> tuple[CaseSpec, ...]:
    """Return the exact case catalogue for one campaign worker."""

    if campaign == "screen":
        return _screen_cases(coordinate.logical_games, coordinate.outer_width)
    if campaign == "qualification":
        return _qualification_cases(
            coordinate.logical_games, coordinate.outer_width
        )
    raise ValueError(f"unknown campaign: {campaign}")


def _probe_coordinate_count(cases: tuple[CaseSpec, ...]) -> int:
    """Count the fixed deduplicated post-parity Adapter probe anchors."""

    total = 0
    for case in cases:
        if case.kind == "snapshot":
            total += 1
            continue
        anchors = {0, 1, 3, 18, 25, 46, 51, case.selected_call_count - 1}
        total += sum(0 <= value < case.selected_call_count for value in anchors)
    return total


def controls(campaign: str) -> dict[str, Any]:
    """Return fixed measurement and supervision controls for a campaign."""

    if campaign == "screen":
        warmups, repetitions, timeout = SCREEN_WARMUPS, SCREEN_REPETITIONS, 3600
        probe_pairs = 5
    elif campaign == "qualification":
        warmups = QUALIFICATION_WARMUPS
        repetitions, timeout = QUALIFICATION_REPETITIONS, 21600
        probe_pairs = 7
    else:
        raise ValueError(f"unknown campaign: {campaign}")
    return {
        "warmups": warmups,
        "repetitions": repetitions,
        "probe_warmups": 2,
        "probe_pairs": probe_pairs,
        "deadline_seconds": DEADLINE_SECONDS,
        "preferred_seconds": PREFERRED_SECONDS,
        "memory_budget_bytes": MEMORY_BUDGET_BYTES,
        "useful_speedup_minimum": USEFUL_SPEEDUP_MINIMUM,
        "worker_timeout_seconds": timeout,
        "rss_memory_worker_sample_interval_seconds": 0.1,
    }


def campaign_plan(campaign: str) -> dict[str, Any]:
    """Materialize one complete immutable catalogue as canonical JSON data."""

    if campaign not in CAMPAIGNS:
        raise ValueError(f"campaign must be one of {CAMPAIGNS}")
    workers = []
    for sequence, coordinate in enumerate(worker_coordinates()):
        cases = cases_for(campaign, coordinate)
        coordinate_count = sum(case.selected_call_count for case in cases)
        probe_count = _probe_coordinate_count(cases)
        workers.append(
            {
                "sequence_index": sequence,
                "campaign": campaign,
                "coordinate": asdict(coordinate),
                "cases": [
                    json.loads(canonical_bytes(asdict(case))) for case in cases
                ],
                "selected_call_coordinate_count": coordinate_count,
                "paired_probe_coordinate_count": probe_count,
            }
        )
    warmups = controls(campaign)["warmups"]
    repetitions = controls(campaign)["repetitions"]
    coordinate_count = sum(
        row["selected_call_coordinate_count"] for row in workers
    )
    probe_count = sum(row["paired_probe_coordinate_count"] for row in workers)
    plan = {
        "schema_version": SCHEMA_VERSION,
        "candidate": CANDIDATE_ID,
        "campaign": campaign,
        "profiles": list(PROFILES),
        "game_width_mapping": [list(pair) for pair in GAME_WIDTHS],
        "declared_support": {
            "players": 5,
            "hand_size": 4,
            "minimum_boundary": 0,
            "maximum_boundary": 71,
            "logical_game_maximum": 10,
            "outer_width_maximum": 16,
            "profiles": list(PROFILES),
        },
        "experimental_outer_widths": [32, 64],
        "experimental_outer_widths_qualified": False,
        "workers": workers,
        "controls": controls(campaign),
        "selected_call_coordinate_count": coordinate_count,
        "warmup_call_count": coordinate_count * warmups,
        "measured_call_count": coordinate_count * repetitions,
        "paired_probe_coordinate_count": probe_count,
        "paired_probe_pair_count": probe_count
        * controls(campaign)["probe_pairs"],
        "qualification_outer_widths_above_16_supported": False,
        "finite_measurements_are_a_latency_guarantee": False,
        "reference_hardware_claim_requires_external_review": True,
        "component_whole_call_scope_only": True,
        "compiled_common_caller_qualified": False,
        "project_selected_rollout_timing_qualified": False,
    }
    plan["plan_sha256"] = canonical_sha256(plan)
    return plan


def validate_plan(value: Any, campaign: str | None = None) -> list[str]:
    """Compare arbitrary JSON against the one exact generated campaign plan."""

    try:
        if not isinstance(value, dict):
            return ["plan.root_object"]
        observed = value.get("campaign")
        selected = observed if campaign is None else campaign
        if selected not in CAMPAIGNS:
            return ["plan.campaign"]
        expected = campaign_plan(selected)
        return (
            []
            if json_exact(value, expected)
            else ["plan.exact_catalogue_mismatch"]
        )
    except Exception as error:
        return [f"plan.validator_exception.{type(error).__name__}"]
