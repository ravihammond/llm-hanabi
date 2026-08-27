"""Import-light fake artifacts for tiny-triage verifier mutation tests."""

from __future__ import annotations

import copy
from typing import Any

import parallel_v2_tiny_triage_contract as contract


def _digest(label: str) -> str:
    """Return a deterministic fake SHA-256 value."""

    return contract.canonical_sha256({"fake": label})


def _progress() -> list[dict[str, Any]]:
    """Build the exact complete phase transcript with monotonic fake times."""

    return [
        {"sequence": index, "phase": phase, "elapsed_ns": index * 10}
        for index, phase in enumerate(contract.PROGRESS_PHASES)
    ]


def _certificate(seed: int) -> dict[str, Any]:
    """Build a schema-valid raw-authority ownership certificate lookalike."""

    action = contract.B0_ACTIONS[seed]
    mask = [int(index == action) for index in range(48)] + [0]
    return {
        "case_id": f"willflame_hgroup_level1_5p_v1_game_{seed}",
        "game_index": seed,
        "game_seed": seed,
        "boundary": 0,
        "selected_action_id": action,
        "acting_roster_player": seed % 5,
        "raw_authority_legal_ids": [action],
        "raw_authority_mask_sha256": contract.canonical_sha256(mask),
        "raw_authority_noop_48_false": True,
        "validation": {
            "physical_actor_valid": True,
            "roster_mapping_valid": True,
            "action_in_range": True,
            "authority_action_legal": True,
            "chronology_valid": True,
        },
        "prevalidation_passed": True,
    }


def _schedule(coordinate: dict[str, Any]) -> dict[str, int]:
    """Build the reviewed default parallel-v2 static schedule."""

    chunk = min(coordinate["outer_width"], 8)
    semantic = min(chunk, 2)
    return {
        "outer_width": coordinate["outer_width"],
        "lane_chunk_width": chunk,
        "semantic_width": semantic,
        "repair_root_width": 8,
        "history_axis_width": min(semantic, 4),
        "history_pair_width": 1,
        "current_axis_width": semantic,
        "current_pair_width": 1,
        "history_axis_limit": 512,
        "current_axis_limit": 320,
    }


def _routes(coordinate: dict[str, Any]) -> dict[str, int]:
    """Build compact B0 route counts with no positive-history work."""

    values = {name: 0 for name in contract.ROUTE_FIELDS}
    logical = coordinate["logical_games"]
    values.update(
        {
            "lane_chunks": coordinate["outer_width"]
            // min(coordinate["outer_width"], 8),
            "chronology_ready_lanes": 0,
            "chronology_ordinary_lanes": logical,
            "semantic_lanes": logical,
            "semantic_groups": (logical + 1) // 2,
            "literal_plan_builds": logical,
            "atomic_input_builds": logical,
            "no_positive_lanes": logical,
            "history_empty_roots": logical,
            "current_program_builds": logical,
        }
    )
    return values


def _compact_output(logical: int) -> dict[str, Any]:
    """Build a bounded active-lane projection with explicit non-parity label."""

    return {
        "follows": [True] * logical,
        "violates": [False] * logical,
        "valid_input": [True] * logical,
        "failure_bits": [0] * logical,
        "used_full_rebuild": [False] * logical,
        "solved_root_count": [0] * logical,
        "historical_pass_count": [0] * logical,
        "current_rectangle_count": [0] * logical,
        "current_scan_cost": [0] * logical,
        "current_backend_id": [0] * logical,
        "candidate_self_consistency_passed": True,
        "semantic_parity_checked": False,
    }


def complete_worker(
    coordinate: dict[str, Any], manifest_sha256: str, *, missed: bool = False
) -> dict[str, Any]:
    """Build one complete fake worker record accepted by the strict verifier."""

    progress = _progress()
    base = contract.DEADLINE_NS + 1 if missed else 100
    output_digest = _digest(f"output-{coordinate['coordinate_id']}")
    state_digest = _digest(f"state-{coordinate['coordinate_id']}")
    logical, width = coordinate["logical_games"], coordinate["outer_width"]
    compact = _compact_output(logical)
    schedule = _schedule(coordinate)
    routes = _routes(coordinate)
    projection_digest = contract.canonical_sha256(
        {"compact_output": compact, "schedule_config": schedule, "route_counts": routes}
    )
    combined_digest = contract.canonical_sha256(
        {
            "output_digest_sha256": output_digest,
            "state_digest_sha256": state_digest,
            "projection_digest_sha256": projection_digest,
        }
    )
    return {
        "coordinate": copy.deepcopy(coordinate),
        "status": "COMPLETE",
        "provenance": {
            "source_manifest_sha256": manifest_sha256,
            "pins": {
                "candidate": dict(contract.CANDIDATE_PINS),
                "fixture": dict(contract.FIXTURE_PINS),
                "candidate_all_match": True,
                "fixture_all_match": True,
            },
            "runtime": contract.runtime_facts(),
        },
        "fixture": {
            "kind": "authentic_raw_authority_b0",
            "boundary": 0,
            "logical_games": logical,
            "outer_width": width,
            "active_mask": [True] * logical + [False] * (width - logical),
            "authority_certificates": [
                _certificate(seed) for seed in coordinate["game_seeds"]
            ],
            "input_digest_sha256": _digest(f"input-{coordinate['coordinate_id']}"),
            "every_action_raw_authority_legal": True,
        },
        "timing": {
            "lower_wall_ns": 10,
            "compile_wall_ns": 20,
            "first_postcompile_ns": 30,
            "discarded_synchronized_warmup_ns": 40,
            "measured_sample_ns": [base, base],
            "measured_max_ns": base,
            "deadline_ns": contract.DEADLINE_NS,
            "deadline_missed": missed,
        },
        "consistency": {
            "call_output_digests": [output_digest] * 4,
            "call_state_digests": [state_digest] * 4,
            "call_projection_digests": [projection_digest] * 4,
            "call_combined_digests": [combined_digest] * 4,
            "output_digest_sha256": output_digest,
            "state_digest_sha256": state_digest,
            "projection_digest_sha256": projection_digest,
            "combined_digest_sha256": combined_digest,
            "all_four_calls_identical": True,
        },
        "compact_output": compact,
        "schedule_config": schedule,
        "route_counts": routes,
        "progress": progress,
        "progress_sha256": contract.canonical_sha256(progress),
        "process_lifetime_resource_fact": {
            "ru_maxrss_raw": 123,
            "ru_maxrss_units": "bytes_on_darwin",
            "scope": "whole_worker_process_lifetime",
            "latency_rss_polling_performed": False,
            "not_synchronized_candidate_memory_peak_evidence": True,
        },
        "claims": dict(contract.CLAIMS),
    }


def failed_worker(coordinate: dict[str, Any], *, kind: str = "WorkerFailure") -> dict:
    """Build one phase-bound normalized worker failure record."""

    progress = _progress()[:3]
    return {
        "coordinate": copy.deepcopy(coordinate),
        "status": "FAILED",
        "failure_kind": kind,
        "failure_message": "fake failure",
        "returncode": 1,
        "timed_out": kind == "SupervisorTimeout",
        "progress": progress,
        "progress_available": True,
        "progress_sha256": contract.canonical_sha256(progress),
        "log_tail": "fake bounded log",
    }


def complete_artifact(*, missed_index: int | None = None) -> dict[str, Any]:
    """Build a source-current two-worker nonqualifying fake artifact."""

    artifact = contract.base_artifact(["fake", "run", "--output", "/tmp/fake.json"])
    manifest = artifact["provenance"]["source_manifest_sha256"]
    artifact["workers"] = [
        complete_worker(row, manifest, missed=index == missed_index)
        for index, row in enumerate(contract.COORDINATES)
    ]
    artifact["outcome"] = (
        "COMPLETE_DEADLINE_MISS"
        if missed_index is not None
        else "COMPLETE_WITHIN_TRIAGE_DEADLINE"
    )
    return artifact


def failure_artifact(failed_index: int) -> dict[str, Any]:
    """Build valid G1-stop or G10-failure evidence."""

    artifact = contract.base_artifact(["fake", "run", "--output", "/tmp/fake.json"])
    manifest = artifact["provenance"]["source_manifest_sha256"]
    artifact["workers"] = []
    for index in range(failed_index):
        artifact["workers"].append(complete_worker(contract.COORDINATES[index], manifest))
    failed = failed_worker(contract.COORDINATES[failed_index])
    artifact["workers"].append(failed)
    artifact["outcome"] = "FAILED_G1_STOPPED" if failed_index == 0 else "FAILED_G10"
    artifact["failure"] = {
        "coordinate_id": failed["coordinate"]["coordinate_id"],
        "failure_kind": failed["failure_kind"],
        "failure_message": failed["failure_message"],
        "g1_stopped_before_g10": failed_index == 0,
    }
    return artifact


def mutate(value: dict[str, Any], path: tuple[Any, ...], replacement: Any) -> dict:
    """Deep-copy an artifact and replace one exact nested field."""

    changed = copy.deepcopy(value)
    owner: Any = changed
    for key in path[:-1]:
        owner = owner[key]
    owner[path[-1]] = replacement
    return changed
