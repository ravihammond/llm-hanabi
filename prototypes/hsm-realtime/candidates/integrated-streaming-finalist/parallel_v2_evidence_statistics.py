"""Import-light independent derivations for parallel-v2 evidence."""

from __future__ import annotations

import math
from typing import Any

import parallel_v2_evidence_contract as contract


def percentile(values: list[float], quantile: float) -> float:
    """Return the fixed linear percentile for a nonempty finite sample."""

    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def sample_summary(durations: list[int], deadline: float) -> dict[str, Any]:
    """Derive every descriptive timing statistic from raw nanoseconds."""

    seconds = [value / 1e9 for value in durations]
    mean = sum(seconds) / len(seconds)
    return {
        "sample_count": len(seconds),
        "minimum_seconds": min(seconds),
        "p50_seconds": percentile(seconds, 0.50),
        "p95_seconds": percentile(seconds, 0.95),
        "p99_seconds": percentile(seconds, 0.99),
        "maximum_seconds": max(seconds),
        "mean_seconds": mean,
        "population_variance_seconds2": sum(
            (value - mean) ** 2 for value in seconds
        )
        / len(seconds),
        "deadline_exceedance_count": sum(value >= deadline for value in seconds),
        "finite_sample_tail_guarantee": False,
    }


def case_rows(worker_plan: dict[str, Any]) -> list[tuple[dict, int]]:
    """Expand one immutable worker plan into selected-call order."""

    return [
        (case, position)
        for case in worker_plan["cases"]
        for position in range(case["selected_call_count"])
    ]


def active_lane_ids(case: dict[str, Any], position: int) -> list[int]:
    """Derive fixed activity solely from immutable corpus lengths."""

    if case["kind"] == "snapshot":
        return list(range(case["active_lanes"]))
    if case["corpus"] == "max_history":
        return list(range(len(case["seeds"]))) if position < 72 else []
    return [
        lane
        for lane, seed in enumerate(case["seeds"])
        if position < contract.PRESET_LENGTHS[seed]
    ]


def peer_counts(case: dict[str, Any], position: int) -> dict[str, int]:
    """Derive active, distinct-game, and synthetic-peer cardinalities."""

    lanes = active_lane_ids(case, position)
    seeds = [case["seeds"][lane] for lane in lanes]
    distinct = len(set(seeds))
    return {
        "active_lane_count": len(lanes),
        "distinct_authority_game_count": distinct,
        "synthetic_peer_count": len(lanes) - distinct,
    }


def probe_positions(case: dict[str, Any]) -> set[int]:
    """Return the exact sorted/deduplicated paired-probe anchors."""

    if case["kind"] == "snapshot":
        return {0}
    values = {0, 1, 3, 18, 25, 46, 51, case["selected_call_count"] - 1}
    return {value for value in values if 0 <= value < case["selected_call_count"]}


def _timing_observations(progress: dict[str, list]) -> tuple[list[int], dict]:
    """Collect raw durations and the exact slowest-sample identity."""

    samples = []
    for wrapper in progress["timing"]:
        coordinate = wrapper["identity"]["worker_plan"]["coordinate"]
        for measurement in wrapper["payload"]["result"]["measurements"]:
            for repetition, duration in enumerate(measurement["sample_duration_ns"]):
                identity = {
                    "duration_ns": duration,
                    "profile": coordinate["profile"],
                    "logical_games": coordinate["logical_games"],
                    "outer_width": coordinate["outer_width"],
                    "case_id": measurement["case_id"],
                    "rollout_position": measurement["rollout_position"],
                    "authority_coordinates": measurement["authority_coordinates"],
                    "selected_action_ids": measurement["selected_action_ids"],
                    "active_mask": measurement["active_mask"],
                    "repetition": repetition,
                }
                samples.append((duration, identity))
    durations = [duration for duration, _ in samples]
    slowest = max(samples, key=lambda item: item[0])[1]
    return durations, slowest


def _concurrency_observations(progress: dict[str, list]) -> tuple[dict, float | None]:
    """Derive independent cells for every profile and authentic game width."""

    cell_values = {
        (profile, games): []
        for profile in contract.PROFILES
        for games in (2, 4, 8, 10)
    }
    for wrapper in progress["audit"]:
        coordinate = wrapper["identity"]["worker_plan"]["coordinate"]
        profile, games = coordinate["profile"], coordinate["logical_games"]
        if games == 1:
            continue
        for probe in wrapper["payload"]["result"]["paired_useful_concurrency_probes"]:
            authentic = (
                probe["active_lane_count"] == games
                and probe["distinct_authority_game_count"] == games
                and probe["synthetic_peer_count"] == 0
            )
            if authentic:
                cell_values[(profile, games)].extend(
                    pair["speedup"] for pair in probe["rows"]
                )
    detail, cell_geometric_means = {}, []
    for (profile, games), speedups in cell_values.items():
        median = percentile(speedups, 0.5) if speedups else None
        fraction = (
            sum(value > 1.0 for value in speedups) / len(speedups)
            if speedups
            else None
        )
        cell_geometric = (
            math.exp(sum(math.log(value) for value in speedups) / len(speedups))
            if speedups else None
        )
        detail[f"{profile}:g{games}"] = {
            "profile": profile,
            "logical_games": games,
            "pair_count": len(speedups),
            "median_speedup": median,
            "fraction_of_pairs_above_one": fraction,
            "geometric_mean_speedup": cell_geometric,
            "median_above_one": median is not None and median > 1.0,
            "at_least_90_percent_pairs_above_one": (
                fraction is not None and fraction >= 0.90
            ),
        }
        if cell_geometric is not None:
            cell_geometric_means.append(cell_geometric)
    geometric = (
        math.exp(
            sum(math.log(value) for value in cell_geometric_means)
            / len(cell_geometric_means)
        )
        if len(cell_geometric_means) == len(cell_values)
        else None
    )
    return detail, geometric


def aggregate_observations(progress: dict[str, list]) -> dict[str, Any]:
    """Recompute latency, concurrency, and memory facts from raw rows."""

    durations, slowest = _timing_observations(progress)
    concurrency, geometric = _concurrency_observations(progress)
    rss_rows = [wrapper["supervisor"]["rss"] for wrapper in progress["memory"]]
    rss_values = [row["maximum_process_group_rss_bytes"] for row in rss_rows]
    complete_rss_values = (
        bool(rss_rows)
        and all(type(value) is int and value > 0 for value in rss_values)
    )
    sampled_without_failure = all(
        row["enabled"] is True
        and bool(row["samples_bytes"])
        and not row["poll_failures"]
        for row in rss_rows
    )
    concurrency_gate = (
        all(
            row["median_above_one"]
            and row["at_least_90_percent_pairs_above_one"]
            for row in concurrency.values()
        )
        and geometric is not None
        and geometric >= contract.USEFUL_SPEEDUP_MINIMUM
    )
    return {
        "sample_count": len(durations),
        "maximum_selected_call_duration_ns": max(durations),
        "slowest_selected_call_sample": slowest,
        "all_observed_calls_below_one_second": all(
            value < 1_000_000_000 for value in durations
        ),
        "all_observed_calls_below_half_second": all(
            value < 500_000_000 for value in durations
        ),
        "useful_concurrency_by_profile_and_logical_games": concurrency,
        "useful_concurrency_overall_geometric_mean": geometric,
        "useful_concurrency_exact_gate": concurrency_gate,
        "memory_worker_count": len(rss_rows),
        "all_memory_workers_sampled_without_poll_failure": (
            bool(rss_rows) and sampled_without_failure
        ),
        "maximum_observed_process_group_rss_bytes": (
            max(rss_values) if complete_rss_values else None
        ),
        "all_memory_workers_within_12_gib": (
            complete_rss_values
            and all(
                value <= contract.MEMORY_BUDGET_BYTES for value in rss_values
            )
        ),
    }
