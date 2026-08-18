"""Project the Selected Rollout Timing report as versioned JSON facts."""

from __future__ import annotations

from typing import Any

from .timing_report import (
    TIMING_MEASUREMENT,
    SelectedRolloutTimingFailure,
    SelectedRolloutTimingReport,
    SelectedRolloutTimingSuccess,
)
from .trusted_preset_games import PRESET_GAME_CORPUS_ID, PRESET_GAME_CORPUS_VERSION
from .timing_configuration import SelectedRolloutTimingConfig

_SUCCESS_FIELDS = {"context", "timed_turns", "summary", "games"}
_CONTEXT_FIELDS = {
    "corpus_id", "corpus_version", "run_seed", "num_players",
    "requested_game_count", "game_indexes", "game_seeds", "jax_backend",
    "jax_device", "hsm_enabled", "measurement",
}
_TURN_FIELDS = {"turn", "active_game_seeds", "duration_ns"}
_SUMMARY_FIELDS = {
    "timed_turn_count", "total_duration_ns", "arithmetic_mean_duration_ns"
}
_GAME_FIELDS = {
    "corpus_case_id", "game_index", "game_seed", "status", "action_count",
    "terminal_timed_turn", "authority_turn_count", "canonical_transition_count",
    "raw_jaxmarl_score", "physical_fireworks_score", "firework_heights",
    "information_tokens", "life_tokens", "remaining_deck_count",
    "raw_last_round_count", "life_exhausted", "fireworks_complete",
    "deck_exhausted",
}


def _validate_context(context: object) -> tuple[int, ...]:
    """Validate fixed workload identity and consecutive selected coordinates."""

    if not isinstance(context, dict) or set(context) != _CONTEXT_FIELDS:
        raise ValueError("timing worker context is malformed")
    count = context["requested_game_count"]
    seeds = context["game_seeds"]
    indexes = context["game_indexes"]
    expected = list(range(count)) if type(count) is int and 1 <= count <= 10 else []
    fixed = (
        context["corpus_id"] == PRESET_GAME_CORPUS_ID,
        type(context["corpus_version"]) is int
        and context["corpus_version"] == PRESET_GAME_CORPUS_VERSION,
        type(context["run_seed"]) is int and context["run_seed"] == 0,
        type(context["num_players"]) is int and context["num_players"] == 5,
        indexes == expected,
        seeds == expected,
        isinstance(context["jax_backend"], str) and bool(context["jax_backend"]),
        isinstance(context["jax_device"], str) and bool(context["jax_device"]),
        type(context["hsm_enabled"]) is bool,
        context["measurement"] == TIMING_MEASUREMENT,
    )
    if not expected or not all(fixed):
        raise ValueError("timing worker context is invalid")
    return tuple(expected)


def _validate_games(games: object, seeds: tuple[int, ...]) -> tuple[dict[str, Any], ...]:
    """Validate complete ordered terminal facts for every selected Game Seed."""

    if not isinstance(games, list) or len(games) != len(seeds):
        raise ValueError("timing worker game completions are malformed")
    rows: list[dict[str, Any]] = []
    integer_fields = _GAME_FIELDS - {
        "corpus_case_id", "status", "firework_heights", "life_exhausted",
        "fireworks_complete", "deck_exhausted",
    }
    for expected_seed, game in zip(seeds, games):
        if not isinstance(game, dict) or set(game) != _GAME_FIELDS:
            raise ValueError("timing worker game completion fields are malformed")
        if any(type(game[field]) is not int for field in integer_fields):
            raise ValueError("timing worker game completion integers are malformed")
        causes = (game["life_exhausted"], game["fireworks_complete"], game["deck_exhausted"])
        if (
            game["corpus_case_id"] != f"{PRESET_GAME_CORPUS_ID}_game_{expected_seed}"
            or game["game_index"] != expected_seed
            or game["game_seed"] != expected_seed
            or game["status"] != "completed"
            or type(game["firework_heights"]) is not list
            or len(game["firework_heights"]) != 5
            or any(type(value) is not int or value < 0 for value in game["firework_heights"])
            or any(type(value) is not bool for value in causes)
            or not any(causes)
            or game["action_count"] != game["terminal_timed_turn"] + 1
            or game["authority_turn_count"] != game["action_count"]
            or game["canonical_transition_count"] != game["action_count"]
        ):
            raise ValueError("timing worker game completion facts are invalid")
        rows.append(dict(game))
    return tuple(rows)


def _validate_turns_and_summary(
    turns: object,
    summary: object,
    games: tuple[dict[str, Any], ...],
) -> tuple[tuple[dict[str, Any], ...], dict[str, int | float]]:
    """Validate contiguous timings, active seeds, and lossless aggregates."""

    if not isinstance(turns, list) or not turns:
        raise ValueError("timing worker Timed Turns are malformed")
    rows: list[dict[str, Any]] = []
    for expected_turn, row in enumerate(turns):
        active = [
            game["game_seed"]
            for game in games
            if expected_turn <= game["terminal_timed_turn"]
        ]
        if (
            not isinstance(row, dict)
            or set(row) != _TURN_FIELDS
            or type(row["turn"]) is not int
            or row["turn"] != expected_turn
            or row["active_game_seeds"] != active
            or type(row["duration_ns"]) is not int
            or row["duration_ns"] < 0
        ):
            raise ValueError("timing worker Timed Turn facts are invalid")
        rows.append(dict(row))
    total = sum(row["duration_ns"] for row in rows)
    expected_summary = {
        "timed_turn_count": len(rows),
        "total_duration_ns": total,
        "arithmetic_mean_duration_ns": total / len(rows),
    }
    if not isinstance(summary, dict) or set(summary) != _SUMMARY_FIELDS or summary != expected_summary:
        raise ValueError("timing worker summary is invalid")
    if max(game["terminal_timed_turn"] for game in games) != len(rows) - 1:
        raise ValueError("timing worker terminal chronology is invalid")
    return tuple(rows), dict(summary)


def timing_success_from_worker(
    payload: object,
    expected: SelectedRolloutTimingConfig,
) -> SelectedRolloutTimingReport:
    """Reconstruct one complete timing success from the worker boundary."""

    if not isinstance(payload, dict) or set(payload) != _SUCCESS_FIELDS:
        raise ValueError("timing worker success fields are malformed")
    seeds = _validate_context(payload["context"])
    context = payload["context"]
    if (
        len(seeds) != expected.num_games
        or context["hsm_enabled"] is not expected.hsm_enabled
        or context["run_seed"] != expected.run_seed
        or context["num_players"] != expected.num_players
        or context["corpus_id"] != expected.corpus_id
    ):
        raise ValueError("timing worker success diverged from its request")
    games = _validate_games(payload["games"], seeds)
    timed_turns, summary = _validate_turns_and_summary(
        payload["timed_turns"], payload["summary"], games
    )
    return SelectedRolloutTimingReport(
        SelectedRolloutTimingSuccess(
            context=dict(context),
            timed_turns=timed_turns,
            summary=summary,
            games=games,
        )
    )


def selected_rollout_timing_structured_result(
    report: SelectedRolloutTimingReport,
) -> dict[str, Any]:
    """Return the timing-owned closed success or failure envelope."""

    outcome = report.outcome
    if isinstance(outcome, SelectedRolloutTimingSuccess):
        projected: dict[str, Any] = {
            "kind": "success",
            "context": dict(outcome.context),
            "timed_turns": list(outcome.timed_turns),
            "summary": dict(outcome.summary),
            "games": list(outcome.games),
        }
    else:
        assert isinstance(outcome, SelectedRolloutTimingFailure)
        projected = {
            "kind": "failure",
            "group": outcome.group,
            "code": outcome.code,
            "message": outcome.message,
        }
        if outcome.diagnostic is not None:
            projected["diagnostic"] = outcome.diagnostic.structured()
    return {
        "schema_version": report.schema_version,
        "workload": report.workload,
        "outcome": projected,
    }
