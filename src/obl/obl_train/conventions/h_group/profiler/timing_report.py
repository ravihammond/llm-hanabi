"""Own Selected Rollout Timing success and failure report values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import numpy as np

from .corpus import PRESET_GAME_CORPUS_ID, PRESET_GAME_CORPUS_VERSION
from .corpus_types import PresetGameCorpus
from .selected_rollout import (
    SelectedRolloutResult,
    validate_selected_rollout_result,
)

TIMING_SCHEMA_VERSION = 1
SELECTED_ROLLOUT_TIMING = "selected_rollout_timing"
TIMING_MEASUREMENT = (
    "instrumented_host_observed_concurrent_selected_action_hsm_makespan"
)


@dataclass(frozen=True)
class SelectedRolloutTimingSuccess:
    """Complete timing context, measurements, aggregates, and terminal facts."""

    context: dict[str, Any]
    timed_turns: tuple[dict[str, Any], ...]
    summary: dict[str, int | float]
    games: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class SelectedRolloutTimingFailure:
    """Timing-owned atomic failure without partial success facts."""

    code: str
    message: str


@dataclass(frozen=True)
class SelectedRolloutTimingReport:
    """Closed versioned report union for Selected Rollout Timing."""

    outcome: SelectedRolloutTimingSuccess | SelectedRolloutTimingFailure
    schema_version: ClassVar[int] = TIMING_SCHEMA_VERSION
    workload: ClassVar[str] = SELECTED_ROLLOUT_TIMING

    def __post_init__(self) -> None:
        """Reject report variants outside the timing-owned closed union."""

        if not isinstance(
            self.outcome,
            (SelectedRolloutTimingSuccess, SelectedRolloutTimingFailure),
        ):
            raise TypeError("Selected Rollout Timing outcome is not recognized.")

    @property
    def success(self) -> bool:
        """Return whether the outcome owns complete success facts."""

        return isinstance(self.outcome, SelectedRolloutTimingSuccess)


def _timed_turn_rows(
    result: SelectedRolloutResult,
    game_seeds: tuple[int, ...],
) -> tuple[dict[str, Any], ...]:
    """Validate collector records against device masks and name active seeds."""

    masks = np.asarray(result.active_masks)
    rows: list[dict[str, Any]] = []
    for expected_turn, measurement in enumerate(result.timed_turns):
        expected_lanes = tuple(
            int(lane) for lane in np.flatnonzero(masks[expected_turn])
        )
        if (
            type(measurement.turn) is not int
            or measurement.turn != expected_turn
            or type(measurement.duration_ns) is not int
            or measurement.duration_ns < 0
            or measurement.active_lanes != expected_lanes
        ):
            raise ValueError(f"Selected Rollout Timed Turn {expected_turn} diverged.")
        rows.append(
            {
                "turn": measurement.turn,
                "active_game_seeds": [game_seeds[lane] for lane in expected_lanes],
                "duration_ns": measurement.duration_ns,
            }
        )
    if not rows or len(rows) != int(np.max(np.asarray(result.action_counts))):
        raise ValueError("Selected Rollout Timed Turn count diverged.")
    return tuple(rows)


def _game_rows(
    result: SelectedRolloutResult,
    corpus: PresetGameCorpus,
) -> tuple[dict[str, Any], ...]:
    """Project ordered corpus-attributed completion facts for every lane."""

    rows: list[dict[str, Any]] = []
    for lane, game in enumerate(corpus.games[: result.batch_width]):
        rows.append(
            {
                "corpus_case_id": game.case_id,
                "game_index": int(result.game_indexes[lane]),
                "game_seed": int(result.game_seeds[lane]),
                "status": "completed",
                "action_count": int(result.action_counts[lane]),
                "terminal_timed_turn": int(result.terminal_turns[lane]),
                "authority_turn_count": int(result.authority_turn_counts[lane]),
                "canonical_transition_count": int(result.transition_counts[lane]),
                "raw_jaxmarl_score": int(result.raw_jaxmarl_score[lane]),
                "physical_fireworks_score": int(
                    result.physical_fireworks_score[lane]
                ),
                "firework_heights": [
                    int(value) for value in result.firework_heights[lane]
                ],
                "information_tokens": int(result.information_tokens[lane]),
                "life_tokens": int(result.life_tokens[lane]),
                "remaining_deck_count": int(result.remaining_deck_count[lane]),
                "raw_last_round_count": int(result.raw_last_round_count[lane]),
                "life_exhausted": bool(result.life_exhausted[lane]),
                "fireworks_complete": bool(result.fireworks_complete[lane]),
                "deck_exhausted": bool(result.deck_exhausted[lane]),
            }
        )
    return tuple(rows)


def build_selected_rollout_success(
    result: SelectedRolloutResult,
    *,
    corpus: PresetGameCorpus,
    hsm_enabled: bool,
) -> SelectedRolloutTimingReport:
    """Build timing-owned context after a synchronized rollout succeeds."""

    if type(hsm_enabled) is not bool:
        raise ValueError("Selected Rollout HSM state must be Boolean.")
    if (
        corpus.corpus_id != PRESET_GAME_CORPUS_ID
        or corpus.run_seed != 0
        or corpus.game_count != 10
        or corpus.num_players != 5
        or len(corpus.games) != corpus.game_count
    ):
        raise ValueError("Selected Rollout corpus coordinates are invalid.")
    selected_games = corpus.games[: result.batch_width]
    validate_selected_rollout_result(result, selected_games)
    game_indexes = tuple(int(value) for value in result.game_indexes)
    game_seeds = tuple(int(value) for value in result.game_seeds)
    expected_indexes = tuple(game.game_index for game in selected_games)
    expected_seeds = tuple(game.game_seed for game in selected_games)
    if (
        len(selected_games) != result.batch_width
        or game_indexes != expected_indexes
        or game_seeds != expected_seeds
    ):
        raise ValueError("Selected Rollout report coordinates diverged.")
    timed_turns = _timed_turn_rows(result, game_seeds)
    total_duration_ns = sum(row["duration_ns"] for row in timed_turns)
    summary: dict[str, int | float] = {
        "timed_turn_count": len(timed_turns),
        "total_duration_ns": total_duration_ns,
        "arithmetic_mean_duration_ns": total_duration_ns / len(timed_turns),
    }
    context = {
        "corpus_id": corpus.corpus_id,
        "corpus_version": PRESET_GAME_CORPUS_VERSION,
        "run_seed": corpus.run_seed,
        "num_players": corpus.num_players,
        "requested_game_count": result.batch_width,
        "game_indexes": list(game_indexes),
        "game_seeds": list(game_seeds),
        "jax_backend": jax.default_backend(),
        "jax_device": jax.devices()[0].device_kind,
        "hsm_enabled": hsm_enabled,
        "measurement": TIMING_MEASUREMENT,
    }
    return SelectedRolloutTimingReport(
        SelectedRolloutTimingSuccess(
            context,
            timed_turns,
            summary,
            _game_rows(result, corpus),
        )
    )
