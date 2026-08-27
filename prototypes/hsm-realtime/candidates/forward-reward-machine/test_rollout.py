"""Integration tests for reward-machine preset rollouts and timing records."""

from __future__ import annotations

import csv
import json

import pytest

from obl.obl_train.conventions.h_group.profiler.trusted_preset_games import (
    load_trusted_preset_games,
)
from rollout import (
    execute_scalar_rollouts,
    execute_width_two_rollout,
    summarize_scalar_csv,
)


@pytest.mark.jax
def test_scalar_rollout_completes_game_and_saves_turn_csv(tmp_path) -> None:
    """One preset game produces an inspectable action-weighted raw record."""

    game = load_trusted_preset_games(1)[0]
    csv_path = tmp_path / "scalar-turns.csv"

    result = execute_scalar_rollouts((game,), csv_path=csv_path, route_capacity=64)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    summary = summarize_scalar_csv(csv_path)

    assert result.completed_game_indexes == (game.game_index,)
    assert result.reward_summary_logical_bytes_per_lane > 0
    assert len(rows) == len(game.canonical_action_ids)
    assert [int(row["selected_action_id"]) for row in rows] == list(
        game.canonical_action_ids
    )
    assert all(float(row["elapsed_seconds"]) >= 0.0 for row in rows)
    assert all(
        not (row["follows"] == "True" and row["violates"] == "True") for row in rows
    )
    assert summary["row_count"] == len(rows)
    assert summary["reward_counts"]["follow"] + summary["reward_counts"][
        "violation"
    ] + summary["reward_counts"]["unknown"] == len(rows)


@pytest.mark.jax
def test_width_two_rollout_records_one_synchronized_duration_per_turn(tmp_path) -> None:
    """Parallel timing observes whole-batch calls and masks a completed lane."""

    games = load_trusted_preset_games(2)
    csv_path = tmp_path / "parallel-width-two-turns.csv"

    result = execute_width_two_rollout(games, csv_path=csv_path, route_capacity=64)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert result.game_indexes == tuple(game.game_index for game in games)
    assert result.physical_batch_width == 2
    assert len(rows) == max(len(game.canonical_action_ids) for game in games)
    assert [int(row["global_turn"]) for row in rows] == list(range(len(rows)))
    assert all(float(row["elapsed_seconds"]) >= 0.0 for row in rows)
    assert all(int(row["batch_width"]) == 2 for row in rows)
    shorter = min(range(2), key=lambda lane: len(games[lane].canonical_action_ids))
    after_shorter = rows[len(games[shorter].canonical_action_ids) :]
    assert all(shorter not in json.loads(row["active_lanes"]) for row in after_shorter)
