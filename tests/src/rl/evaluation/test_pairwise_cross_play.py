"""Check how policy assignments become entries in a training cross-play matrix."""

import itertools

import numpy as np
import pytest

from rl.evaluation.cross_play import cross_play_rosters
from rl.evaluation.evaluation_plots import _score_matrix


@pytest.mark.parametrize("players", [2, 3, 4, 5])
def test_four_policy_matrix(players):
    """Place the focal policy on rows and all its partners on columns.

    Args:
        players: Number of seats at the Hanabi table.
    """
    rosters = cross_play_rosters(4, players, pairwise=True)
    assert len(rosters) == 12
    assert all(len(team) == players and len(set(team[1:])) == 1 for team in rosters)

    # Encode the two policy indices in each score to detect transposed matrices.
    scores = [10 * team[0] + team[1] for team in rosters]
    matrix = _score_matrix([0, 11, 22, 33], scores, 4)
    np.testing.assert_array_equal(matrix, np.arange(4)[:, None] * 10 + np.arange(4))


def test_pairing_requires_a_second_policy():
    """Keep self-play off the list of mixed rosters."""
    assert cross_play_rosters(1, 5, pairwise=True) == []


def test_default_cross_play_still_uses_distinct_policies():
    """Keep the existing ordering used by standalone evaluation reports."""
    assert cross_play_rosters(4, 3) == list(itertools.permutations(range(4), 3))
    assert cross_play_rosters(4, 5) == []


@pytest.mark.jax
def test_five_player_training_logs_four_by_four_scores(tmp_path, monkeypatch):
    """Check a real evaluation with more seats than policies on a single device.

    Args:
        tmp_path: Isolated location for the tiny trainer configuration.
        monkeypatch: Capture the evaluation figure locally.
    """
    import jax

    from rl.training import training_evaluation as evaluation
    from rl.training.training_setup import (
        build_learning_rate_schedule,
        build_training_context,
        initialize_actor,
    )
    from tests.src.rl.training.test_training_modes import tiny_config

    config = tiny_config(tmp_path, "ippo_maxent")
    config.update(ENV_KWARGS={"num_agents": 5}, TRAIN_PAIRWISE_XP=True, EVAL_NUM_GAMES=2)
    context = build_training_context(config, "pairwise", "pairwise")
    schedule = build_learning_rate_schedule(config)
    # Supply four independent parameter trees even on a single-device test host.
    keys = jax.random.split(jax.random.PRNGKey(10), 5)
    actors = [
        initialize_actor(config, context.env, key, None, schedule)[0].params
        for key in keys[:4]
    ]
    figures, metrics = {}, {}
    monkeypatch.setattr(evaluation, "record_metrics", figures.update)
    evaluation.log_policy_scores(dict(config, NUM_GPUS=4), keys[4], actors, 1, metrics)

    matrix = figures["All/XP_Matrix"].axes[0].images[0].get_array()
    assert matrix.shape == (4, 4) and np.isfinite(matrix).all()
    for i, j in itertools.product(range(4), repeat=2):
        key = f"SelfPlay/{i}" if i == j else f"CrossPlay/{i}_with_{j}"
        assert matrix[i, j] == metrics[key]
    assert metrics["Avg XP"] == pytest.approx(matrix[~np.eye(4, dtype=bool)].mean())
