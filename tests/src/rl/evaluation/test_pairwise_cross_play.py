"""Check how policy assignments become entries in a training cross-play matrix."""

import itertools

import numpy as np
import pytest

from rl.evaluation.cross_play import cross_play_rosters
from rl.metrics.episodes import score_matrix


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
    matrix = score_matrix([0, 11, 22, 33], scores, 4)
    np.testing.assert_array_equal(matrix, np.arange(4)[:, None] * 10 + np.arange(4))


def test_pairing_requires_a_second_policy():
    """Keep self-play off the list of mixed rosters."""
    # Repeating a sole policy across seats cannot provide cross-play evidence.
    assert cross_play_rosters(1, 5, pairwise=True) == []


def test_default_cross_play_still_uses_distinct_policies():
    """Keep the existing ordering used by standalone evaluation reports."""
    # Standalone analysis can still ask for the historical roster order.
    assert cross_play_rosters(4, 3) == list(itertools.permutations(range(4), 3))
    assert cross_play_rosters(4, 5) == []


@pytest.mark.jax
def test_multiplayer_preset_does_not_add_an_unbudgeted_partner_roster(tmp_path):
    """Changing the player count alone must not expand the evaluation budget.

    Args:
        tmp_path: Temporary directory for the training configuration.
    """
    import jax

    from rl.evaluation.cross_play import make_policy_evaluator
    from rl.training.training_setup import build_training_context, initialize_actor
    from tests.src.rl.training.test_training_modes import tiny_config

    # The ordinary learning curves are inherited by every player count.
    config = tiny_config(tmp_path, "ippo_maxent")
    config.update(ENV_KWARGS={"num_agents": 5}, EVAL_NUM_GAMES=2)
    config["METRICS"]["eval"] = ["self_play_score", "cross_play_score"]
    context = build_training_context(config, "self")
    actors = [
        initialize_actor(config, context.env, key, None, config["LR"])[0].params
        for key in jax.random.split(jax.random.PRNGKey(10), 2)
    ]
    assert set(make_policy_evaluator(config, 2)(actors)) == {"self_play_score"}


@pytest.mark.jax
def test_five_player_training_logs_four_by_four_scores(tmp_path, monkeypatch):
    """Check a real evaluation with more seats than policies on a single device.

    Args:
        tmp_path: Isolated location for the tiny trainer configuration.
        monkeypatch: Capture the evaluation figure locally.
    """
    import jax

    from rl.evaluation.cross_play import make_policy_evaluator
    from rl.metrics.reporting import publish
    from rl.training.training_setup import (
        build_learning_rate_schedule,
        build_training_context,
        initialize_actor,
    )
    from tests.src.rl.training.test_training_modes import tiny_config

    config = tiny_config(tmp_path, "ippo_maxent")
    config.update(
        ENV_KWARGS={"num_agents": 5}, TRAIN_PAIRWISE_XP=True, EVAL_NUM_GAMES=2
    )
    config["METRICS"] = {
        "eval": [
            "cross_play_matrix",
            "cross_play_score",
            "self_play_by_policy",
            "cross_play_by_pair",
        ]
    }
    context = build_training_context(config, "pairwise")
    schedule = build_learning_rate_schedule(config)
    # Supply four independent parameter trees even on a single-device test host.
    keys = jax.random.split(jax.random.PRNGKey(10), 4)
    actors = [
        initialize_actor(config, context.env, key, None, schedule)[0].params
        for key in keys
    ]
    # The same finished games populate both the optional figure and scalar curves.
    rows = []
    monkeypatch.setattr("wandb.log", rows.append)
    evaluate = make_policy_evaluator(config, len(actors))
    publish({"eval": evaluate(actors)}, 1, steps_per_update=6)
    assert len(rows) == 1
    metrics = rows[0]
    matrix = metrics["eval/cross_play_matrix"].axes[0].images[0].get_array()
    assert matrix.shape == (4, 4) and np.isfinite(matrix).all()
    for i, j in itertools.product(range(4), repeat=2):
        key = (
            f"self_play_by_policy/{i}" if i == j else f"cross_play_by_pair/{i}_with_{j}"
        )
        assert matrix[i, j] == metrics[f"eval/{key}"]
    assert metrics["eval/cross_play_score"] == pytest.approx(
        matrix[~np.eye(4, dtype=bool)].mean()
    )
