"""Specify which behavioural-cloning measurements a run may publish."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from rl.training.configuration import normalized_training_config


def test_saved_cloning_sweep_keeps_its_objective_and_scheduled_self_play():
    """An archived cloning run cannot cross-play with a second trained actor."""
    # The old preset inherited a policy logging flag from the shared base.
    config = normalized_training_config(
        dict(
            DATASET_PATH="actions.safetensors",
            EVAL_SELF_PLAY_INTERVAL=5,
            TRAIN_POLICY=True,
            XP_LOGGING=True,
            HP_TUNE=True,
            SWEEP_FITNESS="best_val_acc",
        )
    )
    assert set(config["METRICS"]["eval"]) == {"best_val_acc", "self_play_score"}


def test_cloning_sweep_needs_a_published_objective():
    """Reject a sweep without its fitness score before contacting W&B."""
    # A silent training run can still choose checkpoints. A sweep needs the value.
    settings = {
        "EVAL_SELF_PLAY_INTERVAL": 5,
        "SWEEP_FITNESS": "best_val_acc",
        "METRICS": {},
    }
    normalized_training_config(settings)
    with pytest.raises(ValueError, match="SWEEP_FITNESS.*best_val_acc"):
        normalized_training_config(dict(settings, HP_TUNE=True))


def test_cloning_preset_reports_only_cloning_metrics():
    """Keep the default sweep fitness available without measuring PPO."""
    # Apply the Hydra overrides before the trial settings become immutable.
    root = Path(__file__).parents[4] / "src/rl/config"
    with initialize_config_dir(version_base=None, config_dir=str(root)):
        config = normalized_training_config(
            compose(config_name="bc", overrides=["HP_TUNE=true"])
        )
    assert config["METRICS"] == {
        "train": ["loss"],
        "eval": ["validation_non_noop_accuracy", "best_val_acc", "self_play_score"],
        "system": [],
    }


def test_cloning_only_prepares_games_for_an_epoch_that_will_run():
    """A short validation-only trial needs no deployment game budget."""
    from rl.metrics.cloning import EpochMetrics

    # The first scheduled self-play epoch lies beyond the last checkpoint.
    config = normalized_training_config(
        {
            "NUM_EPOCHS": 2,
            "EVAL_SELF_PLAY_INTERVAL": 5,
            "EVAL_NUM_GAMES": 0,
            "SAVE_PATH": "models",
            "METRICS": {"eval": ["validation_accuracy"]},
        }
    )
    assert EpochMetrics.for_run(config).make_evaluator(config) is None


def test_final_cloning_assessment_is_independent_of_the_training_schedule():
    """Allow a held-out assessment after training without periodic games."""
    from rl.metrics.selection import final_evaluation_config

    # Only training needs a self-play epoch. A selected checkpoint can be
    # deployed on the final deals without starting another training run.
    config = {
        # The inherited RL batch would overlap both ranges if it dealt games.
        "DATASET_PATH": "games",
        "SEED": 10,
        "NUM_ENVS": 1024,
        "EVAL_SELF_PLAY_INTERVAL": 0,
        "EVAL_GAME_SEED": 100,
        "EVAL_GAME_INDEX": 2,
        "EVAL_NUM_GAMES": 8,
        "FINAL_EVAL_GAME_SEED": 108,
        "METRICS": {"eval": ["best_val_acc", "self_play_score"]},
    }
    with pytest.raises(ValueError, match="self-play epoch"):
        normalized_training_config(dict(config))
    final = final_evaluation_config(config)
    assert final["METRICS"] == {"eval": ["self_play_score"]}
    assert final["EVAL_GAME_SEED"] == 108
    assert config["EVAL_GAME_SEED"] == 100
    with pytest.raises(ValueError, match="FINAL_EVAL_GAME_SEED"):
        final_evaluation_config(dict(config, FINAL_EVAL_GAME_SEED=107))


@pytest.mark.parametrize(
    "overrides",
    [
        {"METRICS": {"train": ["policy_entropy"]}},
        {"METRICS": {"eval": ["cross_play_score"]}},
        {"METRICS": {"eval": ["action_matrix"]}, "ENV_KWARGS": {"num_agents": 5}},
        {"EVAL_SELF_PLAY_INTERVAL": 0},
        {"HP_TUNE": True, "SWEEP_FITNESS": "best_sp_mean", "NUM_EPOCHS": 1},
    ],
)
def test_cloning_rejects_unavailable_measurements(overrides):
    """Fail at configuration time for missing evidence or impossible schedules.

    Args:
        overrides: Unsupported configuration to apply to a valid experiment.
    """
    # This trainer has one learned policy and a separate self-play schedule.
    settings = {
        "EVAL_SELF_PLAY_INTERVAL": 5,
        "METRICS": {"eval": ["best_sp_mean"]},
    }
    with pytest.raises(
        ValueError, match="METRICS|SWEEP_FITNESS|EVAL_SELF_PLAY_INTERVAL"
    ):
        normalized_training_config({**settings, **overrides})


@pytest.mark.jax
def test_validation_loss_needs_only_legal_logits_and_valid_labels():
    """Use the training objective for a requested validation loss."""
    import math

    import jax.numpy as jnp

    from rl.metrics.cloning import BatchMetrics

    # One equally likely choice contributes log(2). Ignore the padded label.
    metrics = BatchMetrics(frozenset({"loss"}))
    totals = metrics.accumulate(
        metrics.empty(),
        jnp.array([[[0.0, 0.0], [10.0, 0.0]]]),
        jnp.array([[0, 1]]),
        jnp.array([[True, False]]),
    )
    assert metrics.report(totals) == {"loss": pytest.approx(math.log(2))}


@pytest.mark.jax
def test_masked_cloning_reports_pool_actions_across_short_batches():
    """Count each valid action once and preserve the checkpoint-selection rule."""
    import jax.numpy as jnp

    from rl.metrics.cloning import BatchMetrics

    # The first batch gets one real action wrong and a no-op right. Ignore padding.
    metrics = BatchMetrics(
        frozenset({"accuracy", "non_noop_accuracy"}), checkpoint=True
    )
    totals = metrics.accumulate(
        metrics.empty(),
        jnp.array([[[0, 1, 0], [0, 0, 1], [0, 1, 0]]]),
        jnp.array([[0, 2, 1]]),
        jnp.array([[True, True, False]]),
    )
    # Both real actions in the second batch are correct.
    totals = metrics.accumulate(
        totals,
        jnp.array([[[0, 1, 0], [1, 0, 0]]]),
        jnp.array([[1, 0]]),
        jnp.array([[True, True]]),
    )
    assert metrics.report(totals) == {
        "accuracy": 0.75,
        "non_noop_accuracy": pytest.approx(2 / 3),
    }
    # Original best-model selection gives equal weight to each validation batch.
    assert metrics.checkpoint_accuracy(totals, batches=2) == 0.5
