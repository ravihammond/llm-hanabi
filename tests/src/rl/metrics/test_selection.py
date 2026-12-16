"""Validate experiment metric choices before opening a training session."""

import pytest

from rl.training.configuration import normalized_training_config


def test_unknown_metric_is_rejected_before_training():
    """Identify an invalid output in the precise phase that requested it."""
    # A misspelled metric would otherwise waste a full experiment.
    with pytest.raises(ValueError, match="METRICS.eval.*self_paly_score"):
        normalized_training_config({"METRICS": {"eval": ["self_paly_score"]}})


def test_training_checks_hydra_overrides_before_creating_a_run(monkeypatch):
    """Apply metric overrides before any training or tracking can start.

    Args:
        monkeypatch: Supply a preset and a misspelled diagnostic on the CLI.
    """
    import sys

    from rl.training.train import main

    # The CLI should surface the same error as a frozen experiment.
    monkeypatch.setattr(
        sys, "argv", ["train", "ippo_maxent", "METRICS.train=[clip_faction]"]
    )
    with pytest.raises(ValueError, match="METRICS.train.*clip_faction"):
        main()


def test_cloning_cli_checks_overrides_before_loading_data(monkeypatch):
    """Check a cloning override against the supervised metric names.

    Args:
        monkeypatch: Replace the command line for a single invocation.
    """
    import sys

    from rl.training.bc import main

    # Cloning has a fixed preset and accepts overrides immediately after it.
    monkeypatch.setattr(sys, "argv", ["bc", "METRICS.train=[policy_entropy]"])
    with pytest.raises(ValueError, match="METRICS.train.*policy_entropy"):
        main()


@pytest.mark.parametrize("source", ["--resume", "--config-file"])
def test_frozen_runs_reject_metric_overrides(monkeypatch, source):
    """Never silently discard a changed metric list on a frozen run.

    Args:
        monkeypatch: Replace the command line for the parser.
        source: An existing run directory or resolved YAML file.
    """
    import sys

    from rl.training import bc, train

    # Reject incompatible arguments before trying to open the frozen settings.
    monkeypatch.setattr(sys, "argv", ["run", source, "saved", "METRICS.eval=[]"])
    for command in (bc, train):
        with pytest.raises(SystemExit) as error:
            command.parse_args()
        assert error.value.code == 2


def test_final_assessment_checks_hydra_choices_before_loading_weights(monkeypatch):
    """Use the same metric vocabulary for a final assessment of an OBL run.

    Args:
        monkeypatch: Supply a deployment experiment and one invalid override.
    """
    import sys

    from rl.evaluation.eval import main

    # The preset has no checkpoint folder. Invalid names must fail first.
    monkeypatch.setattr(sys, "argv", ["eval", "obl", "METRICS.eval=[hsm_violation]"])
    with pytest.raises(ValueError, match="METRICS.eval.*hsm_violation"):
        main()


@pytest.mark.parametrize(
    "settings",
    [
        {"TRAIN_POLICY": False, "TRAIN_BELIEF_MODEL": False},
        {"TRAIN_POLICY": True, "TRAIN_BELIEF_MODEL": True},
        {"BEHAVIORAL_CLONING_FOLDER": "actor", "KL_COEF": 0.25, "OBL": True},
        {
            "BEHAVIORAL_CLONING_FOLDER": "actor",
            "KL_COEF": 0.25,
            "TRAIN_BELIEF_MODEL": True,
        },
    ],
)
def test_experiments_require_one_compatible_learner(settings):
    """Reject contradictory optimizers before any networks are loaded.

    Args:
        settings: Training flags that cannot form one learning iteration.
    """
    # HDR has a frozen reference actor and never initializes a belief model.
    with pytest.raises(ValueError, match="TRAIN_POLICY|HDR"):
        normalized_training_config(settings)


@pytest.mark.parametrize(
    "metrics",
    [
        ["clip_fraction"],
        {"evaluation": []},
        {"eval": "self_play_score"},
        {"train": ["policy_entropy", "policy_entropy"]},
        {"system": [None]},
        {"train": ["violation_rate"]},
        {"eval": ["hsm_violation"]},
    ],
)
def test_invalid_selections_cannot_be_frozen(metrics):
    """Catch malformed or unsupported requests while preparing an experiment.

    Args:
        metrics: One incompatible declaration for an ordinary policy run.
    """
    # Each case must surface the configuration error before any tracing or I/O.
    with pytest.raises(ValueError, match="METRICS"):
        normalized_training_config({"METRICS": metrics})


def test_presets_choose_metrics_for_the_network_being_trained():
    """Keep the default dashboard small and avoid measuring dummy networks."""
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    # Load the shipped presets through the same interface as a command-line run.
    path = Path(__file__).parents[4] / "src/rl/config"
    with initialize_config_dir(version_base=None, config_dir=str(path)):
        policy = normalized_training_config(compose(config_name="ippo_maxent"))
        belief = normalized_training_config(compose(config_name="belief"))
        hsm = normalized_training_config(compose(config_name="ippo_maxent_hsm_rcpo"))
    assert policy["METRICS"] == {
        "train": ["policy_entropy", "value_loss", "clip_fraction"],
        "eval": ["self_play_score", "cross_play_score"],
        "system": ["steps_per_second"],
    }
    assert belief["METRICS"]["train"] == ["belief_loss"]
    assert belief["METRICS"]["eval"] == []
    assert hsm["METRICS"]["eval"] == []
    assert {"constraint_multiplier", "constraint_objective", "violation_rate"} <= set(
        hsm["METRICS"]["train"]
    )


@pytest.mark.parametrize(
    "settings, phase, name",
    [
        ({"TRAIN_BELIEF_MODEL": True}, "train", "value_loss"),
        ({"TRAIN_BELIEF_MODEL": True}, "eval", "self_play_score"),
        ({"TRAIN_BELIEF_MODEL": True}, "system", "evaluation_seconds"),
        ({"BEHAVIORAL_CLONING_FOLDER": "weights"}, "train", "bc_kl_loss"),
        ({"EVAL_PARTNERS": []}, "eval", "held_out_score"),
        ({"ENV_KWARGS": {"num_agents": 5}}, "eval", "action_matrix"),
        ({"ENV_KWARGS": {"num_agents": 2, "hand_size": 4}}, "eval", "action_matrix"),
        ({"ENV_KWARGS": {"num_agents": 2, "num_colors": 4}}, "eval", "action_matrix"),
        ({"ENV_KWARGS": {"num_agents": 2, "num_ranks": 4}}, "eval", "action_matrix"),
        ({"ENV_KWARGS": {"num_agents": 2, "num_moves": 20}}, "eval", "action_matrix"),
        ({"TRAIN_PAIRWISE_XP": "false"}, "eval", "cross_play_score"),
        ({"GREEDY_EVAL": "false"}, "eval", "self_play_score"),
        ({"num_test_envs": 2, "GREEDY_EVAL": False}, "eval", "self_play_score"),
        ({"EVAL_NUM_GAMES": 0}, "eval", "self_play_score"),
        ({"EVAL_GAME_SEED": 12, "SEED": 10, "NUM_ENVS": 3}, "eval", "self_play_score"),
    ],
)
def test_incompatible_experiment_cannot_request_measurement(settings, phase, name):
    """Fail before creating policies for unsupported or overlapping games.

    Args:
        settings: Experiment dimensions incompatible with the measurement.
        phase: Phase that would have reported the invalid measurement.
        name: Requested measurement.
    """
    # The same check runs for the CLI and fully composed pipeline stages.
    with pytest.raises(ValueError, match="METRICS|EVAL_"):
        normalized_training_config(dict(settings, METRICS={phase: [name]}))


def test_frozen_pre_selection_configs_keep_only_their_requested_score_workload():
    """Respect old evaluation budgets unless an explicit selection replaces them."""
    # A legacy policy that omitted XP has no implicit optional measurements.
    assert normalized_training_config({"XP_LOGGING": False})["METRICS"] == {}
    enabled = normalized_training_config({"XP_LOGGING": True, "TRAIN_POLICY": True})
    assert enabled["METRICS"] == {"eval": ["self_play_score", "cross_play_score"]}

    # Old multiplayer configs must not silently pay for new pairwise games.
    original = {
        "XP_LOGGING": True,
        "TRAIN_POLICY": True,
        "ENV_KWARGS": {"num_agents": 5},
    }
    assert normalized_training_config(original)["METRICS"] == {
        "eval": ["self_play_score"]
    }
    assert (
        normalized_training_config({"METRICS": {}, "XP_LOGGING": True})["METRICS"] == {}
    )


@pytest.mark.parametrize(
    "settings, games",
    [
        ({}, 10),
        ({"DATASET_PATH": "sample", "DEBUG_EVAL_NUM_ROLLOUTS": 4}, 4),
        ({"num_test_envs": 16, "DEBUG_EVAL_NUM_ROLLOUTS": 4}, 16),
    ],
)
def test_evaluation_range_preserves_the_debug_workload(settings, games):
    """Keep a short debug run from expanding into a full evaluation.

    Args:
        settings: Older policy, cloning or recurrent checkpoint settings.
        games: Original number of games for each roster.
    """
    from rl.metrics.selection import evaluation_range

    # Recurrent HDR always budgets its own fixed checkpoint games.
    config = dict(settings, DEBUG_EVAL=True, EVAL_GAME_SEED=20, EVAL_NUM_GAMES=5000)
    assert evaluation_range(config) == (20, games)


@pytest.mark.parametrize("interval", [0, -1, False, 1.5])
def test_reporting_interval_must_be_a_positive_update_count(interval):
    """Catch invalid reporting periods before freezing the experiment.

    Args:
        interval: An invalid number of optimizer updates.
    """
    # The same rule applies to the ordinary and recurrent PPO commands.
    with pytest.raises(ValueError, match="LOG_INTERVAL"):
        normalized_training_config({"LOG_INTERVAL": interval})
