"""Compare complete HDR runs with runs continued on another allocation."""

import shutil
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import pytest
import wandb
import yaml
from jaxmarl.wrappers.baselines import load_params, save_params
from ml_collections import ConfigDict
from omegaconf import OmegaConf

from rl.training.hdr import ippo_hdr, ippo_hdr_ah2ac2
from tests.src.rl.models.checkpoint_test_support import FIXTURE_CHECKPOINT_DIR
from tests.src.rl.training.test_hdr_modes import _hdr_config
from tests.src.rl.training.training_test_support import (
    capture_reports,
    compare_training_states,
)


@pytest.mark.jax
def test_hdr_resumes_without_the_frozen_policy_files(tmp_path, monkeypatch):
    """Resume at the second update with the same games and frozen KL reference.

    Args:
        tmp_path: Independent run directories and an expendable partner checkpoint.
        monkeypatch: Command-line and allocation settings for the real trainer.
    """
    # Keep the schedule identical, even when the first allocation is very short.
    partner = shutil.copytree(FIXTURE_CHECKPOINT_DIR, tmp_path / "partner")
    destination = tmp_path / "resumed"
    config = _hdr_config(tmp_path / "continuous")
    config.update(BEHAVIORAL_CLONING_FOLDER=str(partner), TOTAL_TIMESTEPS=8)
    uninterrupted = ippo_hdr.single_run(dict(config))

    # Give the second allocation only the run directory, including its saved state.
    monkeypatch.chdir(tmp_path)
    config["SAVE_PATH"] = destination.name
    frozen = tmp_path / "experiment.yaml"
    frozen.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("HANABI_STOP_AFTER", "1")
    monkeypatch.setattr(sys, "argv", ["ippo_hdr", "--config-file", str(frozen)])
    early = ippo_hdr.main()
    assert int(early["update_states"][1][0]) == 1

    shutil.rmtree(partner)
    monkeypatch.chdir(tmp_path / "continuous")
    monkeypatch.delenv("HANABI_STOP_AFTER")
    monkeypatch.setattr(sys, "argv", ["ippo_hdr", "--resume", str(destination)])
    resumed = ippo_hdr.main()
    assert int(resumed["update_states"][1][0]) == 2
    compare_training_states(uninterrupted, resumed)
    assert (destination / "IPPO_HDR_2P_seed_0.safetensors").is_file()


def _recurrent_experiment(tmp_path):
    """Create a small recurrent policy and its original BC configuration.

    Args:
        tmp_path: Workspace for the temporary BC checkpoint and its settings.

    Returns:
        The recurrent HDR preset with a two-update horizon and matching actor.
    """
    # Let JAXMARL supply the exact action and observation shapes for this roster.
    game = jaxmarl.make("hanabi", num_agents=2)
    agent = game.agents[0]
    actions = int(game.action_space(agent).n)
    width = int(np.prod(game.observation_space(agent).shape))
    actor = ippo_hdr_ah2ac2.ActorLstm([8], [8], [], actions, 0.0, "relu")
    inputs = (jnp.zeros((1, 2, width)), jnp.zeros((1, 2)))
    params = actor.init(jax.random.PRNGKey(0), actor.initialize_carry(2), inputs)

    # These files will be unavailable when the next allocation starts.
    partner = tmp_path / "partner"
    partner.mkdir()
    save_params(params["params"], str(partner / "actor.safetensors"))
    network = dict(
        seed=10,
        preprocessing_features=[8],
        lstm_features=[8],
        postprocessing_features=[],
        action_dim=actions,
        dropout=0.0,
        act_fn="relu",
    )
    OmegaConf.save(network, partner / "actor.yaml")
    config_dir = Path(__file__).resolve().parents[4] / "src/rl/config"
    settings = OmegaConf.load(config_dir / "ippo_hdr_ah2ac2.yaml")
    settings.network.update(
        weights_checkpoint_path=str(partner / "actor.safetensors"),
        config_checkpoint_path=str(partner / "actor.yaml"),
        critic_features=8,
    )
    settings.update(
        total_timesteps=8,
        num_envs=2,
        num_test_envs=2,
        num_steps=2,
        num_minibatches=1,
        update_epochs=1,
        wandb_mode="disabled",
        save_path=str(tmp_path / "full"),
        save_last_policy=True,
    )
    return settings


def _run_recurrent(monkeypatch, config=None):
    """Run a recurrent allocation while observing the public tracking rows.

    Args:
        monkeypatch: Capture the external W&B service calls.
        config: Configured experiment, or None to use command-line arguments.

    Returns:
        The final training state and the published rows in order.
    """
    # Borrow the local connection for this allocation only.
    with capture_reports(monkeypatch) as reports:
        result = ippo_hdr_ah2ac2.main(config)
    return result, reports


def test_recurrent_checkpoint_selection_requires_independent_deals():
    """Keep selection games separate even when their scores stay private."""
    # Greedy scores still determine which weights the runner exports.
    config_dir = Path(__file__).resolve().parents[4] / "src/rl/config"
    preset = OmegaConf.load(config_dir / "ippo_hdr_ah2ac2.yaml")
    config = ConfigDict(OmegaConf.to_container(preset))
    config.update(seed=10, EVAL_GAME_SEED=11, METRICS={})
    with pytest.raises(ValueError, match="EVAL_GAME_SEED"):
        ippo_hdr_ah2ac2.make_train(config)


@pytest.mark.jax
def test_recurrent_evaluation_selection_is_frozen_at_setup(tmp_path, monkeypatch):
    """Keep the recorded measurements aligned with the compiled evaluator.

    Args:
        tmp_path: Directory for the small reference network.
        monkeypatch: Collect external reports locally.
    """
    from rl.game.game_seed import keys_from_game_seed_range

    # Prepare the same network and input keys as the recurrent command.
    settings = _recurrent_experiment(tmp_path)
    network = OmegaConf.load(settings.network.config_checkpoint_path)
    settings.network.update(network)
    settings.update(seed=network.seed, save_path=None, total_timesteps=4)
    config = ConfigDict(OmegaConf.to_container(settings, resolve=True))
    config.METRICS.eval = ["self_play_score"]
    train = ippo_hdr_ah2ac2.make_train(config)

    # Reusing the launcher's list for another run must not change this report.
    config.METRICS.eval.clear()
    rows = []
    monkeypatch.setattr(wandb, "log", rows.append)
    train(
        jax.random.PRNGKey(config.seed),
        keys_from_game_seed_range(config.seed, config.num_envs),
        keys_from_game_seed_range(config.EVAL_GAME_SEED, config.num_test_envs),
    )
    assert [set(row) for row in rows] == [
        {"eval/self_play_score", "UpdateStep", "environment_steps"}
    ]


@pytest.mark.jax
def test_exported_recurrent_actor_plays_independent_final_games(
    tmp_path, monkeypatch, capsys
):
    """Evaluate an exported recurrent HDR policy without the reference actor.

    Args:
        tmp_path: Temporary reference and exported model directories.
        monkeypatch: Capture the external tracking boundary.
        capsys: Read only the final assessment output.
    """
    from rl.evaluation.eval import evaluate

    # The paired YAML contains the trained network dimensions. Keep just the
    # selected checkpoint, as a run may export both recent and best policies.
    settings = _recurrent_experiment(tmp_path)
    settings.total_timesteps = 4
    # A new learner can reuse the original actor's seed for validation only.
    settings.seed = 42
    settings.EVAL_GAME_SEED = 10
    _run_recurrent(monkeypatch, settings)
    checkpoint = next((tmp_path / "full").glob("recent_*.safetensors"))
    config = OmegaConf.to_container(OmegaConf.load(checkpoint.with_suffix(".yaml")))
    assert config["seed"] == 42
    assert config["network"]["seed"] == 10
    selected = tmp_path / "selected"
    selected.mkdir()
    shutil.copy(checkpoint, selected)
    shutil.rmtree(tmp_path / "partner")
    config.update(
        ACTOR_CRITIC_FOLDER=str(selected),
        FINAL_EVAL_GAME_SEED=2_000_000,
        METRICS={"eval": ["games_completed", "self_play_score", "evaluated_update"]},
    )

    # The final test has no learning update or model-selection side effects.
    capsys.readouterr()
    evaluate(config)
    output = capsys.readouterr().out
    assert "eval/games_completed=2" in output
    assert "eval/self_play_score=" in output
    assert "evaluated_update" not in output


@pytest.mark.jax
def test_recurrent_hdr_reports_only_selected_measurements_per_period(
    tmp_path, monkeypatch
):
    """Publish greedy scores after a full block and its partial final block.

    Args:
        tmp_path: Temporary model and run directory.
        monkeypatch: Capture the public W&B stream.
    """
    # Three four-step updates leave one update after the first report.
    settings = _recurrent_experiment(tmp_path)
    settings.update(
        total_timesteps=12, LOG_INTERVAL=2, METRICS={"eval": ["self_play_score"]}
    )
    result, reports = _run_recurrent(monkeypatch, settings)

    # No objective terms, timers, or per-step records leak into this stream.
    assert int(result["update_steps"]) == 3
    assert [set(row) for row in reports] == [
        {"eval/self_play_score", "UpdateStep", "environment_steps"},
        {"eval/self_play_score", "UpdateStep", "environment_steps"},
    ]
    assert [row["UpdateStep"] for row in reports] == [2, 3]
    assert [row["environment_steps"] for row in reports] == [8, 12]
    assert all(0 <= row["eval/self_play_score"] <= 25 for row in reports)


@pytest.mark.jax
def test_recurrent_episode_diagnostics_leave_checkpoint_choice_unchanged(
    tmp_path, monkeypatch
):
    """Omit incomplete returns and preserve checkpoints without public scores.

    Args:
        tmp_path: Two destinations sharing one frozen actor.
        monkeypatch: Capture W&B reports from both experiments.
    """
    # Two turns cannot use all three lives or complete an ordinary game.
    config = _recurrent_experiment(tmp_path)
    config.total_timesteps = 4
    config.METRICS = {
        "train": ["env_reward", "episodes_completed", "episode_return_mean"],
        "system": ["steps_per_second", "evaluation_seconds", "remaining_hours"],
    }
    measured, reports = _run_recurrent(monkeypatch, config)
    assert len(reports) == 1
    assert reports[0]["train/episodes_completed"] == 0
    assert "train/episode_return_mean" not in reports[0]
    assert 0 <= reports[0]["train/env_reward"] <= 1
    assert reports[0]["system/steps_per_second"] > 0
    assert reports[0]["system/evaluation_seconds"] > 0
    assert reports[0]["system/remaining_hours"] == 0

    # An empty report still allows the best and recent checkpoint exports.
    config.METRICS = {}
    config.save_path = str(tmp_path / "silent")
    silent, reports = _run_recurrent(monkeypatch, config)
    assert reports == []
    assert not hasattr(silent["runner_state"].games, "episode_lengths")
    compare_training_states(measured, silent)
    measured_policy = next((tmp_path / "full").glob("recent_*.safetensors"))
    silent_policy = next((tmp_path / "silent").glob("recent_*.safetensors"))
    assert silent_policy.name == measured_policy.name
    compare_training_states(
        load_params(str(measured_policy)), load_params(str(silent_policy))
    )


@pytest.mark.jax
def test_recurrent_hdr_resumes_the_post_update_policy_and_best_score(
    tmp_path, monkeypatch
):
    """Preserve recurrent memory, optimizer progress and the greedy score record.

    Args:
        tmp_path: Local checkpoints, settings and independent runs.
        monkeypatch: The planned allocation stop and resume command.
    """
    # Use the same actor, evaluation deals and two-update decay schedule.
    config = _recurrent_experiment(tmp_path)
    config.METRICS = {
        "train": ["policy_entropy", "value_loss", "bc_kl_loss", "clip_fraction"],
        "eval": ["evaluated_update", "bomb_out_rate"],
    }
    OmegaConf.set_struct(config, True)
    full, reports = _run_recurrent(monkeypatch, config)

    # The exported actor is the one that played the games before update two.
    assert len(reports) == 1
    assert reports[0]["UpdateStep"] == 2
    assert reports[0]["eval/evaluated_update"] == 1
    assert 0 <= reports[0]["eval/bomb_out_rate"] <= 1
    assert "eval/self_play_score" not in reports[0]
    assert reports[0]["train/policy_entropy"] > 0
    assert reports[0]["train/value_loss"] > 0
    assert reports[0]["train/bc_kl_loss"] > 0
    assert reports[0]["train/clip_fraction"] == 0
    destination = tmp_path / "resumed"
    monkeypatch.chdir(tmp_path)
    config.save_path = destination.name
    monkeypatch.setenv("HANABI_STOP_AFTER", "1")
    experiment = tmp_path / "recurrent.yaml"
    OmegaConf.save(config, experiment)
    monkeypatch.setattr(
        sys, "argv", ["ippo_hdr_ah2ac2", "--config-file", str(experiment)]
    )
    early, pending = _run_recurrent(monkeypatch)
    assert pending == []
    assert int(early["runner_state"][0].step) == 1

    # Simulate a later killed writer leaving only one half of its recent export.
    next(destination.glob("recent_*.yaml")).unlink()
    shutil.rmtree(tmp_path / "partner")
    monkeypatch.chdir(tmp_path / "full")
    monkeypatch.delenv("HANABI_STOP_AFTER")
    monkeypatch.setattr(sys, "argv", ["ippo_hdr_ah2ac2", "--resume", str(destination)])
    resumed, after_restart = _run_recurrent(monkeypatch)
    assert after_restart == reports
    assert int(resumed["runner_state"][0].step) == 2
    compare_training_states(full, resumed)
    expected = sorted(path.name for path in (tmp_path / "full").glob("*.safetensors"))
    assert expected
    assert sorted(path.name for path in destination.glob("*.safetensors")) == expected
    for filename in expected:
        assert (destination / filename).with_suffix(".yaml").exists()

    # Recovery continues from the second update, but the recent export still
    # matches the first update's weights that produced the evaluation record.
    recent = next(destination.glob("recent_*.safetensors"))
    compare_training_states(early["runner_state"][0].params, load_params(str(recent)))
