"""Integration coverage for the two HDR commands and their training modes."""

from pathlib import Path

import jax
import pytest
import wandb
from hydra import compose, initialize_config_dir
from ml_collections import ConfigDict
from omegaconf import OmegaConf

from rl.training import train
from rl.training.hdr import ippo_hdr, ippo_hdr_ah2ac2
from tests.src.rl.models.checkpoint_test_support import FIXTURE_CHECKPOINT_DIR


@pytest.mark.parametrize("trainer", [ippo_hdr, ippo_hdr_ah2ac2])
def test_hdr_rejects_legacy_mode_before_loading_models(trainer):
    """Reject unsupported training settings before reading checkpoint paths.

    Args:
        trainer: Standard or recurrent HDR command module.
    """
    # A stale experiment should name the obsolete setting even without a model.
    config = ConfigDict({"VERIFIER_TYPE": "legacy-h-group-flat"})
    with pytest.raises(ValueError, match="VERIFIER_TYPE"):
        if trainer is ippo_hdr:
            trainer.make_train(config, "hdr", "hdr")
        else:
            trainer.make_train(config)


def _hdr_config(tmp_path):
    """Compose the shipped HDR preset for one update against a frozen policy.

    Args:
        tmp_path: Directory receiving the trainable policy checkpoint.

    Returns:
        Resolved HDR settings using the two-player fixture's network dimensions.
    """
    # Use only the frozen policy's weights. The HDR preset owns the training mode.
    config_dir = Path(__file__).resolve().parents[4] / "src" / "rl" / "config"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        config = OmegaConf.to_container(compose(config_name="ippo_hdr"), resolve=True)
    config.update(
        BEHAVIORAL_CLONING_FOLDER=str(FIXTURE_CHECKPOINT_DIR),
        RNN=False,
        LAYER_WIDTH=16,
        NUM_RNN_LAYERS=1,
        NUM_FF_LAYERS=1,
        NUM_ENVS=2,
        NUM_STEPS=2,
        TOTAL_TIMESTEPS=4,
        NUM_MINIBATCHES=1,
        UPDATE_EPOCHS=1,
        LOG_INTERVAL=1,
        SAVE_PATH=str(tmp_path),
        WANDB_MODE="disabled",
        METRICS={"train": ["value_loss", "total_loss", "bc_kl_loss", "env_reward"]},
    )
    return config


def test_hdr_requires_a_frozen_policy_objective(tmp_path):
    """Prevent the dedicated HDR command from silently training ordinary PPO.

    Args:
        tmp_path: Directory reserved for the experiment.
    """
    # A frozen YAML file can accidentally omit the loss coefficient.
    config = _hdr_config(tmp_path)
    del config["KL_COEF"]
    config["METRICS"] = {}
    with pytest.raises(ValueError, match="KL_COEF"):
        ippo_hdr.make_train(config, "hdr", "hdr")


@pytest.mark.jax
@pytest.mark.parametrize("trainer", [ippo_hdr, train])
def test_plain_hdr_trains_a_new_actor_against_the_frozen_policy(
    tmp_path, monkeypatch, trainer
):
    """An all-KL update trains a fresh actor from a fixed checkpoint.

    Args:
        tmp_path: Directory receiving the trainable policy checkpoint.
        monkeypatch: Fixture for capturing external tracking output.
        trainer: Dedicated HDR entry point or the pipeline's shared runner.
    """
    # Isolate the KL term to ensure removing other losses preserves its contribution.
    config = _hdr_config(tmp_path)
    config["KL_COEF"] = 1.0
    metrics = {}
    monkeypatch.setattr(wandb, "log", metrics.update)
    operation = trainer.make_train(config, "hdr", "hdr")
    config["METRICS"]["train"].clear()
    result = operation(jax.random.PRNGKey(10))

    # The selected diagnostics and reference policy belong to this experiment.
    runner, completed = result["update_states"]
    assert int(runner.actor.step[0]) == int(completed[0]) == 1
    assert (tmp_path / "hdr_seed_0.safetensors").exists()
    assert metrics["train/bc_kl_loss"] > 0
    assert metrics["train/total_loss"] == pytest.approx(metrics["train/bc_kl_loss"])
    assert not any("conv" in key.lower() or "hsm" in key.lower() for key in metrics)


@pytest.mark.jax
def test_hdr_fixed_penalty_updates_values_and_reports_raw_scores(tmp_path, monkeypatch):
    """The fixed HSM penalty reaches the critic while scoring stays physical.

    Args:
        tmp_path: Directory receiving the trainable policy checkpoint.
        monkeypatch: Fixture for capturing external tracking output.
    """
    # With zero discount the critic targets equal the immediate training rewards.
    config = _hdr_config(tmp_path)
    config["METRICS"]["train"].append("hsm_violation")
    config.update(
        VERIFIER_TYPE="h-group",
        REWARD_SHAPING_MODE="adaptive_constraint",
        CONSTRAINT_CONTROLLER="fixed_lambda",
        INITIAL_LAMBDA=10.0,
        NUM_STEPS=1,
        TOTAL_TIMESTEPS=2,
        GAMMA=0.0,
    )
    metrics = {}
    monkeypatch.setattr(wandb, "log", metrics.update)
    operation = ippo_hdr.make_train(config, "hdr", "hdr")
    result = operation(jax.random.PRNGKey(10))

    # On the first deal the seeded actor blindly plays a one. Hanabi awards a
    # point while the HSM penalizes both players, making the critic error large.
    assert int(result["update_states"][1][0]) == 1
    assert metrics["train/hsm_violation"] >= 0.5
    assert metrics["train/env_reward"] == pytest.approx(0.5)
    assert metrics["train/value_loss"] > 10
    assert metrics["train/bc_kl_loss"] > 0
