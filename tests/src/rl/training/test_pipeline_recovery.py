"""Exercise the pipeline's distinction between partial and finished stages."""

from pathlib import Path
import sys

import pytest
import yaml

from rl.pipelines import pipeline_train


def _pipeline(tmp_path, monkeypatch):
    """Point the training command at a fresh two-stage pipeline.

    Args:
        tmp_path: Private root for the pipeline settings and checkpoint files.
        monkeypatch: Supplies the pipeline command arguments.

    Returns:
        The pipeline's run directory.
    """
    # Keep the public stage labels and use one level of the production pipeline.
    root = Path(__file__).resolve().parents[4] / "src/rl/pipeline_configs"
    settings = yaml.safe_load((root / "obl.yaml").read_text())
    settings.update(models_root=str(tmp_path), num_levels=1, resume=True)
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(settings))
    monkeypatch.setattr(sys, "argv", ["pipeline_train", str(path), "--dry-run"])
    return tmp_path / settings["run_name"]


def test_pipeline_skips_only_completed_stages(tmp_path, monkeypatch, capsys):
    """Recover a partial policy stage even if it has exported weights.

    Args:
        tmp_path: Root for the interrupted pipeline.
        monkeypatch: Supplies the CLI settings.
        capsys: Captures the planned operations.
    """
    # Both stages exported weights, but only the belief stage finished training.
    root = _pipeline(tmp_path, monkeypatch)
    pipeline_train.main()
    capsys.readouterr()
    for stage in ("BM_L0", "OBL_L1"):
        directory = root / stage
        (directory / "example.safetensors").touch()
        (directory / "recovery").mkdir()
        (directory / "recovery/run.json").write_text("{}")
    (root / "BM_L0/recovery/complete").write_text("done\n")

    pipeline_train.main()
    plan = capsys.readouterr().out
    assert "SKIP" in plan and "BM_L0" in plan
    assert f"--resume {root / 'OBL_L1'}" in plan


def test_resume_preserves_legacy_exports_and_settings(tmp_path, monkeypatch):
    """Keep an older stage without recovery metadata out of the launch plan.

    Args:
        tmp_path: Root containing the original model and its settings.
        monkeypatch: Supplies the CLI settings and captures planned launches.
    """
    root = _pipeline(tmp_path, monkeypatch)
    stage = root / "BM_L0"
    stage.mkdir(parents=True)
    (stage / "model.safetensors").write_bytes(b"existing weights")
    settings = stage / "pipeline_config.yaml"
    settings.write_text("original: true\n")

    # Even a dry run used to rewrite the old stage's settings before execution.
    launches = []
    monkeypatch.setattr(
        pipeline_train, "run_step", lambda step, *a, **kw: launches.append(step["name"])
    )
    pipeline_train.main()
    assert launches == ["OBL_L1"]
    assert settings.read_text() == "original: true\n"
    assert (stage / "model.safetensors").read_bytes() == b"existing weights"


def test_resume_rejects_missing_metadata_for_managed_exports(tmp_path, monkeypatch):
    """Prevent a broken recovery directory from looking like a legacy stage.

    Args:
        tmp_path: Root containing the interrupted training stage.
        monkeypatch: Supplies the CLI settings for a resumed run.
    """
    stage = _pipeline(tmp_path, monkeypatch) / "BM_L0"
    (stage / "recovery").mkdir(parents=True)
    (stage / "model.safetensors").touch()
    with pytest.raises(ValueError, match="Missing recovery metadata"):
        pipeline_train.main()
    assert not (stage / "pipeline_config.yaml").exists()


@pytest.mark.jax
def test_pipeline_pauses_before_using_unfinished_belief_weights(tmp_path, monkeypatch):
    """Continue the interrupted trainer before launching the next level.

    Args:
        tmp_path: Private directory for the real pipeline and exported models.
        monkeypatch: Supplies the command arguments and allocation stop request.
    """
    # Export intermediate weights on every update, as a long pipeline might.
    root = _pipeline(tmp_path, monkeypatch)
    path = tmp_path / "pipeline.yaml"
    settings = yaml.safe_load(path.read_text())
    settings.update(
        WANDB_MODE="disabled",
        NUM_ENVS=2,
        NUM_STEPS=3,
        BM_NUM_STEPS=3,
        LAYER_WIDTH=8,
        UPDATE_EPOCHS=1,
        NUM_MINIBATCHES=1,
        LOG_INTERVAL=1,
        CHECKPOINTS=True,
        XP_LOGGING=False,
        rnn="LSTM",
    )
    settings["bm"]["overrides"] = {"BM_TOTAL_TIMESTEPS": 12}
    settings["obl"]["level_overrides"] = {1: {"TOTAL_TIMESTEPS": 6}}
    path.write_text(yaml.safe_dump(settings))
    monkeypatch.setattr(sys, "argv", ["pipeline_train", str(path)])
    monkeypatch.setenv("HANABI_STOP_AFTER", "1")

    pipeline_train.main()
    belief = root / "BM_L0"
    policy = root / "OBL_L1"
    assert list(belief.glob("*.safetensors"))
    assert not (belief / "recovery/complete").exists()
    assert not (policy / "recovery/run.json").exists()

    # A second allocation finishes the interrupted trainer and its dependent.
    monkeypatch.delenv("HANABI_STOP_AFTER")
    pipeline_train.main()
    assert (belief / "recovery/complete").exists()
    assert (policy / "recovery/complete").exists()
    assert list(policy.glob("*.safetensors"))


def test_pipeline_preserves_frozen_settings_on_incompatible_resume(
    tmp_path, monkeypatch
):
    """Reject changed training settings before replacing any frozen config.

    Args:
        tmp_path: Directory shared between allocations.
        monkeypatch: Supplies the pipeline command arguments.
    """
    # Freeze the original inputs and start one stage of the pipeline.
    root = _pipeline(tmp_path, monkeypatch)
    pipeline_train.main()
    stage = root / "BM_L0"
    (stage / "recovery").mkdir()
    (stage / "recovery/run.json").write_text("{}")
    frozen = stage / "pipeline_config.yaml"
    original = frozen.read_bytes()

    # A new horizon would change the original optimizer schedule.
    path = tmp_path / "pipeline.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["bm"]["overrides"]["BM_TOTAL_TIMESTEPS"] = 1024
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="BM_L0"):
        pipeline_train.main()
    assert frozen.read_bytes() == original


def test_manual_start_rejects_an_interrupted_prerequisite(tmp_path, monkeypatch):
    """A start-level override cannot publish an unfinished belief checkpoint.

    Args:
        tmp_path: Stable pipeline directory.
        monkeypatch: Supplies the CLI settings.
    """
    # The operator requested a later stage, but its input has no completion record.
    root = _pipeline(tmp_path, monkeypatch)
    pipeline_train.main()
    belief = root / "BM_L0"
    (belief / "recovery").mkdir()
    (belief / "recovery/run.json").write_text("{}")
    (belief / "model.safetensors").touch()
    path = tmp_path / "pipeline.yaml"
    settings = yaml.safe_load(path.read_text())
    settings.update(start_level=1, start_type="obl")
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(SystemExit, match="1"):
        pipeline_train.main()
