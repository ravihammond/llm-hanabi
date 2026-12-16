"""Exercise the pipeline's distinction between partial and finished stages."""

import sys
from pathlib import Path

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


def _single_stage(tmp_path, monkeypatch, experiment, **overrides):
    """Configure one standalone trainer with pipeline-managed recovery.

    Args:
        tmp_path: Directory for the pipeline and exports.
        monkeypatch: Supplies the dry-run command.
        experiment: Trainer preset for the only stage.
        **overrides: Changes to the preset.

    Returns:
        Directory assigned to the trainer by the pipeline.
    """
    # As in the standalone MaxEnt example, the only stage occupies level zero.
    root = _pipeline(tmp_path, monkeypatch)
    path = tmp_path / "pipeline.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["num_levels"] = 0
    settings["bm"] = dict(experiment=experiment, label="model", overrides=overrides)
    path.write_text(yaml.safe_dump(settings))
    return root / "model_L0"


@pytest.mark.parametrize(
    "experiment,trainer,directory_key",
    [
        ("bc", "rl.training.bc", "SAVE_PATH"),
        ("ippo_hdr_ah2ac2", "rl.training.hdr.ippo_hdr_ah2ac2", "save_path"),
    ],
)
def test_standalone_stage_resumes_with_its_own_trainer(
    tmp_path, monkeypatch, capsys, experiment, trainer, directory_key
):
    """Launch and recover the trainer whose settings were frozen.

    Args:
        tmp_path: Temporary run directory.
        monkeypatch: Supplies the pipeline command arguments.
        capsys: Captures fresh and resumed commands.
        experiment: Standalone preset.
        trainer: Module that owns its checkpoint format.
        directory_key: Setting used for the trainer's exports.
    """
    # Keep an empty selection valid without letting the PPO defaults choose a trainer.
    stage = _single_stage(tmp_path, monkeypatch, experiment, METRICS={})
    pipeline_train.main()
    path = stage / "pipeline_config.yaml"
    assert f"-m {trainer} --config-file {path}" in capsys.readouterr().out
    config = yaml.safe_load(path.read_text())
    assert config[directory_key] == str(stage)
    assert config["METRICS"] == {}

    # An interrupted allocation must keep the same recovery identity.
    (stage / "recovery").mkdir()
    (stage / "recovery/run.json").write_text("{}")
    pipeline_train.main()
    assert f"-m {trainer} --resume {stage}" in capsys.readouterr().out


def test_recurrent_stage_receives_shared_reporting_settings(tmp_path, monkeypatch):
    """Freeze the fields the recurrent launcher reads from a pipeline.

    Args:
        tmp_path: Temporary pipeline root.
        monkeypatch: Supplies the dry-run command.
    """
    # The preset uses lowercase fields and defaults to an online W&B run.
    stage = _single_stage(tmp_path, monkeypatch, "ippo_hdr_ah2ac2", num_steps=4)
    path = tmp_path / "pipeline.yaml"
    settings = yaml.safe_load(path.read_text())
    settings.update(
        WANDB_MODE="disabled", NUM_STEPS=8, NUM_ENVS=2, SEED=42, EVAL_NUM_GAMES=16
    )
    path.write_text(yaml.safe_dump(settings))
    pipeline_train.main()

    # Check the actual launch values, including the more specific stage override.
    config = yaml.safe_load((stage / "pipeline_config.yaml").read_text())
    assert config["wandb_mode"] == "disabled"
    assert config["wandb_project"] == settings["wandb_project"]
    assert config["num_steps"] == 4
    assert config["num_envs"] == 2
    assert config["seed"] == 42
    assert config["num_test_envs"] == 16
    assert "WANDB_MODE" not in config


def test_cloning_stage_keeps_recovery_beside_exports(tmp_path, monkeypatch):
    """Keep cloning's recovery marker where the pipeline checks for it.

    Args:
        tmp_path: Temporary run directory.
        monkeypatch: Supplies the pipeline command arguments.
    """
    # Standalone cloning can split these paths. A managed stage has one directory.
    stage = _single_stage(tmp_path, monkeypatch, "bc", RECOVERY_PATH="other")
    pipeline_train.main()
    config = yaml.safe_load((stage / "pipeline_config.yaml").read_text())
    assert config["RECOVERY_PATH"] == config["SAVE_PATH"] == str(stage)


@pytest.mark.parametrize(
    "experiment,option,value",
    [("bc", "HP_TUNE", True), ("ippo_hdr_ah2ac2", "save_last_policy", False)],
)
def test_standalone_stage_requires_a_model_export(
    tmp_path, monkeypatch, experiment, option, value
):
    """Reject settings that cannot guarantee a completed stage has weights.

    Args:
        tmp_path: Temporary run directory.
        monkeypatch: Supplies the pipeline command arguments.
        experiment: Preset that might finish without a model.
        option: Setting that prevents a guaranteed export.
        value: Requested option value.
    """
    # Sweeps keep per-trial state. A zero-score recurrent run may have no best.
    stage = _single_stage(tmp_path, monkeypatch, experiment, **{option: value})
    with pytest.raises(ValueError, match=option):
        pipeline_train.main()
    assert not stage.exists()


@pytest.mark.parametrize(
    "section,experiment",
    [
        ("bm", "bc"),
        ("bm", "ippo_maxent"),
        ("obl", "ippo_hdr_ah2ac2"),
        ("obl", "ippo_hdr"),
        ("obl", "belief"),
    ],
)
def test_linked_stages_require_compatible_models(
    tmp_path, monkeypatch, section, experiment
):
    """Catch an incompatible dependency before freezing any stage.

    Args:
        tmp_path: Temporary run directory.
        monkeypatch: Supplies the pipeline command arguments.
        section: Stage whose model will be replaced.
        experiment: Preset unable to serve that stage's role.
    """
    # Separate labels from the actual model selected by the experiment.
    root = _pipeline(tmp_path, monkeypatch)
    path = tmp_path / "pipeline.yaml"
    settings = yaml.safe_load(path.read_text())
    settings[section]["experiment"] = experiment
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="BM_L0|OBL_L1"):
        pipeline_train.main()
    assert not root.exists()


@pytest.mark.jax
def test_first_belief_stage_uses_an_external_cloning_actor(tmp_path, monkeypatch):
    """Start level zero from a cloning export without an OBL level tag.

    Args:
        tmp_path: Directory for the cloning weights and the pipeline.
        monkeypatch: Exposes the two policy lanes of a multi-device job.
    """
    import jax
    import jaxmarl
    import numpy as np
    from jaxmarl.wrappers.baselines import save_params

    from rl.training.bc import get_train_state
    from rl.training.train import run_name_and_tags
    from rl.training.training_setup import build_training_context

    # Create the same unwrapped parameters as a cloning model export.
    root = Path(__file__).resolve().parents[4] / "src/rl"
    config_dir = str(root / "config")
    network = dict(
        OBL=False,
        RNN="LSTM",
        NUM_RNN_LAYERS=1,
        NUM_FF_LAYERS=1,
        LAYER_WIDTH=8,
        LAYER_NORM=True,
        ACT_FN="gelu",
        DROPOUT_RATE=0.5,
    )
    cloning = pipeline_train.compose_config("bc", network, config_dir)
    env = jaxmarl.make("hanabi", num_agents=2)
    agent = env.agents[0]
    width = int(np.prod(env.observation_space(agent).shape))
    cloning.update(HAND_SIZE=env.hand_size, ACTION_DIM=env.action_space(agent).n)
    model = get_train_state(jax.random.PRNGKey(1), (1, width), cloning, 2)
    save_params(model.params, tmp_path / "best_val_acc.safetensors")

    # The first policy level will look for the belief model's L0 suffix.
    settings = yaml.safe_load((root / "pipeline_configs/obl.yaml").read_text())
    settings.update(models_root=str(tmp_path), num_levels=1)
    settings["bm"]["level_overrides"] = {
        0: dict(network, ACTOR_CRITIC_FOLDER=str(tmp_path))
    }
    first, _ = pipeline_train.build_steps(settings, config_dir)
    config = first["frozen_cfg"]
    name, tags = run_name_and_tags(config)
    assert (name, tags) == ("BM_2P_L0", ["BM", "2P", "L0"])

    # Both independent belief models observe the same fixed external actor.
    monkeypatch.setattr(jax, "device_count", lambda: 2)
    context = build_training_context(config, name)
    expected = jax.tree.map(lambda value: np.stack([value, value]), model.params)
    jax.tree.map(
        np.testing.assert_array_equal, context.actor_critic_params, {"params": expected}
    )


@pytest.mark.jax
@pytest.mark.parametrize(
    "actors,level",
    [(("first", "second"), 0), (("OBL3_2P_L3_LOCAL_seed_0",), 3)],
)
def test_belief_stage_never_guesses_missing_policy_lanes(
    tmp_path, monkeypatch, actors, level
):
    """Preserve saved levels and refuse to fill incomplete device rosters.

    Args:
        tmp_path: Directory holding the available policies.
        monkeypatch: Supplies a larger device count than the available actors.
        actors: Checkpoint names in an incomplete roster.
        level: Expected level of the next belief model.
    """
    import jax
    import numpy as np
    from jaxmarl.wrappers.baselines import save_params

    from rl.training.train import run_name_and_tags
    from rl.training.training_setup import build_training_context

    # A missing numbered actor cannot be replaced with its neighbour's weights.
    root = Path(__file__).resolve().parents[4] / "src/rl/config"
    for actor in actors:
        save_params({"weight": np.ones(1)}, tmp_path / f"{actor}.safetensors")
    config = pipeline_train.compose_config(
        "belief", {"ACTOR_CRITIC_FOLDER": str(tmp_path)}, str(root)
    )
    name, tags = run_name_and_tags(config)
    assert (name, tags) == (f"BM_2P_L{level}", ["BM", "2P", f"L{level}"])

    monkeypatch.setattr(jax, "device_count", lambda: 3)
    with pytest.raises(ValueError, match="3 devices"):
        build_training_context(config, name)


@pytest.mark.parametrize(
    "experiment,key",
    [("belief", "ACTOR_CRITIC_FOLDER"), ("obl", "BELIEF_MODEL_FOLDER")],
)
def test_missing_stage_input_names_its_checkpoint_directory(tmp_path, experiment, key):
    """Distinguish an external actor from a missing prerequisite.

    Args:
        tmp_path: Empty input directory.
        experiment: Trainer waiting for an earlier model.
        key: Setting that points to the missing checkpoint.
    """
    from rl.training.train import run_name_and_tags

    # An empty folder cannot identify the stage, even at level zero.
    root = Path(__file__).resolve().parents[4] / "src/rl/config"
    config = pipeline_train.compose_config(experiment, {key: str(tmp_path)}, str(root))
    with pytest.raises(ValueError, match=key):
        run_name_and_tags(config)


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
    # A partially written recovery directory still identifies a managed run.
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
        METRICS={"eval": []},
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
