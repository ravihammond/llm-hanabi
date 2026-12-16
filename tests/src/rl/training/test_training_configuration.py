"""Exercise the configuration accepted by training and frozen pipeline stages."""

from pathlib import Path

import pytest
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rl.pipelines import pipeline_train
from rl.training.configuration import (
    normalized_training_config,
    validate_training_config,
)

RL_ROOT = Path(__file__).resolve().parents[4] / "src" / "rl"
CONFIG_DIR = str(RL_ROOT / "config")


def _preset(name):
    """Resolve the full Hydra defaults for an experiment.

    Args:
        name: Experiment name under the production configuration directory.

    Returns:
        Mutable settings as received by the training entry point.
    """
    # Resolve inherited values so a stale default cannot hide behind a clean preset.
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        return OmegaConf.to_container(compose(config_name=name), resolve=True)


@pytest.mark.parametrize(
    "preset, command",
    [("bc", "rl.training.bc"), ("ippo_hdr_ah2ac2", "rl.training.hdr.ippo_hdr_ah2ac2")],
)
def test_specialised_presets_cannot_silently_run_ppo(preset, command):
    """Direct users to the correct trainer before initializing a different model.

    Args:
        preset: Dedicated trainer's production preset.
        command: Module that can interpret those learning settings.
    """
    from rl.training.train import make_train

    # A quiet run cannot rely on incompatible metric names to catch a mix-up.
    settings = dict(_preset(preset), METRICS={})
    with pytest.raises(ValueError, match=command):
        make_train(settings, "trial")


@pytest.mark.parametrize("preset", ["bc", "ippo_hdr_ah2ac2"])
def test_frozen_specialised_stages_require_plain_games(preset):
    """Reject unsupported trackers before a stage can be frozen.

    Args:
        preset: Dedicated trainer limited to ordinary Hanabi.
    """
    # Pipeline composition should catch the same mistake as a direct launch.
    settings = dict(_preset(preset), VERIFIER_TYPE="h-group", METRICS={})
    with pytest.raises(ValueError, match="VERIFIER_TYPE=none"):
        validate_training_config(settings)


@pytest.mark.parametrize(
    "name",
    ["ippo", "ippo_maxent", "obl", "belief", "ippo_hdr", "ippo_hdr_ah2ac2", "bc"],
)
def test_ordinary_presets_default_to_plain_training(name):
    """Ordinary presets use the game reward and carry no legacy configuration.

    Args:
        name: Production preset to compose.
    """
    # Inspect the real resolved input before any training code can rewrite it.
    config = _preset(name)
    assert config["VERIFIER_TYPE"] == "none"
    assert config["REWARD_SHAPING_MODE"] == "none"
    assert "CONVENTIONS" not in config
    assert "R_MIX" not in config
    assert not any(key.startswith("CONV_") for key in config)


@pytest.mark.parametrize(
    "settings,verifier,labels",
    [({}, "none", []), ({"VERIFIER_TYPE": "h-group"}, "h-group", ["HSM"])],
)
def test_saved_training_config_can_be_revalidated(settings, verifier, labels):
    """Programmatic inputs and their saved metadata resolve to the same settings.

    Args:
        settings: Explicit choices made before training starts.
        verifier: Expected mode after applying the defaults.
        labels: Expected display labels.
    """
    # Verify the defaults and then repeat validation on the frozen form.
    validate_training_config(settings)
    assert settings["VERIFIER_TYPE"] == verifier
    assert settings["REWARD_SHAPING_MODE"] == "none"
    assert settings["CONVENTIONS_STR"] == labels

    saved = yaml.safe_load(yaml.safe_dump(settings))
    validate_training_config(saved)
    assert saved == settings


@pytest.mark.parametrize(
    "key,value",
    [
        ("VERIFIER_TYPE", "H-group"),
        ("VERIFIER_TYPE", "unit"),
        ("REWARD_SHAPING_MODE", "r_mix"),
        ("REWARD_SHAPING_MODE", "adaptive_constraint"),
        ("CONVENTIONS", []),
        ("CONVENTIONS_STR", ["Play"]),
        ("CONV_BELIEF_INJECTION", False),
        ("CONV_PI_INJECTION", False),
        ("CONV_WEIGHT", 1.0),
        ("CONV_ACTION_MASKING_COEF", 0.0),
        ("CONV_ACTION_LOSS_MASKS", False),
        ("ACTION_LOSS_MASKS", False),
        ("R_MIX", False),
        ("HYP_TUNE", True),
        ("verifier_type", "unit"),
        ("reward_shaping_mode", "r_mix"),
    ],
)
def test_invalid_settings_identify_the_offending_key(key, value):
    """Training rejects retired fields even when their old values were disabled.

    Args:
        key: Invalid training field or mode selector.
        value: Supplied value.
    """
    # Keep the remaining defaults valid so the error points to the user's override.
    config = _preset("ippo_maxent")
    config[key] = value
    with pytest.raises(ValueError, match=key):
        validate_training_config(config)


def test_plain_only_training_rejects_hsm():
    """A trainer without a live tracker must reject an explicit HSM request."""
    # Using a plain-only trainer should never silently discard the requested HSM.
    with pytest.raises(ValueError, match="VERIFIER_TYPE"):
        validate_training_config({"VERIFIER_TYPE": "h-group"}, plain_only=True)


@pytest.mark.parametrize(
    "name",
    [
        "beliefCA",
        "oblbeliefconv",
        "oblpiconv",
        "oblrs",
        "ippo_maxent_adaptive_constraint",
        "ippo_maxent_adaptive_rcpo",
        "ippo_maxent_adaptive_pid",
    ],
)
def test_obsolete_presets_are_rejected_before_freezing(name):
    """A historical experiment cannot silently turn into a different training run.

    Args:
        name: Convention-specific experiment retained for reproduction.
    """
    # Compose through the same interface that prepares a pipeline stage.
    with pytest.raises(ValueError, match="legacy|VERIFIER_TYPE"):
        pipeline_train.compose_config(name, {}, CONFIG_DIR)


@pytest.mark.parametrize(
    "name,conventions",
    [
        ("eval_bmconv", ["play", "prompt"]),
        ("eval_obl", ["chop"]),
        (
            "ippo_maxent_adaptive_constraint",
            ["play", "critical_save", "gtp", "chop", "2save", "5save"],
        ),
    ],
)
def test_historical_presets_keep_their_explicit_verifier(name, conventions):
    """Archived experiments and historical evaluation retain their original meaning.

    Args:
        name: Standalone configuration to inspect.
        conventions: Expected historical verifier ordering.
    """
    # Check composition without asking the new trainer to run a retired experiment.
    config = _preset(name)
    assert config["VERIFIER_TYPE"] == "legacy-h-group-flat"
    assert config["CONVENTIONS"] == conventions
    assert "CONV_PI_INJECTION" in config


def _run_pipeline(cfg, tmp_path, monkeypatch):
    """Run the public dry-run command with a temporary model root.

    Args:
        cfg: Pipeline settings to launch.
        tmp_path: Temporary output directory.
        monkeypatch: Pytest fixture controlling command-line arguments.

    Returns:
        Directory containing the frozen stages.
    """
    # A dry run exercises the real configuration path without launching training.
    cfg["models_root"] = str(tmp_path)
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr("sys.argv", ["pipeline_train", str(config_path), "--dry-run"])
    pipeline_train.main()
    return tmp_path / cfg["run_name"]


@pytest.mark.parametrize("name,stages", [("ippo_maxent", 1), ("obl", 8)])
def test_general_pipelines_freeze_plain_training_configs(
    name, stages, tmp_path, monkeypatch
):
    """General pipelines produce reusable, convention-free training inputs.

    Args:
        name: Pipeline configuration.
        stages: Expected number of stages.
        tmp_path: Temporary model root.
        monkeypatch: Pytest fixture controlling command-line arguments.
    """
    # Validate the exact YAML consumed by each training subprocess.
    path = RL_ROOT / "pipeline_configs" / f"{name}.yaml"
    root = _run_pipeline(yaml.safe_load(path.read_text()), tmp_path, monkeypatch)
    paths = list(root.glob("*/pipeline_config.yaml"))
    assert len(paths) == stages
    for path in paths:
        config = yaml.safe_load(path.read_text())
        validate_training_config(config)
        assert config["VERIFIER_TYPE"] == "none"
        assert config["RNN"] == "GRU"

    # The second policy still depends on the first policy and its trained belief.
    if name == "obl":
        policy = yaml.safe_load((root / "OBL_L2/pipeline_config.yaml").read_text())
        assert policy["ACTOR_CRITIC_FOLDER"] == str(root / "OBL_L1")
        assert policy["BELIEF_MODEL_FOLDER"] == str(root / "BM_L1")


def test_hsm_controller_validation_runs_before_training():
    """Validate controller gains at setup, including for saved HSM experiments."""
    # Make the original RCPO configuration invalid at one controller setting.
    config = _preset("ippo_maxent_hsm_rcpo")
    config["RCPO_LR"] = -0.01
    with pytest.raises(ValueError, match="RCPO_LR"):
        validate_training_config(config)


@pytest.mark.parametrize(
    "field,mode",
    [
        ("R_MIX", "top"),
        ("r_mix_grid_search", "section"),
        ("CONV_PI_INJECTION", "overrides"),
        ("CONVENTIONS", "last_level"),
        ("VERIFIER_TYPE", "last_level"),
    ],
)
def test_legacy_pipeline_fails_before_writing_any_stage(
    field, mode, tmp_path, monkeypatch
):
    """An invalid stage prevents creation of the entire pipeline.

    Args:
        field: Setting forbidden by training.
        mode: Pipeline level carrying the invalid setting.
        tmp_path: Temporary model root.
        monkeypatch: Pytest fixture controlling command-line arguments.
    """
    # Exercise the different places where a pipeline can specify an experiment.
    cfg = yaml.safe_load((RL_ROOT / "pipeline_configs/obl.yaml").read_text())
    sections = {
        "top": cfg,
        "section": cfg["bm"],
        "overrides": cfg["bm"]["overrides"],
        "last_level": cfg["obl"]["level_overrides"].setdefault(4, {}),
    }
    sections[mode][field] = "unit" if field == "VERIFIER_TYPE" else False

    with pytest.raises(ValueError, match=field):
        _run_pipeline(cfg, tmp_path, monkeypatch)
    assert not (tmp_path / cfg["run_name"]).exists()


def test_hydra_config_keeps_its_structure_after_validation():
    """Validate direct Hydra input while preserving its protection against typos."""
    # A caller can hand the composed object straight to the training validator.
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        config = compose(config_name="ippo_maxent_hsm_rcpo")
    validate_training_config(config)
    assert config["CONVENTIONS_STR"] == ["HSM"]
    assert OmegaConf.is_struct(config)


def test_training_setup_can_add_derived_dimensions_to_hydra_settings():
    """Prepare mutable training settings while respecting Hydra's input structure."""
    # Training derives batch sizes only after the environment has been constructed.
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        source = compose(config_name="ippo")
    config = normalized_training_config(source)
    config["NUM_ACTORS"] = 2048
    assert "NUM_ACTORS" not in source
    assert config["CONVENTIONS_STR"] == []

    # Existing mutable inputs remain the place to inspect derived settings.
    assert normalized_training_config(config) is config
    unlocked = OmegaConf.create({})
    assert normalized_training_config(unlocked) is unlocked


def test_freeze_rechecks_all_stages_before_writing(tmp_path):
    """Programmatic overrides made after composition cannot bypass validation.

    Args:
        tmp_path: Empty model root.
    """
    # An invalid final stage must leave the earlier checkpoint directories alone.
    stages = [
        {"name": name, "save_path": str(tmp_path / name), "frozen_cfg": _preset(name)}
        for name in ("ippo", "ippo_maxent")
    ]
    stages[-1]["frozen_cfg"]["R_MIX"] = [0, 0, -0.5]
    with pytest.raises(ValueError, match="R_MIX"):
        pipeline_train.freeze_configs(stages)
    assert not list(tmp_path.iterdir())


def test_pipeline_hsm_overrides_preserve_the_selected_topology(tmp_path, monkeypatch):
    """A general pipeline can request HSM constraints for a larger game.

    Args:
        tmp_path: Temporary model root.
        monkeypatch: Pytest fixture controlling command-line arguments.
    """
    # Combine shared selectors with the controller and environment for this stage.
    cfg = yaml.safe_load((RL_ROOT / "pipeline_configs/ippo_maxent.yaml").read_text())
    cfg.update(verifier_type="h-group", reward_shaping_mode="adaptive_constraint")
    cfg["bm"]["overrides"].update(
        CONSTRAINT_CONTROLLER="pid", ENV_KWARGS={"num_agents": 5}
    )
    root = _run_pipeline(cfg, tmp_path, monkeypatch)
    config = yaml.safe_load((root / "IPPO_MAXENT_L0/pipeline_config.yaml").read_text())
    assert config["VERIFIER_TYPE"] == "h-group"
    assert config["REWARD_SHAPING_MODE"] == "adaptive_constraint"
    assert config["CONSTRAINT_CONTROLLER"] == "pid"
    assert config["ENV_KWARGS"] == {"num_agents": 5}


@pytest.mark.parametrize(
    "experiment,selection",
    [
        ("bc", {}),
        ("belief", {"train": ["belief_entropy"]}),
        ("ippo_maxent", {"eval": ["self_play_score"]}),
    ],
)
def test_pipeline_freezes_only_the_selected_metrics(experiment, selection):
    """Treat a complete selection like the equivalent standalone YAML input.

    Args:
        experiment: Preset whose default measurements must be replaced.
        selection: Explicit request, including a fully silent run.
    """
    # Inheriting an omitted section could start unrequested games or plotting.
    frozen = pipeline_train.compose_config(
        experiment, {"METRICS": selection}, CONFIG_DIR
    )
    assert frozen["METRICS"] == selection
    assert normalized_training_config(frozen)["METRICS"] == selection


@pytest.mark.parametrize(
    "level,expected",
    [
        ({}, {"eval": ["self_play_score"]}),
        ({"METRICS": {"train": ["policy_entropy"]}}, {"train": ["policy_entropy"]}),
    ],
)
def test_pipeline_metric_override_precedence(tmp_path, monkeypatch, level, expected):
    """Apply shared, stage and level settings from least to most specific.

    Args:
        tmp_path: Temporary directory containing the frozen stage settings.
        monkeypatch: Supply arguments to the pipeline dry run.
        level: Optional replacement for this one stage.
        expected: The precise selection that should survive freezing.
    """
    # An empty shared selection suppresses every other diagnostic.
    cfg = yaml.safe_load((RL_ROOT / "pipeline_configs/ippo_maxent.yaml").read_text())
    cfg["METRICS"] = {}
    cfg["bm"]["overrides"]["METRICS.eval"] = ["self_play_score"]
    cfg["bm"]["level_overrides"] = {0: level}
    root = _run_pipeline(cfg, tmp_path, monkeypatch)
    settings = yaml.safe_load(
        (root / "IPPO_MAXENT_L0/pipeline_config.yaml").read_text()
    )
    assert settings["METRICS"] == expected


def test_pipeline_overrides_one_phase_across_every_stage():
    """Apply a dotted top-level setting without replacing the other phases."""
    # This switch suppresses all scheduled games without suppressing training.
    cfg = yaml.safe_load((RL_ROOT / "pipeline_configs/obl.yaml").read_text())
    cfg["METRICS.eval"] = []
    steps = pipeline_train.build_steps(cfg, CONFIG_DIR)
    for step in steps:
        selection = step["frozen_cfg"]["METRICS"]
        assert selection["eval"] == []
        assert selection["train"]
