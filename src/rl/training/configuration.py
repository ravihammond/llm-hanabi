"""Resolve experiment settings shared by the training and evaluation commands."""

import argparse
from contextlib import nullcontext
from typing import Any

from omegaconf import DictConfig, OmegaConf, open_dict

from rl.metrics.selection import is_cloning, legacy_metrics, validate_metrics

_RETIRED_SETTINGS = {
    "ACTION_LOSS_MASKS",
    "CONVENTION",
    "CONVENTIONS",
    "CONVENTION_NOT_FOLLOWED",
    "CONVENTION_OPPORTUNITY",
    "HSM_SEMANTIC_PROFILE",
    "RESOLVED_CONVENTION_CLASSIFIER",
    "R_MIX",
    "R_MIX_GRID_SEARCH",
}


def training_entrypoint(config):
    """Choose the trainer that owns a frozen experiment's state.

    Args:
        config: Resolved settings for a fresh or resumed stage.

    Returns:
        Python module that understands the selected model and checkpoints.
    """
    # Cloning inherits the base PPO flags, so identify it by its dataset first.
    if is_cloning(config):
        return "rl.training.bc"
    if "num_test_envs" in config:
        return "rl.training.hdr.ippo_hdr_ah2ac2"
    return "rl.training.train"


def parse_experiment_args(command: str) -> argparse.Namespace:
    """Choose a preset with overrides or one immutable experiment source.

    Args:
        command: One of the train, bc or eval commands.

    Returns:
        The chosen preset, overrides and command-specific options.
    """
    # Frozen files and recovery directories already describe a complete run.
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config-file", help="Resolved experiment YAML.")
    if command != "eval":
        source.add_argument("--resume", help="Existing training run directory.")
    if command == "bc":
        parser.add_argument("--gpu", help="GPU IDs for cloning, e.g. 0 or 1,2.")
    else:
        source.add_argument("experiment", nargs="?", help="Hydra preset name.")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides for the preset.")
    parser.set_defaults(experiment=None, resume=None)
    args = parser.parse_args()

    # A leading override uses the command's default preset.
    if args.experiment and "=" in args.experiment:
        args.overrides.insert(0, args.experiment)
        args.experiment = None
    if args.overrides and (args.config_file or args.resume):
        parser.error("Cannot combine frozen settings with Hydra overrides.")
    return args


def load_experiment(args, default):
    """Resolve the settings for a fresh experiment or a final assessment.

    Args:
        args: Parsed command line with a preset or a frozen file.
        default: Preset used when the caller supplies only overrides.

    Returns:
        A plain configuration ready for the command's validation.
    """
    from hydra import compose, initialize

    # Only presets can inherit or override fields. Read saved settings directly.
    if args.config_file:
        settings = OmegaConf.load(args.config_file)
    else:
        with initialize(version_base=None, config_path="../config"):
            settings = compose(
                config_name=args.experiment or default, overrides=args.overrides
            )
    return OmegaConf.to_container(settings, resolve=True)


def validate_training_overrides(settings: Any) -> None:
    """Validate individual settings before a complete experiment is available.

    Args:
        settings: Training fields or overrides for one pipeline stage.

    Raises:
        ValueError: A requested field belongs to a retired experiment.
    """
    # Flag old fields even when disabled, since they can silently change a run.
    for key in settings:
        name = key.upper()
        if name in _RETIRED_SETTINGS or name.startswith("CONV_"):
            raise ValueError(
                f"Remove legacy setting {key} from training. "
                "Use VERIFIER_TYPE=none or VERIFIER_TYPE=h-group."
            )
        if name in ("VERIFIER_TYPE", "REWARD_SHAPING_MODE") and name != key:
            raise ValueError(f"Use {name} instead of {key} in training settings.")
    if settings.get("HYP_TUNE", False):
        raise ValueError("Remove HYP_TUNE to disable the legacy masking sweep.")
    interval = settings.get("LOG_INTERVAL", 1)
    if type(interval) is not int or interval < 1:
        raise ValueError("LOG_INTERVAL must be a positive number of updates.")

    # Resolve the two selectors independently until all overrides have been applied.
    if settings.get("VERIFIER_TYPE", "none") not in ("none", "h-group"):
        raise ValueError("Set VERIFIER_TYPE to 'none' or 'h-group' for training.")
    if settings.get("REWARD_SHAPING_MODE", "none") not in (
        "none",
        "adaptive_constraint",
    ):
        raise ValueError("Set REWARD_SHAPING_MODE to 'none' or 'adaptive_constraint'.")


def validate_training_config(config: Any, *, plain_only: bool = False) -> None:
    """Apply training defaults to a resolved configuration in place.

    Args:
        config: Mutable settings from Hydra, a saved file, or a direct caller.
        plain_only: Whether this trainer supports only convention-free learning.

    Raises:
        ValueError: Training settings are obsolete or inconsistent.
    """
    # Validate the choices together before storing any derived checkpoint fields.
    validate_training_overrides(config)
    if "TRAIN_POLICY" in config and "TRAIN_BELIEF_MODEL" in config:
        if config["TRAIN_POLICY"] == config["TRAIN_BELIEF_MODEL"]:
            raise ValueError(
                "Enable exactly one of TRAIN_POLICY and TRAIN_BELIEF_MODEL."
            )
    if "KL_COEF" in config:
        if config.get("OBL") or config.get("TRAIN_BELIEF_MODEL"):
            raise ValueError("HDR requires policy training with OBL disabled.")
        if not config.get("BEHAVIORAL_CLONING_FOLDER"):
            raise ValueError("Set BEHAVIORAL_CLONING_FOLDER for HDR training.")
    mode = config.get("VERIFIER_TYPE", "none")
    shaping = config.get("REWARD_SHAPING_MODE", "none")
    if mode != "none" and (
        plain_only or training_entrypoint(config) != "rl.training.train"
    ):
        raise ValueError("This trainer requires VERIFIER_TYPE=none.")
    if shaping == "adaptive_constraint":
        if mode != "h-group":
            raise ValueError(
                "REWARD_SHAPING_MODE=adaptive_constraint requires VERIFIER_TYPE=h-group."
            )
        # Plain pipelines can validate and freeze settings without loading JAX.
        from rl.constraints.adaptive import validate_controller_config

        validate_controller_config(config)

    # Frozen experiments predate per-metric choices. Keep only the score work
    # they explicitly enabled and never expand an old roster into new games.
    if "METRICS" not in config:
        with open_dict(config) if isinstance(config, DictConfig) else nullcontext():
            config["METRICS"] = legacy_metrics(config)
    validate_metrics(config)
    labels = ["HSM"] if mode == "h-group" else []
    if config.get("CONVENTIONS_STR", labels) != labels:
        raise ValueError(
            "Remove stale CONVENTIONS_STR so training can derive the labels."
        )

    # Hydra can lock the field set. Only open it while adding derived metadata.
    with open_dict(config) if isinstance(config, DictConfig) else nullcontext():
        config["VERIFIER_TYPE"] = mode
        config["REWARD_SHAPING_MODE"] = shaping
        config["CONVENTIONS_STR"] = labels


def normalized_training_config(config: Any, *, plain_only: bool = False) -> Any:
    """Prepare validated settings that can receive derived training dimensions.

    Args:
        config: Resolved training fields or an experiment composed with Hydra.
        plain_only: Whether this trainer supports only convention-free learning.

    Returns:
        The mutable input or a resolved copy of a structurally locked experiment.
    """
    # Keep direct callers' mutable settings in sync with the trainer when possible.
    if isinstance(config, DictConfig) and OmegaConf.is_struct(config):
        config = OmegaConf.to_container(config, resolve=True)
    validate_training_config(config, plain_only=plain_only)
    return config


def normalized_policy_config(config: Any, *, require_hdr: bool = False) -> Any:
    """Validate settings for the shared policy and belief training loop.

    Args:
        config: A preset or frozen experiment.
        require_hdr: Whether the caller requires a frozen reference actor.

    Returns:
        Settings for the selected policy or belief algorithm.

    Raises:
        ValueError: A different trainer owns this configuration.
    """
    # Cloning can inherit every PPO setting and still require a dataset.
    command = training_entrypoint(config)
    if command != "rl.training.train":
        raise ValueError(f"Run this configuration with python -m {command}.")
    config = normalized_training_config(config)
    if require_hdr and "KL_COEF" not in config:
        raise ValueError("HDR requires KL_COEF for the frozen policy objective.")
    return config
