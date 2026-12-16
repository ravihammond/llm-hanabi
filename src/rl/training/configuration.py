"""Resolve convention settings shared by the training entry points."""

from contextlib import nullcontext
from typing import Any

from omegaconf import DictConfig, OmegaConf, open_dict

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
    mode = config.get("VERIFIER_TYPE", "none")
    shaping = config.get("REWARD_SHAPING_MODE", "none")
    if plain_only and mode != "none":
        raise ValueError("This trainer requires VERIFIER_TYPE=none.")
    if shaping == "adaptive_constraint":
        if mode != "h-group":
            raise ValueError(
                "REWARD_SHAPING_MODE=adaptive_constraint requires VERIFIER_TYPE=h-group."
            )
        # Plain pipelines can validate and freeze settings without loading JAX.
        from rl.constraints.adaptive import validate_controller_config

        validate_controller_config(config)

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
