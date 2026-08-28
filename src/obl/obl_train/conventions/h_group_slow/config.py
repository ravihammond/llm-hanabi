"""Validate selected-action HSM routes and resolve their semantic options.

The module owns canonical training-route validation and the static Minimum Clue
Value Principle option. Selected-action HSM configuration must identify the
``h-group`` route, must not retain removed HSM selectors or fields owned by
legacy flat verifiers, and must express the optional rule as a Boolean.
"""

from __future__ import annotations

from typing import Any


_INCOMPATIBLE_H_GROUP_FIELDS = frozenset(
    {
        "CONVENTIONS",
        "HSM_SEMANTIC_PROFILE",
        "R_MIX",
        "CONV_PI_INJECTION",
        "CONV_BELIEF_INJECTION",
        "CONV_AWARE_OBS",
        "CONV_AWARE_BELIEF_MODEL",
        "CONV_WEIGHT",
        "CONV_ACTION_LOSS_MASKS",
        "ACTION_LOSS_MASKS",
        "CONV_ACTION_MASKING_COEF",
        "CONVENTION_OPPORTUNITY",
        "CONVENTION_NOT_FOLLOWED",
        "RESOLVED_CONVENTION_CLASSIFIER",
    }
)


def validate_h_group_training_config(config: Any) -> None:
    """Validate configuration owned by selected-action HSM training.

    Args:
        config: Mapping-like training configuration.

    Raises:
        ValueError: If the route is not canonical H-Group training or retains
            a removed selector or legacy flat convention field.
    """

    if config.get("VERIFIER_TYPE") != "h-group":
        raise ValueError("selected-action HSM training requires VERIFIER_TYPE h-group")
    mixed_fields = sorted(
        field for field in _INCOMPATIBLE_H_GROUP_FIELDS if field in config
    )
    if mixed_fields:
        joined = ", ".join(mixed_fields)
        raise ValueError(
            "h-group cannot be combined with configuration field(s): " + joined
        )


def mcvp_enabled_from_config(config: Any) -> bool:
    """Resolve the sole optional H-Group semantic rule at the host seam.

    Args:
        config: Mapping-like training configuration.

    Returns:
        Whether the Minimum Clue Value Principle is enabled.

    Raises:
        ValueError: If the option is not a Boolean.
    """

    enabled = config.get("HSM_ENABLE_MCVP", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"HSM_ENABLE_MCVP must be a boolean, got {enabled!r}")
    return enabled
