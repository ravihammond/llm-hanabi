"""Static semantic-option configuration for the canonical HSM."""

from __future__ import annotations

from typing import Any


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
