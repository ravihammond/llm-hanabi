"""Stable semantic-profile configuration for the production HSM."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from flax import struct

LEVEL1_PROFILE_NAME = "level-1"
LEVEL1_PROFILE_ID = 1
LEVEL1_MCVP_PROFILE_ID = 2


@struct.dataclass
class SemanticProfile:
    """Numeric semantic identity passed to every HSM evaluation.

    Attributes:
        mcvp_enabled: Whether the Minimum Clue Value Principle is enabled.
    """

    mcvp_enabled: jnp.ndarray

    @property
    def profile_id(self) -> jnp.ndarray:
        """Return the stable identity derived from the semantic options."""

        return jnp.where(
            self.mcvp_enabled,
            jnp.asarray(LEVEL1_MCVP_PROFILE_ID, dtype=jnp.uint8),
            jnp.asarray(LEVEL1_PROFILE_ID, dtype=jnp.uint8),
        )


def semantic_profile_from_config(config: Any) -> SemanticProfile:
    """Resolve the supported Level-1 semantic profile from configuration.

    Reward shaping, constraint learning, and policy feature fields are ignored:
    they are consumers of an HSM Result and do not participate in semantic
    identity.

    Args:
        config: Mapping-like configuration object.

    Returns:
        A numeric, pytree-compatible semantic profile.

    Raises:
        ValueError: If the profile name or MCVP option is ambiguous.
    """

    profile_name = config.get("HSM_SEMANTIC_PROFILE", LEVEL1_PROFILE_NAME)
    if profile_name != LEVEL1_PROFILE_NAME:
        raise ValueError(
            f"HSM_SEMANTIC_PROFILE must be {LEVEL1_PROFILE_NAME!r}, got {profile_name!r}"
        )

    mcvp_enabled = config.get("HSM_ENABLE_MCVP", False)
    if not isinstance(mcvp_enabled, bool):
        raise ValueError(f"HSM_ENABLE_MCVP must be a boolean, got {mcvp_enabled!r}")

    return SemanticProfile(
        mcvp_enabled=jnp.asarray(mcvp_enabled, dtype=jnp.bool_),
    )
