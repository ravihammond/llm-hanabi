from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp


class ConventionSemanticProviderResult(NamedTuple):
    """Semantic action masks exposed by one configured convention.

    Attributes:
        action_domain: Boolean mask for actions governed by this convention.
        compatible_actions: Boolean mask for actions that follow the convention.
        candidate_violation_actions: Boolean mask for actions this convention
            considers possible explicit violations before resolver interaction.
        convention_available: Whether at least one compatible convention action
            is available before resolver interaction.
        diagnostics: Optional convention-specific values for public analysis.
    """

    action_domain: jnp.ndarray
    compatible_actions: jnp.ndarray
    candidate_violation_actions: jnp.ndarray
    convention_available: jnp.ndarray
    diagnostics: dict[str, Any]
