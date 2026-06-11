from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp


class ConventionSemanticProviderResult(NamedTuple):
    """Semantic action masks exposed by one configured convention."""

    action_domain: jnp.ndarray
    compatible_actions: jnp.ndarray
    candidate_violation_actions: jnp.ndarray
    convention_available: jnp.ndarray
    diagnostics: dict[str, Any]
