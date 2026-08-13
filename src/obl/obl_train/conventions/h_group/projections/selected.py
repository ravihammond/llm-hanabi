"""Define the width-one selected-training semantic result.

The selected workflow retains only the convention-level Follow and Violation
booleans. Profiler evidence and replay diagnostics belong to their respective
workflow owners and never leak through this contract.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class FollowViolation:
    """Width-one hierarchy result consumed by selected-action training.

    Attributes:
        follows: Whether the selected action follows the convention hierarchy.
        violates: Whether the selected action violates the convention hierarchy.
    """

    follows: jnp.ndarray
    violates: jnp.ndarray
