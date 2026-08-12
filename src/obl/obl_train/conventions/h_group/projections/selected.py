"""Width-one selected-training result."""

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
