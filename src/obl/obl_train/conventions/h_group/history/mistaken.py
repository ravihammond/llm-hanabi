"""Mistaken Action result state owned by historical interpretation."""

from __future__ import annotations


import jax.numpy as jnp
from flax import struct


@struct.dataclass
class MistakenActions:
    """Historical actions proven violating in every compatible world.

    Attributes:
        count: Number of universally proven mistaken transitions.
        valid: Dense Canonical Transition validity mask.
        transition_index: Canonical Transition identity for every valid row.
        historical_actor: Acting player at each mistaken transition.
        action_id: Accepted Canonical Action ID at the pre-action boundary.
        rule_violation_mask: Universally true rule-level violation proof rows.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    transition_index: jnp.ndarray
    historical_actor: jnp.ndarray
    action_id: jnp.ndarray
    rule_violation_mask: jnp.ndarray
