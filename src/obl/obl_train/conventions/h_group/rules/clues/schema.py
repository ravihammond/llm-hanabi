"""Clue-owned executable schemas."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class FocusedInterpretationTable:
    """Guarded peer focused-meaning packages emitted by clue rules."""

    count: jnp.ndarray
    valid: jnp.ndarray
    source_id: jnp.ndarray
    action_id: jnp.ndarray
    focus_card_id: jnp.ndarray
    meaning_decision_id: jnp.ndarray
    guard_id: jnp.ndarray
    provenance_id: jnp.ndarray
    output_start: jnp.ndarray
    meaning: jnp.ndarray
