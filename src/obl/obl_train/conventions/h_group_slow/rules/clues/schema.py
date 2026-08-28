"""Clue-owned executable schemas."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class FocusedInterpretationTable:
    """Guarded peer focused-meaning packages emitted by clue rules.

    Attributes:
        count: Scalar valid-prefix length.
        valid: ``[capacity]`` row validity.
        source_id: Canonical clue Source rows, or ``-1``.
        action_id: Canonical clue Action IDs, or ``-1``.
        focus_card_id: Focus Stable Card IDs, or ``-1``.
        meaning_decision_id: Focused-meaning Decision rows, or ``-1``.
        guard_id: Guard rows selecting the interpretation, or ``-1``.
        provenance_id: Provenance rows, or ``-1``.
        output_start: First paired output contribution, or ``-1``.
        meaning: Valid-gated focused-meaning enum value.
    """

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
