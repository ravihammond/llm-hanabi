"""Shared HSM Debug Capability vocabulary."""

from __future__ import annotations

from enum import Enum


class HSMDebugCapability(str, Enum):
    """Server-resolved diagnostic authority for one stable identity."""

    NONE = "none"
    OWN_PERSPECTIVE = "own_perspective"
    SWITCHABLE = "switchable"


HSM_DEBUG_CAPABILITIES = frozenset(
    capability.value for capability in HSMDebugCapability
)
