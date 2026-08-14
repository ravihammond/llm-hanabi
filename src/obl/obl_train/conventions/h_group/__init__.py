"""Expose the durable selected-action H-Group training interface.

Replay mutation and observer-relative preparation remain private to the replay
domain. The package root deliberately exports only the minimal training
operation and its Follow/Violation result contract.
"""

from .projections.selected import FollowViolation
from .training import HGroupRuntime

__all__ = ["FollowViolation", "HGroupRuntime"]
