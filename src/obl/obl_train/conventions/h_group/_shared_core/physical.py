"""Canonical observer-relative physical identity domains and multiplicities."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class PhysicalDomains:
    """Exact physical feasibility input shared by both retained workflows.

    Attributes:
        identity_masks: Candidate Identity Mask for each symbolic card cell.
        cell_valid: Structural validity for each symbolic card cell.
        remaining_identity_counts: Available indistinguishable copies by
            normalized Physical Card Identity.
        fixed_evidence_feasible: Whether every structurally present fixed cell
            retains a nonempty signed-restriction domain.
    """

    identity_masks: jnp.ndarray
    cell_valid: jnp.ndarray
    remaining_identity_counts: jnp.ndarray
    fixed_evidence_feasible: jnp.ndarray
