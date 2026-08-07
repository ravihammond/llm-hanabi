"""Canonical observer-relative physical identity domains and multiplicities."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct


@struct.dataclass
class CardinalityRelations:
    """Exact inclusive bounds over named cell and identity sets.

    Attributes:
        valid: Structurally present relation rows.
        cell_membership: Named active cells participating in each row.
        identity_masks: Physical Card Identities counted by each row.
        minimum_counts: Inclusive minimum matching-cell counts.
        maximum_counts: Inclusive maximum matching-cell counts.
    """

    valid: jnp.ndarray
    cell_membership: jnp.ndarray
    identity_masks: jnp.ndarray
    minimum_counts: jnp.ndarray
    maximum_counts: jnp.ndarray


@struct.dataclass
class PhysicalDomains:
    """Exact physical feasibility input shared by both retained workflows.

    Attributes:
        identity_masks: Candidate Identity Mask for each symbolic card cell.
        cell_valid: Structural validity for each symbolic card cell.
        remaining_identity_counts: Available indistinguishable copies by
            normalized Physical Card Identity.
        cardinalities: Exact retained relations over arbitrary named cell and
            identity sets. Standard copy limits occupy one row per identity.
        fixed_evidence_feasible: Whether every structurally present fixed cell
            retains a nonempty signed-restriction domain.
    """

    identity_masks: jnp.ndarray
    cell_valid: jnp.ndarray
    remaining_identity_counts: jnp.ndarray
    cardinalities: CardinalityRelations
    fixed_evidence_feasible: jnp.ndarray
