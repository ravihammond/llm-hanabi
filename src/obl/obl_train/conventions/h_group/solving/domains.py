"""Exact physical-domain schemas owned by action-local solving."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from ..contract import MAX_HAND_SIZE, NUM_IDENTITIES
from ..replay.preparation import PreparedReplayBoundary


@struct.dataclass
class CardinalityRelations:
    """Inclusive copy bounds used by exact physical solving."""

    cell_membership: jnp.ndarray
    identity_membership: jnp.ndarray
    minimum_counts: jnp.ndarray
    maximum_counts: jnp.ndarray
    cell_incidence: jnp.ndarray


@struct.dataclass
class PhysicalDomains:
    """Observer-relative physical feasibility inputs for exact solving."""

    identity_membership: jnp.ndarray
    cell_valid: jnp.ndarray
    remaining_identity_counts: jnp.ndarray
    cardinalities: CardinalityRelations
    fixed_evidence_feasible: jnp.ndarray


def physical_domains_from_boundary(
    boundary: PreparedReplayBoundary,
) -> PhysicalDomains:
    """Lower prepared replay evidence into solver-owned domain relations."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    identity_membership = (
        boundary.candidate_identity_masks[:, None] & identity_bits[None, :]
    ) != 0
    return PhysicalDomains(
        identity_membership=identity_membership,
        cell_valid=boundary.cell_valid,
        remaining_identity_counts=boundary.remaining_identity_counts,
        cardinalities=CardinalityRelations(
            cell_membership=jnp.broadcast_to(
                boundary.cell_valid[None, :],
                (NUM_IDENTITIES, MAX_HAND_SIZE),
            ),
            identity_membership=jnp.eye(NUM_IDENTITIES, dtype=jnp.bool_),
            minimum_counts=jnp.zeros((NUM_IDENTITIES,), dtype=jnp.int8),
            maximum_counts=boundary.remaining_identity_counts,
            cell_incidence=boundary.cell_valid[:, None] & identity_membership,
        ),
        fixed_evidence_feasible=boundary.fixed_evidence_feasible,
    )
