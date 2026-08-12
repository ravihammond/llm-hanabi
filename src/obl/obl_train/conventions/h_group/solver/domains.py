"""Exact physical-domain schemas owned by action-local solving."""

from __future__ import annotations


import jax.numpy as jnp
from flax import struct

from ..replay.limits import (
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
)
from ..replay.preparation import PreparedReplayBoundary


@struct.dataclass
class CardinalityRelations:
    """Inclusive copy bounds used by exact physical solving.

    Attributes:
        cell_membership: Boolean ``[relation, hand_slot]`` membership for the
            symbolic cells counted by each relation.
        identity_membership: Boolean ``[relation, physical_identity]``
            membership for the identities counted by each relation.
        minimum_counts: Inclusive lower bound for each relation.
        maximum_counts: Inclusive upper bound for each relation.
        cell_incidence: Boolean ``[hand_slot, physical_identity]`` candidate
            edges before exact matching and relation propagation.
    """

    cell_membership: jnp.ndarray
    identity_membership: jnp.ndarray
    minimum_counts: jnp.ndarray
    maximum_counts: jnp.ndarray
    cell_incidence: jnp.ndarray


@struct.dataclass
class PhysicalDomains:
    """Observer-relative physical feasibility inputs for exact solving.

    Attributes:
        identity_membership: Boolean ``[hand_slot, physical_identity]``
            Candidate Identity Mask expansion for the acting hand.
        cell_valid: Boolean ``[hand_slot]`` structural validity mask.
        remaining_identity_counts: Available physical copies by identity after
            subtracting observer-visible singleton cards outside the hand.
        cardinalities: Inclusive exact-copy relations over the acting hand.
        fixed_evidence_feasible: Whether every born card retains at least one
            identity under Literal Facts and Grounded Facts.
    """

    identity_membership: jnp.ndarray
    cell_valid: jnp.ndarray
    remaining_identity_counts: jnp.ndarray
    cardinalities: CardinalityRelations
    fixed_evidence_feasible: jnp.ndarray


def physical_domains_from_boundary(
    boundary: PreparedReplayBoundary,
) -> PhysicalDomains:
    """Lower prepared replay evidence into solver-owned domain relations.

    Args:
        boundary: One observer-relative prepared Replay Boundary. Its
            ``candidate_identity_masks`` and ``cell_valid`` fields use the
            canonical HSM Hand Slot axis, oldest/rightmost first.

    Returns:
        Exact-solver inputs whose cell axis is ``MAX_HAND_SIZE`` and identity
        axis is ``NUM_IDENTITIES``. Invalid hand slots have no identity edges;
        the result contains no Physical Truth Overlay or convention-derived
        identity assumptions.
    """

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
