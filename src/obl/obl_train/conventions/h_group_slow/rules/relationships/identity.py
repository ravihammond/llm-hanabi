"""Creation-time stable identities for relationship lifecycles."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_ACTIONS, MAX_HAND_SIZE, NUM_IDENTITIES


def play_connection_identity(
    source_boundary: jnp.ndarray,
    action_id: jnp.ndarray,
    focus_identity: jnp.ndarray,
) -> jnp.ndarray:
    """Return the stable identity of one candidate Play Connection.

    The coordinate is derived only from immutable creation facts. Current and
    accepted historical interpretation therefore assign the same identity
    without consulting table allocation order, hidden physical truth, or a
    later reporting projection.

    Args:
        source_boundary: Pre-action Replay Boundary that creates the relation.
        action_id: Canonical Action ID of the creating clue.
        focus_identity: Candidate Physical Card Identity for the focused card.

    Returns:
        A non-negative Archive-Generation-local relationship identity.
    """

    boundary = source_boundary.astype(jnp.int32)
    action = action_id.astype(jnp.int32)
    identity = focus_identity.astype(jnp.int32)
    valid = (
        (boundary >= 0)
        & (action >= 0)
        & (action < MAX_ACTIONS)
        & (identity >= 0)
        & (identity < NUM_IDENTITIES)
    )
    coordinate = (boundary * MAX_ACTIONS + action) * NUM_IDENTITIES + identity
    return jnp.where(valid, coordinate, -1).astype(jnp.int32)


def connection_obligation_identity(
    relationship_id: jnp.ndarray,
    prerequisite_order: jnp.ndarray,
) -> jnp.ndarray:
    """Return the stable identity of one ordered Connection Obligation.

    Args:
        relationship_id: Stable identity of the owning Play Connection.
        prerequisite_order: Zero-based ordered prerequisite position.

    Returns:
        A non-negative identity attached directly to the parent relationship.
    """

    relationship = relationship_id.astype(jnp.int32)
    order = prerequisite_order.astype(jnp.int32)
    valid = (
        (relationship >= 0)
        & (order >= 0)
        & (order < MAX_HAND_SIZE)
    )
    coordinate = relationship * MAX_HAND_SIZE + order
    return jnp.where(valid, coordinate, -1).astype(jnp.int32)
