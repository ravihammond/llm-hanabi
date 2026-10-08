# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Compile the same complete Route prescriptions for checking and storage."""

from __future__ import annotations

import jax.numpy as jnp


def connection_fields(plan):
    """Compile connection dependencies into canonical Route fields.

    Args:
        plan: Connection prescriptions with their existing leading axes.

    Returns:
        Field arrays preserving every prerequisite and original candidate,
        with zero progress for a newly considered or accepted connection.
    """
    # Validation and commitment must carry exactly the same dependency proof.
    return {
        "route_identity_mask": plan.identity_mask,
        "route_prerequisite_identity_masks": plan.prerequisite_masks,
        "route_candidate_card_ids": plan.candidate_card_ids,
        "route_candidate_counts": plan.candidate_counts,
        "route_candidate_indices": jnp.zeros_like(plan.candidate_counts),
        "route_candidate_eligibility": jnp.full_like(plan.identity_mask, (1 << 20) - 1),
        "route_constraint_unavailable": jnp.zeros_like(plan.identity_mask),
        "route_constraint_starts": jnp.zeros(plan.identity_mask.shape, jnp.uint16),
        "route_prerequisite_kinds": plan.prerequisite_kinds,
        "route_prerequisite_owners": plan.prerequisite_owners,
        "route_prerequisite_count": plan.prerequisite_count,
        "route_cursor": jnp.zeros_like(plan.prerequisite_count),
    }


def route_record(
    fields, *, variant_bits, focus_card_id, final_kind, group_id=None,
    identity_mask=None, connected=True,
):
    """Attach the meaning and memberships to one canonical prescription.

    Args:
        fields: Compiled connection fields with unchanged leading axes.
        variant_bits: Observer memberships broadcastable to the focus masks.
        focus_card_id: Stable focus card IDs broadcastable to the focus masks.
        final_kind: Play or Save kinds retaining any individual Save flags.
        group_id: Clue group IDs, or None for independent records.
        identity_mask: Optional accepted focus masks overriding the prescription.
        connected: Whether to retain dependencies; false creates immediate meaning.

    Returns:
        Complete Route field mapping with canonical empty dependencies for
        immediate meanings and no additional Route or observer axes.
    """
    identity = fields["route_identity_mask"] if identity_mask is None else identity_mask
    record = dict(fields)
    if connected is not True:
        # Keep every candidate axis while clearing the whole immediate proof.
        connected = jnp.asarray(connected)
        record = {
            name: jnp.where(
                connected.reshape(connected.shape + (1,) * (value.ndim - connected.ndim)),
                value, -1 if name in {
                    "route_candidate_card_ids", "route_prerequisite_owners"
                } else 0,
            )
            for name, value in fields.items()
        }
    record.update(
        route_identity_mask=identity,
        route_variant_bits=jnp.broadcast_to(jnp.asarray(variant_bits, jnp.uint32), identity.shape),
        route_focus_card_id=jnp.broadcast_to(jnp.asarray(focus_card_id, jnp.int8), identity.shape),
        route_final_kind=jnp.broadcast_to(jnp.asarray(final_kind, jnp.int8), identity.shape),
        route_group_id=jnp.broadcast_to(-1 if group_id is None else group_id, identity.shape),
    )
    return record
