"""Compact action-local license storage for exact solving."""

from __future__ import annotations

import jax.numpy as jnp

from .license_schema import ActionLicenseTable


def compact_action_licenses(
    licenses: ActionLicenseTable,
    selected_rows: jnp.ndarray,
    *,
    capacity: int | None = None,
    physical_predicate_width: int | None = None,
) -> ActionLicenseTable:
    """Pack selected canonical Action License rows into one valid prefix."""

    source_capacity = licenses.valid.shape[0]
    capacity = source_capacity if capacity is None else capacity
    physical_predicate_width = (
        licenses.physical_card_ids.shape[1]
        if physical_predicate_width is None
        else physical_predicate_width
    )
    if not 0 < capacity <= source_capacity:
        raise ValueError("Action License compaction capacity is invalid")
    if not 0 < physical_predicate_width <= licenses.physical_card_ids.shape[1]:
        raise ValueError("physical predicate width is invalid")
    selected_count = jnp.sum(selected_rows, dtype=jnp.int32)
    count = jnp.minimum(selected_count, capacity)
    packed = jnp.nonzero(selected_rows, size=capacity, fill_value=0)[0]
    axis = jnp.arange(capacity, dtype=jnp.int32)
    valid = axis < count
    return licenses.replace(
        count=count,
        valid=valid,
        positive=jnp.where(valid, licenses.positive[packed], False),
        root_boundary=jnp.where(
            valid,
            licenses.root_boundary[packed],
            jnp.asarray(-1, dtype=jnp.int16),
        ),
        action_id=jnp.where(valid, licenses.action_id[packed], -1),
        classifier_id=jnp.where(valid, licenses.classifier_id[packed], -1),
        decision_id=jnp.where(valid, licenses.decision_id[packed], -1),
        guard_id=jnp.where(valid, licenses.guard_id[packed], -1),
        source_id=jnp.where(valid, licenses.source_id[packed], -1),
        required_source_count=jnp.where(
            valid,
            licenses.required_source_count[packed],
            0,
        ),
        required_source_ids=jnp.where(
            valid[:, None],
            licenses.required_source_ids[packed],
            -1,
        ),
        physical_predicate_count=jnp.where(
            valid,
            licenses.physical_predicate_count[packed],
            0,
        ),
        physical_card_ids=jnp.where(
            valid[:, None],
            licenses.physical_card_ids[
                packed,
                :physical_predicate_width,
            ],
            -1,
        ),
        physical_identity_masks=jnp.where(
            valid[:, None],
            licenses.physical_identity_masks[
                packed,
                :physical_predicate_width,
            ],
            jnp.uint32(0),
        ),
        physical_predicate_set_count=jnp.where(
            valid,
            licenses.physical_predicate_set_count[packed],
            0,
        ),
        physical_predicate_set_ids=jnp.where(
            valid[:, None],
            licenses.physical_predicate_set_ids[packed],
            -1,
        ),
        physical_predicate_set_expected=jnp.where(
            valid[:, None],
            licenses.physical_predicate_set_expected[packed],
            True,
        ),
        formula_id=jnp.where(valid, licenses.formula_id[packed], -1),
        formula_expected=jnp.where(
            valid,
            licenses.formula_expected[packed],
            True,
        ),
        kind=jnp.where(valid, licenses.kind[packed], 0).astype(jnp.uint8),
    )
