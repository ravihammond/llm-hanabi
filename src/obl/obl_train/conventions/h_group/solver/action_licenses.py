"""Compact action-local license storage for exact solving."""

from __future__ import annotations

import jax.numpy as jnp

from ..replay.limits import MAX_ACTIONS, MAX_HAND_SIZE
from .license_schema import ActionLicenseTable
from .vocabulary import LicenseKind


def append_classification_licenses(
    licenses: ActionLicenseTable,
    *,
    root_boundary: jnp.ndarray,
    classifier_ids: jnp.ndarray,
    rule_follow: jnp.ndarray,
    rule_violation: jnp.ndarray,
) -> tuple[ActionLicenseTable, jnp.ndarray]:
    """Append resolved current rule rows as exact Action Licenses.

    Args:
        licenses: Existing fixed-capacity executable Action License table.
        root_boundary: Scalar Replay Boundary owning every appended row.
        classifier_ids: Stable classifier IDs with shape ``[rule]``.
        rule_follow: Follow values with shape ``[rule, MAX_ACTIONS]``.
        rule_violation: Violation values with the same shape and action order.

    Returns:
        The table with true contributions packed after its valid prefix and a
        scalar capacity proof. False contributions allocate no executable row;
        padded reference fields retain canonical null values.

    Raises:
        ValueError: If the rule or action axes do not match the contract.
    """

    rule_count = classifier_ids.shape[0]
    if rule_follow.shape != (rule_count, MAX_ACTIONS):
        raise ValueError("Follow classification shape does not match rule IDs")
    if rule_violation.shape != rule_follow.shape:
        raise ValueError("Violation classification shape does not match Follow")
    current_action_count = 2 * MAX_HAND_SIZE
    current_follow = rule_follow[:, :current_action_count]
    current_violation = rule_violation[:, :current_action_count]
    contribution_valid = jnp.concatenate(
        (current_follow.reshape(-1), current_violation.reshape(-1))
    )
    action_ids = jnp.broadcast_to(
        jnp.arange(current_action_count, dtype=jnp.int32)[None, :],
        current_follow.shape,
    ).reshape(-1)
    classifier_rows = jnp.broadcast_to(
        classifier_ids.astype(jnp.int32)[:, None], current_follow.shape
    ).reshape(-1)
    opportunity_action = jnp.concatenate((action_ids, action_ids))
    opportunity_classifier = jnp.concatenate((classifier_rows, classifier_rows))
    opportunity_kind = jnp.concatenate(
        (
            jnp.full(action_ids.shape, int(LicenseKind.FOLLOW), dtype=jnp.uint8),
            jnp.full(action_ids.shape, int(LicenseKind.VIOLATION), dtype=jnp.uint8),
        )
    )
    opportunity_capacity = contribution_valid.size
    contribution_count = jnp.sum(contribution_valid, dtype=jnp.int32)
    packed = jnp.nonzero(contribution_valid, size=opportunity_capacity, fill_value=0)[0]
    destination = licenses.count.astype(jnp.int32) + jnp.arange(
        opportunity_capacity, dtype=jnp.int32
    )
    within_capacity = (
        licenses.count.astype(jnp.int32) + contribution_count <= licenses.valid.size
    )
    write = (jnp.arange(opportunity_capacity) < contribution_count) & (
        destination < licenses.valid.size
    )
    target = jnp.where(write, destination, licenses.valid.size)
    return (
        licenses.replace(
            count=jnp.minimum(
                licenses.count.astype(jnp.int32) + contribution_count,
                licenses.valid.size,
            ),
            valid=licenses.valid.at[target].set(write, mode="drop"),
            positive=licenses.positive.at[target].set(True, mode="drop"),
            root_boundary=licenses.root_boundary.at[target].set(
                jnp.where(write, root_boundary, jnp.int16(-1)), mode="drop"
            ),
            action_id=licenses.action_id.at[target].set(
                jnp.where(write, opportunity_action[packed], -1).astype(
                    licenses.action_id.dtype
                ),
                mode="drop",
            ),
            classifier_id=licenses.classifier_id.at[target].set(
                jnp.where(write, opportunity_classifier[packed], -1).astype(
                    licenses.classifier_id.dtype
                ),
                mode="drop",
            ),
            kind=licenses.kind.at[target].set(
                jnp.where(write, opportunity_kind[packed], jnp.uint8(0)), mode="drop"
            ),
        ),
        within_capacity,
    )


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
