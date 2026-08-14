"""Append already-classified clue Action Licenses to canonical storage."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_HAND_SIZE
from ...solver.executable import GuardedTemporalConstraintProgram


def append_rule_licenses(
    program: GuardedTemporalConstraintProgram,
    *,
    root_boundary: jnp.ndarray,
    valid: jnp.ndarray,
    positive: jnp.ndarray,
    action_id: jnp.ndarray,
    classifier_id: jnp.ndarray,
    kind: jnp.ndarray,
    physical_card_ids: jnp.ndarray,
    physical_identity_masks: jnp.ndarray,
    physical_predicate_set_ids: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Pack semantic rows without inferring their rule meaning.

    Rule owners construct every validity, polarity, classifier, physical-card,
    identity-mask, and predicate-set column. This function only appends those
    columns to fixed storage.
    """

    table = program.action_licenses
    local_count = valid.size
    packed = jnp.nonzero(valid, size=local_count, fill_value=0)[0]
    emitted_count = jnp.sum(valid, dtype=jnp.int32)
    start = table.count.astype(jnp.int32)
    capacity = table.valid.size
    within_capacity = start + emitted_count <= capacity
    local_axis = jnp.arange(local_count, dtype=jnp.int32)
    write = within_capacity & (local_axis < emitted_count)
    destination = start + local_axis
    target = jnp.where(write, destination, capacity)
    selected_cards = physical_card_ids[packed]
    selected_masks = physical_identity_masks[packed]
    physical_count = jnp.sum(
        (selected_cards >= 0) & (selected_masks != 0), axis=1, dtype=jnp.int32
    )
    selected_set = physical_predicate_set_ids[packed]
    has_set = selected_set >= 0
    set_ids = (
        jnp.full((local_count, MAX_HAND_SIZE), -1, dtype=jnp.int32)
        .at[:, 0]
        .set(jnp.where(has_set, selected_set, -1))
    )
    licenses = table.replace(
        count=jnp.where(within_capacity, start + emitted_count, start),
        valid=table.valid.at[target].set(write, mode="drop"),
        positive=table.positive.at[target].set(
            jnp.where(write, positive[packed], False), mode="drop"
        ),
        root_boundary=table.root_boundary.at[target].set(
            jnp.where(write, root_boundary, jnp.int16(-1)), mode="drop"
        ),
        action_id=table.action_id.at[target].set(
            jnp.where(write, action_id[packed], -1).astype(jnp.int8), mode="drop"
        ),
        classifier_id=table.classifier_id.at[target].set(
            jnp.where(write, classifier_id[packed], -1).astype(jnp.int8),
            mode="drop",
        ),
        decision_id=table.decision_id.at[target].set(-1, mode="drop"),
        guard_id=table.guard_id.at[target].set(-1, mode="drop"),
        source_id=table.source_id.at[target].set(-1, mode="drop"),
        required_source_count=table.required_source_count.at[target].set(
            0, mode="drop"
        ),
        required_source_ids=table.required_source_ids.at[target].set(-1, mode="drop"),
        physical_predicate_count=table.physical_predicate_count.at[target].set(
            jnp.where(write, physical_count, 0), mode="drop"
        ),
        physical_card_ids=table.physical_card_ids.at[target].set(
            jnp.where(write[:, None], selected_cards, -1), mode="drop"
        ),
        physical_identity_masks=table.physical_identity_masks.at[target].set(
            jnp.where(write[:, None], selected_masks, jnp.uint32(0)), mode="drop"
        ),
        physical_predicate_set_count=table.physical_predicate_set_count.at[target].set(
            jnp.where(write & has_set, 1, 0), mode="drop"
        ),
        physical_predicate_set_ids=table.physical_predicate_set_ids.at[target].set(
            jnp.where(write[:, None], set_ids, -1), mode="drop"
        ),
        physical_predicate_set_expected=(
            table.physical_predicate_set_expected.at[target].set(True, mode="drop")
        ),
        formula_id=table.formula_id.at[target].set(-1, mode="drop"),
        formula_expected=table.formula_expected.at[target].set(True, mode="drop"),
        kind=table.kind.at[target].set(
            jnp.where(write, kind[packed], jnp.uint8(0)), mode="drop"
        ),
    )
    return program.replace(action_licenses=licenses), within_capacity
