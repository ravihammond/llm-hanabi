"""Append already-classified clue evidence to canonical output storage."""

from __future__ import annotations

import jax.numpy as jnp

from ...replay.limits import MAX_ACTIONS, MAX_HAND_SIZE, MAX_TRANSITIONS
from ...replay.projection import HSMEvaluationRequest
from ...solver.executable import GuardedTemporalConstraintProgram


def append_rule_outputs(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    acting_player: jnp.ndarray,
    outer_observer: jnp.ndarray,
    source_by_transition: jnp.ndarray,
    valid: jnp.ndarray,
    kind: jnp.ndarray,
    target_index: jnp.ndarray,
    auxiliary_index: jnp.ndarray,
    identity_mask: jnp.ndarray,
    physical_card_id: jnp.ndarray,
    predicate_set_id: jnp.ndarray,
    application_rule_id: jnp.ndarray,
    application_meaning_id: jnp.ndarray,
    subject_kind: jnp.ndarray,
    subject_id: jnp.ndarray,
) -> tuple[
    GuardedTemporalConstraintProgram,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """Pack rule-owned output columns without classifying their meaning."""

    outputs = program.output_contributions
    local_count = valid.size
    emitted_count = jnp.sum(valid, dtype=jnp.int32)
    start = outputs.count.astype(jnp.int32)
    provenance_start = program.provenance.count.astype(jnp.int32)
    within_capacity = (start + emitted_count <= outputs.valid.size) & (
        provenance_start + emitted_count <= program.provenance.valid.size
    )
    packed = jnp.nonzero(valid, size=local_count, fill_value=0)[0]
    local_axis = jnp.arange(local_count, dtype=jnp.int32)
    write = within_capacity & (local_axis < emitted_count)
    destination = start + local_axis
    target = jnp.where(write, destination, outputs.valid.size)
    safe_transition = jnp.clip(request.target_boundary, 0, MAX_TRANSITIONS - 1)
    source_id = source_by_transition[safe_transition]
    historical_source = (request.target_boundary < request.evidence_boundary) & (
        source_id >= 0
    )
    selected_set = predicate_set_id[packed]
    has_set = selected_set >= 0
    set_ids = (
        jnp.full((local_count, MAX_HAND_SIZE), -1, dtype=jnp.int32)
        .at[:, 0]
        .set(jnp.where(has_set, selected_set, -1))
    )
    provenance_ids = provenance_start + local_axis
    selected_physical_card = physical_card_id[packed]
    table = outputs.replace(
        count=jnp.where(within_capacity, start + emitted_count, start),
        valid=outputs.valid.at[target].set(write, mode="drop"),
        positive=outputs.positive.at[target].set(write, mode="drop"),
        kind=outputs.kind.at[target].set(
            jnp.where(write, kind[packed], 0), mode="drop"
        ),
        target_index=outputs.target_index.at[target].set(
            jnp.where(write, target_index[packed], -1), mode="drop"
        ),
        identity_decision_id=outputs.identity_decision_id.at[target].set(
            -1, mode="drop"
        ),
        physical_card_id=outputs.physical_card_id.at[target].set(
            jnp.where(write, selected_physical_card, -1), mode="drop"
        ),
        connection_id=outputs.connection_id.at[target].set(-1, mode="drop"),
        physical_predicate_set_count=outputs.physical_predicate_set_count.at[
            target
        ].set(jnp.where(write & has_set, 1, 0), mode="drop"),
        physical_predicate_set_ids=outputs.physical_predicate_set_ids.at[target].set(
            jnp.where(write[:, None], set_ids, -1), mode="drop"
        ),
        physical_predicate_set_expected=(
            outputs.physical_predicate_set_expected.at[target].set(True, mode="drop")
        ),
        formula_id=outputs.formula_id.at[target].set(-1, mode="drop"),
        formula_expected=outputs.formula_expected.at[target].set(True, mode="drop"),
        guard_id=outputs.guard_id.at[target].set(-1, mode="drop"),
        provenance_id=outputs.provenance_id.at[target].set(
            jnp.where(write, provenance_ids, -1), mode="drop"
        ),
        source_id=outputs.source_id.at[target].set(
            jnp.where(write & historical_source, source_id, -1), mode="drop"
        ),
        auxiliary_index=outputs.auxiliary_index.at[target].set(
            jnp.where(write, auxiliary_index[packed], -1), mode="drop"
        ),
        identity_mask=outputs.identity_mask.at[target].set(
            jnp.where(write, identity_mask[packed], jnp.uint32(0)), mode="drop"
        ),
        source_transition_index=outputs.source_transition_index.at[target].set(
            jnp.where(write, request.target_boundary, -1).astype(jnp.int16),
            mode="drop",
        ),
        historical_actor=outputs.historical_actor.at[target].set(
            jnp.where(write, acting_player, -1).astype(jnp.int8), mode="drop"
        ),
        outer_observer=outputs.outer_observer.at[target].set(
            jnp.where(write, outer_observer, -1).astype(jnp.int8), mode="drop"
        ),
        application_rule_id=outputs.application_rule_id.at[target].set(
            jnp.where(write, application_rule_id[packed], -1), mode="drop"
        ),
        application_meaning_id=outputs.application_meaning_id.at[target].set(
            jnp.where(write, application_meaning_id[packed], -1), mode="drop"
        ),
        application_subject_kind=outputs.application_subject_kind.at[target].set(
            jnp.where(write, subject_kind[packed], 0).astype(jnp.uint8),
            mode="drop",
        ),
        application_subject_id=outputs.application_subject_id.at[target].set(
            jnp.where(write, subject_id[packed], -1).astype(jnp.int16),
            mode="drop",
        ),
        application_provenance_id=outputs.application_provenance_id.at[target].set(
            jnp.where(
                write,
                request.target_boundary.astype(jnp.int32) * MAX_ACTIONS
                + target_index[packed],
                -1,
            ),
            mode="drop",
        ),
    )
    provenance_target = jnp.where(
        write, provenance_start + local_axis, program.provenance.valid.size
    )
    provenance = program.provenance.replace(
        count=jnp.where(
            within_capacity, provenance_start + emitted_count, provenance_start
        ),
        valid=program.provenance.valid.at[provenance_target].set(write, mode="drop"),
        source_id=program.provenance.source_id.at[provenance_target].set(
            jnp.where(write & historical_source, source_id, -1), mode="drop"
        ),
        guard_id=program.provenance.guard_id.at[provenance_target].set(-1, mode="drop"),
        parent_count=program.provenance.parent_count.at[provenance_target].set(
            0, mode="drop"
        ),
        output_row_id=program.provenance.output_row_id.at[provenance_target].set(
            jnp.where(write, destination, -1), mode="drop"
        ),
        inherited_decision_id=program.provenance.inherited_decision_id.at[
            provenance_target
        ].set(-1, mode="drop"),
        evidence_id=program.provenance.evidence_id.at[provenance_target].set(
            -1, mode="drop"
        ),
        boundary=program.provenance.boundary.at[provenance_target].set(
            jnp.where(write, request.target_boundary, -1), mode="drop"
        ),
        parent_ids=program.provenance.parent_ids.at[provenance_target].set(
            -1, mode="drop"
        ),
    )
    output_row_ids = jnp.where(
        valid & within_capacity,
        start + jnp.cumsum(valid.astype(jnp.int32)) - 1,
        -1,
    )
    output_provenance_ids = jnp.where(
        valid & within_capacity,
        provenance_start + jnp.cumsum(valid.astype(jnp.int32)) - 1,
        -1,
    )
    return (
        program.replace(output_contributions=table, provenance=provenance),
        output_row_ids,
        output_provenance_ids,
        within_capacity,
    )
