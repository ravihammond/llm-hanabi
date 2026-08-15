"""Emit relationship-owned rows atomically into the canonical plan."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ...replay.limits import MAX_HAND_SIZE, MAX_PLAYERS, MAX_TRANSITIONS
from ...replay.projection import HSMEvaluationRequest
from ...solver.executable import GuardedTemporalConstraintProgram
from ...solver.vocabulary import (
    DecisionKind,
    OutputKind,
    OutputSubjectKind,
    ProgressState,
    WitnessKind,
)
from ..meaning import (
    HSMApplicationMeaning,
    HSMApplicationRule,
)
from .schema import CanonicalPlayConnectionProjection
from .identity import connection_obligation_identity
from ..clues.context import ActionLocalClueContext


def _append_connection_tables(
    program: GuardedTemporalConstraintProgram,
    *,
    publish: jnp.ndarray,
    within_capacity: jnp.ndarray,
    source_id: jnp.ndarray,
    guard_id: jnp.ndarray,
    relationship_id: jnp.ndarray,
    provenance_id: jnp.ndarray,
    physical_predicate_set_count: jnp.ndarray,
    physical_predicate_set_ids: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    focus_identity_mask: jnp.ndarray,
    prerequisite_count: jnp.ndarray,
    prerequisite_card_ids: jnp.ndarray,
    prerequisite_identity_masks: jnp.ndarray,
    prerequisite_kinds: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Append one connection package atomically.

    Args:
        program: Canonical program; ``publish`` and ``within_capacity`` gate it.
        source_id, guard_id: Historical Source/current Guard; unused is ``-1``.
        relationship_id, provenance_id: Stable key and parent provenance.
        physical_predicate_set_count, physical_predicate_set_ids: Count/IDs.
        focus_card_id, focus_identity_mask: Focus Stable Card/domain.
        prerequisite_count, prerequisite_card_ids, prerequisite_identity_masks,
            prerequisite_kinds: Ordered ``MAX_HAND_SIZE`` prerequisite facts.
    Returns:
        Updated program and row ID, or ``-1``; every child table commits jointly.
    """
    connection_start = program.play_connections.count.astype(jnp.int32)
    prerequisite_start = program.play_prerequisites.count.astype(jnp.int32)
    decision_start = program.decisions.count.astype(jnp.int32)
    progress_start = program.progress.count.astype(jnp.int32)
    connection_write = publish & within_capacity
    connection_target = jnp.where(
        connection_write, connection_start, program.play_connections.valid.size
    )
    prerequisite_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    prerequisite_write = (
        connection_write & (prerequisite_axis < prerequisite_count)
    )
    prerequisite_target = jnp.where(
        prerequisite_write,
        prerequisite_start + prerequisite_axis,
        program.play_prerequisites.valid.size,
    )
    progress_state = jnp.where(
        prerequisite_count == 0,
        int(ProgressState.READY),
        int(ProgressState.WAITING),
    )
    progress_decision_id = jnp.where(connection_write, decision_start, -1)
    witness_decision_ids = decision_start + 1 + prerequisite_axis
    connection_table = program.play_connections.replace(
        count=jnp.where(connection_write, connection_start + 1, connection_start),
        valid=program.play_connections.valid.at[connection_target].set(
            connection_write, mode="drop"
        ),
        relationship_id=program.play_connections.relationship_id.at[
            connection_target
        ].set(jnp.where(connection_write, relationship_id, -1), mode="drop"),
        source_id=program.play_connections.source_id.at[connection_target].set(
            jnp.where(connection_write, source_id, -1), mode="drop"
        ),
        focus_card_id=program.play_connections.focus_card_id.at[
            connection_target
        ].set(jnp.where(connection_write, focus_card_id, -1), mode="drop"),
        identity_decision_id=program.play_connections.identity_decision_id.at[
            connection_target
        ].set(jnp.where(connection_write, focus_card_id, -1), mode="drop"),
        prerequisite_start=program.play_connections.prerequisite_start.at[
            connection_target
        ].set(jnp.where(connection_write, prerequisite_start, -1), mode="drop"),
        prerequisite_count=program.play_connections.prerequisite_count.at[
            connection_target
        ].set(jnp.where(connection_write, prerequisite_count, 0), mode="drop"),
        progress_decision_id=program.play_connections.progress_decision_id.at[
            connection_target
        ].set(progress_decision_id, mode="drop"),
        guard_id=program.play_connections.guard_id.at[connection_target].set(
            jnp.where(connection_write, guard_id, -1), mode="drop"
        ),
        provenance_id=program.play_connections.provenance_id.at[
            connection_target
        ].set(jnp.where(connection_write, provenance_id, -1), mode="drop"),
        physical_predicate_set_count=(
            program.play_connections.physical_predicate_set_count.at[
                connection_target
            ].set(
                jnp.where(connection_write, physical_predicate_set_count, 0),
                mode="drop",
            )
        ),
        physical_predicate_set_ids=(
            program.play_connections.physical_predicate_set_ids.at[
                connection_target
            ].set(
                jnp.where(
                    connection_write,
                    physical_predicate_set_ids,
                    -1,
                ),
                mode="drop",
            )
        ),
        physical_predicate_set_expected=(
            program.play_connections.physical_predicate_set_expected.at[
                connection_target
            ].set(True, mode="drop")
        ),
        formula_id=program.play_connections.formula_id.at[connection_target].set(
            -1, mode="drop"
        ),
        formula_expected=program.play_connections.formula_expected.at[
            connection_target
        ].set(True, mode="drop"),
        focus_identity_mask=program.play_connections.focus_identity_mask.at[
            connection_target
        ].set(
            jnp.where(connection_write, focus_identity_mask, jnp.uint32(0)),
            mode="drop",
        ),
    )
    prerequisite_table = program.play_prerequisites.replace(
        count=jnp.where(
            connection_write,
            prerequisite_start + prerequisite_count,
            prerequisite_start,
        ),
        valid=program.play_prerequisites.valid.at[prerequisite_target].set(
            prerequisite_write, mode="drop"
        ),
        relationship_id=program.play_prerequisites.relationship_id.at[
            prerequisite_target
        ].set(jnp.where(prerequisite_write, relationship_id, -1), mode="drop"),
        connection_id=program.play_prerequisites.connection_id.at[
            prerequisite_target
        ].set(jnp.where(prerequisite_write, connection_start, -1), mode="drop"),
        order=program.play_prerequisites.order.at[prerequisite_target].set(
            jnp.where(prerequisite_write, prerequisite_axis, 0), mode="drop"
        ),
        card_id=program.play_prerequisites.card_id.at[prerequisite_target].set(
            jnp.where(prerequisite_write, prerequisite_card_ids, -1), mode="drop"
        ),
        identity_decision_id=program.play_prerequisites.identity_decision_id.at[
            prerequisite_target
        ].set(
            jnp.where(prerequisite_write, prerequisite_card_ids, -1), mode="drop"
        ),
        witness_decision_id=program.play_prerequisites.witness_decision_id.at[
            prerequisite_target
        ].set(
            jnp.where(prerequisite_write, witness_decision_ids, -1), mode="drop"
        ),
        guard_id=program.play_prerequisites.guard_id.at[prerequisite_target].set(
            jnp.where(prerequisite_write, guard_id, -1), mode="drop"
        ),
        source_id=program.play_prerequisites.source_id.at[prerequisite_target].set(
            jnp.where(prerequisite_write, source_id, -1), mode="drop"
        ),
        kind=program.play_prerequisites.kind.at[prerequisite_target].set(
            jnp.where(prerequisite_write, prerequisite_kinds, 0).astype(jnp.uint8),
            mode="drop",
        ),
        identity_mask=program.play_prerequisites.identity_mask.at[
            prerequisite_target
        ].set(
            jnp.where(
                prerequisite_write,
                prerequisite_identity_masks,
                jnp.uint32(0),
            ),
            mode="drop",
        ),
    )
    decision_axis = jnp.arange(1 + MAX_HAND_SIZE, dtype=jnp.int32)
    decision_write = connection_write & (
        (decision_axis == 0)
        | ((decision_axis > 0) & (decision_axis <= prerequisite_count))
    )
    decision_target = jnp.where(
        decision_write,
        decision_start + decision_axis,
        program.decisions.valid.size,
    )
    decisions = program.decisions.replace(
        count=jnp.where(
            connection_write,
            decision_start + 1 + prerequisite_count,
            decision_start,
        ),
        valid=program.decisions.valid.at[decision_target].set(
            decision_write, mode="drop"
        ),
        kind=program.decisions.kind.at[decision_target].set(
            jnp.where(
                decision_write,
                jnp.where(
                    decision_axis == 0,
                    int(DecisionKind.PROGRESS),
                    int(DecisionKind.WITNESS),
                ),
                0,
            ).astype(jnp.uint8),
            mode="drop",
        ),
        domain_size=program.decisions.domain_size.at[decision_target].set(
            jnp.where(
                decision_write,
                jnp.where(decision_axis == 0, len(ProgressState), 2),
                0,
            ).astype(jnp.uint8),
            mode="drop",
        ),
        domain_mask=program.decisions.domain_mask.at[decision_target].set(
            jnp.where(
                decision_write,
                jnp.where(
                    decision_axis == 0,
                    jnp.left_shift(jnp.uint32(1), progress_state),
                    jnp.uint32(1),
                ),
                jnp.uint32(0),
            ),
            mode="drop",
        ),
        source_id=program.decisions.source_id.at[decision_target].set(
            jnp.where(decision_write, source_id, -1), mode="drop"
        ),
    )
    progress_target = jnp.where(
        connection_write, progress_start, program.progress.valid.size
    )
    progress = program.progress.replace(
        count=jnp.where(connection_write, progress_start + 1, progress_start),
        valid=program.progress.valid.at[progress_target].set(
            connection_write, mode="drop"
        ),
        relationship_id=program.progress.relationship_id.at[progress_target].set(
            jnp.where(connection_write, relationship_id, -1), mode="drop"
        ),
        obligation_id=program.progress.obligation_id.at[progress_target].set(
            -1, mode="drop"
        ),
        connection_id=program.progress.connection_id.at[progress_target].set(
            jnp.where(connection_write, connection_start, -1), mode="drop"
        ),
        progress_decision_id=program.progress.progress_decision_id.at[
            progress_target
        ].set(progress_decision_id, mode="drop"),
        satisfied_prefix=program.progress.satisfied_prefix.at[progress_target].set(
            0, mode="drop"
        ),
        active_witness_id=program.progress.active_witness_id.at[
            progress_target
        ].set(-1, mode="drop"),
        guard_id=program.progress.guard_id.at[progress_target].set(
            jnp.where(connection_write, guard_id, -1), mode="drop"
        ),
        state=program.progress.state.at[progress_target].set(
            jnp.where(connection_write, progress_state, 0).astype(jnp.uint8),
            mode="drop",
        ),
    )
    return (
        program.replace(
            decisions=decisions,
            play_connections=connection_table,
            play_prerequisites=prerequisite_table,
            progress=progress,
        ),
        jnp.where(connection_write, connection_start, -1),
    )


def _append_obligation_tables(
    program: GuardedTemporalConstraintProgram,
    *,
    publish: jnp.ndarray,
    within_capacity: jnp.ndarray,
    source_id: jnp.ndarray,
    guard_id: jnp.ndarray,
    relationship_id: jnp.ndarray,
    obligation_id: jnp.ndarray,
    connection_id: jnp.ndarray,
    owner: jnp.ndarray,
    witness_kind: jnp.ndarray,
    candidate_count: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
    candidate_identity_mask: jnp.ndarray,
    provenance_start: jnp.ndarray,
    preceding_output_count: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Append one Prompt/Finesse obligation package atomically.

    Args:
        program: Canonical program; ``publish`` and ``within_capacity`` gate it.
        source_id, guard_id: Historical Source/current Guard; unused is ``-1``.
        relationship_id, obligation_id, connection_id: Stable parent/child IDs.
        owner, witness_kind: Owning player and Prompt/Finesse kind.
        candidate_count, candidate_card_ids, candidate_identity_mask: Ordered
            ``MAX_HAND_SIZE`` candidate facts.
        provenance_start, preceding_output_count: Reserved output offsets.
    Returns:
        Updated program/row ID; every witness, progress, and Decision commits jointly.
    """
    obligation_start = program.obligations.count.astype(jnp.int32)
    witness_start = program.witnesses.count.astype(jnp.int32)
    decision_start = program.decisions.count.astype(jnp.int32)
    progress_start = program.progress.count.astype(jnp.int32)
    obligation_write = publish & within_capacity
    obligation_target = jnp.where(
        obligation_write, obligation_start, program.obligations.valid.size
    )
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    witness_write = obligation_write & (candidate_axis < candidate_count)
    witness_target = jnp.where(
        witness_write,
        witness_start + candidate_axis,
        program.witnesses.valid.size,
    )
    owner_decision_id = decision_start
    progress_decision_id = decision_start + 1
    progress_state = jnp.where(
        candidate_count > 0,
        int(ProgressState.WAITING),
        int(ProgressState.SATISFIED),
    )
    decision_axis = jnp.arange(2, dtype=jnp.int32)
    decision_target = jnp.where(
        obligation_write,
        decision_start + decision_axis,
        program.decisions.valid.size,
    )
    decisions = program.decisions.replace(
        count=jnp.where(obligation_write, decision_start + 2, decision_start),
        valid=program.decisions.valid.at[decision_target].set(
            obligation_write, mode="drop"
        ),
        kind=program.decisions.kind.at[decision_target].set(
            jnp.where(
                obligation_write,
                jnp.asarray(
                    (int(DecisionKind.OWNER), int(DecisionKind.PROGRESS)),
                    dtype=jnp.uint8,
                ),
                jnp.uint8(0),
            ),
            mode="drop",
        ),
        domain_size=program.decisions.domain_size.at[decision_target].set(
            jnp.where(
                obligation_write,
                jnp.asarray((MAX_PLAYERS, len(ProgressState)), dtype=jnp.uint8),
                jnp.uint8(0),
            ),
            mode="drop",
        ),
        domain_mask=program.decisions.domain_mask.at[decision_target].set(
            jnp.where(
                obligation_write,
                jnp.asarray(
                    (
                        jnp.left_shift(jnp.uint32(1), owner),
                        jnp.left_shift(jnp.uint32(1), progress_state),
                    ),
                    dtype=jnp.uint32,
                ),
                jnp.uint32(0),
            ),
            mode="drop",
        ),
        source_id=program.decisions.source_id.at[decision_target].set(
            jnp.where(obligation_write, source_id, -1), mode="drop"
        ),
    )
    obligation_provenance_id = provenance_start + preceding_output_count
    candidate_provenance_ids = obligation_provenance_id + 1 + candidate_axis
    witness_table = program.witnesses.replace(
        count=jnp.where(
            obligation_write, witness_start + candidate_count, witness_start
        ),
        valid=program.witnesses.valid.at[witness_target].set(
            witness_write, mode="drop"
        ),
        relationship_id=program.witnesses.relationship_id.at[witness_target].set(
            jnp.where(witness_write, relationship_id, -1), mode="drop"
        ),
        obligation_id=program.witnesses.obligation_id.at[witness_target].set(
            jnp.where(witness_write, obligation_id, -1), mode="drop"
        ),
        source_id=program.witnesses.source_id.at[witness_target].set(
            jnp.where(witness_write, source_id, -1), mode="drop"
        ),
        connection_id=program.witnesses.connection_id.at[witness_target].set(
            jnp.where(witness_write, connection_id, -1), mode="drop"
        ),
        owner_decision_id=program.witnesses.owner_decision_id.at[
            witness_target
        ].set(jnp.where(witness_write, owner_decision_id, -1), mode="drop"),
        card_id=program.witnesses.card_id.at[witness_target].set(
            jnp.where(witness_write, candidate_card_ids, -1), mode="drop"
        ),
        identity_decision_id=program.witnesses.identity_decision_id.at[
            witness_target
        ].set(jnp.where(witness_write, candidate_card_ids, -1), mode="drop"),
        guard_id=program.witnesses.guard_id.at[witness_target].set(
            jnp.where(witness_write, guard_id, -1), mode="drop"
        ),
        provenance_id=program.witnesses.provenance_id.at[witness_target].set(
            jnp.where(witness_write, candidate_provenance_ids, -1), mode="drop"
        ),
        kind=program.witnesses.kind.at[witness_target].set(
            jnp.where(witness_write, witness_kind, 0).astype(jnp.uint8),
            mode="drop",
        ),
        identity_mask=program.witnesses.identity_mask.at[witness_target].set(
            jnp.where(witness_write, candidate_identity_mask, jnp.uint32(0)),
            mode="drop",
        ),
    )
    obligation_table = program.obligations.replace(
        count=jnp.where(obligation_write, obligation_start + 1, obligation_start),
        valid=program.obligations.valid.at[obligation_target].set(
            obligation_write, mode="drop"
        ),
        obligation_id=program.obligations.obligation_id.at[obligation_target].set(
            jnp.where(obligation_write, obligation_id, -1), mode="drop"
        ),
        relationship_id=program.obligations.relationship_id.at[
            obligation_target
        ].set(jnp.where(obligation_write, relationship_id, -1), mode="drop"),
        source_id=program.obligations.source_id.at[obligation_target].set(
            jnp.where(obligation_write, source_id, -1), mode="drop"
        ),
        connection_id=program.obligations.connection_id.at[obligation_target].set(
            jnp.where(obligation_write, connection_id, -1), mode="drop"
        ),
        owner_decision_id=program.obligations.owner_decision_id.at[
            obligation_target
        ].set(jnp.where(obligation_write, owner_decision_id, -1), mode="drop"),
        progress_decision_id=program.obligations.progress_decision_id.at[
            obligation_target
        ].set(jnp.where(obligation_write, progress_decision_id, -1), mode="drop"),
        witness_start=program.obligations.witness_start.at[obligation_target].set(
            jnp.where(obligation_write, witness_start, -1), mode="drop"
        ),
        witness_count=program.obligations.witness_count.at[obligation_target].set(
            jnp.where(obligation_write, candidate_count, 0), mode="drop"
        ),
        guard_id=program.obligations.guard_id.at[obligation_target].set(
            jnp.where(obligation_write, guard_id, -1), mode="drop"
        ),
        provenance_id=program.obligations.provenance_id.at[obligation_target].set(
            jnp.where(obligation_write, obligation_provenance_id, -1), mode="drop"
        ),
        kind=program.obligations.kind.at[obligation_target].set(
            jnp.where(obligation_write, witness_kind + 1, 0).astype(jnp.uint8),
            mode="drop",
        ),
    )
    progress_target = jnp.where(
        obligation_write, progress_start, program.progress.valid.size
    )
    progress = program.progress.replace(
        count=jnp.where(obligation_write, progress_start + 1, progress_start),
        valid=program.progress.valid.at[progress_target].set(
            obligation_write, mode="drop"
        ),
        relationship_id=program.progress.relationship_id.at[progress_target].set(
            jnp.where(obligation_write, relationship_id, -1), mode="drop"
        ),
        obligation_id=program.progress.obligation_id.at[progress_target].set(
            jnp.where(obligation_write, obligation_id, -1), mode="drop"
        ),
        connection_id=program.progress.connection_id.at[progress_target].set(
            jnp.where(obligation_write, connection_id, -1), mode="drop"
        ),
        progress_decision_id=program.progress.progress_decision_id.at[
            progress_target
        ].set(jnp.where(obligation_write, progress_decision_id, -1), mode="drop"),
        satisfied_prefix=program.progress.satisfied_prefix.at[progress_target].set(
            0, mode="drop"
        ),
        active_witness_id=program.progress.active_witness_id.at[
            progress_target
        ].set(jnp.where(obligation_write & (candidate_count > 0), witness_start, -1), mode="drop"),
        guard_id=program.progress.guard_id.at[progress_target].set(
            jnp.where(obligation_write, guard_id, -1), mode="drop"
        ),
        state=program.progress.state.at[progress_target].set(
            jnp.where(obligation_write, progress_state, 0).astype(jnp.uint8),
            mode="drop",
        ),
    )
    return (
        program.replace(
            decisions=decisions,
            witnesses=witness_table,
            obligations=obligation_table,
            progress=progress,
        ),
        jnp.where(obligation_write, obligation_start, -1),
    )


def _append_relationship_outputs(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    acting_player: jnp.ndarray,
    outer_observer: jnp.ndarray,
    source_id: jnp.ndarray,
    guard_id: jnp.ndarray,
    relationship_id: jnp.ndarray,
    obligation_id: jnp.ndarray,
    connection_id: jnp.ndarray,
    obligation_row: jnp.ndarray,
    publish_connection: jnp.ndarray,
    publish_obligation: jnp.ndarray,
    prerequisite_count: jnp.ndarray,
    prerequisite_card_ids: jnp.ndarray,
    prerequisite_identity_masks: jnp.ndarray,
    focus_card_id: jnp.ndarray,
    focus_identity_mask: jnp.ndarray,
    candidate_count: jnp.ndarray,
    candidate_card_ids: jnp.ndarray,
    candidate_identity_mask: jnp.ndarray,
    within_capacity: jnp.ndarray,
) -> GuardedTemporalConstraintProgram:
    """Append relationship outputs and paired provenance atomically.

    Args:
        program, request: Canonical program and root/observer coordinate.
        acting_player, outer_observer, source_id, guard_id: Authority/gate IDs.
        relationship_id, obligation_id, connection_id, obligation_row: Stable IDs.
        publish_connection, publish_obligation, within_capacity: Atomic gates.
        prerequisite_count, prerequisite_card_ids, prerequisite_identity_masks:
            Ordered ``MAX_HAND_SIZE`` prerequisite facts.
        focus_card_id, focus_identity_mask: Focus Stable Card/domain.
        candidate_count, candidate_card_ids, candidate_identity_mask: Candidate facts.
    Returns:
        Program whose parent/children have paired Output and Provenance rows.
    """

    prerequisite_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    prerequisite_valid = publish_connection & (
        prerequisite_axis < prerequisite_count
    )
    candidate_valid = publish_obligation & (candidate_axis < candidate_count)
    local_valid = jnp.concatenate(
        (
            jnp.asarray((publish_connection,)),
            prerequisite_valid,
            jnp.asarray((publish_obligation,)),
            candidate_valid,
        )
    )
    local_count = jnp.sum(local_valid, dtype=jnp.int32)
    packed = jnp.nonzero(local_valid, size=local_valid.size, fill_value=0)[0]
    local_axis = jnp.arange(local_valid.size, dtype=jnp.int32)
    output_start = program.output_contributions.count.astype(jnp.int32)
    provenance_start = program.provenance.count.astype(jnp.int32)
    write = within_capacity & (local_axis < local_count)
    output_destination = output_start + local_axis
    output_target = jnp.where(
        write, output_destination, program.output_contributions.valid.size
    )
    provenance_destination = provenance_start + local_axis
    provenance_target = jnp.where(
        write, provenance_destination, program.provenance.valid.size
    )
    local_kind = jnp.concatenate(
        (
            jnp.full((1 + MAX_HAND_SIZE,), int(OutputKind.PLAY_CONNECTION)),
            jnp.full((1 + MAX_HAND_SIZE,), int(OutputKind.OBLIGATION)),
        )
    ).astype(jnp.uint8)
    local_auxiliary = jnp.tile(
        jnp.arange(1 + MAX_HAND_SIZE, dtype=jnp.int32), 2
    )
    local_identity_mask = jnp.concatenate(
        (
            jnp.asarray((focus_identity_mask,), dtype=jnp.uint32),
            prerequisite_identity_masks,
            jnp.asarray((focus_identity_mask,), dtype=jnp.uint32),
            jnp.full(
                (MAX_HAND_SIZE,), candidate_identity_mask, dtype=jnp.uint32
            ),
        )
    )
    local_subject_id = jnp.concatenate(
        (
            jnp.full((1 + MAX_HAND_SIZE,), relationship_id, dtype=jnp.int32),
            jnp.full((1 + MAX_HAND_SIZE,), obligation_id, dtype=jnp.int32),
        )
    )
    local_meaning = jnp.concatenate(
        (
            jnp.asarray((int(HSMApplicationMeaning.CONNECTION_FOCUS),)),
            jnp.full(
                (MAX_HAND_SIZE,),
                int(HSMApplicationMeaning.CONNECTION_PREREQUISITE),
            ),
            jnp.asarray((int(HSMApplicationMeaning.OBLIGATION_FOCUS),)),
            jnp.full(
                (MAX_HAND_SIZE,),
                int(HSMApplicationMeaning.OBLIGATION_CANDIDATE),
            ),
        )
    ).astype(jnp.int16)
    selected_kind = local_kind[packed]
    selected_target = jnp.where(
        selected_kind == int(OutputKind.PLAY_CONNECTION),
        connection_id,
        obligation_row,
    )
    selected_rule = jnp.where(
        selected_kind == int(OutputKind.PLAY_CONNECTION),
        int(HSMApplicationRule.PLAY_CONNECTION),
        int(HSMApplicationRule.CONNECTION_OBLIGATION),
    ).astype(jnp.int16)
    selected_identity_mask = local_identity_mask[packed]
    selected_subject_id = local_subject_id[packed]
    selected_meaning = local_meaning[packed]
    selected_auxiliary = local_auxiliary[packed]
    output_provenance_ids = provenance_start + local_axis
    outputs = program.output_contributions.replace(
        count=jnp.where(within_capacity, output_start + local_count, output_start),
        valid=program.output_contributions.valid.at[output_target].set(
            write, mode="drop"
        ),
        positive=program.output_contributions.positive.at[output_target].set(
            write, mode="drop"
        ),
        kind=program.output_contributions.kind.at[output_target].set(
            jnp.where(write, selected_kind, jnp.uint8(0)), mode="drop"
        ),
        target_index=program.output_contributions.target_index.at[
            output_target
        ].set(jnp.where(write, selected_target, -1), mode="drop"),
        identity_decision_id=program.output_contributions.identity_decision_id.at[
            output_target
        ].set(-1, mode="drop"),
        physical_card_id=program.output_contributions.physical_card_id.at[
            output_target
        ].set(-1, mode="drop"),
        connection_id=program.output_contributions.connection_id.at[
            output_target
        ].set(jnp.where(write, connection_id, -1), mode="drop"),
        physical_predicate_set_count=(
            program.output_contributions.physical_predicate_set_count.at[
                output_target
            ].set(0, mode="drop")
        ),
        physical_predicate_set_ids=(
            program.output_contributions.physical_predicate_set_ids.at[
                output_target
            ].set(-1, mode="drop")
        ),
        physical_predicate_set_expected=(
            program.output_contributions.physical_predicate_set_expected.at[
                output_target
            ].set(True, mode="drop")
        ),
        formula_id=program.output_contributions.formula_id.at[output_target].set(
            -1, mode="drop"
        ),
        formula_expected=program.output_contributions.formula_expected.at[
            output_target
        ].set(True, mode="drop"),
        guard_id=program.output_contributions.guard_id.at[output_target].set(
            jnp.where(write, guard_id, -1), mode="drop"
        ),
        provenance_id=program.output_contributions.provenance_id.at[
            output_target
        ].set(jnp.where(write, output_provenance_ids, -1), mode="drop"),
        source_id=program.output_contributions.source_id.at[output_target].set(
            jnp.where(write, source_id, -1), mode="drop"
        ),
        auxiliary_index=program.output_contributions.auxiliary_index.at[
            output_target
        ].set(jnp.where(write, selected_auxiliary, -1), mode="drop"),
        identity_mask=program.output_contributions.identity_mask.at[
            output_target
        ].set(
            jnp.where(write, selected_identity_mask, jnp.uint32(0)), mode="drop"
        ),
        source_transition_index=(
            program.output_contributions.source_transition_index.at[
                output_target
            ].set(
                jnp.where(write, request.target_boundary, -1).astype(jnp.int16),
                mode="drop",
            )
        ),
        historical_actor=program.output_contributions.historical_actor.at[
            output_target
        ].set(jnp.where(write, acting_player, -1).astype(jnp.int8), mode="drop"),
        outer_observer=program.output_contributions.outer_observer.at[
            output_target
        ].set(jnp.where(write, outer_observer, -1).astype(jnp.int8), mode="drop"),
        application_rule_id=program.output_contributions.application_rule_id.at[
            output_target
        ].set(jnp.where(write, selected_rule, -1), mode="drop"),
        application_meaning_id=(
            program.output_contributions.application_meaning_id.at[
                output_target
            ].set(jnp.where(write, selected_meaning, -1), mode="drop")
        ),
        application_subject_kind=(
            program.output_contributions.application_subject_kind.at[
                output_target
            ].set(
                jnp.where(
                    write,
                    jnp.where(
                        selected_kind == int(OutputKind.PLAY_CONNECTION),
                        int(OutputSubjectKind.PLAY_CONNECTION),
                        int(OutputSubjectKind.CONNECTION_OBLIGATION),
                    ),
                    0,
                ).astype(jnp.uint8),
                mode="drop",
            )
        ),
        application_subject_id=(
            program.output_contributions.application_subject_id.at[
                output_target
            ].set(
                jnp.where(write, selected_subject_id, -1).astype(jnp.int32),
                mode="drop",
            )
        ),
        application_provenance_id=(
            program.output_contributions.application_provenance_id.at[
                output_target
            ].set(
                jnp.where(
                    write,
                    selected_subject_id,
                    -1,
                ),
                mode="drop",
            )
        ),
    )
    provenance = program.provenance.replace(
        count=jnp.where(
            within_capacity, provenance_start + local_count, provenance_start
        ),
        valid=program.provenance.valid.at[provenance_target].set(write, mode="drop"),
        source_id=program.provenance.source_id.at[provenance_target].set(
            jnp.where(write, source_id, -1), mode="drop"
        ),
        guard_id=program.provenance.guard_id.at[provenance_target].set(
            jnp.where(write, guard_id, -1), mode="drop"
        ),
        parent_count=program.provenance.parent_count.at[provenance_target].set(
            0, mode="drop"
        ),
        output_row_id=program.provenance.output_row_id.at[provenance_target].set(
            jnp.where(write, output_destination, -1), mode="drop"
        ),
        inherited_decision_id=(
            program.provenance.inherited_decision_id.at[provenance_target].set(
                -1, mode="drop"
            )
        ),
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
    return program.replace(output_contributions=outputs, provenance=provenance)


def append_clue_relationship_rows(
    program: GuardedTemporalConstraintProgram,
    *,
    request: HSMEvaluationRequest,
    acting_player: jnp.ndarray,
    outer_observer: jnp.ndarray,
    guard_id: jnp.ndarray,
    clue: ActionLocalClueContext,
    focused_play: jnp.ndarray,
    connection_projection: CanonicalPlayConnectionProjection,
    physical_predicate_set_ids: jnp.ndarray,
    source_by_transition: jnp.ndarray,
) -> tuple[GuardedTemporalConstraintProgram, jnp.ndarray]:
    """Append one action's canonical connection package from identity facts.

    Args:
        program, request: Canonical program and root/action coordinate.
        acting_player, outer_observer, guard_id: Authority and current Guard IDs.
        clue, focused_play, connection_projection: Focus and relationship facts.
        physical_predicate_set_ids: ``[5, MAX_PLAYERS]`` Finesse predicate IDs.
        source_by_transition: ``[MAX_TRANSITIONS]`` Source map; non-clues ``-1``.
    Returns:
        Updated program/all-rows-fit proof with stable IDs and ordered children.
    """

    focus_identity = jnp.argmax(
        (clue.outer_focus_post_clue_identity_domain & clue.identity_bits) != 0
    ).astype(jnp.int32)
    facts = jax.tree.map(lambda value: value[focus_identity], connection_projection)
    focus_identity_mask = jnp.left_shift(
        jnp.uint32(1), focus_identity.astype(jnp.uint32)
    )
    safe_transition = jnp.clip(request.target_boundary, 0, MAX_TRANSITIONS - 1)
    historical = request.target_boundary < request.evidence_boundary
    historical_source_id = source_by_transition[safe_transition]
    source_id = jnp.where(historical, historical_source_id, -1)
    publishable = jnp.where(historical, historical_source_id >= 0, guard_id >= 0)
    publish_connection = publishable & clue.valid & focused_play
    prerequisite_count = jnp.where(
        publish_connection,
        jnp.minimum(facts.prerequisite_count, MAX_HAND_SIZE),
        0,
    ).astype(jnp.int32)
    prerequisite_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    prerequisite_valid = prerequisite_axis < prerequisite_count
    prerequisite_card_ids = jnp.where(
        prerequisite_valid, facts.prerequisite_card_ids, -1
    ).astype(jnp.int32)
    prerequisite_identity_masks = jnp.where(
        prerequisite_valid,
        jnp.left_shift(
            jnp.uint32(1),
            jnp.clip(facts.prerequisite_identities, 0, 24).astype(jnp.uint32),
        ),
        jnp.uint32(0),
    )
    prerequisite_kinds = jnp.where(
        facts.prompt_owner_count > 0,
        int(WitnessKind.PROMPT),
        int(WitnessKind.FINESSE),
    ).astype(jnp.uint8)
    prompt = publish_connection & facts.prompt_connection
    finesse = publish_connection & facts.finesse_connection
    publish_obligation = prompt | finesse
    witness_kind = jnp.where(
        prompt, int(WitnessKind.PROMPT), int(WitnessKind.FINESSE)
    ).astype(jnp.uint8)
    owner = jnp.where(prompt, facts.prompt_owner[0], facts.finesse_owner).astype(
        jnp.int32
    )
    candidate_count = jnp.where(
        publish_obligation,
        jnp.minimum(facts.candidate_counts[0], MAX_HAND_SIZE),
        0,
    ).astype(jnp.int32)
    candidate_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    candidate_card_ids = jnp.where(
        candidate_axis < candidate_count, facts.candidate_card_ids[0], -1
    ).astype(jnp.int32)
    candidate_identity_mask = prerequisite_identity_masks[0]
    relationship_id = facts.relationship_id.astype(jnp.int32)
    obligation_id = connection_obligation_identity(
        relationship_id, jnp.asarray(0, dtype=jnp.int32)
    )
    connection_start = program.play_connections.count.astype(jnp.int32)
    prerequisite_start = program.play_prerequisites.count.astype(jnp.int32)
    obligation_start = program.obligations.count.astype(jnp.int32)
    witness_start = program.witnesses.count.astype(jnp.int32)
    progress_start = program.progress.count.astype(jnp.int32)
    decision_start = program.decisions.count.astype(jnp.int32)
    output_start = program.output_contributions.count.astype(jnp.int32)
    provenance_start = program.provenance.count.astype(jnp.int32)
    lane_axis = jnp.arange(5, dtype=jnp.int32)
    lane_identity = jnp.where(
        clue.clue_is_color,
        clue.clue_value.astype(jnp.int32) * 5 + lane_axis,
        lane_axis * 5 + clue.clue_value.astype(jnp.int32),
    )
    focus_lane = jnp.argmax(lane_identity == focus_identity).astype(jnp.int32)
    owner_index = jnp.clip(owner, 0, MAX_PLAYERS - 1)
    relationship_predicate_set_id = physical_predicate_set_ids[
        focus_lane, owner_index
    ]
    has_relationship_predicate = finesse & (relationship_predicate_set_id >= 0)
    relationship_predicate_set_ids = (
        jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int32)
        .at[0]
        .set(jnp.where(has_relationship_predicate, relationship_predicate_set_id, -1))
    )
    relationship_output_count = (
        publish_connection.astype(jnp.int32) * (1 + prerequisite_count)
        + publish_obligation.astype(jnp.int32) * (1 + candidate_count)
    )
    within_capacity = (
        (connection_start + publish_connection.astype(jnp.int32)
         <= program.play_connections.valid.size)
        & (prerequisite_start + prerequisite_count
           <= program.play_prerequisites.valid.size)
        & (obligation_start + publish_obligation.astype(jnp.int32)
           <= program.obligations.valid.size)
        & (witness_start + candidate_count <= program.witnesses.valid.size)
        & (progress_start + publish_connection.astype(jnp.int32)
           + publish_obligation.astype(jnp.int32) <= program.progress.valid.size)
        & (decision_start + publish_connection.astype(jnp.int32)
           + prerequisite_count + 2 * publish_obligation.astype(jnp.int32)
           <= program.decisions.valid.size)
        & (output_start + relationship_output_count
           <= program.output_contributions.valid.size)
        & (provenance_start + relationship_output_count
           <= program.provenance.valid.size)
    )
    program, connection_id = _append_connection_tables(
        program,
        publish=publish_connection,
        within_capacity=within_capacity,
        source_id=source_id,
        guard_id=guard_id,
        relationship_id=relationship_id,
        provenance_id=provenance_start,
        physical_predicate_set_count=has_relationship_predicate.astype(jnp.int32),
        physical_predicate_set_ids=relationship_predicate_set_ids,
        focus_card_id=clue.focus_card_id,
        focus_identity_mask=focus_identity_mask,
        prerequisite_count=prerequisite_count,
        prerequisite_card_ids=prerequisite_card_ids,
        prerequisite_identity_masks=prerequisite_identity_masks,
        prerequisite_kinds=prerequisite_kinds,
    )
    program, obligation_row = _append_obligation_tables(
        program,
        publish=publish_obligation,
        within_capacity=within_capacity,
        source_id=source_id,
        guard_id=guard_id,
        relationship_id=relationship_id,
        obligation_id=obligation_id,
        connection_id=connection_id,
        owner=owner,
        witness_kind=witness_kind,
        candidate_count=candidate_count,
        candidate_card_ids=candidate_card_ids,
        candidate_identity_mask=candidate_identity_mask,
        provenance_start=provenance_start,
        preceding_output_count=1 + prerequisite_count,
    )
    program = _append_relationship_outputs(
        program,
        request=request,
        acting_player=acting_player,
        outer_observer=outer_observer,
        source_id=source_id,
        guard_id=guard_id,
        relationship_id=relationship_id,
        obligation_id=obligation_id,
        connection_id=connection_id,
        obligation_row=obligation_row,
        publish_connection=publish_connection,
        publish_obligation=publish_obligation,
        prerequisite_count=prerequisite_count,
        prerequisite_card_ids=prerequisite_card_ids,
        prerequisite_identity_masks=prerequisite_identity_masks,
        focus_card_id=clue.focus_card_id,
        focus_identity_mask=focus_identity_mask,
        candidate_count=candidate_count,
        candidate_card_ids=candidate_card_ids,
        candidate_identity_mask=candidate_identity_mask,
        within_capacity=within_capacity,
    )
    return program, within_capacity
