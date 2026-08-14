"""Pack projected Play Connections and prerequisites into solver-owned rows.

The projection preserves stable relationship identity while allocating progress
and witness decisions for historical and current action semantics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp

from ..replay.limits import (
    MAX_ACTIONS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from ..solver.capacities import license_contribution_count

if TYPE_CHECKING:
    pass
from ..solver.vocabulary import (
    DecisionKind,
    KnowledgeFrameKind,
    ProgressState,
    WitnessKind,
)

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_RANK_ZERO_IDENTITY_MASK = sum(1 << identity for identity in range(0, 25, 5))
_FRAME_KIND_COUNT = len(KnowledgeFrameKind)
_COPY_COUNTS = jnp.asarray(STANDARD_IDENTITY_COPY_COUNTS, dtype=jnp.uint8)
_LICENSE_CONTRIBUTION_COUNT = license_contribution_count(MAX_HAND_SIZE)
_MAX_PLAY_PREREQUISITES = MAX_HAND_SIZE
_MAX_HISTORICAL_FOCUS_LANES = 5
_PHYSICAL_SEMANTIC_VARIANT_COUNT = MAX_PLAYERS + 1


def relationship_source_references(
    compiled,
    result,
    request,
    source_by_transition,
    guarded_result_references,
):
    """Resolve relationship Sources and historical guards for output packing.

    Args:
        compiled: Chronological semantics containing root action/guard tables.
        result: Current semantic projection with durable relationships.
        request: Target Replay Boundary used to distinguish current Sources.
        source_by_transition: Dense Source ID lookup by Replay Transition.
        guarded_result_references: Predicate/formula references already attached
            to guarded relationship rows.

    Returns:
        Connection and obligation Source IDs, connection guard IDs, the
        obligation-to-connection match mask, and obligation guard IDs. Current
        rows and rows with explicit predicate/formula guards use ``-1`` rather
        than duplicating a historical clue guard.
    """

    safe_connection_sources = jnp.clip(
        result.play_connections.source_transition_index, 0, MAX_TRANSITIONS - 1
    )
    connection_source_ids = jnp.where(
        result.play_connections.source_transition_index >= 0,
        source_by_transition[safe_connection_sources],
        -1,
    )
    safe_obligation_sources = jnp.clip(
        result.obligations.source_transition_index, 0, MAX_TRANSITIONS - 1
    )
    obligation_source_ids = jnp.where(
        result.obligations.source_transition_index >= 0,
        source_by_transition[safe_obligation_sources],
        -1,
    )
    roots = compiled.roots
    safe_connection_actions = jnp.clip(
        roots.accepted_action_id[safe_connection_sources].astype(jnp.int32),
        0,
        MAX_ACTIONS - 1,
    )
    historical_connection_guard_ids = roots.clue_guard_id[
        safe_connection_sources, safe_connection_actions
    ]
    current_connection = result.play_connections.valid & (
        result.play_connections.source_transition_index == request.target_boundary
    )
    connection_guard_ids = jnp.where(
        current_connection,
        -1,
        jnp.where(
            (result.play_connections.source_transition_index >= 0)
            & (
                result.play_connections.source_transition_index
                < request.target_boundary
            ),
            historical_connection_guard_ids,
            -1,
        ),
    )
    connection_guard_ids = jnp.where(
        (guarded_result_references.connections.predicate_set_count > 0)
        | (guarded_result_references.connections.formula_id >= 0),
        -1,
        connection_guard_ids,
    )
    safe_obligation_actions = jnp.clip(
        roots.accepted_action_id[safe_obligation_sources].astype(jnp.int32),
        0,
        MAX_ACTIONS - 1,
    )
    historical_obligation_guard_ids = roots.clue_guard_id[
        safe_obligation_sources, safe_obligation_actions
    ]
    obligation_connection_match = (
        result.obligations.valid[:, None]
        & result.play_connections.valid[None, :]
        & (
            result.obligations.source_transition_index[:, None]
            == result.play_connections.source_transition_index[None, :]
        )
        & (
            result.obligations.provenance_id[:, None]
            == result.play_connections.provenance_id[None, :]
        )
        & (
            result.obligations.focus_card_id[:, None]
            == result.play_connections.focus_card_id[None, :]
        )
        & (
            result.obligations.focus_identity_mask[:, None]
            == result.play_connections.focus_identity_mask[None, :]
        )
    )
    current_obligation = jnp.any(
        obligation_connection_match & current_connection[None, :], axis=1
    )
    matched_connection = jnp.argmax(obligation_connection_match, axis=1)
    current_obligation_guard_ids = connection_guard_ids[matched_connection]
    obligation_guard_ids = jnp.where(
        current_obligation,
        current_obligation_guard_ids,
        jnp.where(
            (result.obligations.source_transition_index >= 0)
            & (result.obligations.source_transition_index < request.target_boundary),
            historical_obligation_guard_ids,
            -1,
        ),
    )
    obligation_guard_ids = jnp.where(
        (guarded_result_references.obligations.predicate_set_count > 0)
        | (guarded_result_references.obligations.formula_id >= 0),
        -1,
        obligation_guard_ids,
    )
    return (
        connection_source_ids,
        obligation_source_ids,
        connection_guard_ids,
        obligation_connection_match,
        obligation_guard_ids,
    )


def _append_relationship_decisions(
    decisions,
    represented_decision_count,
    required_typed_decisions,
    typed_relations_within_capacity,
    typed_connection_valid,
    typed_prerequisite_valid,
    progress_decision_ids,
    witness_decision_ids,
    packed_connection_prerequisite_count,
):
    """Append progress and witness decisions for packed relationship rows."""

    decision_capacity = jnp.asarray(decisions.valid.size, dtype=jnp.int32)
    progress_state = jnp.where(
        packed_connection_prerequisite_count == 0,
        int(ProgressState.READY),
        int(ProgressState.WAITING),
    ).astype(jnp.uint32)
    progress_rows = jnp.where(
        typed_connection_valid, progress_decision_ids, decision_capacity
    )
    decisions = decisions.replace(
        count=jnp.where(
            typed_relations_within_capacity,
            required_typed_decisions,
            represented_decision_count,
        ),
        valid=decisions.valid.at[progress_rows].set(
            typed_connection_valid, mode="drop"
        ),
        kind=decisions.kind.at[progress_rows].set(
            jnp.where(typed_connection_valid, int(DecisionKind.PROGRESS), 0).astype(
                jnp.uint8
            ),
            mode="drop",
        ),
        domain_size=decisions.domain_size.at[progress_rows].set(
            jnp.where(typed_connection_valid, len(ProgressState), 0).astype(jnp.uint8),
            mode="drop",
        ),
        domain_mask=decisions.domain_mask.at[progress_rows].set(
            jnp.where(
                typed_connection_valid,
                jnp.left_shift(jnp.uint32(1), progress_state),
                jnp.uint32(0),
            ),
            mode="drop",
        ),
    )
    witness_rows = jnp.where(
        typed_prerequisite_valid, witness_decision_ids, decision_capacity
    )
    return decisions.replace(
        valid=decisions.valid.at[witness_rows].set(
            typed_prerequisite_valid, mode="drop"
        ),
        kind=decisions.kind.at[witness_rows].set(
            jnp.where(typed_prerequisite_valid, int(DecisionKind.WITNESS), 0).astype(
                jnp.uint8
            ),
            mode="drop",
        ),
        domain_size=decisions.domain_size.at[witness_rows].set(
            jnp.where(typed_prerequisite_valid, 2, 0).astype(jnp.uint8), mode="drop"
        ),
        domain_mask=decisions.domain_mask.at[witness_rows].set(
            jnp.where(typed_prerequisite_valid, jnp.uint32(1), jnp.uint32(0)),
            mode="drop",
        ),
    )


def pack_projected_relationship_rows(
    request,
    result,
    program,
    represented_decision_count,
    guarded_result_references,
    decisions,
    identity_decision_count,
    connection_source_ids,
    connection_guard_ids,
    obligation_connection_match,
):
    """Pack typed Play Connections, prerequisites, and their decisions."""

    action_guard_ids = jnp.full((MAX_ACTIONS,), -1, dtype=jnp.int32)
    connection_storage = program.play_connections
    prerequisite_storage = program.play_prerequisites
    result_prerequisite_width = result.play_connections.prerequisite_card_ids.shape[1]
    result_prerequisite_axis = jnp.arange(result_prerequisite_width, dtype=jnp.int32)
    declared_prerequisite_slot = (
        result_prerequisite_axis[None, :]
        < result.play_connections.prerequisite_count[:, None]
    )
    result_prerequisite_slot = (
        declared_prerequisite_slot
        & (result.play_connections.prerequisite_card_ids >= 0)
        & (result.play_connections.prerequisite_card_ids < identity_decision_count)
        & (result.play_connections.prerequisite_identity_masks != 0)
    )
    historical_connection_opportunity = (
        result.play_connections.valid
        & (connection_source_ids >= 0)
        & (
            (result.play_connections.source_transition_index < request.target_boundary)
            | (connection_guard_ids >= 0)
            | (guarded_result_references.connections.predicate_set_count > 0)
            | (guarded_result_references.connections.formula_id >= 0)
        )
        & (result.play_connections.focus_card_id >= 0)
        & (result.play_connections.focus_card_id < identity_decision_count)
        & (result.play_connections.focus_identity_mask != 0)
        & (result.play_connections.prerequisite_count <= _MAX_PLAY_PREREQUISITES)
    )
    typed_connection_count = jnp.sum(historical_connection_opportunity, dtype=jnp.int32)
    packed_result_connections = jnp.nonzero(
        historical_connection_opportunity,
        size=connection_storage.valid.size,
        fill_value=0,
    )[0]
    typed_connection_axis = jnp.arange(connection_storage.valid.size, dtype=jnp.int32)
    preliminary_connection_valid = typed_connection_axis < typed_connection_count
    result_connection_to_typed = (
        jnp.full((result.play_connections.valid.size,), -1, dtype=jnp.int32)
        .at[
            jnp.where(
                preliminary_connection_valid,
                packed_result_connections,
                result.play_connections.valid.size,
            )
        ]
        .set(
            jnp.where(preliminary_connection_valid, typed_connection_axis, -1),
            mode="drop",
        )
    )
    obligation_connection_match_count = jnp.sum(
        obligation_connection_match, axis=1, dtype=jnp.int32
    )
    matched_result_connection = jnp.argmax(obligation_connection_match, axis=1)
    result_obligation_to_typed = jnp.where(
        result.obligations.valid & (obligation_connection_match_count == 1),
        result_connection_to_typed[matched_result_connection],
        -1,
    ).astype(jnp.int32)
    historical_obligation = result.obligations.valid & (
        result.obligations.source_transition_index < request.target_boundary
    )
    historical_connection = result.play_connections.valid & (
        result.play_connections.source_transition_index < request.target_boundary
    )
    historical_connections_mapped = jnp.all(
        ~historical_connection | (result_connection_to_typed >= 0)
    )
    historical_obligations_mapped = jnp.all(
        ~historical_obligation | (result_obligation_to_typed >= 0)
    )
    prerequisite_opportunity = (
        historical_connection_opportunity[:, None] & result_prerequisite_slot
    )
    typed_prerequisite_count = jnp.sum(prerequisite_opportunity, dtype=jnp.int32)
    packed_result_prerequisites = jnp.nonzero(
        prerequisite_opportunity.reshape(-1),
        size=prerequisite_storage.valid.size,
        fill_value=0,
    )[0]
    packed_prerequisite_connection = (
        packed_result_prerequisites // result_prerequisite_width
    )
    packed_prerequisite_order = packed_result_prerequisites % result_prerequisite_width
    typed_prerequisite_axis = jnp.arange(
        prerequisite_storage.valid.size, dtype=jnp.int32
    )
    preliminary_prerequisite_valid = typed_prerequisite_axis < typed_prerequisite_count
    decision_capacity = jnp.asarray(decisions.valid.size, dtype=jnp.int32)
    required_typed_decisions = (
        represented_decision_count + typed_connection_count + typed_prerequisite_count
    )
    typed_relations_within_capacity = (
        (typed_connection_count <= connection_storage.valid.size)
        & (typed_prerequisite_count <= prerequisite_storage.valid.size)
        & (required_typed_decisions <= decision_capacity)
        & historical_connections_mapped
        & historical_obligations_mapped
    )
    typed_connection_valid = (
        preliminary_connection_valid & typed_relations_within_capacity
    )
    typed_prerequisite_valid = (
        preliminary_prerequisite_valid & typed_relations_within_capacity
    )
    typed_connection_count = jnp.where(
        typed_relations_within_capacity, typed_connection_count, 0
    )
    typed_prerequisite_count = jnp.where(
        typed_relations_within_capacity, typed_prerequisite_count, 0
    )
    packed_connection_prerequisite_count = jnp.sum(
        result_prerequisite_slot, axis=1, dtype=jnp.int32
    )[packed_result_connections]
    connection_prerequisite_end = jnp.cumsum(
        packed_connection_prerequisite_count, dtype=jnp.int32
    )
    connection_prerequisite_start = (
        connection_prerequisite_end - packed_connection_prerequisite_count
    )
    progress_decision_ids = (represented_decision_count + typed_connection_axis).astype(
        jnp.int32
    )
    witness_decision_ids = (
        represented_decision_count + typed_connection_count + typed_prerequisite_axis
    ).astype(jnp.int32)
    typed_connections = connection_storage.replace(
        count=typed_connection_count,
        valid=typed_connection_valid,
        source_id=jnp.where(
            typed_connection_valid, connection_source_ids[packed_result_connections], -1
        ).astype(jnp.int32),
        focus_card_id=jnp.where(
            typed_connection_valid,
            result.play_connections.focus_card_id[packed_result_connections],
            -1,
        ).astype(jnp.int32),
        identity_decision_id=jnp.where(
            typed_connection_valid,
            result.play_connections.focus_card_id[packed_result_connections],
            -1,
        ).astype(jnp.int32),
        prerequisite_start=jnp.where(
            typed_connection_valid, connection_prerequisite_start, -1
        ).astype(jnp.int32),
        prerequisite_count=jnp.where(
            typed_connection_valid, packed_connection_prerequisite_count, 0
        ).astype(jnp.int32),
        progress_decision_id=jnp.where(
            typed_connection_valid, progress_decision_ids, -1
        ).astype(jnp.int32),
        guard_id=jnp.where(
            typed_connection_valid, connection_guard_ids[packed_result_connections], -1
        ).astype(jnp.int32),
        physical_predicate_set_count=jnp.where(
            typed_connection_valid,
            guarded_result_references.connections.predicate_set_count[
                packed_result_connections
            ],
            0,
        ).astype(jnp.int32),
        physical_predicate_set_ids=jnp.where(
            typed_connection_valid[:, None],
            guarded_result_references.connections.predicate_set_ids[
                packed_result_connections
            ],
            -1,
        ).astype(jnp.int32),
        physical_predicate_set_expected=jnp.where(
            typed_connection_valid[:, None],
            guarded_result_references.connections.predicate_set_expected[
                packed_result_connections
            ],
            True,
        ),
        formula_id=jnp.where(
            typed_connection_valid,
            guarded_result_references.connections.formula_id[packed_result_connections],
            -1,
        ).astype(jnp.int32),
        formula_expected=jnp.where(
            typed_connection_valid,
            guarded_result_references.connections.formula_expected[
                packed_result_connections
            ],
            True,
        ),
        focus_identity_mask=jnp.where(
            typed_connection_valid,
            result.play_connections.focus_identity_mask[packed_result_connections],
            jnp.uint32(0),
        ),
    )
    typed_prerequisite_cards = result.play_connections.prerequisite_card_ids[
        packed_prerequisite_connection, packed_prerequisite_order
    ]
    typed_prerequisites = prerequisite_storage.replace(
        count=typed_prerequisite_count,
        valid=typed_prerequisite_valid,
        connection_id=jnp.where(
            typed_prerequisite_valid,
            result_connection_to_typed[packed_prerequisite_connection],
            -1,
        ).astype(jnp.int32),
        order=jnp.where(typed_prerequisite_valid, packed_prerequisite_order, 0).astype(
            jnp.int32
        ),
        card_id=jnp.where(
            typed_prerequisite_valid, typed_prerequisite_cards, -1
        ).astype(jnp.int32),
        identity_decision_id=jnp.where(
            typed_prerequisite_valid, typed_prerequisite_cards, -1
        ).astype(jnp.int32),
        witness_decision_id=jnp.where(
            typed_prerequisite_valid, witness_decision_ids, -1
        ).astype(jnp.int32),
        guard_id=jnp.where(
            typed_prerequisite_valid,
            connection_guard_ids[packed_prerequisite_connection],
            -1,
        ).astype(jnp.int32),
        source_id=jnp.where(
            typed_prerequisite_valid,
            connection_source_ids[packed_prerequisite_connection],
            -1,
        ).astype(jnp.int32),
        kind=jnp.where(typed_prerequisite_valid, int(WitnessKind.PROMPT), 0).astype(
            jnp.uint8
        ),
        identity_mask=jnp.where(
            typed_prerequisite_valid,
            result.play_connections.prerequisite_identity_masks[
                packed_prerequisite_connection, packed_prerequisite_order
            ],
            jnp.uint32(0),
        ),
    )
    decisions = _append_relationship_decisions(
        decisions,
        represented_decision_count,
        required_typed_decisions,
        typed_relations_within_capacity,
        typed_connection_valid,
        typed_prerequisite_valid,
        progress_decision_ids,
        witness_decision_ids,
        packed_connection_prerequisite_count,
    )
    represented_decision_count = decisions.count
    program = program.replace(
        decisions=decisions,
        play_connections=typed_connections,
        play_prerequisites=typed_prerequisites,
    )
    return (
        action_guard_ids,
        result_connection_to_typed,
        result_obligation_to_typed,
        typed_relations_within_capacity,
        decisions,
        represented_decision_count,
        program,
    )
