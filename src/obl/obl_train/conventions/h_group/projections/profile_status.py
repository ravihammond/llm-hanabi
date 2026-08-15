"""Publication policy for exact profiler outcomes."""

from __future__ import annotations

import jax.numpy as jnp

from .profile_result import (
    MAX_UNSATISFIABLE_CORE_ROWS,
    HSMEvaluationFailure,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMSemanticCoordinateKind,
    HSMUnsatisfiableCore,
)
from .profile_semantic import ProfileSemanticResult
from ..replay.projection import HSMEvaluationRequest


def _topology_id_from_action_count(action_count: jnp.ndarray) -> jnp.ndarray:
    """Derive the supported topology ID from canonical action geometry."""

    action_count = action_count.astype(jnp.int16)
    return jnp.select(
        (
            action_count == 21,
            action_count == 31,
            action_count == 39,
            action_count == 49,
        ),
        (
            jnp.asarray(2, dtype=jnp.uint8),
            jnp.asarray(3, dtype=jnp.uint8),
            jnp.asarray(4, dtype=jnp.uint8),
            jnp.asarray(5, dtype=jnp.uint8),
        ),
        default=jnp.asarray(0, dtype=jnp.uint8),
    )


def _unsatisfiable_core(
    result: ProfileSemanticResult,
    request: HSMEvaluationRequest,
    category: jnp.ndarray,
) -> HSMUnsatisfiableCore:
    """Select one privacy-safe coordinate for an exact unsatisfiable result."""

    observer_failure = category == int(
        HSMEvaluationFailureCategory.OBSERVER_EVIDENCE_UNSATISFIABLE
    )
    semantic_failure = category == int(
        HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE
    )
    logical_failure = observer_failure | semantic_failure
    impossible_card = result.card_notes.valid & (
        result.card_notes.candidate_identity_mask == 0
    )
    card_row = jnp.argmin(
        jnp.where(
            impossible_card,
            result.card_notes.stable_card_id.astype(jnp.int16),
            jnp.asarray(jnp.iinfo(jnp.int16).max, dtype=jnp.int16),
        )
    ).astype(jnp.int32)
    subject_index = jnp.where(
        observer_failure,
        result.card_notes.stable_card_id[card_row].astype(jnp.int16),
        jnp.asarray(-1, dtype=jnp.int16),
    )
    coordinate_kind = jnp.where(
        observer_failure,
        int(HSMSemanticCoordinateKind.STABLE_CARD),
        int(HSMSemanticCoordinateKind.EVALUATION),
    ).astype(jnp.uint8)
    valid = jnp.arange(MAX_UNSATISFIABLE_CORE_ROWS) == 0
    valid &= logical_failure
    int16_padding = jnp.full((MAX_UNSATISFIABLE_CORE_ROWS,), -1, dtype=jnp.int16)
    int32_padding = jnp.full((MAX_UNSATISFIABLE_CORE_ROWS,), -1, dtype=jnp.int32)
    return HSMUnsatisfiableCore(
        count=logical_failure.astype(jnp.int16),
        valid=valid,
        coordinate_kind=jnp.where(valid, coordinate_kind, jnp.uint8(0)),
        transition_index=int16_padding,
        rule_index=int16_padding,
        subject_index=jnp.where(valid, subject_index, int16_padding),
        evidence_boundary=jnp.where(valid, request.evidence_boundary, int16_padding),
        provenance_id=int32_padding,
        subset_minimal=logical_failure,
    )


def profiled_catalogue_status(
    result: ProfileSemanticResult,
    request: HSMEvaluationRequest,
    legal_action_mask: jnp.ndarray,
) -> tuple[jnp.ndarray, HSMEvaluationFailure]:
    """Return exact logical completion status without revalidating trusted output.

    Args:
        result: Completed profiler-owned semantic result.
        request: Observer and topology evaluation coordinates.
        legal_action_mask: Authority-legal candidates represented by the result.

    Returns:
        The scalar success flag and a command-owned failure value. The failure
        value is canonically inactive when the result completed successfully.
    """

    observer_failure = jnp.any(
        result.card_notes.valid & (result.card_notes.candidate_identity_mask == 0)
    )
    semantic_failure = (
        (result.solver_diagnostics.retained_interpretation_count < 1)
        & jnp.any(legal_action_mask)
        & ~observer_failure
    )
    success = ~observer_failure & ~semantic_failure
    category = jnp.where(
        observer_failure,
        int(HSMEvaluationFailureCategory.OBSERVER_EVIDENCE_UNSATISFIABLE),
        jnp.where(
            semantic_failure,
            int(HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE),
            0,
        ),
    ).astype(jnp.uint8)
    phase = jnp.where(
        observer_failure,
        int(HSMEvaluationPhase.ARCHIVE_PROJECTION),
        jnp.where(semantic_failure, int(HSMEvaluationPhase.EXACT_SOLVING), 0),
    ).astype(jnp.uint8)
    failure = HSMEvaluationFailure(
        category=category,
        phase=phase,
        generation_id=result.generation_id,
        target_boundary=result.target_boundary,
        evidence_boundary=result.evidence_boundary,
        perspective_player=result.perspective_player,
        topology_id=_topology_id_from_action_count(request.action_count),
        legal_action_mask=legal_action_mask,
        unsatisfiable_core=_unsatisfiable_core(result, request, category),
    )
    return success, failure
