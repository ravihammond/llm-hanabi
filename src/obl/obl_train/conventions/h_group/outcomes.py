"""Validation and publication policy for fixed-shape HSM outcomes."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .contract import (
    HSMDiagnoses,
    HSMConsensusProjection,
    HSMEvaluationFailure,
    HSMEvaluationFailureCategory,
    HSMEvaluationRequest,
    HSMFullDiagnosticOutcome,
    HSMFullDiagnosticPayload,
    HSMResult,
    HSMSelectedActionOutcome,
    HSMSelectedActionProjection,
    empty_hsm_result,
)


def _result_invariant_failures(
    result: HSMResult,
    request: HSMEvaluationRequest,
) -> dict[str, jnp.ndarray]:
    """Evaluate the shared eager/JIT publication invariants."""

    classification = result.action_classification
    final_overlap = jnp.any(
        classification.final_follow_mask & classification.final_violation_mask
    )
    rule_overlap = jnp.any(
        classification.rule_follow_mask & classification.rule_violation_mask
    )
    final_classified = (
        classification.final_follow_mask | classification.final_violation_mask
    )
    rule_classified = jnp.any(
        classification.rule_follow_mask | classification.rule_violation_mask,
        axis=0,
    )
    classified = final_classified | rule_classified
    semantic_payload = (
        jnp.any(classified)
        | jnp.any(classification.focused_meaning_mask)
        | jnp.any(classification.semantic_evidence_mask)
    )
    noop_action_id = request.noop_action_id.astype(jnp.int32)
    return {
        "capacity": ~result.capacity_diagnostics.within_proven_capacity,
        "empty_interpretation": (
            result.solver_diagnostics.retained_interpretation_count < 1
        ),
        "final_overlap": final_overlap,
        "rule_overlap": rule_overlap,
        "unavailable_payload": ~classification.available & semantic_payload,
        "noop_classified": classified[noop_action_id],
        "illegal_classified": jnp.any(classified & ~request.legal_action_mask),
        "padded_classified": jnp.any(classified & ~classification.action_valid),
    }


def _outcome_status(
    result: HSMResult,
    request: HSMEvaluationRequest,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Derive fixed-shape success validity and failure category under JIT."""

    failures = _result_invariant_failures(result, request)
    semantic_failure = failures["empty_interpretation"]
    structural_failure = jnp.any(
        jnp.stack(
            tuple(
                failure
                for name, failure in failures.items()
                if name != "empty_interpretation"
            )
        )
    )
    success_valid = ~structural_failure & ~semantic_failure
    category = jnp.where(
        structural_failure,
        int(HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE),
        jnp.where(
            semantic_failure,
            int(HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE),
            0,
        ),
    ).astype(jnp.uint8)
    return success_valid, category


def full_diagnostic_outcome(
    result: HSMResult,
    request: HSMEvaluationRequest,
) -> HSMFullDiagnosticOutcome:
    """Publish one complete full-diagnostic success or typed failure.

    Args:
        result: Complete internal HSM Result candidate.
        request: Evaluation coordinate that produced the candidate.

    Returns:
        A fixed-shape mutually exclusive full-diagnostic outcome.
    """

    success_valid, category = _outcome_status(result, request)
    padding = empty_hsm_result(
        generation_id=result.generation_id,
        request=request,
        exact_status=result.exact_status,
    )
    published_result = jax.tree_util.tree_map(
        lambda value, padded: jnp.where(success_valid, value, padded),
        result,
        padding,
    )
    diagnoses = HSMDiagnoses(
        count=success_valid.astype(jnp.int32),
        valid=jnp.asarray([success_valid], dtype=jnp.bool_),
        card_notes=published_result.card_notes,
        play_connections=published_result.play_connections,
        obligations=published_result.obligations,
        action_classification=published_result.action_classification,
    )
    consensus = HSMConsensusProjection(
        card_notes=published_result.card_notes,
        play_connections=published_result.play_connections,
        obligations=published_result.obligations,
        action_classification=published_result.action_classification,
    )
    return HSMFullDiagnosticOutcome(
        success_valid=success_valid,
        failure_valid=~success_valid,
        success=HSMFullDiagnosticPayload(
            result=published_result,
            diagnoses=diagnoses,
            consensus=consensus,
        ),
        failure=HSMEvaluationFailure(
            category=category,
            generation_id=result.generation_id,
            target_boundary=result.target_boundary,
            evidence_boundary=result.evidence_boundary,
            perspective_player=result.perspective_player,
            semantic_profile_id=result.semantic_profile_id,
        ),
    )


def selected_action_outcome(
    result: HSMResult,
    request: HSMEvaluationRequest,
    selected_action_id: jnp.ndarray,
) -> HSMSelectedActionOutcome:
    """Publish one exact selected-action success without diagnostic tables.

    Args:
        result: Complete internal HSM Result candidate.
        request: Evaluation coordinate that produced the candidate.
        selected_action_id: Canonical Action ID to project.

    Returns:
        A fixed-shape mutually exclusive selected-action outcome.
    """

    result_valid, result_category = _outcome_status(result, request)
    action_id = selected_action_id.astype(jnp.int32)
    safe_action_id = jnp.clip(action_id, 0, request.legal_action_mask.size - 1)
    selected_action_valid = (
        (action_id >= 0)
        & (action_id < request.action_count.astype(jnp.int32))
        & (action_id != request.noop_action_id.astype(jnp.int32))
        & request.legal_action_mask[safe_action_id]
    )
    success_valid = result_valid & selected_action_valid
    category = jnp.where(
        result_valid & ~selected_action_valid,
        int(HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE),
        result_category,
    ).astype(jnp.uint8)
    classification = result.action_classification
    success = HSMSelectedActionProjection(
        generation_id=result.generation_id,
        target_boundary=result.target_boundary,
        evidence_boundary=result.evidence_boundary,
        perspective_player=result.perspective_player,
        semantic_profile_id=result.semantic_profile_id,
        exact_status=result.exact_status,
        selected_action_id=selected_action_id,
        final_follow=(success_valid & classification.final_follow_mask[safe_action_id]),
        final_violation=(
            success_valid & classification.final_violation_mask[safe_action_id]
        ),
        rule_follow_mask=(
            success_valid & classification.rule_follow_mask[:, safe_action_id]
        ),
        rule_violation_mask=(
            success_valid & classification.rule_violation_mask[:, safe_action_id]
        ),
    )
    return HSMSelectedActionOutcome(
        success_valid=success_valid,
        failure_valid=~success_valid,
        success=success,
        failure=HSMEvaluationFailure(
            category=category,
            generation_id=result.generation_id,
            target_boundary=result.target_boundary,
            evidence_boundary=result.evidence_boundary,
            perspective_player=result.perspective_player,
            semantic_profile_id=result.semantic_profile_id,
        ),
    )


def validate_hsm_result(
    result: HSMResult,
    request: HSMEvaluationRequest,
) -> None:
    """Validate public action-classification invariants in eager code.

    Args:
        result: Complete result to validate before publication.
        request: Request whose legal-action geometry produced the result.

    Raises:
        ValueError: If the result cannot be published as a complete success.
    """

    failures = _result_invariant_failures(result, request)
    checks = (
        ("capacity", "HSM Result exceeds a proven structural capacity"),
        (
            "empty_interpretation",
            "HSM Result must retain at least one exact interpretation",
        ),
        ("final_overlap", "final follow and violation masks must be disjoint"),
        (
            "rule_overlap",
            "classification-row follow and violation masks must be disjoint",
        ),
        (
            "unavailable_payload",
            "action semantics must be empty when classification is unavailable",
        ),
        (
            "noop_classified",
            "acting-player NOOP must remain semantically neutral",
        ),
        (
            "illegal_classified",
            "HSM classification must be a subset of legal actions",
        ),
        (
            "padded_classified",
            "padded action slots cannot be semantically classified",
        ),
    )
    for name, message in checks:
        if bool(failures[name]):
            raise ValueError(message)


def require_full_diagnostic_success(
    outcome: HSMFullDiagnosticOutcome,
    *,
    consumer: str,
) -> HSMResult:
    """Return one complete HSM Result or abort an eager consumer.

    Args:
        outcome: Full-diagnostic success-or-failure outcome.
        consumer: Short caller label used in an actionable error.

    Returns:
        The active complete HSM Result payload.

    Raises:
        ValueError: If eager evaluation produced a typed HSM failure.
    """

    if not isinstance(outcome.success_valid, jax.core.Tracer) and not bool(
        outcome.success_valid
    ):
        raise ValueError(
            f"{consumer} failed with HSM category {int(outcome.failure.category)}"
        )
    return outcome.success.result
