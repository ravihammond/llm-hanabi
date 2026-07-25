"""Validation and publication policy for fixed-shape HSM outcomes."""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp

from .contract import (
    HSMDiagnoses,
    HSMConsensusProjection,
    HSMEvaluationFailure,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMEvaluationRequest,
    HSMFullDiagnosticOutcome,
    HSMFullDiagnosticPayload,
    HSMInvariantFailure,
    HSMResult,
    HSMSemanticCoordinateKind,
    HSMSelectedActionOutcome,
    HSMSelectedActionProjection,
    HSMUnsatisfiableCore,
    MAX_ACTIONS,
    MAX_INVARIANT_FAILURES,
    MAX_UNSATISFIABLE_CORE_ROWS,
    empty_hsm_result,
)


@lru_cache(maxsize=2)
def _generated_manifest_digests(
    output_mode: str,
) -> tuple[tuple[int, ...], ...]:
    """Return generated 256-bit manifest identities for topologies two to five."""

    from .manifests import OutputMode, generate_capacity_manifest

    mode = OutputMode(output_mode)
    digests: list[tuple[int, ...]] = []
    for num_players in range(2, 6):
        manifest = generate_capacity_manifest(num_players, output_mode=mode)
        digest = bytes.fromhex(manifest.manifest_id.rsplit(":", 1)[-1])
        digests.append(tuple(digest))
    return tuple(digests)


def _failure_static_identity(
    request: HSMEvaluationRequest,
    *,
    output_mode: str,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Derive topology and generated capacity-manifest identity under JIT."""

    action_count = request.action_count.astype(jnp.int16)
    topology_id = jnp.select(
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
    manifest_index = jnp.clip(topology_id.astype(jnp.int32) - 2, 0, 3)
    manifest_digests = jnp.asarray(
        _generated_manifest_digests(output_mode),
        dtype=jnp.uint8,
    )
    return topology_id, manifest_digests[manifest_index]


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
        "observer_evidence_unsatisfiable": jnp.any(
            result.card_notes.valid
            & (result.card_notes.candidate_identity_mask == 0)
        ),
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
) -> tuple[jnp.ndarray, jnp.ndarray, dict[str, jnp.ndarray]]:
    """Derive fixed-shape success validity and failure category under JIT."""

    failures = _result_invariant_failures(result, request)
    observer_failure = failures["observer_evidence_unsatisfiable"]
    semantic_failure = failures["empty_interpretation"] & ~observer_failure
    structural_failure = jnp.any(
        jnp.stack(
            tuple(
                failure
                for name, failure in failures.items()
                if name
                not in ("observer_evidence_unsatisfiable", "empty_interpretation")
            )
        )
    )
    success_valid = ~structural_failure & ~observer_failure & ~semantic_failure
    category = jnp.where(
        structural_failure,
        int(HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE),
        jnp.where(
            observer_failure,
            int(HSMEvaluationFailureCategory.OBSERVER_EVIDENCE_UNSATISFIABLE),
            jnp.where(
                semantic_failure,
                int(HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE),
                0,
            ),
        ),
    ).astype(jnp.uint8)
    return success_valid, category, failures


def _invariant_failure(
    result: HSMResult,
    request: HSMEvaluationRequest,
    failures: dict[str, jnp.ndarray],
) -> HSMInvariantFailure:
    """Materialize all structural defects in canonical precedence order."""

    classification = result.action_classification
    final_overlap = (
        classification.final_follow_mask & classification.final_violation_mask
    )
    rule_overlap = (
        classification.rule_follow_mask & classification.rule_violation_mask
    )
    classified = (
        classification.final_follow_mask
        | classification.final_violation_mask
        | jnp.any(
            classification.rule_follow_mask | classification.rule_violation_mask,
            axis=0,
        )
    )
    unavailable_subject = jnp.where(
        jnp.any(classified),
        jnp.argmax(classified).astype(jnp.int16),
        jnp.asarray(-1, dtype=jnp.int16),
    )
    rule_overlap_flat = jnp.argmax(rule_overlap.reshape(-1)).astype(jnp.int32)
    active = jnp.stack(
        (
            failures["capacity"],
            failures["final_overlap"],
            failures["rule_overlap"],
            failures["unavailable_payload"],
            failures["noop_classified"],
            failures["illegal_classified"],
            failures["padded_classified"],
        )
    )
    subject_by_defect = jnp.asarray(
        [
            -1,
            jnp.argmax(final_overlap),
            rule_overlap_flat % MAX_ACTIONS,
            unavailable_subject,
            request.noop_action_id,
            jnp.argmax(classified & ~request.legal_action_mask),
            jnp.argmax(classified & ~classification.action_valid),
        ],
        dtype=jnp.int16,
    )
    rule_by_defect = jnp.asarray(
        [
            -1,
            -1,
            rule_overlap_flat // MAX_ACTIONS,
            -1,
            -1,
            -1,
            -1,
        ],
        dtype=jnp.int16,
    )
    active_indices = jnp.nonzero(
        active,
        size=MAX_INVARIANT_FAILURES,
        fill_value=-1,
    )[0]
    safe_indices = jnp.maximum(active_indices, 0)
    count = jnp.sum(active.astype(jnp.int16))
    valid = jnp.arange(MAX_INVARIANT_FAILURES, dtype=jnp.int16) < count
    padding = jnp.full((MAX_INVARIANT_FAILURES,), -1, dtype=jnp.int16)
    defect = jnp.where(
        valid,
        safe_indices.astype(jnp.uint8) + 1,
        jnp.asarray(0, dtype=jnp.uint8),
    )
    primary_defect = jnp.where(
        count > 0,
        defect[0],
        jnp.asarray(0, dtype=jnp.uint8),
    )
    return HSMInvariantFailure(
        primary_defect=primary_defect,
        count=count,
        valid=valid,
        defect=defect,
        transition_index=padding,
        rule_index=jnp.where(valid, rule_by_defect[safe_indices], padding),
        subject_index=jnp.where(valid, subject_by_defect[safe_indices], padding),
        evidence_boundary=jnp.where(valid, request.evidence_boundary, padding),
        provenance_id=padding.astype(jnp.int32),
    )


def _unsatisfiable_core(
    result: HSMResult,
    request: HSMEvaluationRequest,
    category: jnp.ndarray,
) -> HSMUnsatisfiableCore:
    """Select the lexicographically first proof-guided logical core."""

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
    card_row = jnp.argmax(impossible_card).astype(jnp.int32)
    source_row = jnp.argmin(
        jnp.where(
            result.relaxed_sources.valid,
            result.relaxed_sources.source_transition_index,
            jnp.asarray(jnp.iinfo(jnp.int16).max, dtype=jnp.int16),
        )
    ).astype(jnp.int32)
    has_source = jnp.any(result.relaxed_sources.valid)
    coordinate_kind = jnp.where(
        observer_failure,
        int(HSMSemanticCoordinateKind.STABLE_CARD),
        jnp.where(
            has_source,
            int(HSMSemanticCoordinateKind.TRANSITION),
            int(HSMSemanticCoordinateKind.EVALUATION),
        ),
    ).astype(jnp.uint8)
    transition_index = jnp.where(
        semantic_failure & has_source,
        result.relaxed_sources.source_transition_index[source_row],
        jnp.asarray(-1, dtype=jnp.int16),
    )
    subject_index = jnp.where(
        observer_failure,
        result.card_notes.stable_card_id[card_row].astype(jnp.int16),
        jnp.asarray(-1, dtype=jnp.int16),
    )
    valid = jnp.arange(MAX_UNSATISFIABLE_CORE_ROWS) == 0
    valid = valid & logical_failure
    int16_padding = jnp.full(
        (MAX_UNSATISFIABLE_CORE_ROWS,), -1, dtype=jnp.int16
    )
    int32_padding = jnp.full(
        (MAX_UNSATISFIABLE_CORE_ROWS,), -1, dtype=jnp.int32
    )
    return HSMUnsatisfiableCore(
        count=logical_failure.astype(jnp.int16),
        valid=valid,
        coordinate_kind=jnp.where(
            valid,
            coordinate_kind,
            jnp.asarray(0, dtype=jnp.uint8),
        ),
        transition_index=jnp.where(valid, transition_index, int16_padding),
        rule_index=int16_padding,
        subject_index=jnp.where(valid, subject_index, int16_padding),
        evidence_boundary=jnp.where(
            valid,
            request.evidence_boundary,
            int16_padding,
        ),
        provenance_id=int32_padding,
        subset_minimal=logical_failure,
    )


def _failure_phase(category: jnp.ndarray) -> jnp.ndarray:
    """Map a failure category to its canonical detecting phase."""

    return jnp.where(
        category
        == int(HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE),
        int(HSMEvaluationPhase.STRUCTURAL_VALIDATION),
        jnp.where(
            category
            == int(HSMEvaluationFailureCategory.OBSERVER_EVIDENCE_UNSATISFIABLE),
            int(HSMEvaluationPhase.ARCHIVE_PROJECTION),
            jnp.where(
                category
                == int(HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE),
                int(HSMEvaluationPhase.EXACT_SOLVING),
                0,
            ),
        ),
    ).astype(jnp.uint8)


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

    success_valid, category, failures = _outcome_status(result, request)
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
    topology_id, manifest_id = _failure_static_identity(
        request,
        output_mode="full-diagnostic",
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
            phase=_failure_phase(category),
            generation_id=result.generation_id,
            target_boundary=result.target_boundary,
            evidence_boundary=result.evidence_boundary,
            perspective_player=result.perspective_player,
            topology_id=topology_id,
            capacity_manifest_id=manifest_id,
            semantic_program_id=request.semantic_profile.profile_id,
            semantic_profile_id=result.semantic_profile_id,
            unsatisfiable_core=_unsatisfiable_core(result, request, category),
            invariant_failure=_invariant_failure(result, request, failures),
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

    result_valid, result_category, failures = _outcome_status(result, request)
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
    failures = dict(failures)
    failures["padded_classified"] = (
        failures["padded_classified"] | (result_valid & ~selected_action_valid)
    )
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
    topology_id, manifest_id = _failure_static_identity(
        request,
        output_mode="selected-action",
    )
    return HSMSelectedActionOutcome(
        success_valid=success_valid,
        failure_valid=~success_valid,
        success=success,
        failure=HSMEvaluationFailure(
            category=category,
            phase=_failure_phase(category),
            generation_id=result.generation_id,
            target_boundary=result.target_boundary,
            evidence_boundary=result.evidence_boundary,
            perspective_player=result.perspective_player,
            topology_id=topology_id,
            capacity_manifest_id=manifest_id,
            semantic_program_id=request.semantic_profile.profile_id,
            semantic_profile_id=result.semantic_profile_id,
            unsatisfiable_core=_unsatisfiable_core(result, request, category),
            invariant_failure=_invariant_failure(result, request, failures),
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
