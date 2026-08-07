"""Validation and publication policy for fixed-shape HSM outcomes."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from .contract import (
    HSMEvaluationFailure,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMEvaluationRequest,
    HSMInvariantDefect,
    HSMInvariantFailure,
    HSMResult,
    HSMSemanticCoordinateKind,
    HSMSelectedActionOutcome,
    HSMSelectedActionProjection,
    HSMUnsatisfiableCore,
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_INVARIANT_FAILURES,
    MAX_UNSATISFIABLE_CORE_ROWS,
    SelectedActionMode,
    empty_hsm_result,
)
if TYPE_CHECKING:
    from .manifests import CapacityManifest, OutputMode


def _manifest_digest(manifest: CapacityManifest) -> tuple[int, ...]:
    """Decode a generated manifest identity into its fixed-width digest."""

    return tuple(bytes.fromhex(manifest.manifest_id.rsplit(":", 1)[-1]))


@lru_cache(maxsize=2)
def _generated_manifest_digests(
    output_mode: OutputMode,
) -> tuple[tuple[int, ...], ...]:
    """Return generated 256-bit manifest identities for topologies two to five."""

    from .manifests import generate_capacity_manifest

    digests: list[tuple[int, ...]] = []
    for num_players in range(2, 6):
        manifest = generate_capacity_manifest(num_players, output_mode=output_mode)
        digests.append(_manifest_digest(manifest))
    return tuple(digests)


def _failure_static_identity(
    request: HSMEvaluationRequest,
    *,
    output_mode: OutputMode,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Derive topology and generated capacity-manifest identity under JIT."""

    topology_id = _topology_id_from_action_count(request.action_count)
    return _failure_identity_for_topology(topology_id, output_mode=output_mode)


def _topology_id_from_action_count(action_count: jnp.ndarray) -> jnp.ndarray:
    """Derive the supported topology ID from canonical action geometry."""

    action_count = action_count.astype(jnp.int16)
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
    return topology_id


def _failure_identity_for_topology(
    topology_id: jnp.ndarray,
    *,
    output_mode: OutputMode,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return an actual topology's manifest identity or canonical padding."""

    topology_id = topology_id.astype(jnp.uint8)
    manifest_index = jnp.clip(topology_id.astype(jnp.int32) - 2, 0, 3)
    manifest_digests = jnp.asarray(
        _generated_manifest_digests(output_mode),
        dtype=jnp.uint8,
    )
    manifest_id = manifest_digests[manifest_index]
    manifest_id = jnp.where(
        topology_id != 0,
        manifest_id,
        jnp.zeros_like(manifest_id),
    )
    return topology_id, manifest_id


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
        classified
        | jnp.any(classification.focused_meaning_mask, axis=1)
        | jnp.any(classification.semantic_evidence_mask, axis=1)
    )
    noop_action_id = request.noop_action_id.astype(jnp.int32)
    failures = {
        "capacity": ~result.capacity_diagnostics.within_proven_capacity,
        "observer_evidence_unsatisfiable": jnp.any(
            result.card_notes.valid & (result.card_notes.candidate_identity_mask == 0)
        ),
        "empty_interpretation": (
            result.solver_diagnostics.retained_interpretation_count < 1
        ),
        "final_overlap": final_overlap,
        "rule_overlap": rule_overlap,
        "unavailable_payload": ~classification.available & semantic_payload,
        "noop_classified": classified[noop_action_id],
        "illegal_classified": classified & ~request.legal_action_mask,
        "padded_classified": classified & ~classification.action_valid,
    }
    return failures


def _outcome_status(
    result: HSMResult,
    request: HSMEvaluationRequest,
) -> tuple[jnp.ndarray, jnp.ndarray, dict[str, jnp.ndarray]]:
    """Derive fixed-shape success validity and failure category under JIT."""

    failures = _result_invariant_failures(
        result,
        request,
    )
    observer_failure = failures["observer_evidence_unsatisfiable"]
    semantic_failure = failures["empty_interpretation"] & ~observer_failure
    structural_failure = jnp.any(
        jnp.stack(
            tuple(
                jnp.any(failure)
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
    rule_overlap = classification.rule_follow_mask & classification.rule_violation_mask
    action_axis = jnp.arange(MAX_ACTIONS, dtype=jnp.int16)
    rule_axis = jnp.repeat(
        jnp.arange(rule_overlap.shape[0], dtype=jnp.int16),
        MAX_ACTIONS,
    )
    active = jnp.concatenate(
        (
            failures["capacity"].reshape((1,)),
            final_overlap,
            rule_overlap.reshape((-1,)),
            failures["unavailable_payload"],
            failures["noop_classified"].reshape((1,)),
            failures["illegal_classified"],
            failures["padded_classified"],
        )
    )
    defect_by_row = jnp.concatenate(
        (
            jnp.full((1,), int(HSMInvariantDefect.CAPACITY_EXCEEDED), jnp.uint8),
            jnp.full(
                (MAX_ACTIONS,),
                int(HSMInvariantDefect.FINAL_CLASSIFICATION_OVERLAP),
                jnp.uint8,
            ),
            jnp.full(
                (rule_overlap.size,),
                int(HSMInvariantDefect.RULE_CLASSIFICATION_OVERLAP),
                jnp.uint8,
            ),
            jnp.full(
                (MAX_ACTIONS,),
                int(HSMInvariantDefect.UNAVAILABLE_CLASSIFICATION_PAYLOAD),
                jnp.uint8,
            ),
            jnp.full((1,), int(HSMInvariantDefect.NOOP_CLASSIFIED), jnp.uint8),
            jnp.full(
                (MAX_ACTIONS,),
                int(HSMInvariantDefect.ILLEGAL_ACTION_CLASSIFIED),
                jnp.uint8,
            ),
            jnp.full(
                (MAX_ACTIONS,),
                int(HSMInvariantDefect.PADDED_ACTION_CLASSIFIED),
                jnp.uint8,
            ),
        )
    )
    rule_by_row = jnp.concatenate(
        (
            jnp.full((2 + MAX_ACTIONS,), -1, dtype=jnp.int16),
            rule_axis,
            jnp.full((3 * MAX_ACTIONS + 1,), -1, dtype=jnp.int16),
        )
    )
    subject_by_row = jnp.concatenate(
        (
            jnp.full((1,), -1, dtype=jnp.int16),
            jnp.full((1,), -1, dtype=jnp.int16),
            action_axis,
            jnp.tile(action_axis, rule_overlap.shape[0]),
            action_axis,
            request.noop_action_id.reshape((1,)).astype(jnp.int16),
            action_axis,
            action_axis,
        )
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
    defect = jnp.where(valid, defect_by_row[safe_indices], jnp.uint8(0))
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
        rule_index=jnp.where(valid, rule_by_row[safe_indices], padding),
        subject_index=jnp.where(valid, subject_by_row[safe_indices], padding),
        evidence_boundary=jnp.where(valid, request.evidence_boundary, padding),
        provenance_id=padding.astype(jnp.int32),
    )


def _unsatisfiable_core(
    result: HSMResult,
    request: HSMEvaluationRequest,
    category: jnp.ndarray,
) -> HSMUnsatisfiableCore:
    """Select the lexicographically first proof-guided logical core.

    An empty normalized card domain is independently contradictory, so its
    single Stable Card coordinate is deletion-minimal. An unsatisfiable result
    names the evaluation's root existence constraint; removing that sole root
    leaves no semantic requirement and is likewise deletion-minimal.
    """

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
    coordinate_kind = jnp.where(
        observer_failure,
        int(HSMSemanticCoordinateKind.STABLE_CARD),
        int(HSMSemanticCoordinateKind.EVALUATION),
    ).astype(jnp.uint8)
    transition_index = jnp.asarray(-1, dtype=jnp.int16)
    subject_index = jnp.where(
        observer_failure,
        result.card_notes.stable_card_id[card_row].astype(jnp.int16),
        jnp.asarray(-1, dtype=jnp.int16),
    )
    valid = jnp.arange(MAX_UNSATISFIABLE_CORE_ROWS) == 0
    valid = valid & logical_failure
    int16_padding = jnp.full((MAX_UNSATISFIABLE_CORE_ROWS,), -1, dtype=jnp.int16)
    int32_padding = jnp.full((MAX_UNSATISFIABLE_CORE_ROWS,), -1, dtype=jnp.int32)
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
        category == int(HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE),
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


def _evaluation_failure(
    result: HSMResult,
    request: HSMEvaluationRequest,
    category: jnp.ndarray,
    failures: dict[str, jnp.ndarray],
    *,
    output_mode: OutputMode | None,
    capacity_manifest: CapacityManifest | None = None,
    include_manifest_identity: bool = True,
) -> HSMEvaluationFailure:
    """Build the shared fixed-shape failure payload for either output mode."""

    if include_manifest_identity:
        assert output_mode is not None
        topology_id, manifest_id = _failure_static_identity(
            request,
            output_mode=output_mode,
        )
    else:
        topology_id = _topology_id_from_action_count(request.action_count)
        manifest_id = jnp.zeros((32,), dtype=jnp.uint8)
    if include_manifest_identity and capacity_manifest is not None:
        manifest_id = jnp.asarray(
            _manifest_digest(capacity_manifest),
            dtype=jnp.uint8,
        )
    return HSMEvaluationFailure(
        category=category,
        phase=_failure_phase(category),
        generation_id=result.generation_id,
        target_boundary=result.target_boundary,
        evidence_boundary=result.evidence_boundary,
        perspective_player=result.perspective_player,
        topology_id=topology_id,
        capacity_manifest_id=manifest_id,
        semantic_program_id=result.semantic_program_id,
        semantic_profile_id=result.semantic_profile_id,
        legal_action_mask=request.legal_action_mask,
        unsatisfiable_core=_unsatisfiable_core(result, request, category),
        invariant_failure=_invariant_failure(result, request, failures),
    )


def selected_action_outcome(
    result: HSMResult,
    request: HSMEvaluationRequest,
    selected_action_id: jnp.ndarray,
    *,
    capacity_manifest: CapacityManifest | None = None,
) -> HSMSelectedActionOutcome:
    """Publish one exact selected-action success without diagnostic tables.

    Args:
        result: Complete internal HSM Result candidate.
        request: Evaluation coordinate that produced the candidate.
        selected_action_id: Canonical Action ID to project.
        capacity_manifest: Internally selected static request capacity identity.

    Returns:
        A fixed-shape mutually exclusive selected-action outcome.
    """

    from .manifests import OutputMode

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
        failures["padded_classified"]
        .at[safe_action_id]
        .set(
            failures["padded_classified"][safe_action_id]
            | (result_valid & ~selected_action_valid)
        )
    )
    classification = result.action_classification
    success = HSMSelectedActionProjection(
        generation_id=result.generation_id,
        target_boundary=result.target_boundary,
        evidence_boundary=result.evidence_boundary,
        perspective_player=result.perspective_player,
        semantic_program_id=result.semantic_program_id,
        semantic_profile_id=result.semantic_profile_id,
        selected_action_id=selected_action_id,
        mistaken_actions=result.mistaken_actions,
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
        failure=_evaluation_failure(
            result,
            request,
            category,
            failures,
            output_mode=OutputMode.SELECTED_ACTION,
            capacity_manifest=capacity_manifest,
        ),
    )


def profiled_catalogue_status(
    result: HSMResult,
    request: HSMEvaluationRequest,
) -> tuple[jnp.ndarray, HSMEvaluationFailure]:
    """Validate an all-action profiler result without manifest identity.

    Retained profiler failures publish topology and structural defects while
    keeping unavailable manifest identity at canonical zero padding.

    Args:
        result: Complete action-catalogue semantic result candidate.
        request: Observer-relative coordinate that produced the candidate.

    Returns:
        The success flag and complete command-owned failure padding.
    """

    result_valid, result_category, failures = _outcome_status(result, request)
    failure = _evaluation_failure(
        result,
        request,
        result_category,
        failures,
        output_mode=None,
        include_manifest_identity=False,
    )
    return result_valid, failure


def profiled_catalogue_preflight_failure(
    *,
    generation_id: jnp.ndarray,
    request: HSMEvaluationRequest,
    defect: jnp.ndarray,
    topology_id: jnp.ndarray,
) -> HSMEvaluationFailure:
    """Return a typed catalogue failure without a selected action or manifest.

    Args:
        generation_id: Archive Generation rejected before semantic solving.
        request: Complete profiler evaluation coordinate.
        defect: Canonical primary preflight defect.
        topology_id: Actual archive topology independent of request data.

    Returns:
        A complete failure with zeroed manifest identity and semantic payload.
    """

    result = empty_hsm_result(
        generation_id=generation_id,
        request=request,
    )
    result = result.replace(
        capacity_diagnostics=result.capacity_diagnostics.replace(
            within_proven_capacity=jnp.asarray(False, dtype=jnp.bool_)
        )
    )
    _, failure = profiled_catalogue_status(
        result,
        request,
    )
    actual_topology = topology_id.astype(jnp.uint8)
    report = failure.invariant_failure
    valid = jnp.zeros_like(report.valid).at[0].set(True)
    int16_padding = jnp.full_like(report.transition_index, -1)
    report = report.replace(
        primary_defect=defect.astype(jnp.uint8),
        count=jnp.ones_like(report.count),
        valid=valid,
        defect=jnp.zeros_like(report.defect).at[0].set(defect.astype(jnp.uint8)),
        transition_index=int16_padding,
        rule_index=int16_padding,
        subject_index=int16_padding,
        evidence_boundary=int16_padding.at[0].set(request.evidence_boundary),
        provenance_id=jnp.full_like(report.provenance_id, -1),
    )
    return failure.replace(
        topology_id=actual_topology,
        capacity_manifest_id=jnp.zeros_like(failure.capacity_manifest_id),
        invariant_failure=report,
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
        if bool(jnp.any(failures[name])):
            raise ValueError(message)
