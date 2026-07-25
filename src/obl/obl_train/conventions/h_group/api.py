"""Single public operation boundary for canonical HSM implementations."""

from __future__ import annotations

from typing import Protocol, TypeVar

import jax
import jax.numpy as jnp

from .config import SemanticProfile
from .contract import (
    BoundaryZeroGame,
    ActionTimeClassificationRecord,
    CanonicalTransition,
    FullDiagnosticMode,
    GroundedRepair,
    HSMEvaluationRequest,
    HSMEvaluationFailureCategory,
    HSMFullDiagnosticOutcome,
    HSMResult,
    HSMSelectedActionOutcome,
    SelectedActionMode,
    full_diagnostic_failure_outcome,
    full_diagnostic_outcome,
    selected_action_failure_outcome,
    selected_action_outcome,
    validate_hsm_result,
)

ArchiveState = TypeVar("ArchiveState")


class HSMImplementation(Protocol[ArchiveState]):
    """Backend contract implemented by the canonical replay-and-solve module."""

    def initialize_archive(
        self,
        generation_id: jnp.ndarray,
        boundary_zero_game: BoundaryZeroGame,
    ) -> ArchiveState:
        """Initialize Boundary 0 for one Archive Generation."""

    def record_transition(
        self,
        archive: ArchiveState,
        transition: CanonicalTransition,
    ) -> ArchiveState:
        """Record one accepted action and advance one Replay Boundary."""

    def admit_grounded_repair(
        self,
        archive: ArchiveState,
        repair: GroundedRepair,
    ) -> ArchiveState:
        """Admit one authority-validated Grounded Repair."""

    def evaluate_hsm(
        self,
        archive: ArchiveState,
        request: HSMEvaluationRequest,
    ) -> HSMResult:
        """Return the complete observer-relative exact HSM Result."""


def initialize_archive(
    implementation: HSMImplementation[ArchiveState],
    *,
    generation_id: jnp.ndarray,
    boundary_zero_game: BoundaryZeroGame,
) -> ArchiveState:
    """Initialize an Archive Generation through the public HSM boundary."""

    return implementation.initialize_archive(generation_id, boundary_zero_game)


def record_transition(
    implementation: HSMImplementation[ArchiveState],
    archive: ArchiveState,
    transition: CanonicalTransition,
) -> ArchiveState:
    """Record one accepted Canonical Transition through the public boundary."""

    return implementation.record_transition(archive, transition)


def admit_grounded_repair(
    implementation: HSMImplementation[ArchiveState],
    archive: ArchiveState,
    repair: GroundedRepair,
) -> ArchiveState:
    """Admit one Grounded Repair through the public HSM boundary."""

    return implementation.admit_grounded_repair(archive, repair)


def evaluate_hsm(
    implementation: HSMImplementation[ArchiveState],
    archive: ArchiveState,
    *,
    target_boundary: jnp.ndarray,
    evidence_boundary: jnp.ndarray,
    perspective_player: jnp.ndarray,
    action_count: jnp.ndarray,
    noop_action_id: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    semantic_profile: SemanticProfile,
    output_mode: FullDiagnosticMode | SelectedActionMode = FullDiagnosticMode(),
    selected_action_id: jnp.ndarray | None = None,
) -> HSMFullDiagnosticOutcome | HSMSelectedActionOutcome:
    """Evaluate one archive coordinate through the unified semantic operation.

    Args:
        implementation: Canonical replay-and-solve implementation.
        archive: One implementation-owned HSM Archive State.
        target_boundary: Replay Boundary whose action meaning is interpreted.
        evidence_boundary: Equal or later boundary supplying grounded evidence.
        perspective_player: Observer whose projection is interpreted.
        action_count: Number of real action slots for the selected topology.
        noop_action_id: Canonical NOOP slot, which is never classified.
        legal_action_mask: Sole physical-action legality projection.
        semantic_profile: Stable Level-1 semantic identity and MCVP option.
        output_mode: Static full-diagnostic or selected-action executable mode.
        selected_action_id: Canonical action projected only in selected-action mode.

    Returns:
        A statically distinct complete success-or-failure outcome.
    """

    request = HSMEvaluationRequest(
        target_boundary=target_boundary,
        evidence_boundary=evidence_boundary,
        perspective_player=perspective_player,
        action_count=action_count,
        noop_action_id=noop_action_id,
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile,
    )
    result = implementation.evaluate_hsm(archive, request)
    if not isinstance(request.target_boundary, jax.core.Tracer):
        if int(result.solver_diagnostics.retained_interpretation_count) < 1:
            if isinstance(output_mode, FullDiagnosticMode):
                return full_diagnostic_failure_outcome(
                    result,
                    request,
                    HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE,
                )
            if (
                isinstance(output_mode, SelectedActionMode)
                and selected_action_id is not None
            ):
                return selected_action_failure_outcome(
                    result,
                    request,
                    selected_action_id,
                    HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE,
                )
        try:
            validate_hsm_result(result, request)
        except ValueError:
            if isinstance(output_mode, FullDiagnosticMode):
                return full_diagnostic_failure_outcome(
                    result,
                    request,
                    HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE,
                )
            if (
                isinstance(output_mode, SelectedActionMode)
                and selected_action_id is not None
            ):
                return selected_action_failure_outcome(
                    result,
                    request,
                    selected_action_id,
                    HSMEvaluationFailureCategory.STRUCTURAL_INVARIANT_FAILURE,
                )
            raise
    if isinstance(output_mode, FullDiagnosticMode):
        if selected_action_id is not None:
            raise ValueError(
                "full-diagnostic mode does not accept a selected action ID"
            )
        return full_diagnostic_outcome(result, request)
    if not isinstance(output_mode, SelectedActionMode):
        raise TypeError("output mode must be a static HSM mode marker")
    if selected_action_id is None:
        raise ValueError("selected-action mode requires a selected action ID")
    if selected_action_id.shape != () or selected_action_id.dtype != jnp.dtype(
        jnp.int8
    ):
        raise ValueError("selected action ID violates its fixed scalar schema")
    if not isinstance(selected_action_id, jax.core.Tracer):
        action_id = int(selected_action_id)
        if action_id < 0 or action_id >= int(request.action_count):
            raise ValueError("selected action ID is outside the topology action axis")
        if action_id == int(request.noop_action_id):
            raise ValueError("acting-player NOOP has no HSM classification")
        if not bool(request.legal_action_mask[action_id]):
            raise ValueError("selected action ID is not authority-legal")
    return selected_action_outcome(result, request, selected_action_id)


def capture_action_time_classification(
    result: HSMResult,
    *,
    selected_action_id: jnp.ndarray,
) -> ActionTimeClassificationRecord:
    """Detach the selected classification from one current-turn HSM Result.

    The projection cannot invoke semantic evaluation and deliberately contains
    no archive or cache reference. Consequently later transitions, repairs,
    cache changes, or hindsight requests cannot rewrite the captured value.

    Args:
        result: Complete equal-boundary result for the acting player.
        selected_action_id: Canonical Action ID selected from that result.

    Returns:
        An immutable numeric action-time classification snapshot.

    Raises:
        ValueError: If the result is not an acting-player current-turn result or
            the selected action is outside its canonical action geometry.
    """

    if selected_action_id.shape != () or selected_action_id.dtype != jnp.dtype(
        jnp.int8
    ):
        raise ValueError("selected action ID violates its fixed scalar schema")
    # Eager calls fail synchronously with actionable projection errors. Compiled
    # callers validate at their action-authority boundary and execute only the
    # fixed-shape projection below.
    if not isinstance(selected_action_id, jax.core.Tracer):
        if int(result.target_boundary) != int(result.evidence_boundary):
            raise ValueError(
                "action-time classification requires equal target and evidence boundaries"
            )
        if not bool(result.action_classification.available):
            raise ValueError(
                "action-time classification requires an acting-player result"
            )
        action_id = int(selected_action_id)
        if action_id < 0 or action_id >= result.action_classification.action_valid.size:
            raise ValueError("selected action ID is outside the fixed action axis")
        if not bool(result.action_classification.action_valid[action_id]):
            raise ValueError("selected action ID is outside the topology action axis")
        noop_action_id = int(jnp.sum(result.action_classification.action_valid)) - 1
        if action_id == noop_action_id:
            raise ValueError("acting-player NOOP has no action-time classification")

    action_id = selected_action_id.astype(jnp.int32)
    classification = result.action_classification
    record = ActionTimeClassificationRecord(
        generation_id=result.generation_id,
        target_boundary=result.target_boundary,
        evidence_boundary=result.evidence_boundary,
        perspective_player=result.perspective_player,
        semantic_profile_id=result.semantic_profile_id,
        exact_status=result.exact_status,
        selected_action_id=selected_action_id,
        final_follow=classification.final_follow_mask[action_id],
        final_violation=classification.final_violation_mask[action_id],
        rule_follow_mask=classification.rule_follow_mask[:, action_id],
        rule_violation_mask=classification.rule_violation_mask[:, action_id],
        focused_meaning_mask=classification.focused_meaning_mask[action_id],
        semantic_evidence_mask=classification.semantic_evidence_mask[action_id],
        relaxed_source_count=result.relaxed_sources.count,
        relaxed_source_valid=result.relaxed_sources.valid,
        relaxed_source_transition_index=(
            result.relaxed_sources.source_transition_index
        ),
    )
    return jax.lax.stop_gradient(record)
