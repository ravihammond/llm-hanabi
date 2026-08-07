"""Single public operation boundary for canonical HSM implementations."""

from __future__ import annotations

from typing import Protocol, TypeVar, cast, overload

import jax
import jax.numpy as jnp

from .config import SemanticProfile
from .contract import (
    BoundaryZeroGame,
    ActionTimeClassificationRecord,
    CanonicalTransition,
    FullDiagnosticMode,
    FollowViolation,
    GroundedRepair,
    HSMEvaluationRequest,
    HSMFullDiagnosticOutcome,
    HSMProfiledCatalogueComputation,
    HSMResult,
    HSMSelectedActionOutcome,
    SelectedActionMode,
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

    def evaluate_selected(
        self,
        archive: ArchiveState,
        selected_action_id: jnp.ndarray,
    ) -> FollowViolation:
        """Classify one already-authority-legal Canonical Action ID."""

    @overload
    def evaluate_hsm(
        self,
        archive: ArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode: FullDiagnosticMode,
        selected_action_id: None,
    ) -> HSMFullDiagnosticOutcome: ...

    @overload
    def evaluate_hsm(
        self,
        archive: ArchiveState,
        request: HSMEvaluationRequest,
        *,
        output_mode: SelectedActionMode,
        selected_action_id: jnp.ndarray,
    ) -> HSMSelectedActionOutcome: ...


class HSMProfileImplementation(HSMImplementation[ArchiveState], Protocol):
    """Profiler-only extension for the complete legal-action catalogue."""

    def evaluate_hsm_profiled_catalogue(
        self,
        archive: ArchiveState,
        request: HSMEvaluationRequest,
        *,
        include_decisions: bool,
    ) -> HSMProfiledCatalogueComputation:
        """Evaluate the complete action catalogue without selecting an action.

        Args:
            archive: Canonical archive at the inspected Replay Boundary.
            request: Observer-relative catalogue coordinate and legal-action mask.
            include_decisions: Whether to retain the bounded search-choice ledger.

        Returns:
            The complete catalogue computation. Its telemetry omits the decision
            ledger when ``include_decisions`` is false.
        """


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


@overload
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
    output_mode: FullDiagnosticMode,
    selected_action_id: None = None,
) -> HSMFullDiagnosticOutcome: ...


@overload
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
    output_mode: SelectedActionMode,
    selected_action_id: jnp.ndarray,
) -> HSMSelectedActionOutcome: ...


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
    output_mode: FullDiagnosticMode | SelectedActionMode,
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

    if isinstance(output_mode, FullDiagnosticMode):
        if selected_action_id is not None:
            raise ValueError(
                "full-diagnostic mode does not accept a selected action ID"
            )
    elif isinstance(output_mode, SelectedActionMode):
        if selected_action_id is None:
            raise ValueError("selected-action mode requires a selected action ID")
        if selected_action_id.shape != () or selected_action_id.dtype != jnp.dtype(
            jnp.int8
        ):
            raise ValueError("selected action ID violates its fixed scalar schema")
        if not isinstance(selected_action_id, jax.core.Tracer):
            action_id = int(selected_action_id)
            if action_id < 0 or action_id >= int(action_count):
                raise ValueError(
                    "selected action ID is outside the topology action axis"
                )
            if action_id == int(noop_action_id):
                raise ValueError("acting-player NOOP has no HSM classification")
            if not bool(legal_action_mask[action_id]):
                raise ValueError("selected action ID is not authority-legal")
    else:
        raise TypeError("output mode must be a static HSM mode marker")

    request = HSMEvaluationRequest(
        target_boundary=target_boundary,
        evidence_boundary=evidence_boundary,
        perspective_player=perspective_player,
        action_count=action_count,
        noop_action_id=noop_action_id,
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile,
    )
    return implementation.evaluate_hsm(
        archive,
        request,
        output_mode=output_mode,
        selected_action_id=selected_action_id,
    )


def evaluate_full_diagnostic(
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
) -> HSMFullDiagnosticOutcome:
    """Evaluate and preserve the complete correlated diagnostic outcome.

    This named seam prevents authority and transport adapters from accidentally
    reducing a full diagnostic to its aggregate ``HSMResult``. Callers that
    need diagnoses, Physical Guards, consensus, or a typed failure must use
    this operation.

    Args:
        implementation: Canonical replay-and-solve implementation.
        archive: One implementation-owned HSM Archive State.
        target_boundary: Replay Boundary whose action meaning is interpreted.
        evidence_boundary: Equal or later boundary supplying grounded evidence.
        perspective_player: Outer observer whose possible worlds are retained.
        action_count: Number of real action slots for the selected topology.
        noop_action_id: Canonical NOOP slot, which is never classified.
        legal_action_mask: Sole authority-owned physical legality projection.
        semantic_profile: Stable Level-1 semantic identity and MCVP option.

    Returns:
        Complete correlated success-or-typed-failure outcome.
    """

    outcome = evaluate_hsm(
        implementation,
        archive,
        target_boundary=target_boundary,
        evidence_boundary=evidence_boundary,
        perspective_player=perspective_player,
        action_count=action_count,
        noop_action_id=noop_action_id,
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile,
        output_mode=FullDiagnosticMode(),
    )
    return cast(HSMFullDiagnosticOutcome, outcome)


def evaluate_selected_action(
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
    selected_action_id: jnp.ndarray,
) -> HSMSelectedActionOutcome:
    """Evaluate one action without constructing correlated diagnoses.

    Args:
        implementation: Canonical replay-and-solve implementation.
        archive: One implementation-owned HSM Archive State.
        target_boundary: Replay Boundary whose action meaning is interpreted.
        evidence_boundary: Equal or later boundary supplying grounded evidence.
        perspective_player: Outer observer whose possible worlds are retained.
        action_count: Number of real action slots for the selected topology.
        noop_action_id: Canonical NOOP slot, which is never classified.
        legal_action_mask: Sole authority-owned physical legality projection.
        semantic_profile: Stable Level-1 semantic identity and MCVP option.
        selected_action_id: Authority-legal Canonical Action ID to project.

    Returns:
        Diagnosis-free selected-action success-or-typed-failure outcome.
    """

    outcome = evaluate_hsm(
        implementation,
        archive,
        target_boundary=target_boundary,
        evidence_boundary=evidence_boundary,
        perspective_player=perspective_player,
        action_count=action_count,
        noop_action_id=noop_action_id,
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile,
        output_mode=SelectedActionMode(),
        selected_action_id=selected_action_id,
    )
    return cast(HSMSelectedActionOutcome, outcome)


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
        selected_action_id=selected_action_id,
        final_follow=classification.final_follow_mask[action_id],
        final_violation=classification.final_violation_mask[action_id],
        rule_follow_mask=classification.rule_follow_mask[:, action_id],
        rule_violation_mask=classification.rule_violation_mask[:, action_id],
    )
    return jax.lax.stop_gradient(record)
