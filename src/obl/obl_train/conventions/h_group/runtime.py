"""Compiled per-lane HSM runtime ownership for environment rollouts."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct

# ArchiveReplaySpine loads its compiler lazily to avoid an archive/compiler
# import cycle. Import it once at runtime-module setup so JAX tracing never
# creates module-level arrays while compiling selected-action evaluation.
from . import compiler as _compiler  # noqa: F401
from .api import HSMImplementation, HSMProfileImplementation
from .archive import HSMArchiveState
from .config import SemanticProfile
from .contract import (
    MAX_ACTIONS,
    NUM_CLASSIFIERS,
    ActionTimeClassificationRecord,
    BoundaryZeroGame,
    GroundedRepair,
    HSMEvaluationFailure,
    HSMEvaluationRequest,
    HSMProfiledCatalogueComputation,
    HSMProfileTelemetry,
    HSMProfiledSelectedActionComputation,
    HSMSelectedActionProjection,
    SelectedActionMode,
    empty_hsm_profile_telemetry,
    empty_hsm_result,
)
from .outcomes import selected_action_outcome
from .evaluation import (
    HSMSelectedActionPerformanceSidecar,
    selected_action_performance_sidecar,
)
from .workflow_adapters import canonical_transition_from_action_id


@dataclass(frozen=True)
class HGroupRuntime:
    """Resolved implementation and semantic profile for the canonical route."""

    implementation: HSMImplementation[HSMArchiveState]
    semantic_profile: SemanticProfile
    labels: tuple[str, ...] = ("HSM",)


@struct.dataclass
class HGroupLaneState:
    """HSM runtime memory owned by exactly one live environment lane.

    Ordinary rollout carry owns only the archive and the latest typed failure.
    Selected-action classifications leave the lane only as detached
    :class:`ActionTimeClassificationRecord` values.
    """

    archive: HSMArchiveState
    failure_valid: jnp.ndarray
    failure: HSMEvaluationFailure


def initialize_h_group_lane(
    implementation: HSMImplementation[HSMArchiveState],
    *,
    generation_id: jnp.ndarray,
    boundary_zero_game: BoundaryZeroGame,
    semantic_profile: SemanticProfile,
) -> HGroupLaneState:
    """Initialize one Archive Generation without evaluating HSM semantics.

    Args:
        implementation: Canonical replay-and-solve implementation.
        generation_id: Nonzero opaque identity for this lane generation.
        boundary_zero_game: Authority-normalized initial physical layout.
        semantic_profile: Profile used only to shape the inactive failure value.

    Returns:
        Fixed-shape lane state suitable for ``jit``, ``vmap``, and ``scan``.
    """

    archive = implementation.initialize_archive(generation_id, boundary_zero_game)
    return _lane_without_failure(archive, semantic_profile)


def evaluate_h_group_selected_action(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    semantic_profile: SemanticProfile,
) -> tuple[HGroupLaneState, ActionTimeClassificationRecord, jnp.ndarray]:
    """Evaluate and detach exactly one acting-player pre-action classification.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: Current lane-owned archive and failure state.
        perspective_player: Acting player at the current Replay Boundary.
        legal_action_mask: Sole physical legal mask on the fixed HSM axis.
        selected_action_id: Authority-selected Canonical Action ID.
        semantic_profile: Stable semantic profile for this decision.

    Returns:
        Updated failure state, detached action-time record, and success flag.

    Raises:
        ValueError: If an eager request does not have the compiled schema.
    """

    _validate_decision_schema(
        perspective_player,
        legal_action_mask,
        selected_action_id=selected_action_id,
    )
    boundary = lane.archive.transition_count.astype(jnp.int16)
    request = _evaluation_request(
        lane.archive,
        target_boundary=boundary,
        evidence_boundary=boundary,
        perspective_player=perspective_player,
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile,
    )
    outcome = implementation.evaluate_hsm(
        lane.archive,
        request,
        output_mode=SelectedActionMode(),
        selected_action_id=selected_action_id,
    )
    success_valid = outcome.success_valid
    action_time = _capture_selected_action_time(outcome.success)
    action_time = jax.tree.map(
        lambda value: jnp.where(success_valid, value, jnp.zeros_like(value)),
        action_time,
    )
    updated = lane.replace(
        failure_valid=~success_valid,
        failure=outcome.failure,
    )
    return (
        jax.lax.stop_gradient(updated),
        jax.lax.stop_gradient(action_time),
        success_valid,
    )


def evaluate_h_group_profiled_selected_action(
    implementation: HSMProfileImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    semantic_profile: SemanticProfile,
) -> tuple[
    HGroupLaneState,
    ActionTimeClassificationRecord,
    jnp.ndarray,
    HSMProfileTelemetry,
]:
    """Evaluate one selected action and retain its same-run telemetry sidecar."""

    _validate_decision_schema(
        perspective_player,
        legal_action_mask,
        selected_action_id=selected_action_id,
    )
    boundary = lane.archive.transition_count.astype(jnp.int16)
    request = _evaluation_request(
        lane.archive,
        target_boundary=boundary,
        evidence_boundary=boundary,
        perspective_player=perspective_player,
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile,
    )
    computation: HSMProfiledSelectedActionComputation = (
        implementation.evaluate_hsm_profiled(
            lane.archive,
            request,
            selected_action_id=selected_action_id,
        )
    )
    outcome = computation.outcome
    success_valid = outcome.success_valid
    action_time = _capture_selected_action_time(outcome.success)
    action_time = jax.tree.map(
        lambda value: jnp.where(success_valid, value, jnp.zeros_like(value)),
        action_time,
    )
    updated = lane.replace(
        failure_valid=~success_valid,
        failure=outcome.failure,
    )
    telemetry = computation.telemetry.replace(
        semantic_result_valid=success_valid,
        failure_category=outcome.failure.category,
        failure_phase=outcome.failure.phase,
    )
    return (
        jax.lax.stop_gradient(updated),
        jax.lax.stop_gradient(action_time),
        success_valid,
        jax.lax.stop_gradient(telemetry),
    )


def evaluate_h_group_selected_action_with_performance(
    implementation: HSMProfileImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    semantic_profile: SemanticProfile,
) -> tuple[
    HGroupLaneState,
    ActionTimeClassificationRecord,
    jnp.ndarray,
    HSMSelectedActionPerformanceSidecar,
]:
    """Evaluate once and retain only the lightweight performance projection."""

    updated, action_time, success, telemetry = (
        evaluate_h_group_profiled_selected_action(
            implementation,
            lane,
            perspective_player=perspective_player,
            legal_action_mask=legal_action_mask,
            selected_action_id=selected_action_id,
            semantic_profile=semantic_profile,
        )
    )
    return (
        updated,
        action_time,
        success,
        selected_action_performance_sidecar(telemetry),
    )


def skip_h_group_selected_action_with_performance(
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    semantic_profile: SemanticProfile,
) -> tuple[
    HGroupLaneState,
    ActionTimeClassificationRecord,
    jnp.ndarray,
    HSMSelectedActionPerformanceSidecar,
]:
    """Skip semantics and return a canonical inactive performance sidecar."""

    current, action_time, success = skip_h_group_selected_action(
        lane,
        perspective_player=perspective_player,
        selected_action_id=selected_action_id,
        semantic_profile=semantic_profile,
    )
    return (
        current,
        action_time,
        success,
        selected_action_performance_sidecar(empty_hsm_profile_telemetry()),
    )


def evaluate_h_group_profiled_catalogue(
    implementation: HSMProfileImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    semantic_profile: SemanticProfile,
) -> tuple[HGroupLaneState, jnp.ndarray, HSMProfileTelemetry]:
    """Evaluate the unchanged lane's complete action catalogue."""

    _validate_profile_catalogue_schema(
        perspective_player,
        legal_action_mask,
    )
    boundary = lane.archive.transition_count.astype(jnp.int16)
    request = _evaluation_request(
        lane.archive,
        target_boundary=boundary,
        evidence_boundary=boundary,
        perspective_player=perspective_player,
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile,
    )
    computation: HSMProfiledCatalogueComputation = (
        implementation.evaluate_hsm_profiled_catalogue(
            lane.archive,
            request,
        )
    )
    updated = lane.replace(
        failure_valid=computation.failure_valid,
        failure=computation.failure,
    )
    telemetry = computation.telemetry.replace(
        semantic_result_valid=computation.success_valid,
        failure_category=computation.failure.category,
        failure_phase=computation.failure.phase,
    )
    return (
        jax.lax.stop_gradient(updated),
        computation.success_valid,
        jax.lax.stop_gradient(telemetry),
    )


def skip_h_group_selected_action(
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    semantic_profile: SemanticProfile,
) -> tuple[HGroupLaneState, ActionTimeClassificationRecord, jnp.ndarray]:
    """Return an inactive classification while retaining the archive.

    This is the profiler traversal branch of the production step. It advances
    physical history through :func:`complete_h_group_step` without invoking the
    HSM compiler or solver.

    Args:
        lane: Current lane-owned archive and failure state.
        perspective_player: Acting player at the current Replay Boundary.
        selected_action_id: Authority-selected Canonical Action ID.
        semantic_profile: Stable semantic profile for the eventual target.

    Returns:
        The unchanged evaluated lane, a zero-valued action-time record, and a
        successful transition flag.
    """

    boundary = lane.archive.transition_count.astype(jnp.int16)
    action_time = ActionTimeClassificationRecord(
        generation_id=lane.archive.generation_id,
        target_boundary=boundary,
        evidence_boundary=boundary,
        perspective_player=perspective_player,
        semantic_profile_id=semantic_profile.profile_id,
        selected_action_id=selected_action_id,
        final_follow=jnp.asarray(False, dtype=jnp.bool_),
        final_violation=jnp.asarray(False, dtype=jnp.bool_),
        rule_follow_mask=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_),
        rule_violation_mask=jnp.zeros((NUM_CLASSIFIERS,), dtype=jnp.bool_),
    )
    return (
        lane,
        jax.lax.stop_gradient(action_time),
        jnp.asarray(True, dtype=jnp.bool_),
    )


def skip_h_group_profiled_selected_action(
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    semantic_profile: SemanticProfile,
) -> tuple[
    HGroupLaneState,
    ActionTimeClassificationRecord,
    jnp.ndarray,
    HSMProfileTelemetry,
]:
    """Skip semantic work and return canonical inactive profile telemetry."""

    current, action_time, success = skip_h_group_selected_action(
        lane,
        perspective_player=perspective_player,
        selected_action_id=selected_action_id,
        semantic_profile=semantic_profile,
    )
    return current, action_time, success, empty_hsm_profile_telemetry()


def advance_h_group_lane(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
    evaluation_succeeded: jnp.ndarray,
) -> HGroupLaneState:
    """Record one accepted action only after selected-action evaluation succeeds.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: Lane whose current archive governed policy choice.
        selected_action_id: Accepted Canonical Action ID selected by the policy.
        evaluation_succeeded: Whether exact selected-action evaluation succeeded.

    Returns:
        Advanced lane, or the unchanged lane after an HSM failure.
    """

    def advance(_: None) -> HSMArchiveState:
        transition = canonical_transition_from_action_id(
            lane.archive,
            selected_action_id,
        )
        return implementation.record_transition(lane.archive, transition)

    if isinstance(evaluation_succeeded, jax.core.Tracer):
        archive = jax.lax.cond(
            evaluation_succeeded,
            advance,
            lambda _: lane.archive,
            operand=None,
        )
    else:
        archive = advance(None) if bool(evaluation_succeeded) else lane.archive
    return jax.lax.stop_gradient(lane.replace(archive=archive))


def h_group_constraint_info(
    action_time: ActionTimeClassificationRecord,
    *,
    num_agents: int,
    acting_agent_index: jnp.ndarray | None = None,
) -> dict[str, jnp.ndarray]:
    """Project one detached selected-action record onto the constraint boundary.

    The canonical HSM supplies only semantic classification. This projection
    therefore emits raw binary Follow and Violation with their acting-agent
    ownership; it does not accept or modify rewards or legal-action masks.

    Args:
        action_time: Immutable pre-transition selected-action classification.
        num_agents: Static number of agents in the wrapped environment.
        acting_agent_index: Optional authority-agent index occupying the acting
            physical seat. Defaults to the HSM perspective when seat order is
            identity.

    Returns:
        Stop-gradient rollout info containing ``hsm_follow``,
        ``hsm_violation``, and ``is_acting_player`` vectors with shape
        ``[num_agents]``.

    Raises:
        ValueError: If eager code supplies an unsupported player count or an
            action-time perspective outside that topology.
    """

    if num_agents < 2 or num_agents > 5:
        raise ValueError("HSM constraint projection requires two to five agents")
    perspective = action_time.perspective_player
    acting_agent = perspective if acting_agent_index is None else acting_agent_index
    # Eager validation gives callers an actionable error without attempting to
    # concretize a dynamic player index while this projection is JAX-traced.
    if acting_agent.shape != () or acting_agent.dtype != jnp.dtype(jnp.int8):
        raise ValueError("acting agent index violates its fixed scalar schema")
    if not isinstance(acting_agent, jax.core.Tracer):
        agent_index = int(acting_agent)
        if agent_index < 0 or agent_index >= num_agents:
            raise ValueError("acting agent is outside the environment topology")

    is_acting_player = jnp.arange(num_agents, dtype=jnp.int8) == acting_agent
    acting_mask = is_acting_player.astype(jnp.float32)
    hsm_follow = acting_mask * action_time.final_follow.astype(jnp.float32)
    hsm_violation = acting_mask * action_time.final_violation.astype(jnp.float32)
    return jax.lax.stop_gradient(
        {
            "is_acting_player": is_acting_player,
            "hsm_follow": hsm_follow,
            "hsm_violation": hsm_violation,
        }
    )


def admit_h_group_repair(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    repair: GroundedRepair,
) -> HGroupLaneState:
    """Admit one applicable Grounded Repair into the lane-owned archive."""

    archive = jax.lax.stop_gradient(
        implementation.admit_grounded_repair(lane.archive, repair)
    )
    return lane.replace(archive=archive)


def step_h_group_lane(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    selected_action_id: jnp.ndarray,
    replacement_generation_id: jnp.ndarray,
    replacement_boundary_zero_game: BoundaryZeroGame,
    semantic_profile: SemanticProfile,
) -> tuple[HGroupLaneState, ActionTimeClassificationRecord, jnp.ndarray]:
    """Evaluate and record an accepted action before automatic reset.

    The replacement layout is supplied on every step because compiled branches
    require one fixed input shape. It is consumed only when the recorded action
    makes the old Archive Generation terminal.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: Lane with the pre-action HSM Archive State.
        perspective_player: Acting player at the current Replay Boundary.
        legal_action_mask: Authority legal actions on the fixed HSM axis.
        selected_action_id: Accepted Canonical Action ID selected by the policy.
        replacement_generation_id: Identity reserved for an auto-reset game.
        replacement_boundary_zero_game: Auto-reset physical layout.
        semantic_profile: Profile used to shape replacement failure state.

    Returns:
        Active post-step lane, detached old-generation action-time record, and
        whether the old generation ended and was replaced.
    """

    evaluated, action_time, success = evaluate_h_group_selected_action(
        implementation,
        lane,
        perspective_player=perspective_player,
        legal_action_mask=legal_action_mask,
        selected_action_id=selected_action_id,
        semantic_profile=semantic_profile,
    )
    active, terminal = complete_h_group_step(
        implementation,
        evaluated,
        selected_action_id=selected_action_id,
        evaluation_succeeded=success,
        replacement_generation_id=replacement_generation_id,
        replacement_boundary_zero_game=replacement_boundary_zero_game,
        semantic_profile=semantic_profile,
    )
    return active, action_time, terminal


def complete_h_group_step(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
    evaluation_succeeded: jnp.ndarray,
    replacement_generation_id: jnp.ndarray,
    replacement_boundary_zero_game: BoundaryZeroGame,
    semantic_profile: SemanticProfile,
) -> tuple[HGroupLaneState, jnp.ndarray]:
    """Advance a successful selected action and replace a terminal generation.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: Lane containing the selected-action evaluation outcome.
        selected_action_id: Authority-accepted Canonical Action ID.
        evaluation_succeeded: Whether selected-action evaluation succeeded.
        replacement_generation_id: Identity reserved for an auto-reset game.
        replacement_boundary_zero_game: Auto-reset physical layout.
        semantic_profile: Profile used to shape replacement failure state.

    Returns:
        Active post-step lane and whether the old Archive Generation ended.
    """

    advanced = advance_h_group_lane(
        implementation,
        lane,
        selected_action_id=selected_action_id,
        evaluation_succeeded=evaluation_succeeded,
    )
    boundary = advanced.archive.transition_count
    terminal = evaluation_succeeded & advanced.archive.terminal[boundary]

    def reset(_: None) -> HGroupLaneState:
        return initialize_h_group_lane(
            implementation,
            generation_id=replacement_generation_id,
            boundary_zero_game=replacement_boundary_zero_game,
            semantic_profile=semantic_profile,
        )

    def keep(_: None) -> HGroupLaneState:
        return advanced

    if isinstance(terminal, jax.core.Tracer):
        active = jax.lax.cond(terminal, reset, keep, operand=None)
    else:
        active = reset(None) if bool(terminal) else keep(None)
    return active, terminal


def _lane_without_failure(
    archive: HSMArchiveState,
    semantic_profile: SemanticProfile,
) -> HGroupLaneState:
    boundary = archive.transition_count.astype(jnp.int16)
    empty_legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
    request = _evaluation_request(
        archive,
        target_boundary=boundary,
        evidence_boundary=boundary,
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        legal_action_mask=empty_legal,
        semantic_profile=semantic_profile,
    )
    empty_result = empty_hsm_result(
        generation_id=archive.generation_id,
        request=request,
    )
    padding_failure = selected_action_outcome(
        empty_result,
        request,
        jnp.asarray(0, dtype=jnp.int8),
    ).failure
    return HGroupLaneState(
        archive=jax.lax.stop_gradient(archive),
        failure_valid=jnp.asarray(False, dtype=jnp.bool_),
        failure=padding_failure,
    )


def _capture_selected_action_time(
    projection: HSMSelectedActionProjection,
) -> ActionTimeClassificationRecord:
    """Detach the selected-mode projection without constructing diagnostics."""

    return ActionTimeClassificationRecord(
        generation_id=projection.generation_id,
        target_boundary=projection.target_boundary,
        evidence_boundary=projection.evidence_boundary,
        perspective_player=projection.perspective_player,
        semantic_profile_id=projection.semantic_profile_id,
        selected_action_id=projection.selected_action_id,
        final_follow=projection.final_follow,
        final_violation=projection.final_violation,
        rule_follow_mask=projection.rule_follow_mask,
        rule_violation_mask=projection.rule_violation_mask,
    )


def _evaluation_request(
    archive: HSMArchiveState,
    *,
    target_boundary: jnp.ndarray,
    evidence_boundary: jnp.ndarray,
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    semantic_profile: SemanticProfile,
) -> HSMEvaluationRequest:
    hand_size = archive.hand_size.astype(jnp.int8)
    num_players = archive.num_players.astype(jnp.int8)
    action_count = 2 * hand_size + 10 * (num_players - 1) + 1
    return HSMEvaluationRequest(
        target_boundary=target_boundary,
        evidence_boundary=evidence_boundary,
        perspective_player=perspective_player,
        action_count=action_count.astype(jnp.int8),
        noop_action_id=(action_count - 1).astype(jnp.int8),
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile,
    )


def _validate_decision_schema(
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    *,
    selected_action_id: jnp.ndarray,
) -> None:
    if perspective_player.shape != () or perspective_player.dtype != jnp.dtype(
        jnp.int8
    ):
        raise ValueError("perspective player violates its fixed scalar schema")
    if legal_action_mask.shape != (
        MAX_ACTIONS,
    ) or legal_action_mask.dtype != jnp.dtype(jnp.bool_):
        raise ValueError("legal action mask violates its fixed schema")
    if selected_action_id.shape != () or selected_action_id.dtype != jnp.dtype(
        jnp.int8
    ):
        raise ValueError("selected action ID violates its fixed scalar schema")
    if not isinstance(selected_action_id, jax.core.Tracer):
        action_id = int(selected_action_id)
        if action_id < 0 or action_id >= legal_action_mask.size:
            raise ValueError("selected action ID is outside the fixed action axis")
        if not bool(legal_action_mask[action_id]):
            raise ValueError("selected action ID is not authority-legal")


def _validate_profile_catalogue_schema(
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
) -> None:
    """Validate fixed catalogue coordinates without an action selection."""

    if perspective_player.shape != () or perspective_player.dtype != jnp.dtype(
        jnp.int8
    ):
        raise ValueError("perspective player violates its fixed scalar schema")
    if legal_action_mask.shape != (
        MAX_ACTIONS,
    ) or legal_action_mask.dtype != jnp.dtype(jnp.bool_):
        raise ValueError("legal action mask violates its fixed schema")
