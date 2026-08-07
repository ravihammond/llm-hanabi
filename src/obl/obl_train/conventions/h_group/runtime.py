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
    BoundaryZeroGame,
    FollowViolation,
    GroundedRepair,
    HSMEvaluationRequest,
    HSMProfiledCatalogueComputation,
    HSMProfileTelemetry,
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
    """HSM Archive State owned by exactly one environment lane.

    Attributes:
        archive: Current generation-scoped archive for this lane.
    """

    archive: HSMArchiveState


def initialize_h_group_lane(
    implementation: HSMImplementation[HSMArchiveState],
    *,
    generation_id: jnp.ndarray,
    boundary_zero_game: BoundaryZeroGame,
) -> HGroupLaneState:
    """Initialize one Archive Generation without evaluating HSM semantics.

    Args:
        implementation: Canonical replay-and-solve implementation.
        generation_id: Nonzero opaque identity for this lane generation.
        boundary_zero_game: Authority-normalized initial physical layout.

    Returns:
        Fixed-shape lane state suitable for ``jit``, ``vmap``, and ``scan``.
    """

    archive = implementation.initialize_archive(generation_id, boundary_zero_game)
    return HGroupLaneState(archive=jax.lax.stop_gradient(archive))


def evaluate_h_group_selected_action(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
) -> FollowViolation:
    """Evaluate exactly one trusted acting-player pre-action classification.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: Current lane-owned archive.
        selected_action_id: Authority-selected Canonical Action ID.

    Returns:
        Detached width-one Follow and Violation result.
    """

    result = implementation.evaluate_selected(lane.archive, selected_action_id)
    return jax.lax.stop_gradient(result)


def evaluate_h_group_profiled_catalogue(
    implementation: HSMProfileImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    semantic_profile: SemanticProfile,
    include_decisions: bool,
) -> tuple[HGroupLaneState, jnp.ndarray, HSMProfileTelemetry]:
    """Evaluate the unchanged lane's complete action catalogue.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: H-Group lane at the inspected Replay Boundary.
        perspective_player: Observer whose information constrains the solve.
        legal_action_mask: Authority-legal actions at the boundary.
        semantic_profile: Static Level-1 semantic configuration.
        include_decisions: Whether to retain the bounded search-choice ledger.

    Returns:
        The unchanged semantic lane, success flag, and catalogue telemetry.
    """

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
            include_decisions=include_decisions,
        )
    )
    telemetry = computation.telemetry.replace(
        semantic_result_valid=computation.success_valid,
        failure_category=computation.failure.category,
        failure_phase=computation.failure.phase,
    )
    return (
        lane,
        computation.success_valid,
        jax.lax.stop_gradient(telemetry),
    )


def advance_h_group_lane(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
) -> HGroupLaneState:
    """Record one accepted authority-legal action.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: Lane whose current archive governed policy choice.
        selected_action_id: Accepted Canonical Action ID selected by the policy.

    Returns:
        Advanced lane.
    """

    def advance(_: None) -> HSMArchiveState:
        transition = canonical_transition_from_action_id(
            lane.archive,
            selected_action_id,
        )
        return implementation.record_transition(lane.archive, transition)

    archive = advance(None)
    return jax.lax.stop_gradient(lane.replace(archive=archive))


def h_group_constraint_info(
    result: FollowViolation,
    *,
    num_agents: int,
    acting_agent_index: jnp.ndarray | None = None,
) -> dict[str, jnp.ndarray]:
    """Project one detached selected-action result onto the constraint boundary.

    The canonical HSM supplies only semantic classification. This projection
    therefore emits raw binary Follow and Violation with their acting-agent
    ownership; it does not accept or modify rewards or legal-action masks.

    Args:
        result: Immutable pre-transition selected-action classification.
        num_agents: Static number of agents in the wrapped environment.
        acting_agent_index: Authority-agent index occupying the acting seat.

    Returns:
        Stop-gradient rollout info containing ``hsm_follow``,
        ``hsm_violation``, and ``is_acting_player`` vectors with shape
        ``[num_agents]``.

    Raises:
        ValueError: If the player count or acting-agent index violates the
            supported scalar schema.
    """

    if num_agents < 2 or num_agents > 5:
        raise ValueError("HSM constraint projection requires two to five agents")
    if acting_agent_index is None:
        raise ValueError("acting agent index is required for FollowViolation")
    acting_agent = acting_agent_index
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
    hsm_follow = acting_mask * result.follows.astype(jnp.float32)
    hsm_violation = acting_mask * result.violates.astype(jnp.float32)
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
    selected_action_id: jnp.ndarray,
    replacement_generation_id: jnp.ndarray,
    replacement_boundary_zero_game: BoundaryZeroGame,
) -> tuple[HGroupLaneState, FollowViolation, jnp.ndarray]:
    """Evaluate and record an accepted action before automatic reset.

    The replacement layout is supplied on every step because compiled branches
    require one fixed input shape. It is consumed only when the recorded action
    makes the old Archive Generation terminal.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: Lane with the pre-action HSM Archive State.
        selected_action_id: Accepted Canonical Action ID selected by the policy.
        replacement_generation_id: Identity reserved for an auto-reset game.
        replacement_boundary_zero_game: Auto-reset physical layout.

    Returns:
        Active post-step lane, detached old-generation classification, and
        whether the old generation ended and was replaced.
    """

    result = evaluate_h_group_selected_action(
        implementation,
        lane,
        selected_action_id=selected_action_id,
    )
    active, terminal = complete_h_group_step(
        implementation,
        lane,
        selected_action_id=selected_action_id,
        replacement_generation_id=replacement_generation_id,
        replacement_boundary_zero_game=replacement_boundary_zero_game,
    )
    return active, result, terminal


def complete_h_group_step(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
    replacement_generation_id: jnp.ndarray,
    replacement_boundary_zero_game: BoundaryZeroGame,
) -> tuple[HGroupLaneState, jnp.ndarray]:
    """Advance an accepted selected action and replace a terminal generation.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: Lane containing the pre-action HSM Archive State.
        selected_action_id: Authority-accepted Canonical Action ID.
        replacement_generation_id: Identity reserved for an auto-reset game.
        replacement_boundary_zero_game: Auto-reset physical layout.

    Returns:
        Active post-step lane and whether the old Archive Generation ended.
    """

    advanced = advance_h_group_lane(
        implementation,
        lane,
        selected_action_id=selected_action_id,
    )
    boundary = advanced.archive.transition_count
    terminal = advanced.archive.terminal[boundary]

    def reset(_: None) -> HGroupLaneState:
        return initialize_h_group_lane(
            implementation,
            generation_id=replacement_generation_id,
            boundary_zero_game=replacement_boundary_zero_game,
        )

    def keep(_: None) -> HGroupLaneState:
        return advanced

    if isinstance(terminal, jax.core.Tracer):
        active = jax.lax.cond(terminal, reset, keep, operand=None)
    else:
        active = reset(None) if bool(terminal) else keep(None)
    return active, terminal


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
