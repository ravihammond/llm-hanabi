"""Compiled per-lane HSM runtime ownership for environment rollouts."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from .pipeline import evaluate_profiled_catalogue_jax, evaluate_selected_action_jax
from .projections.profile_result import (
    HSMProfiledCatalogueComputation,
    HSMProfileTelemetry,
)
from .projections.selected import FollowViolation
from .replay.archive import ArchiveReplay
from .replay.limits import MAX_ACTIONS
from .replay.normalization import canonical_transition_from_action_id
from .replay.preparation import prepare_observer_boundary
from .replay.projection import HSMEvaluationRequest
from .replay.state import BoundaryZeroGame, GroundedRepair, HSMArchiveState
from .solver.capacities import RetainedProjection, retained_runtime_shape


@struct.dataclass
class HGroupLaneState:
    """HSM Archive State owned by exactly one environment lane.

    Attributes:
        archive: Current generation-scoped archive for this lane.
    """

    archive: HSMArchiveState


@struct.dataclass
class HGroupAdvanceResult:
    """Accepted transition retained beside the active post-reset lane.

    Attributes:
        active_lane: Lane used by the next selected-action training step.
        completed_lane: Lane after recording the accepted action and before any
            authority-requested replacement generation.
        generation_was_reset: Whether ``active_lane`` is a new generation.
    """

    active_lane: HGroupLaneState
    completed_lane: HGroupLaneState
    generation_was_reset: jnp.ndarray


def initialize_h_group_lane(
    replay: ArchiveReplay,
    *,
    generation_id: jnp.ndarray,
    boundary_zero_game: BoundaryZeroGame,
) -> HGroupLaneState:
    """Initialize one Archive Generation without evaluating HSM semantics.

    Args:
        replay: Canonical physical replay owner.
        generation_id: Nonzero opaque identity for this lane generation.
        boundary_zero_game: Authority-normalized initial physical layout.

    Returns:
        Fixed-shape lane state suitable for ``jit``, ``vmap``, and ``scan``.
    """

    archive = replay.initialize_archive(generation_id, boundary_zero_game)
    return HGroupLaneState(archive=jax.lax.stop_gradient(archive))


def evaluate_h_group_selected_action(
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
    num_players: int,
    mcvp_enabled: bool = False,
) -> FollowViolation:
    """Evaluate exactly one trusted acting-player pre-action classification.

    Args:
        lane: Current lane-owned archive.
        selected_action_id: Authority-selected Canonical Action ID.
        num_players: Static authority topology for selected compilation.
        mcvp_enabled: Static, default-off Minimum Clue Value Principle option.

    Returns:
        Detached width-one Follow and Violation result.
    """

    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = _evaluation_request(
        lane.archive,
        target_boundary=boundary_index,
        evidence_boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index].astype(jnp.int8),
        legal_action_mask=(
            jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[selected_action_id.astype(jnp.int32)]
            .set(True)
        ),
        mcvp_enabled=mcvp_enabled,
    )
    with jax.named_scope("observer_replay_projection"):
        prepared_boundary = prepare_observer_boundary(lane.archive, request)
    result = evaluate_selected_action_jax(
        prepared_boundary,
        request,
        selected_action_id,
        runtime_shape=retained_runtime_shape(
            num_players,
            RetainedProjection.SELECTED,
        ),
    )
    return jax.lax.stop_gradient(result)


def evaluate_h_group_profiled_catalogue(
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    include_decisions: bool,
    num_players: int,
) -> tuple[HGroupLaneState, jnp.ndarray, HSMProfileTelemetry]:
    """Evaluate the unchanged lane's complete action catalogue.

    Args:
        lane: H-Group lane at the inspected Replay Boundary.
        perspective_player: Observer whose information constrains the solve.
        legal_action_mask: Authority-legal actions at the boundary.
        include_decisions: Whether to retain the bounded search-choice ledger.
        num_players: Static authority topology for profiler compilation.

    Returns:
        The unchanged semantic lane, success flag, and catalogue telemetry.
    """

    boundary_index = lane.archive.transition_count.astype(jnp.int16)
    request = _evaluation_request(
        lane.archive,
        target_boundary=boundary_index,
        evidence_boundary=boundary_index,
        perspective_player=perspective_player,
        legal_action_mask=legal_action_mask,
        mcvp_enabled=False,
    )
    with jax.named_scope("observer_replay_projection"):
        prepared_boundary = prepare_observer_boundary(lane.archive, request)
    computation: HSMProfiledCatalogueComputation = evaluate_profiled_catalogue_jax(
        prepared_boundary,
        request,
        runtime_shape=retained_runtime_shape(
            num_players,
            RetainedProjection.PROFILER,
        ),
        include_decisions=include_decisions,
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
    replay: ArchiveReplay,
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
) -> HGroupLaneState:
    """Record one accepted authority-legal action.

    Args:
        replay: Canonical physical replay owner.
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
        return replay.record_transition(lane.archive, transition)

    archive = advance(None)
    return jax.lax.stop_gradient(lane.replace(archive=archive))


def advance_h_group_lane_with_reset(
    replay: ArchiveReplay,
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
    reset_requested: jnp.ndarray,
    reset_generation_id: jnp.ndarray,
    reset_boundary_zero_game: BoundaryZeroGame,
) -> HGroupAdvanceResult:
    """Record an accepted action before selecting the active generation.

    This is the selected-action runtime's terminal/reset ownership. The
    completed pre-reset lane remains observable even when the authority asks
    the wrapper to activate a freshly initialized generation.

    Args:
        replay: Canonical physical replay owner.
        lane: Lane whose pre-action boundary governed policy choice.
        selected_action_id: Accepted authority-legal Canonical Action ID.
        reset_requested: Whether authority terminal handling requests reset.
        reset_generation_id: Nonzero identity for a replacement generation.
        reset_boundary_zero_game: Authority-normalized replacement layout.

    Returns:
        Both the completed lane and the lane active after optional reset.
    """

    completed_lane = advance_h_group_lane(
        replay,
        lane,
        selected_action_id=selected_action_id,
    )

    def initialize_reset_lane(_: None) -> HGroupLaneState:
        """Initialize replacement replay only on the authority reset branch."""

        return initialize_h_group_lane(
            replay,
            generation_id=reset_generation_id,
            boundary_zero_game=reset_boundary_zero_game,
        )

    # Eager nonterminal steps carry the current, non-Boundary-zero authority
    # layout in the unused reset argument, so they must not initialize it.
    # Traced execution retains one fixed-shape conditional for compiled rollout.
    if isinstance(reset_requested, jax.core.Tracer):
        active_lane = jax.lax.cond(
            reset_requested,
            initialize_reset_lane,
            lambda _: completed_lane,
            operand=None,
        )
    elif bool(reset_requested):
        active_lane = initialize_reset_lane(None)
    else:
        active_lane = completed_lane
    return HGroupAdvanceResult(
        active_lane=jax.lax.stop_gradient(active_lane),
        completed_lane=jax.lax.stop_gradient(completed_lane),
        generation_was_reset=reset_requested,
    )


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
    replay: ArchiveReplay,
    lane: HGroupLaneState,
    repair: GroundedRepair,
) -> HGroupLaneState:
    """Admit one applicable Grounded Repair into the lane-owned archive."""

    archive = jax.lax.stop_gradient(replay.admit_grounded_repair(lane.archive, repair))
    return lane.replace(archive=archive)


def _evaluation_request(
    archive: HSMArchiveState,
    *,
    target_boundary: jnp.ndarray,
    evidence_boundary: jnp.ndarray,
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    mcvp_enabled: bool,
) -> HSMEvaluationRequest:
    """Build fixed-dtype evaluation coordinates from trusted archive topology.

    Args:
        archive: HSM Archive State that determines canonical action geometry.
        target_boundary: Replay Boundary whose meaning is interpreted.
        evidence_boundary: Boundary supplying grounded evidence.
        perspective_player: Observer whose replay projection is evaluated.
        legal_action_mask: Authority-legal actions on the fixed HSM axis.
        mcvp_enabled: Static Minimum Clue Value Principle option.

    Returns:
        Evaluation coordinates with topology-derived action and NOOP IDs.
    """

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
        mcvp_enabled=mcvp_enabled,
    )
