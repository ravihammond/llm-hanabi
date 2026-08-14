"""Compiled per-lane HSM runtime ownership for environment rollouts."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .projections.evaluation import (
    evaluate_profiled_catalogue_jax,
    evaluate_selected_action_jax,
)
from .projections.profile_result import (
    HSMProfiledCatalogueComputation,
    HSMProfileTelemetry,
)
from .projections.selected import FollowViolation
from .replay import (
    BoundaryZeroGame,
    CanonicalReplay,
    GroundedRepair,
    HGroupLaneState,
)
from .solver.capacities import RetainedProjection, retained_runtime_shape

_REPLAY = CanonicalReplay()


def initialize_h_group_lane(
    *,
    generation_id: jnp.ndarray,
    boundary_zero_game: BoundaryZeroGame,
) -> HGroupLaneState:
    """Initialize one archive generation without evaluating semantics."""

    return _REPLAY.initialize(
        generation_id=generation_id,
        boundary_zero_game=boundary_zero_game,
    )


def initialize_h_group_lane_from_authority(
    *,
    generation_id: jnp.ndarray,
    authority_state: object,
) -> HGroupLaneState:
    """Normalize an authority reset and initialize its canonical replay."""

    return _REPLAY.initialize_from_authority(
        generation_id=generation_id,
        authority_state=authority_state,
    )


def evaluate_h_group_selected_action(
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
    num_players: int,
    mcvp_enabled: bool = False,
    authority_legal_action_mask: jnp.ndarray | None = None,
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
    request = _REPLAY.selected_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=lane.archive.current_player[boundary_index].astype(jnp.int8),
        selected_action_id=selected_action_id,
        mcvp_enabled=mcvp_enabled,
        authority_legal_action_mask=authority_legal_action_mask,
    )
    with jax.named_scope("observer_replay_projection"):
        prepared_boundary = _REPLAY.prepare(lane.archive, request)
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
    request = _REPLAY.profile_evaluation_request(
        lane.archive,
        boundary=boundary_index,
        perspective_player=perspective_player,
        legal_action_mask=legal_action_mask,
    )
    with jax.named_scope("observer_replay_projection"):
        prepared_boundary = _REPLAY.prepare(lane.archive, request)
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
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
) -> HGroupLaneState:
    """Append one accepted authority-legal action to canonical replay."""

    return _REPLAY.advance(lane, selected_action_id=selected_action_id)


def project_h_group_legal_actions(
    lane: HGroupLaneState,
    authority_legal_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Normalize an authority legal-action mask to canonical capacity."""

    return _REPLAY.project_legal_actions(lane.archive, authority_legal_mask)


def h_group_generation_id(game_seed_key: jnp.ndarray) -> jnp.ndarray:
    """Derive the canonical nonzero generation ID for an authority reset."""

    return _REPLAY.generation_id(game_seed_key)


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
    lane: HGroupLaneState,
    repair: GroundedRepair,
) -> HGroupLaneState:
    """Admit one applicable Grounded Repair into the lane-owned archive."""

    archive = jax.lax.stop_gradient(_REPLAY.admit_grounded_repair(lane.archive, repair))
    return lane.replace(archive=archive)
