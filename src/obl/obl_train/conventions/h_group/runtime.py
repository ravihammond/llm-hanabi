"""Composition of canonical replay with the two supported H-Group runtimes."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ._runtime_shapes import RetainedProjection, retained_runtime_shape
from .contract import (
    FollowViolation,
    HSMProfiledCatalogueComputation,
    HSMProfileTelemetry,
)
from .pipeline import evaluate_profiled_catalogue_jax, evaluate_selected_action_jax
from .replay import (
    BoundaryZeroGame,
    CanonicalReplay,
    GroundedRepair,
    HGroupLaneState,
)

_REPLAY = CanonicalReplay()


def initialize_h_group_lane(
    authority_adapter: Any | None = None,
    *,
    generation_id: jnp.ndarray,
    boundary_zero_game: BoundaryZeroGame,
) -> HGroupLaneState:
    """Initialize one Archive Generation without evaluating semantics.

    ``authority_adapter`` accepts the installed profiler's retained JAXMARL
    adapter owner. The immutable normalized value is interoperable; canonical
    replay still exclusively owns initialization and later preparation.
    """

    del authority_adapter

    return _REPLAY.initialize(
        generation_id=generation_id,
        boundary_zero_game=boundary_zero_game,
    )


def initialize_h_group_lane_from_authority(
    *,
    generation_id: jnp.ndarray,
    authority_state: Any,
) -> HGroupLaneState:
    """Normalize one supported authority reset and initialize its replay."""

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
    """Classify one authority-legal selected action from one prepared boundary."""

    boundary = lane.archive.transition_count.astype(jnp.int16)
    request = _REPLAY.selected_evaluation_request(
        lane.archive,
        boundary=boundary,
        perspective_player=lane.archive.current_player[boundary].astype(jnp.int8),
        selected_action_id=selected_action_id,
        mcvp_enabled=mcvp_enabled,
        authority_legal_action_mask=authority_legal_action_mask,
    )
    with jax.named_scope("observer_replay_projection"):
        prepared = _REPLAY.prepare(lane.archive, request)
    result = evaluate_selected_action_jax(
        prepared,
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
    """Evaluate every authority-legal candidate from the same prepared owner."""

    boundary = lane.archive.transition_count.astype(jnp.int16)
    request = _REPLAY.profile_evaluation_request(
        lane.archive,
        boundary=boundary,
        perspective_player=perspective_player,
        legal_action_mask=legal_action_mask,
    )
    with jax.named_scope("observer_replay_projection"):
        prepared = _REPLAY.prepare(lane.archive, request)
    computation: HSMProfiledCatalogueComputation = evaluate_profiled_catalogue_jax(
        prepared,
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
    """Project a detached selected result onto the rollout info boundary."""

    if num_agents < 2 or num_agents > 5:
        raise ValueError("HSM constraint projection requires two to five agents")
    if acting_agent_index is None:
        raise ValueError("acting agent index is required for FollowViolation")
    acting_agent = acting_agent_index
    if acting_agent.shape != () or acting_agent.dtype != jnp.dtype(jnp.int8):
        raise ValueError("acting agent index violates its fixed scalar schema")
    if not isinstance(acting_agent, jax.core.Tracer):
        agent_index = int(acting_agent)
        if agent_index < 0 or agent_index >= num_agents:
            raise ValueError("acting agent is outside the environment topology")

    is_acting_player = jnp.arange(num_agents, dtype=jnp.int8) == acting_agent
    acting_mask = is_acting_player.astype(jnp.float32)
    return jax.lax.stop_gradient(
        {
            "is_acting_player": is_acting_player,
            "hsm_follow": acting_mask * result.follows.astype(jnp.float32),
            "hsm_violation": acting_mask * result.violates.astype(jnp.float32),
        }
    )


def admit_h_group_repair(
    lane: HGroupLaneState,
    repair: GroundedRepair,
) -> HGroupLaneState:
    """Admit one applicable Grounded Repair into the lane-owned archive."""

    archive = jax.lax.stop_gradient(
        _REPLAY.admit_grounded_repair(lane.archive, repair)
    )
    return lane.replace(archive=archive)
