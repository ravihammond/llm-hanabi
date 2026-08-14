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
    *,
    generation_id: jnp.ndarray,
    boundary_zero_game: BoundaryZeroGame,
) -> HGroupLaneState:
    """Initialize one Archive Generation without evaluating semantics.

    Args:
        generation_id: Nonzero opaque identity for this Archive Generation.
        boundary_zero_game: Authority-neutral standard-Hanabi initial state.

    Returns:
        Immutable fixed-shape lane state at Replay Boundary zero.

    Raises:
        ValueError: If the identity or initial game violates replay invariants.
    """

    return _REPLAY.initialize(
        generation_id=generation_id,
        boundary_zero_game=boundary_zero_game,
    )


def initialize_h_group_lane_from_authority(
    *,
    generation_id: jnp.ndarray,
    authority_state: Any,
) -> HGroupLaneState:
    """Normalize one supported authority reset and initialize its replay.

    Args:
        generation_id: Nonzero opaque identity for this Archive Generation.
        authority_state: Raw JAXMARL state returned by authority reset.

    Returns:
        Immutable fixed-shape lane state at Replay Boundary zero.

    Raises:
        ValueError: If authority geometry or replay invariants are invalid.
    """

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
    """Classify one authority-legal action from one prepared boundary.

    Args:
        lane: Current generation-scoped replay lane before the selected action.
        selected_action_id: Scalar Canonical Action ID already accepted as legal
            by Game Authority.
        num_players: Static standard-Hanabi topology from two through five.
        mcvp_enabled: Static Minimum Clue Value Principle selection.
        authority_legal_action_mask: Optional Boolean vector on the fixed
            canonical action axis. The selected action remains included even if
            the supplied authority mask omits it.

    Returns:
        Detached width-one Follow and Violation Boolean tensors. Both values
        cannot be true for a successful hierarchy reduction.

    Raises:
        ValueError: If the topology or prepared replay coordinates violate the
            supported fixed-shape contract.
    """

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
    """Evaluate every authority-legal candidate at an unchanged boundary.

    Args:
        lane: Current generation-scoped replay lane to inspect read-only.
        perspective_player: Scalar ``int8`` Seat ID whose Observer Replay
            Projection bounds every candidate solve.
        legal_action_mask: Boolean vector on the fixed canonical action axis;
            only authority-legal candidate positions are evaluated.
        include_decisions: Static selection for the bounded search-choice ledger.
        num_players: Static standard-Hanabi topology from two through five.

    Returns:
        A tuple containing the unchanged lane, a scalar Boolean success tensor,
        and detached fixed-shape profiler telemetry. A false success tensor means
        the telemetry carries failure coordinates and no semantic result is valid.

    Raises:
        ValueError: If the topology, observer, legal mask, or replay coordinates
            violate the supported fixed-shape contract.
    """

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
    """Project a detached selected result onto the rollout info boundary.

    The canonical HSM supplies semantic classification only. This projection
    emits raw binary Follow and Violation with acting-agent ownership; it never
    accepts or modifies rewards or legal-action masks.

    Args:
        result: Immutable pre-transition selected-action classification.
        num_agents: Static number of agents in the wrapped environment.
        acting_agent_index: Scalar ``int8`` authority-agent index occupying the
            acting seat.

    Returns:
        Stop-gradient ``is_acting_player`` Boolean, ``hsm_follow`` float32, and
        ``hsm_violation`` float32 vectors, each shaped ``(num_agents,)``. Follow
        or Violation is nonzero only at the acting-agent coordinate.

    Raises:
        ValueError: If ``num_agents`` is outside two through five, the acting
            index is absent, its scalar/dtype schema is invalid, or an eager
            index falls outside the environment topology.
    """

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
