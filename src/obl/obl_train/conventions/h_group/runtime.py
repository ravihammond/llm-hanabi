"""Compiled per-lane HSM runtime ownership for environment rollouts."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import struct

# ArchiveReplaySpine loads its compiler lazily to avoid an archive/compiler
# import cycle. Import it once at runtime-module setup so JAX tracing never
# creates module-level arrays inside a conditional cache-miss branch.
from . import compiler as _compiler
from .api import HSMImplementation, capture_action_time_classification
from .archive import HSMArchiveState
from .config import SemanticProfile
from .contract import (
    MAX_ACTIONS,
    ActionTimeClassificationRecord,
    BoundaryZeroGame,
    ExactStatus,
    FullDiagnosticMode,
    GroundedRepair,
    HSMEvaluationFailure,
    HSMEvaluationRequest,
    HSMResult,
    empty_hsm_result,
)
from .outcomes import full_diagnostic_outcome, require_full_diagnostic_success
from .workflow_adapters import canonical_transition_from_action_id


@dataclass(frozen=True)
class HGroupRuntime:
    """Resolved implementation and semantic profile for the canonical route."""

    implementation: HSMImplementation[HSMArchiveState]
    semantic_profile: SemanticProfile
    labels: tuple[str, ...] = ("HSM",)


@struct.dataclass
class HGroupCacheKey:
    """Complete identity of one current HSM Result cache entry."""

    generation_id: jnp.ndarray
    target_boundary: jnp.ndarray
    evidence_boundary: jnp.ndarray
    perspective_player: jnp.ndarray
    semantic_profile_id: jnp.ndarray
    legal_action_mask: jnp.ndarray


@struct.dataclass
class HGroupLaneState:
    """HSM runtime memory owned by exactly one live environment lane.

    The archive and result cache are scan carry only. Rollout outputs retain
    detached :class:`ActionTimeClassificationRecord` projections instead.
    """

    archive: HSMArchiveState
    cache_valid: jnp.ndarray
    failure_valid: jnp.ndarray
    failure: HSMEvaluationFailure
    cache_key: HGroupCacheKey
    cached_result: HSMResult


def initialize_h_group_lane(
    implementation: HSMImplementation[HSMArchiveState],
    *,
    generation_id: jnp.ndarray,
    boundary_zero_game: BoundaryZeroGame,
    semantic_profile: SemanticProfile,
) -> HGroupLaneState:
    """Initialize one Archive Generation and an empty per-lane result cache.

    Args:
        implementation: Canonical replay-and-solve implementation.
        generation_id: Nonzero opaque identity for this lane generation.
        boundary_zero_game: Authority-normalized initial physical layout.
        semantic_profile: Profile used only to shape the invalid cache value.

    Returns:
        Fixed-shape lane state suitable for ``jit``, ``vmap``, and ``scan``.
    """

    archive = implementation.initialize_archive(generation_id, boundary_zero_game)
    return _lane_with_invalid_cache(archive, semantic_profile)


def evaluate_h_group_lane(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
    semantic_profile: SemanticProfile,
) -> tuple[HGroupLaneState, HSMResult, jnp.ndarray]:
    """Return one acting-player pre-action result, evaluating only on a miss.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: Current lane-owned archive and cache.
        perspective_player: Acting player at the current Replay Boundary.
        legal_action_mask: Sole physical legal mask on the fixed HSM axis.
        semantic_profile: Stable semantic profile for this decision.

    Returns:
        Updated lane, its current HSM Result, and whether the cache was hit.

    Raises:
        ValueError: If an eager request does not have the compiled schema.
    """

    _validate_decision_schema(perspective_player, legal_action_mask)
    boundary = lane.archive.transition_count.astype(jnp.int16)
    key = HGroupCacheKey(
        generation_id=lane.archive.generation_id,
        target_boundary=boundary,
        evidence_boundary=boundary,
        perspective_player=perspective_player,
        semantic_profile_id=semantic_profile.profile_id,
        legal_action_mask=legal_action_mask,
    )
    cache_hit = lane.cache_valid & _cache_keys_equal(lane.cache_key, key)
    request = _evaluation_request(
        lane.archive,
        target_boundary=boundary,
        evidence_boundary=boundary,
        perspective_player=perspective_player,
        legal_action_mask=legal_action_mask,
        semantic_profile=semantic_profile,
    )

    def use_cached(
        _: None,
    ) -> tuple[HSMResult, jnp.ndarray, HSMEvaluationFailure]:
        return (
            lane.cached_result,
            jnp.asarray(True, dtype=jnp.bool_),
            lane.failure,
        )

    def evaluate(
        _: None,
    ) -> tuple[HSMResult, jnp.ndarray, HSMEvaluationFailure]:
        outcome = implementation.evaluate_hsm(
            lane.archive,
            request,
            output_mode=FullDiagnosticMode(),
            selected_action_id=None,
        )
        result = require_full_diagnostic_success(
            outcome,
            consumer="H-Group runtime evaluation",
        )
        return result, outcome.success_valid, outcome.failure

    if isinstance(cache_hit, jax.core.Tracer):
        result, result_valid, failure = jax.lax.cond(
            cache_hit, use_cached, evaluate, operand=None
        )
    else:
        result, result_valid, failure = (
            use_cached(None) if bool(cache_hit) else evaluate(None)
        )
    result = jax.lax.stop_gradient(result)
    updated = lane.replace(
        cache_valid=result_valid,
        failure_valid=~result_valid,
        failure=failure,
        cache_key=key,
        cached_result=result,
    )
    return updated, result, cache_hit


def record_h_group_action(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
) -> tuple[HGroupLaneState, ActionTimeClassificationRecord]:
    """Freeze selected meaning, record the accepted action, and clear cache.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: Lane whose current cached result governed policy choice.
        selected_action_id: Accepted Canonical Action ID selected by the policy.

    Returns:
        Advanced lane and detached immutable action-time projection.

    Raises:
        ValueError: If eager code records without a current cached result or
            selects an action outside its cached environment legal mask.
    """

    if not isinstance(lane.cache_valid, jax.core.Tracer) and not bool(lane.cache_valid):
        raise ValueError("H-Group action recording requires a current HSM Result")
    action_time = capture_action_time_classification(
        lane.cached_result,
        selected_action_id=selected_action_id,
    )
    action_time = jax.tree.map(
        lambda value: jnp.where(lane.cache_valid, value, jnp.zeros_like(value)),
        action_time,
    )
    if not isinstance(selected_action_id, jax.core.Tracer) and not bool(
        lane.cache_key.legal_action_mask[int(selected_action_id)]
    ):
        raise ValueError("selected action is outside the cached environment legal mask")
    transition = canonical_transition_from_action_id(
        lane.archive,
        selected_action_id,
    )
    def advance(_: None) -> HSMArchiveState:
        return implementation.record_transition(lane.archive, transition)

    if isinstance(lane.cache_valid, jax.core.Tracer):
        archive = jax.lax.cond(
            lane.cache_valid,
            advance,
            lambda _: lane.archive,
            operand=None,
        )
    else:
        archive = advance(None)
    archive = jax.lax.stop_gradient(archive)
    return (
        lane.replace(
            archive=archive,
            cache_valid=jnp.asarray(False, dtype=jnp.bool_),
        ),
        action_time,
    )


def h_group_constraint_info(
    action_time: ActionTimeClassificationRecord,
    *,
    num_agents: int,
    acting_agent_index: jnp.ndarray | None = None,
) -> dict[str, jnp.ndarray]:
    """Project one detached selected-action record onto the constraint boundary.

    The canonical HSM supplies only semantic classification. This projection
    therefore emits the raw binary violation and its acting-agent ownership;
    it does not accept or modify environment rewards or legal-action masks.

    Args:
        action_time: Immutable pre-transition selected-action classification.
        num_agents: Static number of agents in the wrapped environment.
        acting_agent_index: Optional authority-agent index occupying the acting
            physical seat. Defaults to the HSM perspective when seat order is
            identity.

    Returns:
        Stop-gradient rollout info containing ``hsm_violation`` and
        ``is_acting_player`` vectors with shape ``[num_agents]``.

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
    hsm_violation = is_acting_player.astype(
        jnp.float32
    ) * action_time.final_violation.astype(jnp.float32)
    return jax.lax.stop_gradient(
        {
            "is_acting_player": is_acting_player,
            "hsm_violation": hsm_violation,
        }
    )


def admit_h_group_repair(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    repair: GroundedRepair,
) -> HGroupLaneState:
    """Admit one applicable repair and invalidate the lane cache."""

    archive = jax.lax.stop_gradient(
        implementation.admit_grounded_repair(lane.archive, repair)
    )
    return lane.replace(
        archive=archive,
        cache_valid=jnp.asarray(False, dtype=jnp.bool_),
    )


def step_h_group_lane(
    implementation: HSMImplementation[HSMArchiveState],
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
    replacement_generation_id: jnp.ndarray,
    replacement_boundary_zero_game: BoundaryZeroGame,
    semantic_profile: SemanticProfile,
) -> tuple[HGroupLaneState, ActionTimeClassificationRecord, jnp.ndarray]:
    """Record an accepted action before applying JAXMARL auto-reset.

    The replacement layout is supplied on every step because compiled branches
    require one fixed input shape. It is consumed only when the recorded action
    makes the old Archive Generation terminal.

    Args:
        implementation: Canonical replay-and-solve implementation.
        lane: Lane with the cached pre-action HSM Result.
        selected_action_id: Accepted Canonical Action ID selected by the policy.
        replacement_generation_id: Identity reserved for an auto-reset game.
        replacement_boundary_zero_game: Auto-reset physical layout.
        semantic_profile: Profile used to shape an invalid replacement cache.

    Returns:
        Active post-step lane, detached old-generation action-time record, and
        whether the old generation ended and was replaced.
    """

    advanced, action_time = record_h_group_action(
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
            semantic_profile=semantic_profile,
        )

    def keep(_: None) -> HGroupLaneState:
        return advanced

    if isinstance(terminal, jax.core.Tracer):
        active = jax.lax.cond(terminal, reset, keep, operand=None)
    else:
        active = reset(None) if bool(terminal) else keep(None)
    return active, action_time, terminal


def _lane_with_invalid_cache(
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
        exact_status=ExactStatus.EXACT_TRUSTED,
    )
    padding_failure = full_diagnostic_outcome(empty_result, request).failure
    return HGroupLaneState(
        archive=jax.lax.stop_gradient(archive),
        cache_valid=jnp.asarray(False, dtype=jnp.bool_),
        failure_valid=jnp.asarray(False, dtype=jnp.bool_),
        failure=padding_failure,
        cache_key=HGroupCacheKey(
            generation_id=archive.generation_id,
            target_boundary=boundary,
            evidence_boundary=boundary,
            perspective_player=jnp.asarray(0, dtype=jnp.int8),
            semantic_profile_id=semantic_profile.profile_id,
            legal_action_mask=empty_legal,
        ),
        cached_result=empty_result,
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


def _cache_keys_equal(
    actual: HGroupCacheKey,
    expected: HGroupCacheKey,
) -> jnp.ndarray:
    return (
        (actual.generation_id == expected.generation_id)
        & (actual.target_boundary == expected.target_boundary)
        & (actual.evidence_boundary == expected.evidence_boundary)
        & (actual.perspective_player == expected.perspective_player)
        & (actual.semantic_profile_id == expected.semantic_profile_id)
        & jnp.array_equal(actual.legal_action_mask, expected.legal_action_mask)
    )


def _validate_decision_schema(
    perspective_player: jnp.ndarray,
    legal_action_mask: jnp.ndarray,
) -> None:
    if perspective_player.shape != () or perspective_player.dtype != jnp.dtype(
        jnp.int8
    ):
        raise ValueError("perspective player violates its fixed scalar schema")
    if legal_action_mask.shape != (
        MAX_ACTIONS,
    ) or legal_action_mask.dtype != jnp.dtype(jnp.bool_):
        raise ValueError("legal action mask violates its fixed schema")
