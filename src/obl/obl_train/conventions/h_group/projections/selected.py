"""Define the width-one selected-training semantic result.

The selected workflow retains only the convention-level Follow and Violation
booleans. Profiler evidence and replay diagnostics belong to their respective
workflow owners and never leak through this contract.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from ..history.fixed_point import resolve_mistaken_actions
from ..history.interpretation import (
    ChronologicalKnowledgeCompilation,
    PreparedHistory,
    compile_chronological_knowledge,
    compile_current_action_plan,
    interpret_accepted_actions,
    prepare_current_action,
)
from ..replay import CanonicalReplay, HGroupLaneState
from ..replay.preparation import PreparedReplayBoundary
from ..replay.projection import HSMEvaluationRequest
from ..rules.clues.licenses import clue_action_license_capacity
from ..solver.capacities import RuntimeShape, selected_runtime_shape
from ..solver.plan_compilation import knowledge_frame_id
from ..solver.solve import classify_action_plan
from ..solver.vocabulary import KnowledgeFrameKind

_SELECTED_SCOPE = "selected_action_hsm"
_REPLAY = CanonicalReplay()


@struct.dataclass
class FollowViolation:
    """Width-one hierarchy result consumed by selected-action training.

    Attributes:
        follows: Whether the selected action follows the convention hierarchy.
        violates: Whether the selected action violates the convention hierarchy.
    """

    follows: jnp.ndarray
    violates: jnp.ndarray


def _classify_action_plan(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    compilation: ChronologicalKnowledgeCompilation,
    history: PreparedHistory,
    selected_action_id: jnp.ndarray,
    shape: RuntimeShape,
) -> FollowViolation:
    """Compile and exactly solve one authority-legal action once."""

    fixed_point, _, _ = resolve_mistaken_actions(request, history, shape)
    prepared_current = prepare_current_action(
        boundary,
        compilation,
        request,
        history,
        fixed_point.disabled_sources,
    )
    finalized = compile_current_action_plan(
        boundary,
        compilation,
        request,
        prepared_current,
        selected_action_id,
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    follows, violates = classify_action_plan(
        finalized.plan,
        frame_id=frame_id,
        root_boundary=request.target_boundary,
        selected_action_id=selected_action_id,
        disabled_sources=fixed_point.disabled_sources,
        license_row_capacity=clue_action_license_capacity(
            shape.topology.num_players,
            shape.topology.hand_size,
        ),
        physical_predicate_width=shape.topology.hand_size,
        merge_cache_capacity=shape.caches.merges,
        knowledge_cache_capacity=shape.caches.knowledge_queries,
        knowledge_queries_enabled=False,
    )
    return FollowViolation(
        follows=follows,
        violates=violates,
    )


def _evaluate_selected_action(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    selected_action_id: jnp.ndarray,
    *,
    runtime_shape: RuntimeShape,
) -> FollowViolation:
    """Compose the concrete width-one selected-action executable."""

    with jax.named_scope(_SELECTED_SCOPE):
        compilation = compile_chronological_knowledge(
            boundary,
            request,
            runtime_shape,
            knowledge_queries_enabled=False,
        )
        history = interpret_accepted_actions(boundary, compilation, request)
        return _classify_action_plan(
            boundary,
            request,
            compilation,
            history,
            selected_action_id,
            runtime_shape,
        )


def evaluate_selected_action(
    lane: HGroupLaneState,
    *,
    selected_action_id: jnp.ndarray,
    num_players: int,
    mcvp_enabled: bool = False,
    authority_legal_action_mask: jnp.ndarray | None = None,
) -> FollowViolation:
    """Return Follow and Violation for one authority-legal selected action."""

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
    result = _evaluate_selected_action(
        prepared_boundary,
        request,
        selected_action_id,
        runtime_shape=selected_runtime_shape(num_players),
    )
    return jax.lax.stop_gradient(result)
