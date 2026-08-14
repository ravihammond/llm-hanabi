"""Compile clue behavior directly into the canonical executable plan."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from ...replay.limits import MAX_ACTIONS
from ...replay.preparation import PreparedReplayBoundary
from ...replay.projection import HSMEvaluationRequest
from ...solver.executable import GuardedTemporalConstraintProgram
from ..relationships.projection import HistoricalSemanticReplay
from .action_plan import append_clue_action_plan_relations
from .context import ActionLocalClueContext, prepare_clue_context
from .counterfactual import interpret_clue_contexts
from .license_rows import (
    clue_action_license_capacity,
    correlated_clue_duplicate_capacity,
)


def _prepare_root_clue_contexts(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    acting_player: jnp.ndarray,
    historical_replay: HistoricalSemanticReplay,
) -> ActionLocalClueContext:
    """Prepare every legal clue context once for one semantic root."""

    archive = boundary.replay
    action_axis = jnp.arange(request.legal_action_mask.size, dtype=jnp.int32)

    def reuse_historical(_: None) -> ActionLocalClueContext:
        """Broadcast the source context already prepared by the history owner."""

        context = jax.tree.map(
            lambda value: value[request.target_boundary],
            historical_replay.contexts,
        )
        contexts = jax.tree.map(
            lambda value: jnp.broadcast_to(
                value,
                (request.legal_action_mask.size,) + value.shape,
            ),
            context,
        )
        return contexts.replace(
            valid=(
                context.valid
                & request.legal_action_mask
                & (action_axis == context.action_id)
            )
        )

    def prepare_current(_: None) -> ActionLocalClueContext:
        """Prepare every authority-legal current clue exactly once."""

        already_gotten_by_card = historical_replay.timeline.already_gotten_before[
            request.target_boundary
        ]
        effective_identity_domains = (
            historical_replay.timeline.effective_identity_mask_before[
                request.target_boundary
            ]
        )
        clue_start = 2 * archive.hand_size.astype(jnp.int32)
        clue_valid = (
            request.legal_action_mask
            & (action_axis >= clue_start)
            & (action_axis < request.noop_action_id)
            & ~archive.terminal[request.target_boundary]
        )
        return jax.vmap(
            lambda action_id, active: prepare_clue_context(
                boundary,
                target_boundary=request.target_boundary,
                noop_action_id=request.noop_action_id,
                source_boundary=request.target_boundary,
                action_id=action_id,
                giver=acting_player,
                active=active,
                already_gotten_by_card=already_gotten_by_card,
                effective_identity_domains=effective_identity_domains,
            )
        )(action_axis, clue_valid)

    return lax.cond(
        request.target_boundary < request.evidence_boundary,
        reuse_historical,
        prepare_current,
        operand=None,
    )


def compile_clue_action_plan(
    boundary: PreparedReplayBoundary,
    request: HSMEvaluationRequest,
    program: GuardedTemporalConstraintProgram,
    acting_player: jnp.ndarray,
    historical_replay: HistoricalSemanticReplay,
    source_by_transition: jnp.ndarray,
    *,
    retained_action_id: jnp.ndarray | None = None,
) -> tuple[
    GuardedTemporalConstraintProgram,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """Interpret one current or historical root and emit its complete clue plan."""

    contexts = _prepare_root_clue_contexts(
        boundary,
        request,
        acting_player,
        historical_replay,
    )
    (
        classification,
        connection_projections,
        blocked_finesse_owner,
    ) = interpret_clue_contexts(
        boundary,
        request,
        historical_replay.result.action_classification,
        historical_replay,
        contexts,
    )
    action_axis = jnp.arange(request.legal_action_mask.size, dtype=jnp.int32)
    retained = (
        contexts.valid
        if retained_action_id is None
        else contexts.valid & (action_axis == retained_action_id)
    )
    initial_start = program.action_licenses.count.astype(jnp.int32)

    def emit_action(carry, action_id):
        """Emit one valid clue action into the growing canonical program."""

        current_program, all_within_capacity = carry

        def emit_valid(_: None):
            clue = jax.tree.map(lambda value: value[action_id], contexts)
            connection_projection = jax.tree.map(
                lambda value: value[action_id], connection_projections
            )
            emitted_program, _start, _count, within_capacity = (
                append_clue_action_plan_relations(
                    boundary,
                    request,
                    current_program,
                    clue,
                    classification,
                    acting_player,
                    historical_replay,
                    connection_projection,
                    blocked_finesse_owner,
                    source_by_transition,
                    retained_action_id=action_id,
                )
            )
            return emitted_program, all_within_capacity & within_capacity

        return lax.cond(
            retained[action_id],
            emit_valid,
            lambda _: (current_program, all_within_capacity),
            operand=None,
        ), None

    (program, within_capacity), _ = lax.scan(
        emit_action,
        (program, jnp.asarray(True, dtype=jnp.bool_)),
        action_axis,
    )
    root_count = program.action_licenses.count.astype(jnp.int32) - initial_start
    return program, initial_start, root_count, within_capacity
