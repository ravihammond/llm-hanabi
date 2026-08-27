"""Accepted-history compiler with activation-normalized capacity evidence."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import lax

from obl.obl_train.conventions.h_group.history.interpretation import (
    HistoricalActionRoots,
    PreparedHistory,
    _action_local_boundary,
)
from obl.obl_train.conventions.h_group.history.source_graph import (
    compile_source_graph,
    install_clue_sources,
)
from obl.obl_train.conventions.h_group.history.source_view import source_graph_view
from obl.obl_train.conventions.h_group.rules.clues.action_plan import (
    _append_action_local_clue,
    _prepare_root_clue_context,
)
from obl.obl_train.conventions.h_group.rules.play_discard.early_game import (
    is_early_game,
)
from obl.obl_train.conventions.h_group.rules.play_discard.plan import (
    append_play_discard_action_plan,
)


class AcceptedHistoryResult(NamedTuple):
    """Protected-compatible history plus distinct capacity certificates."""

    history: PreparedHistory
    accepted_complete_fit: jnp.ndarray


class _HistoryCarry(NamedTuple):
    """Plan and raw/activation-normalized capacity conjunctions."""

    plan: object
    raw_fit: jnp.ndarray
    complete_fit: jnp.ndarray


def _emit_root(
    carry,
    root_id,
    *,
    boundary,
    compilation,
    request,
    accepted_boundary,
    accepted_valid,
    accepted_actor,
    accepted_action_id,
    source_graph,
    source_by_transition,
):
    """Emit one accepted root while retaining exact active-writer fit."""

    root_boundary = accepted_boundary[root_id]
    root_actor = accepted_actor[root_id]
    root_valid = (
        accepted_valid[root_id]
        & (root_actor >= 0)
        & (accepted_action_id[root_id] >= 0)
        & (accepted_action_id[root_id] < request.noop_action_id)
    )

    def emit_valid(current):
        root_request = request.replace(target_boundary=root_boundary)
        action_boundary = _action_local_boundary(boundary, root_boundary)
        source_view = source_graph_view(source_graph, root_boundary)
        clue = _prepare_root_clue_context(
            action_boundary,
            root_request,
            root_actor,
            accepted_action_id[root_id],
            source_view.chronology.already_gotten_before[root_boundary],
            source_view.chronology.effective_identity_mask_before[root_boundary],
        )
        plan, clue_fit = _append_action_local_clue(
            action_boundary,
            root_request,
            current.plan,
            clue,
            source_view.target,
            source_by_transition,
        )
        plan, play_fit = append_play_discard_action_plan(
            plan,
            action_boundary,
            root_request,
            source_view.relationships,
            compilation.actor_candidate_identity_masks[root_id],
            is_early_game(
                boundary,
                root_boundary,
                compilation.actor_candidate_identity_masks,
            ),
            action_id=accepted_action_id[root_id],
        )
        shared_fit = source_view.relationships.within_capacity & play_fit
        return _HistoryCarry(
            plan,
            current.raw_fit & shared_fit & clue_fit,
            current.complete_fit & shared_fit & (~clue.valid | clue_fit),
        )

    return lax.cond(root_valid, emit_valid, lambda value: value, carry), None


def interpret_accepted_actions_with_fit(boundary, compilation, request):
    """Compile accepted roots and retain normalized no-truncation evidence."""

    projection = boundary.replay
    represented_count = compilation.actor_candidate_identity_masks.shape[0]
    accepted_capacity = max(represented_count - 1, 1)
    accepted_boundary = jnp.arange(accepted_capacity, dtype=jnp.int16)
    accepted_valid = accepted_boundary < request.target_boundary
    accepted_actor = projection.current_player[accepted_boundary]
    accepted_action_id = projection.transition_action_id[accepted_boundary]
    plan, source_by_transition, sources_fit = install_clue_sources(
        compilation.plan,
        projection,
        request.target_boundary,
        transition_capacity=accepted_capacity,
    )
    source_graph = compile_source_graph(
        boundary,
        request.target_boundary,
        jnp.zeros_like(plan.sources.valid),
        source_by_transition,
        transition_capacity=accepted_capacity,
    )
    emit = lambda carry, root: _emit_root(
        carry,
        root,
        boundary=boundary,
        compilation=compilation,
        request=request,
        accepted_boundary=accepted_boundary,
        accepted_valid=accepted_valid,
        accepted_actor=accepted_actor,
        accepted_action_id=accepted_action_id,
        source_graph=source_graph,
        source_by_transition=source_by_transition,
    )
    initial = _HistoryCarry(plan, sources_fit, sources_fit)
    result, _ = lax.scan(
        emit, initial, jnp.arange(accepted_capacity, dtype=jnp.int32)
    )
    history = PreparedHistory(
        plan=result.plan,
        historical_roots=HistoricalActionRoots(
            observer=request.perspective_player,
            valid=accepted_valid,
            pre_action_boundary=accepted_boundary,
            historical_actor=accepted_actor,
            action_id=accepted_action_id,
        ),
        source_graph=source_graph,
        source_by_transition=source_by_transition,
        disabled_sources=jnp.zeros_like(result.plan.sources.valid),
        within_capacity=result.raw_fit,
    )
    return AcceptedHistoryResult(history, result.complete_fit)
