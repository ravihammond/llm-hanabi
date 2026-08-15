"""Resolve one monotone Mistaken Action fixed point over canonical history.

The chronological Source graph and accepted action-local plans are immutable
for the duration of a solve. Only the set of disabled convention Source rows
grows between passes. Literal and Grounded facts are outside that set.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from flax import struct
from jax import lax

from ..replay.limits import MAX_TRANSITIONS
from ..replay.projection import HSMEvaluationRequest
from ..rules.clues.licenses import clue_action_license_capacity
from ..rules.meaning import NUM_CLASSIFIERS
from ..solver.capacities import RuntimeShape
from ..solver.results import KnowledgeWorkCounts
from ..solver.selected import solve_selected_action_plan
from ..solver.vocabulary import KnowledgeFrameKind, LicenseKind
from ..solver.work import (
    add_knowledge_work_counts,
    empty_knowledge_work_counts,
    scheduler_knowledge_work_counts,
)
from .source_types import SourceNodeKind

if TYPE_CHECKING:
    from .interpretation import PreparedHistory


@struct.dataclass
class MistakenActions:
    """Historical actions proven violating in every compatible world.

    Attributes:
        count: Number of universally proven mistaken transitions.
        valid: Dense Canonical Transition validity mask.
        transition_index: Canonical Transition identity for every valid row.
        historical_actor: Acting player at each mistaken transition.
        action_id: Accepted Canonical Action ID at the pre-action boundary.
        rule_violation_mask: Universally true rule-level violation proof rows.
    """

    count: jnp.ndarray
    valid: jnp.ndarray
    transition_index: jnp.ndarray
    historical_actor: jnp.ndarray
    action_id: jnp.ndarray
    rule_violation_mask: jnp.ndarray


@struct.dataclass
class MistakenActionResolution:
    """Completed historical trust state shared by every current candidate.

    Attributes:
        mistaken_actions: Final universal historical violation proofs.
        disabled_sources: Canonical Source-row set disabled by those proofs.
    """

    mistaken_actions: MistakenActions
    disabled_sources: jnp.ndarray


def empty_mistaken_actions() -> MistakenActions:
    """Return the canonical empty Mistaken Action projection."""

    return MistakenActions(
        count=jnp.asarray(0, dtype=jnp.int16),
        valid=jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_),
        transition_index=jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int16),
        historical_actor=jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int8),
        action_id=jnp.full((MAX_TRANSITIONS,), -1, dtype=jnp.int8),
        rule_violation_mask=jnp.zeros(
            (MAX_TRANSITIONS, NUM_CLASSIFIERS), dtype=jnp.bool_
        ),
    )


def _mistaken_actions_from_proofs(
    request: HSMEvaluationRequest,
    history: PreparedHistory,
    satisfiable: jnp.ndarray,
    universal_final_violation: jnp.ndarray,
    universal_rule_violation: jnp.ndarray,
    within_capacity: jnp.ndarray,
    initial: MistakenActions,
) -> MistakenActions:
    """Accumulate one pass's root proofs for final publication.

    The accumulated projection never feeds a later solve; the disabled-Source
    set remains the sole behavior-changing fixed-point state.
    """

    roots = history.historical_roots
    proven_root = (
        roots.valid
        & (roots.pre_action_boundary < request.target_boundary)
        & (roots.action_id >= 0)
        & within_capacity
        & satisfiable
        & universal_final_violation
    )
    transition = roots.pre_action_boundary.astype(jnp.int32)
    transition_in_range = (transition >= 0) & (transition < MAX_TRANSITIONS)
    safe_transition = jnp.clip(transition, 0, MAX_TRANSITIONS - 1)
    proven_root &= transition_in_range
    proven = (
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)
        .at[safe_transition]
        .max(proven_root)
    )
    proven_actor = (
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.int16)
        .at[safe_transition]
        .max(
            jnp.where(
                proven_root,
                roots.historical_actor.astype(jnp.int16) + 1,
                jnp.int16(0),
            )
        )
        - 1
    ).astype(jnp.int8)
    proven_action_id = (
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.int16)
        .at[safe_transition]
        .max(
            jnp.where(
                proven_root,
                roots.action_id.astype(jnp.int16) + 1,
                jnp.int16(0),
            )
        )
        - 1
    ).astype(jnp.int8)
    proven_rule_violation = (
        jnp.zeros((MAX_TRANSITIONS, NUM_CLASSIFIERS), dtype=jnp.bool_)
        .at[safe_transition]
        .max(proven_root[:, None] & universal_rule_violation)
    )
    valid = initial.valid | proven
    transition_axis = jnp.arange(MAX_TRANSITIONS, dtype=jnp.int16)
    return MistakenActions(
        count=jnp.sum(valid, dtype=jnp.int16),
        valid=valid,
        transition_index=jnp.where(valid, transition_axis, jnp.int16(-1)),
        historical_actor=jnp.where(proven, proven_actor, initial.historical_actor),
        action_id=jnp.where(proven, proven_action_id, initial.action_id),
        rule_violation_mask=jnp.where(
            proven[:, None],
            proven_rule_violation,
            initial.rule_violation_mask,
        ),
    )


def _dependent_source_nodes(
    history: PreparedHistory,
    mistaken_actions: MistakenActions,
) -> jnp.ndarray:
    """Return directly retracted and graph-dependent Source nodes."""

    graph = history.source_graph
    transition = graph.node_source_transition.astype(jnp.int32)
    transition_in_range = (transition >= 0) & (transition < MAX_TRANSITIONS)
    safe_transition = jnp.clip(transition, 0, MAX_TRANSITIONS - 1)
    directly_retracted = (
        graph.node_valid
        & transition_in_range
        & mistaken_actions.valid[safe_transition]
        & (
            (graph.node_kind == int(SourceNodeKind.CONVENTION_APPLICATION))
            | (graph.node_kind == int(SourceNodeKind.DERIVED_BELIEF))
        )
    )
    node_capacity = graph.node_valid.size
    safe_parent = jnp.clip(graph.edge_from, 0, node_capacity - 1)
    safe_child = jnp.clip(graph.edge_to, 0, node_capacity - 1)

    def propagate(_: int, disabled: jnp.ndarray) -> jnp.ndarray:
        """Advance one deterministic layer through the acyclic Source graph."""

        dependent = (
            jnp.zeros((node_capacity,), dtype=jnp.bool_)
            .at[safe_child]
            .max(graph.edge_valid & disabled[safe_parent])
        )
        return disabled | dependent

    return lax.fori_loop(
        0,
        len(SourceNodeKind),
        propagate,
        directly_retracted,
    )


def _disable_proven_sources(
    history: PreparedHistory,
    mistaken_actions: MistakenActions,
    disabled_sources: jnp.ndarray,
) -> jnp.ndarray:
    """Grow only canonical nonliteral Source rows authorized by the graph."""

    graph = history.source_graph
    dependent_nodes = _dependent_source_nodes(history, mistaken_actions)
    transition = graph.node_source_transition.astype(jnp.int32)
    transition_in_range = (transition >= 0) & (transition < MAX_TRANSITIONS)
    safe_transition = jnp.clip(transition, 0, MAX_TRANSITIONS - 1)
    affected_transition = (
        jnp.zeros((MAX_TRANSITIONS,), dtype=jnp.bool_)
        .at[safe_transition]
        .max(dependent_nodes & transition_in_range)
    )
    source_id = history.source_by_transition.astype(jnp.int32)
    source_capacity = disabled_sources.size
    source_in_range = (source_id >= 0) & (source_id < source_capacity)
    safe_source = jnp.clip(source_id, 0, source_capacity - 1)
    newly_disabled = (
        jnp.zeros((source_capacity,), dtype=jnp.bool_)
        .at[safe_source]
        .max(affected_transition & source_in_range)
    )
    sources = history.program.sources
    authorized = sources.valid & ~sources.literal
    return disabled_sources | (newly_disabled & authorized)


def _evaluate_historical_roots(
    request: HSMEvaluationRequest,
    history: PreparedHistory,
    disabled_sources: jnp.ndarray,
    shape: RuntimeShape,
) -> tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    KnowledgeWorkCounts,
    jnp.ndarray,
]:
    """Evaluate canonical historical roots through the sole exact solver."""

    roots = history.historical_roots
    program = history.program
    root_count = roots.valid.size
    frames = program.knowledge_frames
    satisfiable = jnp.zeros((root_count,), dtype=jnp.bool_)
    universal_final = jnp.zeros((root_count,), dtype=jnp.bool_)
    universal_rule = jnp.zeros((root_count, NUM_CLASSIFIERS), dtype=jnp.bool_)
    historical_root_valid = (
        roots.valid
        & (roots.pre_action_boundary < request.target_boundary)
        & (roots.action_id >= 0)
    )
    license_capacity = clue_action_license_capacity(
        shape.topology.num_players,
        shape.topology.hand_size,
    )

    def evaluate_root(root_id: int, state):
        """Collect one action-local root without a historical solver route."""

        root_satisfiable, root_final, root_rule, work, all_fit = state
        boundary = roots.pre_action_boundary[root_id]
        frame_matches = (
            frames.valid
            & (frames.kind == int(KnowledgeFrameKind.ONTIC))
            & (frames.boundary == boundary)
            & (frames.observer_player == roots.observer)
        )
        frame_exists = jnp.any(frame_matches)
        frame_id = jnp.argmax(frame_matches).astype(jnp.int32)
        valid = historical_root_valid[root_id] & frame_exists

        def evaluate_valid(current):
            """Fold one authoritative action-local exact result."""

            current_satisfiable, current_final, current_rule, current_work, fit = (
                current
            )
            exact, root_fit = solve_selected_action_plan(
                program,
                frame_id=frame_id,
                root_boundary=boundary,
                selected_action_id=roots.action_id[root_id],
                disabled_sources=disabled_sources,
                license_row_capacity=license_capacity,
                physical_predicate_width=shape.topology.hand_size,
                merge_cache_capacity=shape.caches.merges,
                knowledge_cache_capacity=shape.caches.knowledge_queries,
                knowledge_queries_enabled=False,
            )
            root_work = scheduler_knowledge_work_counts(exact.scheduler).replace(
                historical_roots_evaluated=jnp.asarray(1, dtype=jnp.int32),
                retained_interpretations=exact.retained_interpretation_count,
            )
            return (
                current_satisfiable.at[root_id].set(exact.satisfiable),
                current_final.at[root_id].set(
                    exact.satisfiable & exact.universal_final_violation
                ),
                current_rule.at[root_id].set(
                    exact.satisfiable & exact.universal_rule_violation_mask
                ),
                add_knowledge_work_counts(current_work, root_work),
                fit & root_fit,
            )

        return lax.cond(valid, evaluate_valid, lambda current: current, state)

    return lax.fori_loop(
        0,
        root_count,
        evaluate_root,
        (
            satisfiable,
            universal_final,
            universal_rule,
            empty_knowledge_work_counts(),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )


def resolve_mistaken_actions(
    request: HSMEvaluationRequest,
    history: PreparedHistory,
    shape: RuntimeShape,
) -> tuple[MistakenActionResolution, KnowledgeWorkCounts, jnp.ndarray]:
    """Return the least deterministic Mistaken Action fixed point.

    Canonical roots, the chronological Source graph, and action-local plans are
    immutable. Each pass uses the authoritative exact selected-action solver,
    admits all newly proven Source retractions simultaneously, and terminates
    when the disabled-Source set stops growing or its topology proof bound is
    reached.

    Args:
        request: Evaluated Replay Boundary and observer coordinate.
        history: Once-prepared canonical roots, Source graph, and action plans.
        shape: Private proof-derived topology and exact-solver bounds.

    Returns:
        Completed fixed-point state, exact work, and capacity status.
    """

    program = history.program
    licenses = program.action_licenses
    historical_violation_possible = jnp.any(
        licenses.valid
        & licenses.positive
        & (licenses.kind == int(LicenseKind.VIOLATION))
        & (licenses.root_boundary >= 0)
        & (licenses.root_boundary < request.target_boundary)
    )
    active_iteration_bound = jnp.minimum(
        request.target_boundary.astype(jnp.int32),
        jnp.asarray(shape.history.target_bound, dtype=jnp.int32),
    )
    empty_actions = empty_mistaken_actions()
    empty_sources = jnp.zeros_like(program.sources.valid)

    def continue_resolving(state) -> jnp.ndarray:
        """Continue while a bounded pass can grow disabled Sources."""

        iteration, _actions, _disabled, changed, _work, within_capacity = state
        return (iteration < active_iteration_bound) & changed & within_capacity

    def solve_pass(state):
        """Evaluate every root and admit one simultaneous Source-set growth."""

        iteration, _actions, disabled, _changed, work, within_capacity = state
        (
            satisfiable,
            universal_final_violation,
            universal_rule_violation,
            pass_work,
            pass_within_capacity,
        ) = _evaluate_historical_roots(request, history, disabled, shape)
        actions = _mistaken_actions_from_proofs(
            request,
            history,
            satisfiable,
            universal_final_violation,
            universal_rule_violation,
            pass_within_capacity,
            _actions,
        )
        updated_disabled = _disable_proven_sources(history, actions, disabled)
        pass_work = pass_work.replace(
            mistaken_action_fixed_point_passes=jnp.asarray(1, dtype=jnp.int32),
        )
        return (
            iteration + 1,
            actions,
            updated_disabled,
            jnp.any(updated_disabled != disabled),
            add_knowledge_work_counts(work, pass_work),
            within_capacity & pass_within_capacity,
        )

    _, actions, disabled_sources, _, work, within_capacity = lax.while_loop(
        continue_resolving,
        solve_pass,
        (
            jnp.asarray(0, dtype=jnp.int32),
            empty_actions,
            empty_sources,
            (active_iteration_bound > 0) & historical_violation_possible,
            empty_knowledge_work_counts(),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return (
        MistakenActionResolution(
            mistaken_actions=actions,
            disabled_sources=disabled_sources,
        ),
        work,
        within_capacity,
    )
