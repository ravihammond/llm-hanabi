"""Select relevant Decisions and execute bounded exact decision search.

Dependency closure removes choices that cannot affect requested outputs, then
a fixed-shape depth-first search retains every relevant feasible leaf. Stack,
domain, diagnostic, and aggregate state remain correlated under JAX tracing.
"""

from __future__ import annotations

from typing import Any, Callable

import jax.numpy as jnp
from flax import struct
from jax import lax

from .plan import ActionLocalPlan
from .decision_order import canonical_decision_keys

from .state import SolverState, restore_solver_state, narrow_decision
from .work import (
    SchedulerDiagnostics,
    empty_scheduler_diagnostics,
    saturating_add_with_overflow,
)


@struct.dataclass
class DepthFirstSearchState:
    """Fixed-shape continuation state for one sequential exact DFS."""

    active: jnp.ndarray
    depth: jnp.ndarray
    decision_domains: jnp.ndarray
    guard_status: jnp.ndarray
    consistent: jnp.ndarray
    cursor: jnp.ndarray
    trail_domain: jnp.ndarray


@struct.dataclass
class _ProfiledSearchMeasurements:
    """Profiler-only measurements retained beside the exact DFS state."""

    choice_attempt_count: jnp.ndarray
    immediately_inconsistent_choice_count: jnp.ndarray
    completed_residual_count: jnp.ndarray
    decision_choice_attempt_count: jnp.ndarray
    decision_feasible_child_count: jnp.ndarray
    decision_contradictory_child_count: jnp.ndarray
    decision_completed_residual_count: jnp.ndarray
    counter_overflow: jnp.ndarray
    decision_counter_overflow: jnp.ndarray


def _future_relevant_decisions(
    plan: ActionLocalPlan,
) -> jnp.ndarray:
    """Prove syntactic relevance to feasibility, provenance, cost, or output."""

    relevant = jnp.zeros_like(plan.decisions.valid)

    def include(current, table, field: str):
        """Mark every valid Decision referenced by one executable table field."""

        decision_ids = getattr(table, field)
        safe_ids = jnp.maximum(decision_ids, 0)
        return current.at[safe_ids].max(table.valid & (decision_ids >= 0), mode="drop")

    references = (
        (plan.guards, "decision_id"),
        (plan.knowledge_queries, "result_decision_id"),
        (plan.focused_interpretations, "meaning_decision_id"),
        (plan.play_connections, "identity_decision_id"),
        (plan.play_connections, "progress_decision_id"),
        (plan.play_prerequisites, "identity_decision_id"),
        (plan.play_prerequisites, "witness_decision_id"),
        (plan.witnesses, "owner_decision_id"),
        (plan.witnesses, "identity_decision_id"),
        (plan.obligations, "owner_decision_id"),
        (plan.obligations, "progress_decision_id"),
        (plan.progress, "progress_decision_id"),
        (plan.action_licenses, "decision_id"),
        (plan.provenance, "inherited_decision_id"),
        (plan.output_contributions, "identity_decision_id"),
    )
    for table, field in references:
        relevant = include(relevant, table, field)
    return relevant


def _scoped_relevant_decisions(
    plan: ActionLocalPlan,
    *,
    active_frames: jnp.ndarray,
    active_licenses: jnp.ndarray,
) -> jnp.ndarray:
    """Return dependencies owned by selected frames and Action Licenses."""

    if active_frames.shape != plan.knowledge_frames.valid.shape:
        raise ValueError("active Knowledge Frames must match the plan")
    if active_licenses.shape != plan.action_licenses.valid.shape:
        raise ValueError("active Action Licenses must match the plan")

    decisions = jnp.zeros_like(plan.decisions.valid)
    guards = jnp.zeros_like(plan.guards.valid)
    sources = jnp.zeros_like(plan.sources.valid)
    evidence = jnp.zeros_like(plan.evidence_availability.valid)
    provenance = jnp.zeros_like(plan.provenance.valid)

    def include(current, references, active):
        """Scatter active non-sentinel references into a dependency mask."""

        references = references.reshape((-1,))
        active = active.reshape((-1,))
        safe = jnp.maximum(references, 0)
        return current.at[safe].max(active & (references >= 0), mode="drop")

    decisions = include(
        decisions,
        plan.action_licenses.decision_id,
        active_licenses,
    )
    guards = include(guards, plan.action_licenses.guard_id, active_licenses)
    sources = include(sources, plan.action_licenses.source_id, active_licenses)
    required_source_slots = (
        jnp.arange(
            plan.action_licenses.required_source_ids.shape[1],
            dtype=jnp.int32,
        )[None, :]
        < plan.action_licenses.required_source_count[:, None]
    )
    sources = include(
        sources,
        plan.action_licenses.required_source_ids,
        active_licenses[:, None] & required_source_slots,
    )

    def rows_in_active_frames(table) -> jnp.ndarray:
        """Return valid rows owned by one of the selected Knowledge Frames."""

        frame_ids = table.frame_id.astype(jnp.int32)
        frame_in_range = (frame_ids >= 0) & (frame_ids < active_frames.size)
        safe_frame_ids = jnp.clip(frame_ids, 0, active_frames.size - 1)
        return table.valid & frame_in_range & active_frames[safe_frame_ids]

    frame_tables = (
        plan.identity_restrictions,
        plan.cardinalities,
    )
    for table in frame_tables:
        active = rows_in_active_frames(table)
        if hasattr(table, "guard_id"):
            guards = include(guards, table.guard_id, active)
        if hasattr(table, "source_id"):
            sources = include(sources, table.source_id, active)
    relation_tables = (
        plan.play_connections,
        plan.play_prerequisites,
        plan.witnesses,
    )
    for table in relation_tables:
        if hasattr(table, "guard_id"):
            guards = include(guards, table.guard_id, table.valid)
        if hasattr(table, "source_id"):
            sources = include(sources, table.source_id, table.valid)
    # Query results may feed active provenance across frame boundaries. Keep
    # their dependencies global until that transitive relation is frame-tagged.
    guards = include(
        guards,
        plan.knowledge_queries.guard_id,
        plan.knowledge_queries.valid,
    )
    sources = include(
        sources,
        plan.knowledge_queries.source_id,
        plan.knowledge_queries.valid,
    )
    active_restrictions = rows_in_active_frames(plan.identity_restrictions)
    evidence = include(
        evidence,
        plan.identity_restrictions.evidence_id,
        active_restrictions,
    )
    provenance = include(
        provenance,
        plan.witnesses.provenance_id,
        plan.witnesses.valid,
    )

    decision_fields = (
        (
            plan.knowledge_queries,
            "result_decision_id",
            plan.knowledge_queries.valid,
        ),
        (
            plan.play_connections,
            "identity_decision_id",
            plan.play_connections.valid,
        ),
        (
            plan.play_connections,
            "progress_decision_id",
            plan.play_connections.valid,
        ),
        (
            plan.play_prerequisites,
            "identity_decision_id",
            plan.play_prerequisites.valid,
        ),
        (
            plan.play_prerequisites,
            "witness_decision_id",
            plan.play_prerequisites.valid,
        ),
        (plan.witnesses, "owner_decision_id", plan.witnesses.valid),
        (plan.witnesses, "identity_decision_id", plan.witnesses.valid),
    )
    for table, field, active in decision_fields:
        decisions = include(decisions, getattr(table, field), active)

    def close_dependencies(_, dependency_state):
        """Expand Source, evidence, provenance, and Guard dependencies once."""

        current_guards, current_sources, current_evidence, current_provenance = (
            dependency_state
        )
        current_provenance = include(
            current_provenance,
            plan.sources.provenance_id,
            current_sources & plan.sources.valid,
        )
        current_provenance = include(
            current_provenance,
            plan.evidence_availability.provenance_id,
            current_evidence & plan.evidence_availability.valid,
        )
        parent_active = (
            current_provenance[:, None]
            & plan.provenance.valid[:, None]
            & (
                jnp.arange(plan.provenance.parent_ids.shape[1])[None, :]
                < plan.provenance.parent_count[:, None]
            )
        )
        current_provenance = include(
            current_provenance,
            plan.provenance.parent_ids,
            parent_active,
        )
        current_evidence = include(
            current_evidence,
            plan.provenance.evidence_id,
            current_provenance & plan.provenance.valid,
        )
        current_guards = include(
            current_guards,
            plan.evidence_availability.guard_id,
            current_evidence & plan.evidence_availability.valid,
        )
        current_guards = include(
            current_guards,
            plan.provenance.guard_id,
            current_provenance & plan.provenance.valid,
        )
        current_sources = include(
            current_sources,
            plan.guards.source_id,
            current_guards & plan.guards.valid,
        )
        current_sources = include(
            current_sources,
            plan.evidence_availability.source_id,
            current_evidence & plan.evidence_availability.valid,
        )
        current_sources = include(
            current_sources,
            plan.provenance.source_id,
            current_provenance & plan.provenance.valid,
        )
        return (
            current_guards,
            current_sources,
            current_evidence,
            current_provenance,
        )

    safety_bound = (
        plan.guards.count
        + plan.sources.count
        + plan.evidence_availability.count
        + plan.provenance.count
        + jnp.int32(1)
    )

    def closure_condition(loop_state):
        """Continue dependency closure while a bounded pass changes a mask."""

        _, _, _, _, changed, iteration = loop_state
        return changed & (iteration < safety_bound)

    def closure_body(loop_state):
        """Advance transitive dependency closure by one monotone pass."""

        (
            current_guards,
            current_sources,
            current_evidence,
            current_provenance,
            _,
            iteration,
        ) = loop_state
        next_masks = close_dependencies(
            iteration,
            (
                current_guards,
                current_sources,
                current_evidence,
                current_provenance,
            ),
        )
        changed = (
            jnp.any(next_masks[0] != current_guards)
            | jnp.any(next_masks[1] != current_sources)
            | jnp.any(next_masks[2] != current_evidence)
            | jnp.any(next_masks[3] != current_provenance)
        )
        return (*next_masks, changed, iteration + jnp.int32(1))

    guards, sources, evidence, provenance, _, _ = lax.while_loop(
        closure_condition,
        closure_body,
        (
            guards,
            sources,
            evidence,
            provenance,
            jnp.asarray(True),
            jnp.asarray(0, dtype=jnp.int32),
        ),
    )
    decisions = include(
        decisions,
        plan.guards.decision_id,
        guards & plan.guards.valid,
    )
    decisions = include(
        decisions,
        plan.provenance.inherited_decision_id,
        provenance & plan.provenance.valid,
    )
    return decisions & plan.decisions.valid


def relevant_decisions_for_action(
    plan: ActionLocalPlan,
    selected_action_id: jnp.ndarray,
    frame_id: jnp.ndarray,
) -> jnp.ndarray:
    """Return the selected action's dependencies in one exact frame."""

    frame_capacity = plan.knowledge_frames.valid.size
    frame_in_range = (frame_id >= 0) & (frame_id < frame_capacity)
    safe_frame_id = jnp.clip(frame_id, 0, frame_capacity - 1)
    active_frames = (
        jnp.zeros_like(plan.knowledge_frames.valid)
        .at[safe_frame_id]
        .set(frame_in_range)
    )
    active_licenses = plan.action_licenses.valid & (
        plan.action_licenses.action_id == selected_action_id
    )
    return _scoped_relevant_decisions(
        plan,
        active_frames=active_frames,
        active_licenses=active_licenses,
    )


def profile_decision_coordinates(
    plan: ActionLocalPlan,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return bounded card, Source, root, and rule coordinates per Decision."""

    capacity = plan.decisions.valid.shape[0]
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    _, rule, card, _, _ = canonical_decision_keys(plan)
    source = jnp.where(
        plan.decisions.valid & (plan.decisions.source_id >= 0),
        plan.decisions.source_id.astype(jnp.int32),
        sentinel,
    )
    root = jnp.full((capacity,), sentinel, dtype=jnp.int32)

    def scatter_min(current, decision_ids, values, valid):
        """Retain the smallest profiler coordinate for each Decision."""

        safe_ids = jnp.maximum(decision_ids, 0)
        contributions = jnp.where(valid & (decision_ids >= 0), values, sentinel)
        return current.at[safe_ids].min(contributions, mode="drop")

    guards = plan.guards
    source = scatter_min(
        source,
        guards.decision_id,
        guards.source_id.astype(jnp.int32),
        guards.valid & (guards.source_id >= 0),
    )
    licenses = plan.action_licenses
    source = scatter_min(
        source,
        licenses.decision_id,
        licenses.source_id.astype(jnp.int32),
        licenses.valid & (licenses.source_id >= 0),
    )
    root = scatter_min(
        root,
        licenses.decision_id,
        licenses.root_boundary.astype(jnp.int32),
        licenses.valid & (licenses.root_boundary >= 0),
    )
    safe_guard_ids = jnp.maximum(licenses.guard_id, 0)
    guarded_decision_ids = guards.decision_id[safe_guard_ids]
    guarded_license = (
        licenses.valid & (licenses.guard_id >= 0) & guards.valid[safe_guard_ids]
    )
    source = scatter_min(
        source,
        guarded_decision_ids,
        licenses.source_id.astype(jnp.int32),
        guarded_license & (licenses.source_id >= 0),
    )
    root = scatter_min(
        root,
        guarded_decision_ids,
        licenses.root_boundary.astype(jnp.int32),
        guarded_license & (licenses.root_boundary >= 0),
    )
    rule = scatter_min(
        rule,
        guarded_decision_ids,
        licenses.classifier_id.astype(jnp.int32),
        guarded_license & (licenses.classifier_id >= 0),
    )
    physical_axis = jnp.arange(
        licenses.physical_card_ids.shape[1],
        dtype=jnp.int32,
    )
    physical_valid = (
        physical_axis[None, :] < licenses.physical_predicate_count[:, None]
    ) & (licenses.physical_card_ids >= 0)
    license_card = jnp.min(
        jnp.where(
            physical_valid,
            licenses.physical_card_ids.astype(jnp.int32),
            sentinel,
        ),
        axis=1,
    )
    card = scatter_min(
        card,
        licenses.decision_id,
        license_card,
        licenses.valid & jnp.any(physical_valid, axis=1),
    )
    card = scatter_min(
        card,
        guarded_decision_ids,
        license_card,
        guarded_license & jnp.any(physical_valid, axis=1),
    )

    def normalize(values: jnp.ndarray) -> jnp.ndarray:
        """Convert absent coordinate sentinels to the public negative sentinel."""

        return jnp.where(values == sentinel, -1, values).astype(jnp.int16)

    return normalize(card), normalize(source), normalize(root), normalize(rule)


def _advance_sequential_search(
    carry: tuple[DepthFirstSearchState, Any],
    *,
    plan: ActionLocalPlan,
    decision_ids: jnp.ndarray,
    reverse_values: bool,
    search_decision_count: jnp.ndarray,
    decision_capacity: int,
    retain_leaf,
    record_choice,
) -> tuple[DepthFirstSearchState, Any]:
    """Advance one bounded depth-first Decision search to its next leaf."""

    search, current_aggregate = carry

    def advance_active(
        value: tuple[DepthFirstSearchState, Any],
    ) -> tuple[DepthFirstSearchState, Any]:
        """Advance the active depth-first cursor by one bounded search event.

        One event either chooses the next eligible value, retains a completed
        leaf, descends to a consistent child, or restores the parent after a
        domain is exhausted. The compile-time collector records the event or
        discards it; selected execution therefore carries no profiler state.
        """

        current_search, active_aggregate = value
        depth = current_search.depth
        state = SolverState(
            decision_domains=current_search.decision_domains,
            guard_status=current_search.guard_status,
            consistent=current_search.consistent,
        )
        decision_id = decision_ids[depth]
        cursor_by_depth = current_search.cursor
        trail_by_depth = current_search.trail_domain
        domain = jnp.where(
            cursor_by_depth[depth] == 0,
            state.decision_domains[decision_id],
            trail_by_depth[depth],
        )
        values = jnp.arange(32, dtype=jnp.int32)
        value_order = jnp.where(reverse_values, 31 - values, values)
        bits = jnp.left_shift(jnp.uint32(1), value_order.astype(jnp.uint32))
        eligible = (values >= cursor_by_depth[depth].astype(jnp.int32)) & (
            domain & bits != 0
        )
        has_value = jnp.any(eligible)
        cursor = jnp.argmax(eligible).astype(jnp.int8)
        bit = bits[cursor.astype(jnp.int32)]

        def choose(
            chosen: tuple[DepthFirstSearchState, Any],
        ) -> tuple[DepthFirstSearchState, Any]:
            """Advance one exact depth-first branch for the selected value.

            Args:
                chosen: Current bounded search stack and leaf aggregate.

            Returns:
                Search and aggregate after exactly one choice attempt. The
                operation either retains a consistent leaf, descends one
                decision depth, or records an inconsistent child.

            Notes:
                The finite 32-bit value domain and bounded decision depth make
                termination explicit: exhausted domains restore their parent,
                and the root marks the search finished.
            """

            chosen_search, chosen_aggregate = chosen
            next_cursor = cursor_by_depth.at[depth].set(cursor + 1)
            next_trail = trail_by_depth.at[depth].set(domain)
            chosen_search = chosen_search.replace(
                cursor=next_cursor, trail_domain=next_trail
            )
            child = narrow_decision(state, plan, decision_id, bit)
            leaf = depth + 1 == search_decision_count
            chosen_aggregate = record_choice(
                chosen_aggregate,
                decision_id,
                child.consistent,
                leaf,
            )

            def retain(
                retained: tuple[DepthFirstSearchState, Any],
            ) -> tuple[DepthFirstSearchState, Any]:
                """Fold one consistent leaf into the caller-owned aggregate."""

                retained_search, retained_aggregate = retained
                return (retained_search, retain_leaf(child, retained_aggregate))

            def descend(
                pending: tuple[DepthFirstSearchState, Any],
            ) -> tuple[DepthFirstSearchState, Any]:
                """Push the consistent child state onto the next search depth."""

                pending_search, pending_aggregate = pending
                child_depth = depth + 1
                child_cursor = next_cursor.at[child_depth].set(0)
                return (
                    pending_search.replace(
                        depth=child_depth,
                        decision_domains=child.decision_domains,
                        guard_status=child.guard_status,
                        consistent=child.consistent,
                        cursor=child_cursor,
                    ),
                    pending_aggregate,
                )

            return lax.cond(
                leaf,
                retain,
                lambda pending: lax.cond(
                    child.consistent, descend, lambda unchanged: unchanged, pending
                ),
                (chosen_search, chosen_aggregate),
            )

        def backtrack(
            exhausted: tuple[DepthFirstSearchState, Any],
        ) -> tuple[DepthFirstSearchState, Any]:
            """Retire an exhausted root or restore the exact parent state."""

            exhausted_search, exhausted_aggregate = exhausted
            retire = depth == 0

            def finish(retired: DepthFirstSearchState) -> DepthFirstSearchState:
                """Mark an exhausted root inactive and clear its private stack."""

                return retired.replace(
                    active=jnp.asarray(False, dtype=jnp.bool_),
                    depth=jnp.asarray(0, dtype=jnp.int32),
                    decision_domains=jnp.zeros_like(retired.decision_domains),
                    guard_status=jnp.zeros_like(retired.guard_status),
                    consistent=jnp.asarray(False, dtype=jnp.bool_),
                    cursor=jnp.zeros((decision_capacity,), dtype=jnp.int8),
                    trail_domain=jnp.zeros((decision_capacity,), dtype=jnp.uint32),
                )

            def restore_parent(
                restored: DepthFirstSearchState,
            ) -> DepthFirstSearchState:
                """Reconstruct the parent domains and resume its next choice."""

                parent_depth = depth - 1
                parent_decision = decision_ids[parent_depth]
                parent_domain = trail_by_depth[parent_depth]
                parent_domains = state.decision_domains.at[parent_decision].set(
                    parent_domain
                )
                parent = restore_solver_state(plan, parent_domains)
                next_cursor = cursor_by_depth.at[depth].set(0)
                return restored.replace(
                    depth=parent_depth,
                    decision_domains=parent.decision_domains,
                    guard_status=parent.guard_status,
                    consistent=parent.consistent,
                    cursor=next_cursor,
                )

            return (
                lax.cond(retire, finish, restore_parent, exhausted_search),
                exhausted_aggregate,
            )

        next_search, next_aggregate = lax.cond(
            has_value, choose, backtrack, (current_search, active_aggregate)
        )
        return (next_search, next_aggregate)

    return lax.cond(
        search.active,
        advance_active,
        lambda value: value,
        (search, current_aggregate),
    )


def _initial_search(
    plan: ActionLocalPlan,
    root: SolverState,
) -> DepthFirstSearchState:
    """Return the diagnostics-free continuation for one exact DFS."""

    decision_capacity = plan.decisions.valid.shape[0]
    return DepthFirstSearchState(
        active=jnp.asarray(True, dtype=jnp.bool_),
        depth=jnp.asarray(0, dtype=jnp.int32),
        decision_domains=root.decision_domains,
        guard_status=root.guard_status,
        consistent=root.consistent,
        cursor=jnp.zeros((decision_capacity,), dtype=jnp.int8),
        trail_domain=jnp.zeros((decision_capacity,), dtype=jnp.uint32),
    )


def run_selected_decision_search(
    plan: ActionLocalPlan,
    *,
    root: SolverState,
    decision_ids: jnp.ndarray,
    search_decision_count: jnp.ndarray,
    aggregate: Any,
    retain_leaf: Callable[[SolverState, Any], Any],
    reverse_values: bool,
) -> Any:
    """Enumerate one exact tree with the compile-time selected collector.

    Only the solver continuation and caller's semantic reducer are carried.
    No profiler counters or per-decision arrays exist in this executable.

    Args:
        plan: Compiled constraint plan whose decision and guard axes own
            the fixed continuation shapes.
        root: Propagated solver state used to initialize every active lane.
        decision_ids: Fixed-width search order over the plan decision axis.
        search_decision_count: Scalar number of valid entries in
            ``decision_ids``.
        aggregate: Initial PyTree reducer state carried across completed leaves.
        retain_leaf: JAX-compatible reducer that combines one consistent leaf
            state with the current aggregate without changing its PyTree shape.
        reverse_values: Whether each finite decision domain is traversed from
            its highest identity bit to its lowest.

    Returns:
        The final selected reducer state.
    """
    decision_capacity = plan.decisions.valid.shape[0]
    initial_search = _initial_search(plan, root)

    def search_condition(state: tuple[DepthFirstSearchState, Any]) -> jnp.ndarray:
        """Continue the bounded search until the root has been exhausted."""

        return state[0].active

    def enumerate_sequential_search(value: Any) -> Any:
        """Enumerate all relevant leaves into the narrow reducer."""

        _, result = lax.while_loop(
            search_condition,
            lambda carry: _advance_sequential_search(
                carry,
                plan=plan,
                decision_ids=decision_ids,
                reverse_values=reverse_values,
                search_decision_count=search_decision_count,
                decision_capacity=decision_capacity,
                retain_leaf=retain_leaf,
                record_choice=lambda current, *_: current,
            ),
            (initial_search, value),
        )
        return result

    return lax.cond(
        search_decision_count == 0,
        lambda value: retain_leaf(root, value),
        enumerate_sequential_search,
        aggregate,
    )


def run_profiled_decision_search(
    plan: ActionLocalPlan,
    *,
    root: SolverState,
    decision_ids: jnp.ndarray,
    search_decision_count: jnp.ndarray,
    aggregate: Any,
    retain_leaf: Callable[[SolverState, Any], Any],
    reverse_values: bool,
) -> tuple[Any, SchedulerDiagnostics]:
    """Enumerate one exact tree with same-traversal profiler diagnostics."""

    decision_capacity = plan.decisions.valid.shape[0]
    decision_axis = jnp.arange(decision_capacity, dtype=jnp.int32)
    search_decision_mask = (
        jnp.zeros((decision_capacity,), dtype=jnp.bool_)
        .at[decision_ids]
        .set(decision_axis < search_decision_count)
    )
    zero = jnp.asarray(0, dtype=jnp.int32)
    measurements = _ProfiledSearchMeasurements(
        choice_attempt_count=zero,
        immediately_inconsistent_choice_count=zero,
        completed_residual_count=zero,
        decision_choice_attempt_count=jnp.zeros((decision_capacity,), jnp.int32),
        decision_feasible_child_count=jnp.zeros((decision_capacity,), jnp.int32),
        decision_contradictory_child_count=jnp.zeros(
            (decision_capacity,), jnp.int32
        ),
        decision_completed_residual_count=jnp.zeros(
            (decision_capacity,), jnp.int32
        ),
        counter_overflow=jnp.asarray(False),
        decision_counter_overflow=jnp.zeros((decision_capacity, 4), jnp.bool_),
    )

    def record_choice(value, decision_id, child_consistent, leaf):
        """Record one choice event emitted by the shared traversal spine."""

        result, current = value
        choice_count, choice_overflow = saturating_add_with_overflow(
            current.choice_attempt_count, jnp.int32(1)
        )
        inconsistent_count, inconsistent_overflow = saturating_add_with_overflow(
            current.immediately_inconsistent_choice_count,
            (~child_consistent).astype(jnp.int32),
        )
        residual_count, residual_overflow = saturating_add_with_overflow(
            current.completed_residual_count, leaf.astype(jnp.int32)
        )
        choice_by_decision, choice_by_decision_overflow = (
            saturating_add_with_overflow(
                current.decision_choice_attempt_count[decision_id], jnp.int32(1)
            )
        )
        feasible_by_decision, feasible_by_decision_overflow = (
            saturating_add_with_overflow(
                current.decision_feasible_child_count[decision_id],
                child_consistent.astype(jnp.int32),
            )
        )
        contradictory_by_decision, contradictory_by_decision_overflow = (
            saturating_add_with_overflow(
                current.decision_contradictory_child_count[decision_id],
                (~child_consistent).astype(jnp.int32),
            )
        )
        completed_by_decision, completed_by_decision_overflow = (
            saturating_add_with_overflow(
                current.decision_completed_residual_count,
                (search_decision_mask & leaf).astype(jnp.int32),
            )
        )
        current = current.replace(
            choice_attempt_count=choice_count,
            immediately_inconsistent_choice_count=inconsistent_count,
            completed_residual_count=residual_count,
            decision_choice_attempt_count=current.decision_choice_attempt_count.at[
                decision_id
            ].set(choice_by_decision),
            decision_feasible_child_count=current.decision_feasible_child_count.at[
                decision_id
            ].set(feasible_by_decision),
            decision_contradictory_child_count=(
                current.decision_contradictory_child_count.at[decision_id].set(
                    contradictory_by_decision
                )
            ),
            decision_completed_residual_count=completed_by_decision,
            counter_overflow=(
                current.counter_overflow
                | choice_overflow
                | inconsistent_overflow
                | residual_overflow
            ),
            decision_counter_overflow=(
                current.decision_counter_overflow.at[decision_id, 0]
                .set(
                    current.decision_counter_overflow[decision_id, 0]
                    | choice_by_decision_overflow
                )
                .at[decision_id, 1]
                .set(
                    current.decision_counter_overflow[decision_id, 1]
                    | feasible_by_decision_overflow
                )
                .at[decision_id, 2]
                .set(
                    current.decision_counter_overflow[decision_id, 2]
                    | contradictory_by_decision_overflow
                )
                .at[:, 3]
                .set(
                    current.decision_counter_overflow[:, 3]
                    | completed_by_decision_overflow
                )
            ),
        )
        return result, current

    def retain_profiled_leaf(state, value):
        result, current = value
        return retain_leaf(state, result), current

    def enumerate_search(value):
        _, result = lax.while_loop(
            lambda state: state[0].active,
            lambda carry: _advance_sequential_search(
                carry,
                plan=plan,
                decision_ids=decision_ids,
                reverse_values=reverse_values,
                search_decision_count=search_decision_count,
                decision_capacity=decision_capacity,
                retain_leaf=retain_profiled_leaf,
                record_choice=record_choice,
            ),
            (_initial_search(plan, root), value),
        )
        return result

    result, measurements = lax.cond(
        search_decision_count == 0,
        lambda value: (
            retain_leaf(root, value[0]),
            value[1].replace(completed_residual_count=jnp.int32(1)),
        ),
        enumerate_search,
        (aggregate, measurements),
    )
    scheduler = empty_scheduler_diagnostics(plan).replace(
        completed_branch_count=measurements.completed_residual_count,
        search_decision_mask=search_decision_mask,
        choice_attempt_count=measurements.choice_attempt_count,
        immediately_inconsistent_choice_count=(
            measurements.immediately_inconsistent_choice_count
        ),
        decision_choice_attempt_count=measurements.decision_choice_attempt_count,
        decision_feasible_child_count=measurements.decision_feasible_child_count,
        decision_contradictory_child_count=(
            measurements.decision_contradictory_child_count
        ),
        decision_completed_residual_count=(
            measurements.decision_completed_residual_count
        ),
        counter_overflow=measurements.counter_overflow,
        decision_counter_overflow=measurements.decision_counter_overflow,
    )
    return result, scheduler
