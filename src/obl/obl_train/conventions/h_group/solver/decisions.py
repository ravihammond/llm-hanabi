"""Select relevant Decisions and execute bounded exact decision search.

Dependency closure removes choices that cannot affect requested outputs, then
a fixed-shape depth-first search retains every relevant feasible leaf. Stack,
domain, diagnostic, and aggregate state remain correlated under JAX tracing.
"""

from __future__ import annotations

from typing import Any, Callable

import jax.numpy as jnp
from jax import lax

from ..replay.limits import NUM_IDENTITIES, STANDARD_IDENTITY_COPY_COUNTS
from .executable import GuardedTemporalConstraintProgram

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_COPY_SLOT_IDENTITIES = jnp.asarray(
    [
        identity
        for identity, count in enumerate(STANDARD_IDENTITY_COPY_COUNTS)
        for _ in range(count)
    ],
    dtype=jnp.int8,
)

from .results import DepthFirstSearchState, SchedulerDiagnostics
from .state import SolverState, _restore_solver_state, narrow_decision
from .work import saturating_add_with_overflow


def _future_relevant_decisions(
    program: GuardedTemporalConstraintProgram,
) -> jnp.ndarray:
    """Prove syntactic relevance to feasibility, provenance, cost, or output."""

    relevant = jnp.zeros_like(program.decisions.valid)

    def include(current, table, field: str):
        """Mark every valid Decision referenced by one executable table field."""

        decision_ids = getattr(table, field)
        safe_ids = jnp.maximum(decision_ids, 0)
        return current.at[safe_ids].max(table.valid & (decision_ids >= 0), mode="drop")

    references = (
        (program.guards, "decision_id"),
        (program.knowledge_queries, "result_decision_id"),
        (program.focused_interpretations, "meaning_decision_id"),
        (program.play_connections, "identity_decision_id"),
        (program.play_connections, "progress_decision_id"),
        (program.play_prerequisites, "identity_decision_id"),
        (program.play_prerequisites, "witness_decision_id"),
        (program.witnesses, "owner_decision_id"),
        (program.witnesses, "identity_decision_id"),
        (program.obligations, "owner_decision_id"),
        (program.obligations, "progress_decision_id"),
        (program.progress, "progress_decision_id"),
        (program.action_licenses, "decision_id"),
        (program.provenance, "inherited_decision_id"),
        (program.output_contributions, "identity_decision_id"),
    )
    for table, field in references:
        relevant = include(relevant, table, field)
    return relevant


def _derived_knowledge_query_decisions(
    program: GuardedTemporalConstraintProgram,
) -> jnp.ndarray:
    """Return result Decisions solved exactly rather than searched as choices."""

    queries = program.knowledge_queries
    result_id = queries.result_decision_id
    safe_result = jnp.maximum(result_id, 0)
    return (
        jnp.zeros_like(program.decisions.valid)
        .at[safe_result]
        .max(queries.valid & (result_id >= 0), mode="drop")
    )


def _scoped_relevant_decisions(
    program: GuardedTemporalConstraintProgram,
    *,
    active_frames: jnp.ndarray,
    active_licenses: jnp.ndarray,
) -> jnp.ndarray:
    """Return dependencies owned by selected frames and Action Licenses."""

    if active_frames.shape != program.knowledge_frames.valid.shape:
        raise ValueError("active Knowledge Frames must match the program")
    if active_licenses.shape != program.action_licenses.valid.shape:
        raise ValueError("active Action Licenses must match the program")

    decisions = jnp.zeros_like(program.decisions.valid)
    guards = jnp.zeros_like(program.guards.valid)
    sources = jnp.zeros_like(program.sources.valid)
    evidence = jnp.zeros_like(program.evidence_availability.valid)
    provenance = jnp.zeros_like(program.provenance.valid)

    def include(current, references, active):
        """Scatter active non-sentinel references into a dependency mask."""

        references = references.reshape((-1,))
        active = active.reshape((-1,))
        safe = jnp.maximum(references, 0)
        return current.at[safe].max(active & (references >= 0), mode="drop")

    decisions = include(
        decisions,
        program.action_licenses.decision_id,
        active_licenses,
    )
    guards = include(guards, program.action_licenses.guard_id, active_licenses)
    sources = include(sources, program.action_licenses.source_id, active_licenses)
    required_source_slots = (
        jnp.arange(
            program.action_licenses.required_source_ids.shape[1],
            dtype=jnp.int32,
        )[None, :]
        < program.action_licenses.required_source_count[:, None]
    )
    sources = include(
        sources,
        program.action_licenses.required_source_ids,
        active_licenses[:, None] & required_source_slots,
    )

    def rows_in_active_frames(table) -> jnp.ndarray:
        """Return valid rows owned by one of the selected Knowledge Frames."""

        frame_ids = table.frame_id.astype(jnp.int32)
        frame_in_range = (frame_ids >= 0) & (frame_ids < active_frames.size)
        safe_frame_ids = jnp.clip(frame_ids, 0, active_frames.size - 1)
        return table.valid & frame_in_range & active_frames[safe_frame_ids]

    frame_tables = (
        program.identity_restrictions,
        program.cardinalities,
    )
    for table in frame_tables:
        active = rows_in_active_frames(table)
        if hasattr(table, "guard_id"):
            guards = include(guards, table.guard_id, active)
        if hasattr(table, "source_id"):
            sources = include(sources, table.source_id, active)
    relation_tables = (
        program.play_connections,
        program.play_prerequisites,
        program.witnesses,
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
        program.knowledge_queries.guard_id,
        program.knowledge_queries.valid,
    )
    sources = include(
        sources,
        program.knowledge_queries.source_id,
        program.knowledge_queries.valid,
    )
    active_restrictions = rows_in_active_frames(program.identity_restrictions)
    evidence = include(
        evidence,
        program.identity_restrictions.evidence_id,
        active_restrictions,
    )
    provenance = include(
        provenance,
        program.witnesses.provenance_id,
        program.witnesses.valid,
    )

    decision_fields = (
        (
            program.knowledge_queries,
            "result_decision_id",
            program.knowledge_queries.valid,
        ),
        (
            program.play_connections,
            "identity_decision_id",
            program.play_connections.valid,
        ),
        (
            program.play_connections,
            "progress_decision_id",
            program.play_connections.valid,
        ),
        (
            program.play_prerequisites,
            "identity_decision_id",
            program.play_prerequisites.valid,
        ),
        (
            program.play_prerequisites,
            "witness_decision_id",
            program.play_prerequisites.valid,
        ),
        (program.witnesses, "owner_decision_id", program.witnesses.valid),
        (program.witnesses, "identity_decision_id", program.witnesses.valid),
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
            program.sources.provenance_id,
            current_sources & program.sources.valid,
        )
        current_provenance = include(
            current_provenance,
            program.evidence_availability.provenance_id,
            current_evidence & program.evidence_availability.valid,
        )
        parent_active = (
            current_provenance[:, None]
            & program.provenance.valid[:, None]
            & (
                jnp.arange(program.provenance.parent_ids.shape[1])[None, :]
                < program.provenance.parent_count[:, None]
            )
        )
        current_provenance = include(
            current_provenance,
            program.provenance.parent_ids,
            parent_active,
        )
        current_evidence = include(
            current_evidence,
            program.provenance.evidence_id,
            current_provenance & program.provenance.valid,
        )
        current_guards = include(
            current_guards,
            program.evidence_availability.guard_id,
            current_evidence & program.evidence_availability.valid,
        )
        current_guards = include(
            current_guards,
            program.provenance.guard_id,
            current_provenance & program.provenance.valid,
        )
        current_sources = include(
            current_sources,
            program.guards.source_id,
            current_guards & program.guards.valid,
        )
        current_sources = include(
            current_sources,
            program.evidence_availability.source_id,
            current_evidence & program.evidence_availability.valid,
        )
        current_sources = include(
            current_sources,
            program.provenance.source_id,
            current_provenance & program.provenance.valid,
        )
        return (
            current_guards,
            current_sources,
            current_evidence,
            current_provenance,
        )

    safety_bound = (
        program.guards.count
        + program.sources.count
        + program.evidence_availability.count
        + program.provenance.count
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
        program.guards.decision_id,
        guards & program.guards.valid,
    )
    decisions = include(
        decisions,
        program.provenance.inherited_decision_id,
        provenance & program.provenance.valid,
    )
    return decisions & program.decisions.valid


def _selected_relevant_decisions(
    program: GuardedTemporalConstraintProgram,
    selected_action_id: jnp.ndarray,
    frame_id: jnp.ndarray,
) -> jnp.ndarray:
    """Return the selected action's dependencies in one exact frame."""

    frame_capacity = program.knowledge_frames.valid.size
    frame_in_range = (frame_id >= 0) & (frame_id < frame_capacity)
    safe_frame_id = jnp.clip(frame_id, 0, frame_capacity - 1)
    active_frames = (
        jnp.zeros_like(program.knowledge_frames.valid)
        .at[safe_frame_id]
        .set(frame_in_range)
    )
    active_licenses = program.action_licenses.valid & (
        program.action_licenses.action_id == selected_action_id
    )
    return _scoped_relevant_decisions(
        program,
        active_frames=active_frames,
        active_licenses=active_licenses,
    )


def _canonical_decision_keys(
    program: GuardedTemporalConstraintProgram,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build the PRD's deterministic semantic tie-break fields."""

    capacity = program.decisions.valid.shape[0]
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    event = jnp.full((capacity,), sentinel, dtype=jnp.int32)
    rule = jnp.full((capacity,), sentinel, dtype=jnp.int32)
    card = jnp.full((capacity,), sentinel, dtype=jnp.int32)

    def scatter_min(current, decision_ids, values, valid):
        """Retain the smallest canonical coordinate for each Decision."""

        safe_ids = jnp.maximum(decision_ids, 0)
        contributions = jnp.where(valid & (decision_ids >= 0), values, sentinel)
        return current.at[safe_ids].min(contributions, mode="drop")

    sources = program.sources
    safe_decision_sources = jnp.maximum(program.decisions.source_id, 0)
    direct_source_events = sources.source_transition_index[
        safe_decision_sources
    ].astype(jnp.int32)
    event = scatter_min(
        event,
        jnp.arange(capacity, dtype=jnp.int32),
        direct_source_events,
        program.decisions.valid
        & (program.decisions.source_id >= 0)
        & sources.valid[safe_decision_sources],
    )
    guards = program.guards
    safe_guard_sources = jnp.maximum(guards.source_id, 0)
    event = scatter_min(
        event,
        guards.decision_id,
        sources.source_transition_index[safe_guard_sources].astype(jnp.int32),
        guards.valid & (guards.source_id >= 0) & sources.valid[safe_guard_sources],
    )

    licenses = program.action_licenses
    rule = scatter_min(
        rule,
        licenses.decision_id,
        licenses.classifier_id.astype(jnp.int32),
        licenses.valid,
    )
    safe_license_guards = jnp.maximum(licenses.guard_id, 0)
    rule = scatter_min(
        rule,
        guards.decision_id[safe_license_guards],
        licenses.classifier_id.astype(jnp.int32),
        licenses.valid & (licenses.guard_id >= 0) & guards.valid[safe_license_guards],
    )

    def include_card(table, decision_field: str, card_values):
        """Include Stable Card coordinates owned directly by a decision field."""

        return scatter_min(
            card,
            getattr(table, decision_field),
            jnp.asarray(card_values, dtype=jnp.int32),
            table.valid,
        )

    focused = program.focused_interpretations
    card = include_card(focused, "meaning_decision_id", focused.focus_card_id)
    connections = program.play_connections
    card = include_card(connections, "identity_decision_id", connections.focus_card_id)
    card = include_card(connections, "progress_decision_id", connections.focus_card_id)
    prerequisites = program.play_prerequisites
    card = include_card(prerequisites, "identity_decision_id", prerequisites.card_id)
    card = include_card(prerequisites, "witness_decision_id", prerequisites.card_id)
    witnesses = program.witnesses
    card = include_card(witnesses, "owner_decision_id", witnesses.card_id)
    card = include_card(witnesses, "identity_decision_id", witnesses.card_id)

    # Guard-owned decisions inherit the smallest Stable Card ID of the guarded
    # semantic rows. This keeps equivalent compiler layouts on the same order.
    guard_card = jnp.full_like(guards.decision_id, sentinel, dtype=jnp.int32)

    def include_guard_card(current, table, card_values):
        """Include Stable Card coordinates inherited through referenced Guards."""

        guard_ids = table.guard_id
        safe_guards = jnp.maximum(guard_ids, 0)
        contributions = jnp.where(
            table.valid & (guard_ids >= 0),
            jnp.asarray(card_values, dtype=jnp.int32),
            sentinel,
        )
        return current.at[safe_guards].min(contributions, mode="drop")

    guard_card = include_guard_card(guard_card, focused, focused.focus_card_id)
    guard_card = include_guard_card(guard_card, connections, connections.focus_card_id)
    guard_card = include_guard_card(guard_card, prerequisites, prerequisites.card_id)
    guard_card = include_guard_card(guard_card, witnesses, witnesses.card_id)
    restrictions = program.identity_restrictions
    guard_card = include_guard_card(guard_card, restrictions, restrictions.card_id)
    card = scatter_min(card, guards.decision_id, guard_card, guards.valid)

    return (
        event,
        rule,
        card,
        program.decisions.kind.astype(jnp.int32),
        jnp.arange(capacity, dtype=jnp.int32),
    )


def profile_decision_coordinates(
    program: GuardedTemporalConstraintProgram,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return bounded card, Source, root, and rule coordinates per Decision."""

    capacity = program.decisions.valid.shape[0]
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    _, rule, card, _, _ = _canonical_decision_keys(program)
    source = jnp.where(
        program.decisions.valid & (program.decisions.source_id >= 0),
        program.decisions.source_id.astype(jnp.int32),
        sentinel,
    )
    root = jnp.full((capacity,), sentinel, dtype=jnp.int32)

    def scatter_min(current, decision_ids, values, valid):
        """Retain the smallest profiler coordinate for each Decision."""

        safe_ids = jnp.maximum(decision_ids, 0)
        contributions = jnp.where(valid & (decision_ids >= 0), values, sentinel)
        return current.at[safe_ids].min(contributions, mode="drop")

    guards = program.guards
    source = scatter_min(
        source,
        guards.decision_id,
        guards.source_id.astype(jnp.int32),
        guards.valid & (guards.source_id >= 0),
    )
    licenses = program.action_licenses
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
    program: GuardedTemporalConstraintProgram,
    decision_ids: jnp.ndarray,
    reverse_values: bool,
    search_decision_count: jnp.ndarray,
    search_decision_mask: jnp.ndarray,
    decision_capacity: int,
    retain_leaf,
) -> tuple[DepthFirstSearchState, Any]:
    """Advance one bounded depth-first Decision search to its next leaf."""

    search, current_aggregate = carry

    def advance_active(
        value: tuple[DepthFirstSearchState, Any],
    ) -> tuple[DepthFirstSearchState, Any]:
        """Advance the active depth-first cursor by one bounded search event.

        One event either chooses the next eligible value, retains a completed
        leaf, descends to a consistent child, or restores the parent after a
        domain is exhausted. Saturating work counters are updated atomically
        with the state transition so profiler telemetry describes this exact
        search rather than a second traversal.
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
                decision depth, or records an inconsistent child; every work
                counter saturates with its overflow bit in the same update.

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
            child = narrow_decision(state, program, decision_id, bit)
            leaf = depth + 1 == search_decision_count
            choice_attempt_count, choice_overflow = saturating_add_with_overflow(
                chosen_search.choice_attempt_count, jnp.int32(1)
            )
            inconsistent_choice_count, inconsistent_overflow = (
                saturating_add_with_overflow(
                    chosen_search.immediately_inconsistent_choice_count,
                    (~child.consistent).astype(jnp.int32),
                )
            )
            completed_residual_count, residual_overflow = saturating_add_with_overflow(
                chosen_search.completed_residual_count, leaf.astype(jnp.int32)
            )
            decision_choice_attempt, decision_choice_overflow = (
                saturating_add_with_overflow(
                    chosen_search.decision_choice_attempt_count[decision_id],
                    jnp.int32(1),
                )
            )
            decision_feasible_child, decision_feasible_overflow = (
                saturating_add_with_overflow(
                    chosen_search.decision_feasible_child_count[decision_id],
                    child.consistent.astype(jnp.int32),
                )
            )
            decision_contradictory_child, decision_contradictory_overflow = (
                saturating_add_with_overflow(
                    chosen_search.decision_contradictory_child_count[decision_id],
                    (~child.consistent).astype(jnp.int32),
                )
            )
            residual_increment = (search_decision_mask & leaf).astype(jnp.int32)
            decision_completed_residual, decision_residual_overflow = (
                saturating_add_with_overflow(
                    chosen_search.decision_completed_residual_count,
                    residual_increment,
                )
            )
            chosen_search = chosen_search.replace(
                choice_attempt_count=choice_attempt_count,
                immediately_inconsistent_choice_count=inconsistent_choice_count,
                completed_residual_count=completed_residual_count,
                decision_choice_attempt_count=chosen_search.decision_choice_attempt_count.at[
                    decision_id
                ].set(
                    decision_choice_attempt
                ),
                decision_feasible_child_count=chosen_search.decision_feasible_child_count.at[
                    decision_id
                ].set(
                    decision_feasible_child
                ),
                decision_contradictory_child_count=chosen_search.decision_contradictory_child_count.at[
                    decision_id
                ].set(
                    decision_contradictory_child
                ),
                decision_completed_residual_count=decision_completed_residual,
                counter_overflow=chosen_search.counter_overflow
                | choice_overflow
                | inconsistent_overflow
                | residual_overflow,
                decision_counter_overflow=chosen_search.decision_counter_overflow.at[
                    decision_id, 0
                ]
                .set(
                    chosen_search.decision_counter_overflow[decision_id, 0]
                    | decision_choice_overflow
                )
                .at[decision_id, 1]
                .set(
                    chosen_search.decision_counter_overflow[decision_id, 1]
                    | decision_feasible_overflow
                )
                .at[decision_id, 2]
                .set(
                    chosen_search.decision_counter_overflow[decision_id, 2]
                    | decision_contradictory_overflow
                )
                .at[:, 3]
                .set(
                    chosen_search.decision_counter_overflow[:, 3]
                    | decision_residual_overflow
                ),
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
                parent = _restore_solver_state(program, parent_domains)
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


def _run_sequential_decision_search(
    program: GuardedTemporalConstraintProgram,
    *,
    root: SolverState,
    decision_ids: jnp.ndarray,
    search_decision_count: jnp.ndarray,
    aggregate: Any,
    retain_leaf: Callable[[SolverState, Any], Any],
    reverse_values: bool,
) -> tuple[Any, SchedulerDiagnostics]:
    """Enumerate one exact decision tree into an arbitrary PyTree reducer.

    This is the shared exact search spine. Callers decide what a
    completed decision state means by supplying ``retain_leaf``. The retained
    implementation walks one action-local tree in deterministic depth-first
    order.

    Args:
        program: Compiled constraint program whose decision and guard axes own
            the fixed continuation shapes.
        root: Propagated solver state used to initialize every active lane.
        decision_ids: Fixed-width search order over the program decision axis.
        search_decision_count: Scalar number of valid entries in
            ``decision_ids``.
        aggregate: Initial PyTree reducer state carried across completed leaves.
        retain_leaf: JAX-compatible reducer that combines one consistent leaf
            state with the current aggregate without changing its PyTree shape.
        reverse_values: Whether each finite decision domain is traversed from
            its highest identity bit to its lowest.

    Returns:
        The final reducer state and saturating scheduler diagnostics.
    """
    decision_capacity = program.decisions.valid.shape[0]
    decision_axis = jnp.arange(decision_capacity, dtype=jnp.int32)
    search_decision_mask = (
        jnp.zeros((decision_capacity,), dtype=jnp.bool_)
        .at[decision_ids]
        .set(decision_axis < search_decision_count)
    )
    initial_search = DepthFirstSearchState(
        active=jnp.asarray(True, dtype=jnp.bool_),
        depth=jnp.asarray(0, dtype=jnp.int32),
        decision_domains=root.decision_domains,
        guard_status=root.guard_status,
        consistent=root.consistent,
        cursor=jnp.zeros((decision_capacity,), dtype=jnp.int8),
        trail_domain=jnp.zeros((decision_capacity,), dtype=jnp.uint32),
        choice_attempt_count=jnp.asarray(0, dtype=jnp.int32),
        immediately_inconsistent_choice_count=jnp.asarray(0, dtype=jnp.int32),
        completed_residual_count=jnp.asarray(0, dtype=jnp.int32),
        decision_choice_attempt_count=jnp.zeros((decision_capacity,), dtype=jnp.int32),
        decision_feasible_child_count=jnp.zeros((decision_capacity,), dtype=jnp.int32),
        decision_contradictory_child_count=jnp.zeros(
            (decision_capacity,), dtype=jnp.int32
        ),
        decision_completed_residual_count=jnp.zeros(
            (decision_capacity,), dtype=jnp.int32
        ),
        counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
        decision_counter_overflow=jnp.zeros((decision_capacity, 4), dtype=jnp.bool_),
    )

    def search_condition(state: tuple[DepthFirstSearchState, Any]) -> jnp.ndarray:
        """Continue the bounded search until the root has been exhausted."""

        return state[0].active

    def enumerate_sequential_search(value: Any) -> tuple[Any, SchedulerDiagnostics]:
        """Enumerate all relevant leaves and project bounded search diagnostics."""

        final_search, result = lax.while_loop(
            search_condition,
            lambda carry: _advance_sequential_search(
                carry,
                program=program,
                decision_ids=decision_ids,
                reverse_values=reverse_values,
                search_decision_count=search_decision_count,
                search_decision_mask=search_decision_mask,
                decision_capacity=decision_capacity,
                retain_leaf=retain_leaf,
            ),
            (initial_search, value),
        )
        return (
            result,
            SchedulerDiagnostics(
                completed_branch_count=final_search.completed_residual_count,
                reused_residual_count=jnp.asarray(0, dtype=jnp.int32),
                distinct_guard_reuse_count=jnp.asarray(0, dtype=jnp.int32),
                cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
                cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_solve_requests=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_hits=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_misses=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_fallbacks=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_hits=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_misses=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_fallbacks=jnp.asarray(0, dtype=jnp.int32),
                cardinality_passes_avoided=jnp.asarray(0, dtype=jnp.int32),
                cardinality_propagation_passes=jnp.asarray(0, dtype=jnp.int32),
                matching_requests=jnp.asarray(0, dtype=jnp.int32),
                complete_matching_traversals=jnp.asarray(0, dtype=jnp.int32),
                exact_matching_reused_results=jnp.asarray(0, dtype=jnp.int32),
                supported_identity_edges=jnp.asarray(0, dtype=jnp.int32),
                matching_avoided_duplicate_work=jnp.asarray(0, dtype=jnp.int32),
                search_decision_mask=search_decision_mask,
                choice_attempt_count=final_search.choice_attempt_count,
                immediately_inconsistent_choice_count=final_search.immediately_inconsistent_choice_count,
                semantic_cell_attempt_count=jnp.asarray(0, dtype=jnp.int32),
                semantic_cell_verified_count=jnp.asarray(0, dtype=jnp.int32),
                decision_choice_attempt_count=final_search.decision_choice_attempt_count,
                decision_feasible_child_count=final_search.decision_feasible_child_count,
                decision_contradictory_child_count=final_search.decision_contradictory_child_count,
                decision_completed_residual_count=final_search.decision_completed_residual_count,
                counter_overflow=final_search.counter_overflow,
                decision_counter_overflow=final_search.decision_counter_overflow,
            ),
        )

    return lax.cond(
        search_decision_count == 0,
        lambda value: (
            retain_leaf(root, value),
            SchedulerDiagnostics(
                completed_branch_count=jnp.asarray(1, dtype=jnp.int32),
                reused_residual_count=jnp.asarray(0, dtype=jnp.int32),
                distinct_guard_reuse_count=jnp.asarray(0, dtype=jnp.int32),
                cache_miss_count=jnp.asarray(0, dtype=jnp.int32),
                cache_fallback_count=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_solve_requests=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_hits=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_misses=jnp.asarray(0, dtype=jnp.int32),
                knowledge_frame_cache_fallbacks=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_hits=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_misses=jnp.asarray(0, dtype=jnp.int32),
                knowledge_query_cache_fallbacks=jnp.asarray(0, dtype=jnp.int32),
                cardinality_passes_avoided=jnp.asarray(0, dtype=jnp.int32),
                cardinality_propagation_passes=jnp.asarray(0, dtype=jnp.int32),
                matching_requests=jnp.asarray(0, dtype=jnp.int32),
                complete_matching_traversals=jnp.asarray(0, dtype=jnp.int32),
                exact_matching_reused_results=jnp.asarray(0, dtype=jnp.int32),
                supported_identity_edges=jnp.asarray(0, dtype=jnp.int32),
                matching_avoided_duplicate_work=jnp.asarray(0, dtype=jnp.int32),
                search_decision_mask=search_decision_mask,
                choice_attempt_count=jnp.asarray(0, dtype=jnp.int32),
                immediately_inconsistent_choice_count=jnp.asarray(0, dtype=jnp.int32),
                semantic_cell_attempt_count=jnp.asarray(0, dtype=jnp.int32),
                semantic_cell_verified_count=jnp.asarray(0, dtype=jnp.int32),
                decision_choice_attempt_count=jnp.zeros(
                    (decision_capacity,), dtype=jnp.int32
                ),
                decision_feasible_child_count=jnp.zeros(
                    (decision_capacity,), dtype=jnp.int32
                ),
                decision_contradictory_child_count=jnp.zeros(
                    (decision_capacity,), dtype=jnp.int32
                ),
                decision_completed_residual_count=jnp.zeros(
                    (decision_capacity,), dtype=jnp.int32
                ),
                counter_overflow=jnp.asarray(False, dtype=jnp.bool_),
                decision_counter_overflow=jnp.zeros(
                    (decision_capacity, 4), dtype=jnp.bool_
                ),
            ),
        ),
        enumerate_sequential_search,
        aggregate,
    )
