"""Deterministic exact-solver Decision relevance and ordering."""

from __future__ import annotations

import jax.numpy as jnp

from .executable import GuardedTemporalConstraintProgram


def derived_knowledge_query_decisions(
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


def canonical_decision_keys(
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

    guard_card = jnp.full_like(guards.decision_id, sentinel, dtype=jnp.int32)

    def include_guard_card(current, table, card_values):
        """Include Stable Card coordinates inherited through Guards."""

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
