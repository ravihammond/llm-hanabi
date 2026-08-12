"""Fold exact physical worlds for the Boundary-0 tracer.

Search assigns normalized identities to symbolic card cells. It never chooses
among equivalent physical copies, so duplicate cards constrain feasibility
without creating factorially duplicated semantic worlds.
"""

from __future__ import annotations


import jax
import jax.numpy as jnp
from flax import struct

from ..replay.limits import (
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
)
from ..replay.state import ActionKind
from .copy_matching import (
    matching_feasible,
    matching_solution,
)
from .action_plan import SolverPlan


@struct.dataclass
class WorldFold:
    """Semantic facts folded directly across feasible physical worlds.

    Attributes:
        feasible: Whether every valid cell has a jointly feasible identity.
        supported_identity_membership: Cell edges participating in at least one
            complete feasible assignment.
        query_possible: Whether the query holds in any feasible assignment.
        query_known: Whether the query holds in every assignment of a nonempty
            feasible set.
        worlds_visited: Number of semantic branches whose physical feasibility
            was evaluated by this projection.
        local_propagation_steps: Incident cardinality constraints processed.
        witness_valid: Whether each false/true semantic choice has an exact
            physical witness.
        witness_identities: One exact normalized identity assignment for each
            feasible false/true semantic choice. Invalid cells remain ``-1``.
    """

    feasible: jnp.ndarray
    supported_identity_membership: jnp.ndarray
    query_possible: jnp.ndarray
    query_known: jnp.ndarray
    worlds_visited: jnp.ndarray
    local_propagation_steps: jnp.ndarray
    witness_valid: jnp.ndarray
    witness_identities: jnp.ndarray


@struct.dataclass
class TrainingWorldFold:
    """Minimal semantic facts retained by selected-action training.

    Attributes:
        feasible: Whether at least one semantic branch is physically feasible.
        false_feasible: Whether the non-playable semantic branch is feasible.
        supported_identity_membership: Exact supported identities when the
            action requires exhaustive hand support; otherwise the visited
            prefix.
        query_known: Whether the action query holds in every feasible world.
        worlds_visited: Number of branches visited before the pair became final.
    """

    feasible: jnp.ndarray
    false_feasible: jnp.ndarray
    supported_identity_membership: jnp.ndarray
    query_known: jnp.ndarray
    worlds_visited: jnp.ndarray


def _propagate_cardinalities(
    identity_membership: jnp.ndarray,
    plan: SolverPlan,
    constraint_worklist: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Narrow identity domains under every retained cardinality relation.

    Args:
        identity_membership: Boolean Candidate Identity Mask membership with
            shape ``[MAX_HAND_SIZE, NUM_IDENTITIES]``.
        plan: Action-local plan containing structural cell validity and the
            fixed set of inclusive cardinality relations.
        constraint_worklist: Optional cardinality rows incident to domains that
            changed from an already-propagated fixed point. All rows are queued
            when propagation starts from an unpropagated domain matrix.

    Returns:
        The fixed-point identity membership and whether every valid cell and
        cardinality row remains consistent, followed by the number of incident
        rows processed.
    """

    relations = plan.physical.cardinalities

    if constraint_worklist is None:
        constraint_worklist = jnp.ones(
            (relations.identity_membership.shape[0],),
            dtype=jnp.bool_,
        )

    def condition(
        state: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> jnp.ndarray:
        _, consistent, worklist, _ = state
        return consistent & jnp.any(worklist)

    def body(
        state: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        domains, consistent, worklist, propagation_steps = state
        # ``argmax`` selects the lowest queued row, so notification order is
        # deterministic without retaining a dynamic-size device queue.
        row = jnp.argmax(worklist).astype(jnp.int32)
        remaining_work = worklist.at[row].set(False)
        members = relations.cell_membership[row] & plan.physical.cell_valid
        relation_membership = relations.identity_membership[row]
        possible = members & jnp.any(domains & relation_membership, axis=1)
        definite = possible & jnp.all(~domains | relation_membership, axis=1)
        possible_count = jnp.sum(possible, dtype=jnp.int8)
        definite_count = jnp.sum(definite, dtype=jnp.int8)
        row_consistent = (definite_count <= relations.maximum_counts[row]) & (
            possible_count >= relations.minimum_counts[row]
        )
        force_out = definite_count == relations.maximum_counts[row]
        force_in = possible_count == relations.minimum_counts[row]
        uncertain = possible & ~definite
        narrowed = jnp.where(
            (uncertain & force_out)[:, None],
            domains & ~relation_membership,
            domains,
        )
        narrowed = jnp.where(
            (uncertain & force_in)[:, None],
            narrowed & relation_membership,
            narrowed,
        )
        nonempty = jnp.all(
            jnp.where(
                plan.physical.cell_valid,
                jnp.any(narrowed, axis=1),
                True,
            )
        )
        changed_cells = plan.physical.cell_valid & jnp.any(
            narrowed != domains,
            axis=1,
        )
        notified = jnp.any(
            relations.cell_incidence & changed_cells[:, None],
            axis=0,
        )
        return (
            narrowed,
            consistent & row_consistent & nonempty,
            remaining_work | notified,
            propagation_steps + jnp.int32(1),
        )

    narrowed, consistent, _, propagation_steps = jax.lax.while_loop(
        condition,
        body,
        (
            identity_membership,
            jnp.asarray(True, dtype=jnp.bool_),
            constraint_worklist,
            jnp.asarray(0, dtype=jnp.int32),
        ),
    )
    return narrowed, consistent, propagation_steps


def _supported_identity_membership(
    identity_membership: jnp.ndarray,
    plan: SolverPlan,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Retain identity edges supported by cardinality and matching witnesses.

    Args:
        identity_membership: Boolean Candidate Identity Mask membership with
            shape ``[MAX_HAND_SIZE, NUM_IDENTITIES]``.
        plan: Action-local plan supplying structural validity, cardinality
            relations, and remaining identity multiplicities.

    Returns:
        Exact supported membership with the same shape as the input, whether
        every valid cell participates in a complete feasible assignment, and
        incident cardinality rows processed while proving edge support.
    """

    relations = plan.physical.cardinalities
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
    cell_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)

    def support_cell(
        cell: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Return one cell's supported identities and propagation work."""

        def support_identity(identity: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
            """Return one edge's witness support and propagation work."""

            edge_present = (
                plan.physical.cell_valid[cell] & (identity_membership[cell, identity])
            )
            forced = identity_membership.at[cell].set(
                jnp.arange(NUM_IDENTITIES, dtype=jnp.int32) == identity
            )
            forced, cardinalities_hold, propagation_steps = _propagate_cardinalities(
                forced,
                plan,
                relations.cell_incidence[cell] & edge_present,
            )
            matching_holds = matching_feasible(
                forced,
                plan.physical.cell_valid,
                plan.physical.remaining_identity_counts,
            )
            return edge_present & cardinalities_hold & matching_holds, propagation_steps

        return jax.vmap(support_identity)(identity_axis)

    supported, propagation_steps = jax.vmap(support_cell)(cell_axis)
    feasible = jnp.all(
        jnp.where(plan.physical.cell_valid, jnp.any(supported, axis=1), True)
    ) & matching_feasible(
        supported,
        plan.physical.cell_valid,
        plan.physical.remaining_identity_counts,
    )
    return supported, feasible, jnp.sum(propagation_steps, dtype=jnp.int32)


def _select_mrv_query(
    identity_membership: jnp.ndarray, plan: SolverPlan
) -> jnp.ndarray:
    """Select the smallest remaining Boolean query domain deterministically.

    Query-false and query-true remain available only when the current physical
    domain intersects the corresponding predicate side. Equal domain widths
    are broken by ``ExecutionSlices.search_order`` and therefore remain stable
    across eager, JIT, and profiler catalogue execution.

    Args:
        identity_membership: Propagated Candidate Identity membership.
        plan: Action-local plan containing query predicates and compiler priority.

    Returns:
        Scalar knowledge-query row ID selected by MRV.
    """

    query_count = plan.condition_cells.shape[0]
    safe_cells = jnp.clip(
        plan.condition_cells.astype(jnp.int32),
        0,
        MAX_HAND_SIZE - 1,
    )
    query_domains = identity_membership[safe_cells]
    false_possible = jnp.any(
        query_domains & ~plan.condition_identity_membership,
        axis=1,
    )
    true_possible = jnp.any(
        query_domains & plan.condition_identity_membership,
        axis=1,
    )
    domain_width = false_possible.astype(jnp.int32) + true_possible.astype(jnp.int32)
    priority_by_query = (
        jnp.zeros((query_count,), dtype=jnp.int32)
        .at[plan.execution.search_order.astype(jnp.int32)]
        .set(jnp.arange(query_count, dtype=jnp.int32))
    )
    score = domain_width * jnp.int32(query_count + 1) + priority_by_query
    return jnp.argmin(score).astype(jnp.int32)


def _fold_feasible_worlds(
    plan: SolverPlan,
    *,
    exhaustive: bool,
) -> WorldFold | TrainingWorldFold:
    """Stream correlated semantic choices and physical witnesses into facts.

    The leading witness axis is ordered as query-false, then query-true.
    Supported identity membership is the union of exact support across those
    feasible semantic branches; no feasible-world table is retained.

    Args:
        plan: Action-local physical domains, semantic rows, and compiler-owned
            execution topology.
        exhaustive: Whether to continue after Violation is already immutable.

    Returns:
        Training receives exact feasibility, support, query reductions, and
        visited-branch work. The exhaustive profiler additionally receives at
        most one physical witness per semantic branch and the number of local
        cardinality rows processed.
    """

    base_domains, base_consistent, base_propagation_steps = _propagate_cardinalities(
        plan.physical.identity_membership,
        plan,
    )
    query_id = _select_mrv_query(base_domains, plan)
    dependency_by_query = (
        jnp.zeros_like(plan.execution.query_dependency_order)
        .at[plan.execution.search_order.astype(jnp.int32)]
        .set(plan.execution.query_dependency_order)
    )
    dependency_query_id = dependency_by_query[query_id].astype(jnp.int32)
    safe_query_cell = jnp.clip(
        plan.condition_cells[query_id].astype(jnp.int32), 0, MAX_HAND_SIZE - 1
    )
    query_valid = plan.physical.cell_valid[safe_query_cell]

    def visit_choice(
        choice_id: jnp.ndarray,
        state: tuple[jnp.ndarray, ...],
    ) -> tuple[jnp.ndarray, ...]:
        """Narrow, propagate, solve, and fold one semantic CSP decision."""

        (
            any_feasible,
            supported_union,
            query_possible,
            false_feasible,
            witness_valid,
            witnesses,
            worlds_visited,
            local_propagation_steps,
        ) = state
        choice = choice_id == 1
        relevant_applications = plan.execution.relevance_closure[query_id]
        active_applications = relevant_applications
        application_values = jnp.where(
            plan.applications.condition_ids == dependency_query_id,
            plan.applications.condition_values == choice,
            False,
        )
        application_values &= active_applications
        true_counts = jnp.sum(
            plan.meaning_constraints.application_membership
            & application_values[None, :],
            axis=1,
            dtype=jnp.int8,
        )
        incident_constraints = plan.execution.constraint_incidence[query_id]
        meanings_hold = jnp.all(
            ~incident_constraints
            | (
                (true_counts >= plan.meaning_constraints.minimum_counts)
                & (true_counts <= plan.meaning_constraints.maximum_counts)
            )
        )
        semantic_domain = jnp.where(
            choice,
            plan.condition_identity_membership[query_id],
            ~plan.condition_identity_membership[query_id],
        )
        narrowed = base_domains.at[safe_query_cell].set(
            base_domains[safe_query_cell] & semantic_domain
        )
        query_domain_nonempty = jnp.any(narrowed[safe_query_cell])
        query_changed = jnp.any(
            narrowed[safe_query_cell] != base_domains[safe_query_cell]
        )
        should_solve = (
            plan.active
            & meanings_hold
            & base_consistent
            & plan.physical.fixed_evidence_feasible
            & query_valid
            & query_domain_nonempty
        )

        def solve_branch(
            domains: jnp.ndarray,
        ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
            """Propagate only notified rows and prove exact physical support."""

            worklist = plan.physical.cardinalities.cell_incidence[safe_query_cell] & (
                query_changed
            )
            propagated, cardinalities_hold, branch_steps = _propagate_cardinalities(
                domains,
                plan,
                worklist,
            )
            supported, support_holds, support_steps = _supported_identity_membership(
                propagated,
                plan,
            )
            witness_holds, witness = matching_solution(
                supported,
                plan.physical.cell_valid,
                plan.physical.remaining_identity_counts,
            )
            return (
                cardinalities_hold & support_holds & witness_holds,
                supported,
                witness,
                branch_steps + support_steps,
            )

        physical_holds, supported, witness, branch_propagation_steps = jax.lax.cond(
            should_solve,
            solve_branch,
            lambda domains: (
                jnp.asarray(False, dtype=jnp.bool_),
                jnp.zeros_like(domains),
                jnp.full((MAX_HAND_SIZE,), -1, dtype=jnp.int8),
                jnp.asarray(0, dtype=jnp.int32),
            ),
            narrowed,
        )
        world_feasible = should_solve & physical_holds
        supported_union |= jnp.where(
            world_feasible,
            supported,
            False,
        )
        witness_valid = witness_valid.at[choice_id].set(world_feasible)
        witnesses = witnesses.at[choice_id].set(
            jnp.where(world_feasible, witness, jnp.int8(-1))
        )
        return (
            any_feasible | world_feasible,
            supported_union,
            query_possible | (world_feasible & choice),
            false_feasible | (world_feasible & ~choice),
            witness_valid,
            witnesses,
            worlds_visited + should_solve.astype(jnp.int32),
            local_propagation_steps + branch_propagation_steps,
        )

    initial_fold = (
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.zeros_like(plan.physical.identity_membership),
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.zeros((2,), dtype=jnp.bool_),
        jnp.full((2, MAX_HAND_SIZE), -1, dtype=jnp.int8),
        jnp.asarray(0, dtype=jnp.int32),
        base_propagation_steps,
    )

    def continue_training(state: tuple[jnp.ndarray, ...]) -> jnp.ndarray:
        """Continue until exhausted or a Violation witness is final."""

        choice_id, _, _, _, false_feasible, *_ = state
        return (
            plan.active
            & (choice_id < 2)
            & ((plan.action_kind == int(ActionKind.DISCARD)) | ~false_feasible)
        )

    def fold_choice(state: tuple[jnp.ndarray, ...]) -> tuple[jnp.ndarray, ...]:
        """Visit the next false/true semantic branch."""

        choice_id, *fold_state = state
        return (choice_id + jnp.int8(1), *visit_choice(choice_id, tuple(fold_state)))

    if exhaustive:

        def scan_choice(
            state: tuple[jnp.ndarray, ...],
            choice_id: jnp.ndarray,
        ) -> tuple[tuple[jnp.ndarray, ...], None]:
            """Visit one profiler branch in fixed exhaustive order."""

            return visit_choice(choice_id, state), None

        fold_state, _ = jax.lax.scan(
            scan_choice,
            initial_fold,
            jnp.arange(2, dtype=jnp.int8),
        )
    else:
        training_state = jax.lax.while_loop(
            continue_training,
            fold_choice,
            (jnp.asarray(0, dtype=jnp.int8), *initial_fold),
        )
        _, *fold_state = training_state

    (
        feasible,
        supported,
        query_possible,
        false_feasible,
        witness_valid,
        witnesses,
        worlds_visited,
        local_propagation_steps,
    ) = fold_state
    if not exhaustive:
        # The false branch is visited first because one feasible non-playable
        # world makes Violation immutable. Training retains only the facts that
        # determine its public pair; exhaustive support and witnesses belong to
        # the profiler projection.
        return TrainingWorldFold(
            feasible=feasible,
            false_feasible=false_feasible,
            supported_identity_membership=supported,
            query_known=feasible & ~false_feasible,
            worlds_visited=worlds_visited.astype(jnp.int8),
        )

    query_known = feasible & ~false_feasible
    return WorldFold(
        feasible=feasible,
        supported_identity_membership=supported,
        query_possible=query_possible,
        query_known=query_known,
        worlds_visited=worlds_visited.astype(jnp.int8),
        local_propagation_steps=jnp.where(
            plan.active,
            local_propagation_steps,
            jnp.int32(0),
        ),
        witness_valid=witness_valid,
        witness_identities=witnesses,
    )


def fold_training_worlds(plan: SolverPlan) -> TrainingWorldFold:
    """Fold only until the selected-action pair is mathematically final.

    Args:
        plan: Action-local physical and semantic program.

    Returns:
        Only the semantic facts needed by the selected-action hierarchy.
    """

    return _fold_feasible_worlds(plan, exhaustive=False)


def fold_profiler_worlds(plan: SolverPlan) -> WorldFold:
    """Exhaust every semantic branch needed by profiler-owned evidence.

    Args:
        plan: Action-local physical and semantic program.

    Returns:
        Exhaustive semantic facts, physical support, and bounded witnesses.
    """

    return _fold_feasible_worlds(plan, exhaustive=True)
