"""Fold exact physical worlds for the Boundary-0 tracer.

Search assigns normalized identities to symbolic card cells. It never chooses
among equivalent physical copies, so duplicate cards constrain feasibility
without creating factorially duplicated semantic worlds.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct

from ..contract import MAX_HAND_SIZE, NUM_IDENTITIES
from .physical import matching_feasible, matching_solution
from .plan import ConventionApplicationState, SolverPlan


@struct.dataclass
class WorldFold:
    """Semantic facts folded directly across feasible physical worlds.

    Attributes:
        feasible: Whether every valid cell has a jointly feasible identity.
        supported_identity_masks: Cell edges participating in at least one
            complete feasible assignment.
        query_possible: Whether the query holds in any feasible assignment.
        query_known: Whether the query holds in every assignment of a nonempty
            feasible set.
        justification_states: Application states projected through canonical
            Justification Formula leaves.
        worlds_visited: Number of semantic branches whose physical feasibility
            was evaluated by this projection.
        witness_valid: Whether each false/true semantic choice has an exact
            physical witness.
        witness_identities: One exact normalized identity assignment for each
            feasible false/true semantic choice. Invalid cells remain ``-1``.
    """

    feasible: jnp.ndarray
    supported_identity_masks: jnp.ndarray
    query_possible: jnp.ndarray
    query_known: jnp.ndarray
    justification_states: jnp.ndarray
    worlds_visited: jnp.ndarray
    witness_valid: jnp.ndarray
    witness_identities: jnp.ndarray


@struct.dataclass
class TrainingWorldFold:
    """Minimal semantic facts retained by selected-action training.

    Attributes:
        feasible: Whether at least one semantic branch is physically feasible.
        false_feasible: Whether the non-playable semantic branch is feasible.
        supported_identity_masks: Exact supported identities when the action
            requires exhaustive hand support; otherwise the visited prefix.
        query_known: Whether the action query holds in every feasible world.
        worlds_visited: Number of branches visited before the pair became final.
    """

    feasible: jnp.ndarray
    false_feasible: jnp.ndarray
    supported_identity_masks: jnp.ndarray
    query_known: jnp.ndarray
    worlds_visited: jnp.ndarray


def _propagate_cardinalities(
    identity_masks: jnp.ndarray,
    plan: SolverPlan,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Narrow arbitrary retained minimum/maximum relations to a fixed point."""

    relations = plan.physical.cardinalities

    def apply_pass(domains: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Apply every relation once in canonical row order."""

        def apply_relation(
            row: jnp.ndarray,
            state: tuple[jnp.ndarray, jnp.ndarray],
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            current, consistent = state
            members = relations.cell_membership[row] & plan.physical.cell_valid
            relation_mask = relations.identity_masks[row]
            possible = members & ((current & relation_mask) != 0)
            definite = possible & ((current & ~relation_mask) == 0)
            possible_count = jnp.sum(possible, dtype=jnp.int8)
            definite_count = jnp.sum(definite, dtype=jnp.int8)
            applies = relations.valid[row]
            row_consistent = (definite_count <= relations.maximum_counts[row]) & (
                possible_count >= relations.minimum_counts[row]
            )
            force_out = applies & (definite_count == relations.maximum_counts[row])
            force_in = applies & (possible_count == relations.minimum_counts[row])
            uncertain = possible & ~definite
            narrowed = jnp.where(
                uncertain & force_out,
                current & ~relation_mask,
                current,
            )
            narrowed = jnp.where(
                uncertain & force_in,
                narrowed & relation_mask,
                narrowed,
            )
            return narrowed, consistent & (~applies | row_consistent)

        return jax.lax.fori_loop(
            0,
            relations.valid.size,
            apply_relation,
            (domains, jnp.asarray(True, dtype=jnp.bool_)),
        )

    def condition(
        state: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> jnp.ndarray:
        iteration, _, consistent, changed = state
        return (iteration < MAX_HAND_SIZE * NUM_IDENTITIES) & consistent & changed

    def body(
        state: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        iteration, domains, consistent, _ = state
        narrowed, rows_consistent = apply_pass(domains)
        nonempty = jnp.all(jnp.where(plan.physical.cell_valid, narrowed != 0, True))
        return (
            iteration + jnp.int32(1),
            narrowed,
            consistent & rows_consistent & nonempty,
            jnp.any(narrowed != domains),
        )

    _, narrowed, consistent, _ = jax.lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            identity_masks,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return narrowed, consistent


def _supported_identity_masks(
    identity_masks: jnp.ndarray,
    plan: SolverPlan,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Retain exactly the identity edges with one complete matching witness."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity_axis)
    cell_axis = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)

    def support_cell(cell: jnp.ndarray) -> jnp.ndarray:
        """Return the supported identity mask for one symbolic cell."""

        def support_identity(identity: jnp.ndarray) -> jnp.ndarray:
            bit = identity_bits[identity]
            edge_present = plan.physical.cell_valid[cell] & (
                (identity_masks[cell] & bit) != 0
            )
            forced = identity_masks.at[cell].set(bit)
            forced, cardinalities_hold = _propagate_cardinalities(forced, plan)
            matching_holds = matching_feasible(
                forced,
                plan.physical.cell_valid,
                plan.physical.remaining_identity_counts,
            )
            return jnp.where(
                edge_present & cardinalities_hold & matching_holds,
                bit,
                jnp.uint32(0),
            )

        return jnp.bitwise_or.reduce(jax.vmap(support_identity)(identity_axis))

    supported = jax.vmap(support_cell)(cell_axis)
    feasible = jnp.all(
        jnp.where(plan.physical.cell_valid, supported != 0, True)
    ) & matching_feasible(
        supported,
        plan.physical.cell_valid,
        plan.physical.remaining_identity_counts,
    )
    return supported, feasible


def _fold_feasible_worlds(
    plan: SolverPlan,
    *,
    exhaustive: bool,
) -> WorldFold | TrainingWorldFold:
    """Stream correlated semantic choices and physical witnesses into facts.

    The leading witness axis is ordered as query-false, then query-true.
    Supported identity masks are the union of exact support across those
    feasible semantic branches; no feasible-world table is retained.

    Args:
        plan: Action-local physical domains, semantic rows, and compiler-owned
            execution topology.
        exhaustive: Whether to continue after Violation is already immutable.

    Returns:
        Exact feasibility, support, query reductions, Justification Formula
        states, and at most one physical witness for each semantic branch.
    """

    query_id = plan.execution.search_order[0].astype(jnp.int32)
    dependency_query_id = plan.execution.query_dependency_order[0].astype(jnp.int32)
    safe_query_cell = jnp.clip(
        plan.query_cells[query_id].astype(jnp.int32), 0, MAX_HAND_SIZE - 1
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
            application_any_true,
            application_any_false,
            witness_valid,
            witnesses,
        ) = state
        choice = choice_id == 1
        relevant_applications = plan.execution.relevance_closure[query_id]
        active_applications = plan.applications.valid & relevant_applications
        application_values = jnp.where(
            plan.applications.query_ids == dependency_query_id,
            plan.applications.query_values == choice,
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
            ~plan.meaning_constraints.valid
            | ~incident_constraints
            | (
                (true_counts >= plan.meaning_constraints.minimum_counts)
                & (true_counts <= plan.meaning_constraints.maximum_counts)
            )
        )
        semantic_domain = jnp.where(
            choice,
            plan.query_identity_masks[query_id],
            ~plan.query_identity_masks[query_id],
        )
        narrowed = plan.physical.identity_masks.at[safe_query_cell].set(
            plan.physical.identity_masks[safe_query_cell] & semantic_domain
        )
        narrowed, cardinalities_hold = _propagate_cardinalities(narrowed, plan)
        supported, support_holds = _supported_identity_masks(narrowed, plan)
        witness_holds, witness = matching_solution(
            supported,
            plan.physical.cell_valid,
            plan.physical.remaining_identity_counts,
        )
        world_feasible = (
            plan.active
            & meanings_hold
            & plan.physical.fixed_evidence_feasible
            & query_valid
            & cardinalities_hold
            & support_holds
            & witness_holds
        )
        supported_union |= jnp.where(
            world_feasible,
            supported,
            jnp.uint32(0),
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
            application_any_true | (world_feasible & application_values),
            application_any_false
            | (world_feasible & active_applications & ~application_values),
            witness_valid,
            witnesses,
        )

    initial_fold = (
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.zeros_like(plan.physical.identity_masks),
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.zeros_like(plan.applications.valid),
        jnp.zeros_like(plan.applications.valid),
        jnp.zeros((2,), dtype=jnp.bool_),
        jnp.full((2, MAX_HAND_SIZE), -1, dtype=jnp.int8),
    )

    def continue_training(state: tuple[jnp.ndarray, ...]) -> jnp.ndarray:
        """Continue until exhausted or a Violation witness is final."""

        choice_id, _, _, _, false_feasible, *_ = state
        return (
            plan.active
            & (choice_id < 2)
            & (plan.exhaustive_training | ~false_feasible)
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
        worlds_visited = jnp.where(plan.active, jnp.int8(2), jnp.int8(0))
    else:
        training_state = jax.lax.while_loop(
            continue_training,
            fold_choice,
            (jnp.asarray(0, dtype=jnp.int8), *initial_fold),
        )
        worlds_visited, *fold_state = training_state

    (
        feasible,
        supported,
        query_possible,
        false_feasible,
        application_any_true,
        application_any_false,
        witness_valid,
        witnesses,
    ) = fold_state
    if not exhaustive:
        # The false branch is visited first because one feasible non-playable
        # world makes Violation immutable. Training retains only the facts that
        # determine its public pair; exhaustive support and witnesses belong to
        # the profiler projection.
        return TrainingWorldFold(
            feasible=feasible,
            false_feasible=false_feasible,
            supported_identity_masks=supported,
            query_known=feasible & ~false_feasible,
            worlds_visited=worlds_visited,
        )

    query_known = feasible & ~false_feasible
    application_states = jnp.where(
        application_any_true & application_any_false,
        int(ConventionApplicationState.UNRESOLVED),
        jnp.where(
            application_any_true,
            int(ConventionApplicationState.TRUE),
            int(ConventionApplicationState.FALSE),
        ),
    ).astype(jnp.int8)
    safe_application_ids = jnp.clip(
        plan.justifications.application_ids.astype(jnp.int32),
        0,
        plan.applications.valid.size - 1,
    )
    justification_states = jnp.where(
        plan.justifications.valid,
        application_states[safe_application_ids],
        jnp.int8(int(ConventionApplicationState.FALSE)),
    )
    return WorldFold(
        feasible=feasible,
        supported_identity_masks=supported,
        query_possible=query_possible,
        query_known=query_known,
        justification_states=justification_states,
        worlds_visited=worlds_visited,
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
