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
from .plan import SolverPlan

_CELL_SUBSET_COUNT = 1 << MAX_HAND_SIZE
_CELL_SUBSETS = jnp.arange(_CELL_SUBSET_COUNT, dtype=jnp.uint8)
_CELL_SUBSET_SIZES = jnp.asarray(
    tuple(subset.bit_count() for subset in range(_CELL_SUBSET_COUNT)),
    dtype=jnp.int8,
)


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
    """

    feasible: jnp.ndarray
    supported_identity_masks: jnp.ndarray
    query_possible: jnp.ndarray
    query_known: jnp.ndarray


def _matching_feasible(
    identity_masks: jnp.ndarray,
    cell_valid: jnp.ndarray,
    remaining_identity_counts: jnp.ndarray,
) -> jnp.ndarray:
    """Return whether one complete identity-capacity matching exists."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.asarray(1, dtype=jnp.uint32), identity_axis)
    cell_bits = jnp.left_shift(
        jnp.asarray(1, dtype=jnp.uint8),
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.uint8),
    )
    eligible_cells = jnp.sum(
        jnp.where(
            cell_valid[:, None]
            & ((identity_masks[:, None] & identity_bits[None, :]) != 0),
            cell_bits[:, None],
            jnp.uint8(0),
        ),
        axis=0,
        dtype=jnp.uint8,
    )
    state_axis = _CELL_SUBSETS[:, None]
    chosen_axis = _CELL_SUBSETS[None, :]
    disjoint = (state_axis & chosen_axis) == 0
    target_states = state_axis | chosen_axis

    # A state bit records a cell already assigned by earlier identities. For one
    # normalized identity, choose any eligible unassigned cell subset no larger
    # than its multiplicity; equivalent physical copies never enter the state.
    def assign_identity(
        reachable: jnp.ndarray,
        inputs: tuple[jnp.ndarray, ...],
    ) -> tuple[jnp.ndarray, None]:
        """Advance reachable assigned-cell subsets for one identity."""

        eligible, copies = inputs
        chosen_allowed = ((chosen_axis & ~eligible) == 0) & (
            _CELL_SUBSET_SIZES[None, :] <= copies
        )
        transitions = reachable[:, None] & disjoint & chosen_allowed
        next_reachable = (
            jnp.zeros((_CELL_SUBSET_COUNT,), dtype=jnp.uint8)
            .at[target_states.reshape(-1)]
            .max(transitions.reshape(-1).astype(jnp.uint8))
            .astype(jnp.bool_)
        )
        return next_reachable, None

    reachable, _ = jax.lax.scan(
        assign_identity,
        jnp.arange(_CELL_SUBSET_COUNT, dtype=jnp.uint8) == 0,
        (eligible_cells, remaining_identity_counts),
    )
    required_cells = jnp.sum(
        jnp.where(cell_valid, cell_bits, jnp.uint8(0)),
        dtype=jnp.uint8,
    )
    return reachable[required_cells]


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
            matching_holds = _matching_feasible(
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
    ) & _matching_feasible(
        supported,
        plan.physical.cell_valid,
        plan.physical.remaining_identity_counts,
    )
    return supported, feasible


def fold_feasible_worlds(plan: SolverPlan) -> WorldFold:
    """Fold exact support and knowledge without distinguishable-copy worlds."""

    domains, cardinalities_hold = _propagate_cardinalities(
        plan.physical.identity_masks,
        plan,
    )
    supported, matching_holds = _supported_identity_masks(domains, plan)
    feasible = (
        plan.active
        & plan.physical.fixed_evidence_feasible
        & cardinalities_hold
        & matching_holds
    )
    supported = jnp.where(feasible, supported, jnp.uint32(0))
    safe_query_cell = jnp.clip(plan.query_cell, 0, MAX_HAND_SIZE - 1)
    query_domain = supported[safe_query_cell]
    query_valid = plan.physical.cell_valid[safe_query_cell]
    query_possible = (
        feasible & query_valid & ((query_domain & plan.query_identity_mask) != 0)
    )
    query_known = (
        feasible & query_valid & ((query_domain & ~plan.query_identity_mask) == 0)
    )
    return WorldFold(
        feasible=feasible,
        supported_identity_masks=supported,
        query_possible=query_possible,
        query_known=query_known,
    )
