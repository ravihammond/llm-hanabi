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
        every_world_unlicensed_play: Whether every feasible world is unlicensed.
    """

    feasible: jnp.ndarray
    every_world_unlicensed_play: jnp.ndarray


def fold_feasible_worlds(plan: SolverPlan) -> WorldFold:
    """Fold exact identity-quotient assignments without copy permutations."""

    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.asarray(1, dtype=jnp.uint32), identity_axis)
    cell_bits = jnp.left_shift(
        jnp.asarray(1, dtype=jnp.uint8),
        jnp.arange(MAX_HAND_SIZE, dtype=jnp.uint8),
    )
    eligible_cells = jnp.sum(
        jnp.where(
            plan.physical.cell_valid[:, None]
            & ((plan.physical.identity_masks[:, None] & identity_bits[None, :]) != 0),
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
        (eligible_cells, plan.physical.remaining_identity_counts),
    )
    required_cells = jnp.sum(
        jnp.where(plan.physical.cell_valid, cell_bits, jnp.uint8(0)),
        dtype=jnp.uint8,
    )
    feasible = (
        plan.active & plan.physical.fixed_evidence_feasible & reachable[required_cells]
    )
    return WorldFold(
        feasible=feasible,
        every_world_unlicensed_play=feasible & plan.unlicensed_play,
    )
