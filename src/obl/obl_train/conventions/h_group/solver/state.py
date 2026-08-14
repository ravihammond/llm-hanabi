"""Maintain exact Decision domains and derived Guard status during search.

Solver states are immutable fixed-shape JAX values. Initialization, narrowing,
and restoration recompute dependent Guards while preserving the parent state
needed for deterministic depth-first backtracking.
"""

from __future__ import annotations

from enum import IntEnum

import jax.numpy as jnp
from flax import struct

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


class GuardStatus(IntEnum):
    """Exact status of a guard under current decision domains."""

    IMPOSSIBLE = -1
    UNRESOLVED = 0
    TRUE = 1


@struct.dataclass
class SolverState:
    """Explicitly threaded monotone state for one exact search node.

    Attributes:
        decision_domains: Current allowed-value masks for every Decision row.
        guard_status: Current three-valued status for every Guard row.
        consistent: Whether all narrowing performed at this node is consistent.
    """

    decision_domains: jnp.ndarray
    guard_status: jnp.ndarray
    consistent: jnp.ndarray


def _guard_statuses(
    program: GuardedTemporalConstraintProgram,
    decision_domains: jnp.ndarray,
) -> jnp.ndarray:
    """Classify all guards from the complete referenced decision domains."""

    decision_ids = program.guards.decision_id
    safe_decisions = jnp.maximum(decision_ids, 0)
    domains = decision_domains[safe_decisions]
    allowed = program.guards.allowed_value_mask
    supported = domains & allowed
    resolved_true = (domains != 0) & ((domains & ~allowed) == 0)
    status = jnp.where(
        supported == 0,
        int(GuardStatus.IMPOSSIBLE),
        jnp.where(
            resolved_true,
            int(GuardStatus.TRUE),
            int(GuardStatus.UNRESOLVED),
        ),
    )
    return jnp.where(
        program.guards.valid,
        status,
        int(GuardStatus.UNRESOLVED),
    ).astype(jnp.int8)


def initialize_solver_state(
    program: GuardedTemporalConstraintProgram,
) -> SolverState:
    """Initialize one immutable root search node from compiled decisions.

    Args:
        program: Compiled Guarded Temporal Constraint Program.

    Returns:
        The root Solver State with all guards classified.
    """

    domains = program.decisions.domain_mask
    consistent = jnp.all(jnp.where(program.decisions.valid, domains != 0, True))
    return SolverState(
        decision_domains=domains,
        guard_status=_guard_statuses(program, domains),
        consistent=consistent,
    )


def _restore_solver_state(
    program: GuardedTemporalConstraintProgram,
    decision_domains: jnp.ndarray,
) -> SolverState:
    """Restore a checkpoint and conservatively reschedule dependent work.

    Guard status and domain consistency are materialized search state, so they
    are rebuilt immediately. All remaining propagator families are stateless:
    Knowledge Queries, identity/cardinality relations, provenance, licenses,
    verification, and output reducers reread these restored domains when the
    residual is evaluated. Recomputing from the checkpoint therefore avoids
    carrying any child-derived state into a sibling.
    """

    return SolverState(
        decision_domains=decision_domains,
        guard_status=_guard_statuses(program, decision_domains),
        consistent=jnp.all(
            jnp.where(program.decisions.valid, decision_domains != 0, True)
        ),
    )


def narrow_decision(
    state: SolverState,
    program: GuardedTemporalConstraintProgram,
    decision_id: jnp.ndarray,
    allowed_value_mask: jnp.ndarray,
) -> SolverState:
    """Return a child node narrowed by an assumption, preserving the parent.

    Args:
        state: Parent Solver State.
        program: Compiled Guarded Temporal Constraint Program.
        decision_id: Decision row to narrow.
        allowed_value_mask: Values retained by the child assumption.

    Returns:
        A new child Solver State; the parent remains unchanged.
    """

    safe_decision = jnp.maximum(decision_id, 0)
    narrowed = state.decision_domains[safe_decision] & allowed_value_mask.astype(
        jnp.uint32
    )
    domains = state.decision_domains.at[safe_decision].set(narrowed)
    child = _restore_solver_state(program, domains)
    return child.replace(consistent=state.consistent & child.consistent)
