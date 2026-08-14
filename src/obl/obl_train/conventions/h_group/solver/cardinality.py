"""Propagate bounded identity cardinalities through exact solver domains.

Cardinality rows constrain how many referenced cards may match an identity
mask. The fixed-point reducer narrows domains monotonically and reports both
consistency and the number of passes executed under JAX control flow.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from ..replay.limits import MAX_CARDS, NUM_IDENTITIES, STANDARD_IDENTITY_COPY_COUNTS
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

from .predicates import _guard_is_true, _source_is_active
from .state import SolverState


def propagate_cardinalities(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    identity_domains: jnp.ndarray,
    state: SolverState,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Propagate exact lower and upper bounds to a monotone fixed point."""

    table = program.cardinalities
    member_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)

    def pass_once(propagation_state):
        """Apply every active cardinality row once to the current domains."""

        start_domains, start_consistent, _ = propagation_state

        def apply_row(index, row_state):
            """Narrow member domains when one cardinality bound becomes tight."""

            current_domains, current_consistent = row_state
            members = table.member_card_ids[index]
            member_valid = member_axis < table.member_count[index]
            safe_members = jnp.maximum(members, 0)
            member_domains = current_domains[safe_members]
            mask = table.identity_mask[index]
            possible = member_valid & ((member_domains & mask) != 0)
            definite = member_valid & ((member_domains & ~mask) == 0)
            possible_count = jnp.sum(possible, dtype=jnp.int32)
            definite_count = jnp.sum(definite, dtype=jnp.int32)
            applies = (
                table.valid[index]
                & (table.frame_id[index] == frame_id)
                & _guard_is_true(program, state.decision_domains, table.guard_id[index])
                & _source_is_active(program, state, table.source_id[index], frame_id)
            )
            row_consistent = (definite_count <= table.maximum_count[index]) & (
                possible_count >= table.minimum_count[index]
            )
            force_out = applies & (definite_count == table.maximum_count[index])
            force_in = applies & (possible_count == table.minimum_count[index])

            def update_member(member_index, domains):
                """Apply the current row's forced inclusion or exclusion to one card."""

                card = safe_members[member_index]
                old = domains[card]
                remove = force_out & possible[member_index] & ~definite[member_index]
                require = force_in & possible[member_index] & ~definite[member_index]
                narrowed = jnp.where(remove, old & ~mask, old)
                narrowed = jnp.where(require, narrowed & mask, narrowed)
                return lax.cond(
                    member_valid[member_index],
                    lambda value: value.at[card].set(narrowed),
                    lambda value: value,
                    domains,
                )

            current_domains = lax.fori_loop(
                0, MAX_CARDS, update_member, current_domains
            )
            current_consistent = current_consistent & (~applies | row_consistent)
            return current_domains, current_consistent

        next_domains, next_consistent = lax.fori_loop(
            0,
            table.count,
            apply_row,
            (start_domains, start_consistent),
        )
        changed = jnp.any(next_domains != start_domains)
        return next_domains, next_consistent, changed

    def condition(loop_state):
        """Continue while propagation changed a consistent bounded state."""

        iteration, _, consistent, changed = loop_state
        return (iteration < MAX_CARDS * NUM_IDENTITIES) & consistent & changed

    def body(loop_state):
        """Advance the monotone cardinality fixed point by one complete pass."""

        iteration, domains, consistent, _ = loop_state
        next_domains, next_consistent, changed = pass_once((domains, consistent, True))
        nonempty = jnp.all(domains != 0)
        return iteration + 1, next_domains, next_consistent & nonempty, changed

    passes, domains, consistent, _ = lax.while_loop(
        condition,
        body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            identity_domains,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return domains, consistent, passes
