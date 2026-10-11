# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Apply additional restrictions to complete retained Clue Group choices.

Only original game/variant coordinates accompany action rows. The Route bank
remains shared, and every conditional query uses the same compiler and matching
repair as boundary projection.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group.grouped_query_cache import QueryDemand
from rl.conventions.h_group import grounding_batches
from rl.conventions.h_group import identity_relationships
from rl.conventions.h_group import query_frames


def conditional_query_mask(program, coordinates):
    """Identify query rows needing joint Route or retained-relationship repair.

    Args:
        program: Shared retained constraint bank, or None for ordinary matching.
        coordinates: Original game and observer indices shaped [..., 2].

    Returns:
        Joint-repair flags with the query coordinates' leading shape.
    """
    # All query consumers use the same original memberships and dependency rule.
    if program is None:
        return jnp.zeros(coordinates.shape[:-1], jnp.bool_)
    state = program.state
    conditional = group_choices.pending_membership_union(state, state.route_variant_bits)
    observer_bit = jnp.left_shift(jnp.uint32(1), coordinates[..., 1].astype(jnp.uint32))
    # An OR may leave every marginal unchanged; extra exclusions must still
    # satisfy its original relationship in the same complete assignment.
    game, variant = coordinates[..., 0], coordinates[..., 1]
    outer = state.variant_outer[game, variant]
    seat_bit = jnp.uint32(1) << jnp.maximum(outer, 0).astype(jnp.uint32)
    relations = identity_relationships.observer_bits(state)[game] & seat_bit
    return ((conditional[game] & observer_bit) != 0) | ((outer >= 0) & (relations != 0))


def ordinary_query_feasibility(grounding, applies, feasible):
    """Skip an ordinary baseline only where exact group repair replaces it.

    Args:
        grounding: Original shared program and query coordinates.
        applies: Rows whose consumer replaces the entire ordinary baseline.
        feasible: Original baseline feasibility, before any work is skipped.

    Returns:
        Feasibility enabling only baseline results that their consumer will use.
    """
    # The original query and its witness remain untouched for complete repair.
    if grounding.program is None:
        return feasible
    conditional = conditional_query_mask(grounding.program, grounding.query_coordinates)
    return feasible & ~(applies & conditional)


def _repair_query(program, query, *, feasibility_only, self_hand_size, self_question):
    """Repair one restricted frame through every retained explanation.

    Args:
        program: Shared original Route, fact, and visible-card bank.
        query: One scalar matching query in canonical frame order.
        feasibility_only: Static request for existence without a support union.
        self_hand_size: Static real-hand width for the shared query family.
        self_question: Shared phase selecting SELF or foreign numerical geometry.

    Returns:
        Grounded support or Boolean feasibility, followed by traversal overflow.
    """
    # All retained groups see the additional restriction in the same matching.
    game, variant = query.coordinates
    bank = grouped_grounding.select_query_bank(program.state, game, variant)
    prepared = query_frames.prepare_query(bank, query)
    result = grouped_grounding.repair_query_frame(
        bank, prepared.frame, prepared.witness, program.physical[game][None],
        program.unreachable[game][None], query.owner,
        demand=QueryDemand.EXISTS if feasibility_only else QueryDemand.SELF_SUPPORT,
        self_hand_size=self_hand_size, self_question=self_question,
    )
    return result if feasibility_only else (result.grounding, result.overflow)


def repair_queries(program, query, baseline, *, feasibility_only=False):
    """Repair restricted original frames while keeping the Route bank shared.

    Args:
        program: Original constraint bank, or None for plain standalone frames.
        query: MatchingQuery on any consistent leading query coordinates.
        baseline: Inexpensive ordinary matching for those same restrictions.
        feasibility_only: Static request for existence without a support union.

    Returns:
        GroundedDomains and overflow by default. With feasibility_only true,
        Boolean feasibility and overflow on the original query leading axes.
    """
    # Unconditional frames reuse their inexpensive matching result unchanged.
    ordinary = baseline.feasible if feasibility_only else baseline
    if program is None:
        return ordinary, jnp.zeros_like(baseline.feasible)
    shape = query.feasible.shape
    size = query.feasible.size
    flattened = jax.tree.map(
        lambda value: value.reshape((size,) + value.shape[len(shape):]), query
    )
    ordinary = jax.tree.map(
        lambda value: value.reshape((size,) + value.shape[len(shape):]), ordinary
    )
    required = conditional_query_mask(program, flattened.coordinates) & flattened.feasible

    def repair(row, *, self_hand_size, self_question):
        """Visit an enabled original frame without expanding its Route bank.

        Args:
            row: Flattened matching query index.
            self_hand_size: Static real-hand width for the shared query family.
            self_question: Hand phase shared by every mapped game.

        Returns:
            Complete matching support and capacity status for this query.
        """
        # The schedule visits only enabled rows; the retained bank remains shared.
        selected = jax.tree.map(lambda value: value[row], flattened)
        return _repair_query(
            program, selected, feasibility_only=feasibility_only, self_hand_size=self_hand_size,
            self_question=self_question,
        )

    coordinates = flattened.coordinates
    outer = program.state.variant_outer[coordinates[:, 0], coordinates[:, 1]]
    repaired = grounding_batches.map_query_families(
        repair, required, flattened.owner == outer,
        (ordinary, jnp.zeros((size,), dtype=jnp.bool_)),
        hand_size=program.state.hand_card_ids.shape[-1],
    )
    return jax.tree.map(
        lambda value: value.reshape(shape + value.shape[1:]), repaired
    )


def repair_recipient(grounding, owner, domains, active, baseline):
    """Repair literal recipient restrictions against retained relationships.

    Args:
        grounding: Selected recipient witness and shared constraint references.
        owner: Absolute recipient seats [N].
        domains: Restricted recipient-frame identity domains [N, C].
        active: Enabled literal clue queries [N].
        baseline: Inexpensive ordinary matching result for the same query.

    Returns:
        GroundedDomains and overflow [N]; unconditional rows reuse baseline.
    """
    # The same query representation also serves guard and exclusion checks.
    query = query_frames.saved_query(grounding, "recipient", owner)._replace(
        domains=domains, feasible=grounding.recipient_feasible & active,
    )
    return repair_queries(grounding.program, query, baseline)


def actor_exclusions(grounding, actor, outer, domains, active, baseline):
    """Check identity exclusions against every retained actor-frame explanation.

    Args:
        grounding: Original canonical subject witness and shared references.
        actor: Absolute acting seats [N].
        outer: Original outer-observer seats [N].
        domains: Actor-first restricted domains [N, Q, C].
        active: Enabled exclusion queries [N, Q].
        baseline: Ordinary actor-first repair of those same exclusions.

    Returns:
        Exact query feasibility and explicit overflow, each [N, Q].
    """
    # Keep coordinate and validity arrays aligned when restoring hidden hands.
    if grounding.program is None:
        return baseline.feasible, jnp.zeros_like(baseline.feasible)
    query, ordinary = query_frames.actor_query(
        grounding, actor, outer, domains, active, baseline,
    )
    return repair_queries(
        grounding.program, query, ordinary, feasibility_only=True
    )
