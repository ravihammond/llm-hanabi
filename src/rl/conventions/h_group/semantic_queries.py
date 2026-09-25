# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Apply additional restrictions to complete retained Clue Group choices.

Only original game/variant coordinates accompany action rows. The Route bank
remains shared, and every conditional query uses the same compiler and matching
repair as boundary projection.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import promise_frames


def _query_frame(bank, owner, domains, valid, capacities):
    """Build one original observer/owner frame in canonical matching order.

    Args:
        bank: One-game constraint bank with one original membership selected.
        owner: Absolute modeled-owner seat for this query.
        domains: Additional restricted identity domains [C].
        valid: Original occupied hidden-card positions [C].
        capacities: Original physical-copy capacities [25].

    Returns:
        AssignmentFrames with singleton game, variant, and owner axes.
    """
    # Equal owners share the first hand; validity disables the duplicate half.
    outer = jnp.maximum(bank.variant_outer[0, 0], 0)
    return promise_frames.AssignmentFrames(
        domains[None, None, None],
        valid[None, None, None],
        capacities[None, None, None],
        bank.hand_card_ids[0, outer][None, None, None],
        bank.hand_card_ids[0, owner][None, None, None],
        (outer != owner)[None, None, None],
    )


class MatchingQuery(NamedTuple):
    """Reference original matching frames with additional local restrictions.

    Attributes:
        coordinates: Original game/variant pairs [..., 2].
        owner: Absolute modeled owners on the query's leading axes.
        domains: Restricted domains in outer-first matching order [..., C].
        valid: Original occupied hidden-card positions [..., C].
        capacities: Original physical-copy capacities [..., 25].
        feasible: Enabled original frame feasibility, before query restriction.
        matching: Original assignment used only as a repair seed [..., C].
    """

    coordinates: jax.Array
    owner: jax.Array
    domains: jax.Array
    valid: jax.Array
    capacities: jax.Array
    feasible: jax.Array
    matching: jax.Array


def conditional_query_mask(program, coordinates):
    """Identify original query rows that require complete retained group repair.

    Args:
        program: Shared retained constraint bank, or None for ordinary matching.
        coordinates: Original game and observer indices shaped [..., 2].

    Returns:
        Conditional-group flags with the query coordinates' leading shape.
    """
    # All query consumers use the same original memberships and dependency rule.
    if program is None:
        return jnp.zeros(coordinates.shape[:-1], jnp.bool_)
    state = program.state
    memberships = observer_state.variant_membership(
        state.route_variant_bits, state.variant_outer.shape[1]
    )
    conditional = jnp.any(
        group_choices.conditional_membership(state, memberships), axis=-1
    )
    return conditional[coordinates[..., 0], coordinates[..., 1]]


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


def _repair_query(program, query, *, feasibility_only=False):
    """Repair one restricted frame through every retained explanation.

    Args:
        program: Shared original Route, fact, and visible-card bank.
        query: One scalar matching query in canonical frame order.
        feasibility_only: Static request for existence without a support union.

    Returns:
        Grounded support or Boolean feasibility, followed by traversal overflow.
    """
    # All retained groups see the additional restriction in the same matching.
    game, variant = query.coordinates
    bank = grouped_grounding.select_query_bank(program.state, game, variant)
    frame = _query_frame(
        bank, query.owner, query.domains, query.valid, query.capacities
    )
    literal = copy_grounding.GroundedDomains(
        frame.domains,
        query.feasible[None, None, None],
        query.matching[None, None, None],
    )
    result = grouped_grounding.repair_query_frame(
        bank, frame, literal, program.physical[game][None],
        program.unreachable[game][None], query.owner,
        feasibility_only=feasibility_only,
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

    def repair(row):
        """Visit an enabled original frame without expanding its Route bank.

        Args:
            row: Flattened matching query index.

        Returns:
            Complete matching support and capacity status for this query.
        """
        # Native membership flags are shared across all action/query dimensions.
        selected = jax.tree.map(lambda value: value[row], flattened)
        unchanged = jax.tree.map(lambda value: value[row], ordinary)
        return jax.lax.cond(
            required[row],
            lambda: _repair_query(program, selected, feasibility_only=feasibility_only),
            lambda: (unchanged, jnp.asarray(False)),
        )

    repaired = jax.lax.cond(
        jnp.any(required),
        lambda: jax.lax.map(repair, jnp.arange(size)),
        lambda: (ordinary, jnp.zeros((size,), dtype=jnp.bool_)),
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
    query = MatchingQuery(
        grounding.query_coordinates, owner, domains,
        grounding.recipient_valid, grounding.recipient_capacities,
        grounding.recipient_feasible & active, grounding.recipient_matching,
    )
    return repair_queries(grounding.program, query, baseline)


def _outer_first(values, distinct):
    """Restore canonical frame order from actor-first card arrays.

    Args:
        values: Card fields [N, ..., 2H] with actor positions first.
        distinct: Whether actor and outer observer differ [N].

    Returns:
        The same fields with outer-observer positions first.
    """
    # Equal owners already use only the first hand and require no permutation.
    hand_size = values.shape[-1] // 2
    swapped = jnp.concatenate(
        (values[..., hand_size:], values[..., :hand_size]), axis=-1
    )
    applies = distinct.reshape(distinct.shape + (1,) * (values.ndim - 1))
    return jnp.where(applies, swapped, values)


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
    distinct = actor != outer

    def expand(value):
        """Repeat one saved witness field across its identity-removal queries.

        Args:
            value: Original witness field with leading row axis N.

        Returns:
            The same field repeated over the Q query positions.
        """
        # Each exclusion starts from the same original copy and frame facts.
        return jnp.broadcast_to(value[:, None], active.shape + value.shape[1:])

    query = MatchingQuery(
        expand(grounding.query_coordinates), expand(actor),
        _outer_first(domains, distinct), expand(grounding.subject_valid),
        expand(grounding.subject_capacities), active,
        expand(grounding.subject_matching),
    )
    ordinary = copy_grounding.GroundedDomains(
        _outer_first(baseline.identity_masks, distinct), baseline.feasible,
        _outer_first(baseline.matching, distinct),
    )
    return repair_queries(
        grounding.program, query, ordinary, feasibility_only=True
    )
