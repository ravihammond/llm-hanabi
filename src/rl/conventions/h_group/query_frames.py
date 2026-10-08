# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep original matching witnesses attached to semantic query geometry."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import promise_frames


class MatchingQuery(NamedTuple):
    """Reference original matching frames with additional local restrictions.

    Attributes:
        coordinates: Original game/variant pairs [..., 2].
        owner: Absolute modeled owners on the query's leading axes.
        domains: Restricted domains in outer-first matching order [..., C].
        valid: Original occupied hidden-card positions [..., C].
        capacities: Original physical-copy capacities [..., 25].
        feasible: Enabled original frame feasibility, before query restriction.
        matching: Original complete assignment retained as a witness preference
            [..., C]. Its validity is rechecked against any new restrictions.
    """

    coordinates: jax.Array
    owner: jax.Array
    domains: jax.Array
    valid: jax.Array
    capacities: jax.Array
    feasible: jax.Array
    matching: jax.Array


class PreparedQuery(NamedTuple):
    """Keep matching geometry paired with its original repair witness.

    Attributes:
        frame: Original physical geometry with the query's restrictions.
        witness: Original assignment and feasibility in matching frame order.
    """

    frame: promise_frames.AssignmentFrames
    witness: copy_grounding.GroundedDomains


def publicly_useful_bits(program, coordinates):
    """Read public usefulness at each query's original game boundary.

    Args:
        program: Shared public facts, or None for a standalone matching problem.
        coordinates: Original game and variant pairs with shape [..., 2].

    Returns:
        Live identity masks on the query axes. Standalone problems leave all
        identities useful unless their caller supplies public constraints.
    """
    # Query expansion can repeat games in any order; follow their saved origin.
    if program is None:
        return jnp.full(coordinates.shape[:-1], hsm_types.FULL_IDENTITY_MASK)
    return ~program.unreachable[coordinates[..., 0]] & hsm_types.FULL_IDENTITY_MASK


def prepare_query(bank, query):
    """Prepare one observer-owner request in canonical frame order.

    Args:
        bank: Selected original constraint bank.
        query: Aligned domains, capacities, coordinates, and original witness.

    Returns:
        Matching geometry paired with its original repair evidence.
    """
    # Both hidden hands belong to the same original observer membership.
    outer = jnp.maximum(bank.variant_outer[0, 0], 0)
    frame = promise_frames.AssignmentFrames(
        query.domains[None, None, None], query.valid[None, None, None],
        query.capacities[None, None, None],
        bank.hand_card_ids[0, outer][None, None, None],
        bank.hand_card_ids[0, query.owner][None, None, None],
        (outer != query.owner)[None, None, None],
    )
    witness = copy_grounding.GroundedDomains(
        frame.domains, query.feasible[None, None, None],
        query.matching[None, None, None],
    )
    return PreparedQuery(frame, witness)


def select_query(frames, witness, coordinates):
    """Select one original frame and its witness with identical coordinates.

    Args:
        frames: Original assignment geometry on game, observer, and owner axes.
        witness: Original matching evidence on the same axes.
        coordinates: Scalar game, observer, and owner indices.

    Returns:
        Selected geometry and witness retaining singleton matching axes.
    """
    # A single tree selection keeps card geometry and saved assignments aligned.
    return jax.tree.map(
        lambda value: value[coordinates][None, None, None],
        PreparedQuery(frames, witness),
    )


def saved_query(grounding, role, owner):
    """Read one role's complete original request without detaching its witness.

    Args:
        grounding: Saved geometry, witness fields, and original coordinates.
        role: Observer, subject, or recipient field prefix.
        owner: Absolute modeled owners aligned with the saved fields.

    Returns:
        An unrestricted original query ready for local domain restrictions.
    """
    # Read every field from the same role before callers restrict its domains.
    return MatchingQuery(
        grounding.query_coordinates, owner,
        *(getattr(grounding, role + "_" + field) for field in
          ("domains", "valid", "capacities", "feasible", "matching")),
    )


def expand_query(query, shape):
    """Repeat original query evidence across additional restriction axes.

    Args:
        query: Original request with consistent leading axes.
        shape: Expanded leading shape, beginning with the original leading axes.

    Returns:
        The paired query fields broadcast over the additional query positions.
    """
    # Every restriction starts with the same original frame and complete witness.
    leading = query.feasible.shape
    return jax.tree.map(
        lambda value: jnp.broadcast_to(
            value.reshape(leading + (1,) * (len(shape) - len(leading))
                          + value.shape[len(leading):]),
            shape + value.shape[len(leading):],
        ), query,
    )


def _outer_first(values, distinct):
    """Restore canonical frame order from actor-first card arrays.

    Args:
        values: Card fields [N, ..., 2H] with actor positions first.
        distinct: Whether actor and outer observer differ [N].

    Returns:
        The same fields with outer-observer positions first.
    """
    # Equal owners already use only the first hand and need no permutation.
    hand_size = values.shape[-1] // 2
    swapped = jnp.concatenate(
        (values[..., hand_size:], values[..., :hand_size]), axis=-1
    )
    applies = distinct.reshape(distinct.shape + (1,) * (values.ndim - 1))
    return jnp.where(applies, swapped, values)


def actor_query(grounding, actor, outer, domains, active, baseline):
    """Align actor-first restrictions with the original canonical witness.

    Args:
        grounding: Original canonical subject witness and shared references.
        actor: Absolute acting seats [N].
        outer: Original outer-observer seats [N].
        domains: Actor-first restricted domains [N, Q, C].
        active: Enabled exclusion queries [N, Q].
        baseline: Ordinary actor-first repair of the same exclusions.

    Returns:
        Restricted query and ordinary baseline in canonical outer-first order.
    """
    # Saved subject validity and matching are already in canonical frame order.
    distinct = actor != outer
    query = expand_query(saved_query(grounding, "subject", actor), active.shape)
    query = query._replace(domains=_outer_first(domains, distinct), feasible=active)
    ordinary = copy_grounding.GroundedDomains(
        _outer_first(baseline.identity_masks, distinct), baseline.feasible,
        _outer_first(baseline.matching, distinct),
    )
    return query, ordinary
