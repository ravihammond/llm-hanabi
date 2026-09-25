# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check response evidence against complete existing clue explanations."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import semantic_queries


def _response_support(state, views, supporting, game, variant):
    """Repair one observer's full explanation of the original response.

    Args:
        state: Original shared constraint bank.
        views: Original observer-safe actor matching witnesses.
        supporting: Prescriptions explaining this response, shaped [B, V, R].
        game: Original game index.
        variant: Original observer variant index.

    Returns:
        Supported routes, feasible first-witness groups, and query overflow.
    """
    # The actor frame hides both hands that cannot supply evidence for this play.
    bank = grouped_grounding.select_query_bank(state, game, variant)
    grounding = views.grounding
    owner = views.subject_player[game, variant]
    frame = semantic_queries._query_frame(
        bank, owner, grounding.subject_domains[game, variant],
        grounding.subject_valid[game, variant],
        grounding.subject_capacities[game, variant],
    )
    literal = copy_grounding.GroundedDomains(
        frame.domains,
        grounding.subject_feasible[game, variant][None, None, None],
        grounding.subject_matching[game, variant][None, None, None],
    )

    # Every response-bearing group must choose a whole alternative. Otherwise
    # an unselected sibling could incorrectly provide the response's witness.
    supports = supporting[game, variant]
    keys = group_choices.group_keys(bank)[0]
    separate = mask_reductions.lookup(keys, supports.astype(jnp.uint32), keys) != 0
    result, witnesses = grouped_grounding.repair_query_frame(
        bank, frame, literal, grounding.program.physical[game][None],
        grounding.program.unreachable[game][None], owner,
        forced_routes=separate, supporting_routes=supports,
    )
    representatives, _ = group_choices._group_counts(
        keys, supports, supports, jnp.ones_like(keys)
    )
    return result.focus_masks != 0, witnesses & representatives, result.overflow


def supported_explanations(state, views, supporting, enabled):
    """Retain only routes belonging to complete explanations of the response.

    Args:
        state: Original shared route and fact bank.
        views: Original complete observer cohort and matching frames.
        supporting: Ready prescriptions of the successful response [B, V, R].
        enabled: Observers needing response inference, shaped [B, V].

    Returns:
        Compatible routes and first-witness groups [B, V, R], followed by
        query overflow [B, V].
    """
    # Most actions have no demonstrated blind response and need no extra repair.
    variants = enabled.shape[1]
    unchanged = jnp.ones(state.route_identity_mask.shape[1:], dtype=jnp.bool_)

    def visit(index):
        """Visit one original observer only when response inference is needed.

        Args:
            index: Flattened original game and variant coordinate.

        Returns:
            Route support, first-witness groups, and explicit query overflow.
        """
        # A scalar branch avoids expanding the route bank across observers.
        game, variant = index // variants, index % variants
        return jax.lax.cond(
            enabled[game, variant],
            lambda: _response_support(state, views, supporting, game, variant),
            lambda: (unchanged, jnp.zeros_like(unchanged), jnp.asarray(False)),
        )

    supported, witnesses, overflow = jax.lax.map(visit, jnp.arange(enabled.size))
    shape = enabled.shape + unchanged.shape
    return supported.reshape(shape), witnesses.reshape(shape), overflow.reshape(enabled.shape)
