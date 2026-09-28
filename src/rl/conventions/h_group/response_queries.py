# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check response evidence against complete existing clue explanations."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import group_choices
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import observer_state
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


def _deferred_support(state, views, eligible, played, game, variant):
    """Prove a deferred supplier in the original outer observer's own frame.

    Args:
        state: Original shared connection bank.
        views: Original literal matching witnesses and safe geometry.
        eligible: Successful prerequisite route flags [B, R].
        played: Acting seats and original played cards, each [B].
        game: Original game index.
        variant: Original observer variant index.

    Returns:
        Agreed original supplier bits [R] and explicit traversal overflow.
    """
    # Hide the observer's entire hand, using their own saved matching witness.
    bank = grouped_grounding.select_query_bank(state, game, variant)
    grounding = views.grounding
    owner = bank.variant_outer[0, 0]
    frame = semantic_queries._query_frame(
        bank, owner, grounding.observer_domains[game, variant],
        grounding.observer_valid[game, variant],
        grounding.observer_capacities[game, variant],
    )
    literal = copy_grounding.GroundedDomains(
        frame.domains,
        grounding.observer_feasible[game, variant][None, None, None],
        grounding.observer_matching[game, variant][None, None, None],
    )
    result = grouped_grounding.repair_query_frame(
        bank, frame, literal, grounding.program.physical[game][None],
        grounding.program.unreachable[game][None], owner,
        forced_routes=eligible[game],
        deferred_play=tuple(value[game] for value in played),
    )
    complete = result.grounding.feasible & ~result.overflow
    candidates = jnp.where(eligible[game] & complete, result.deferred_candidates, 0)
    return candidates, result.overflow


def deferred_suppliers(state, views, eligible, played):
    """Check complete explanations only for real deferred prerequisite plays.

    Args:
        state: Original shared routes and observer memberships.
        views: Original observer-safe boundary and saved matching witnesses.
        eligible: Original successful prerequisite route flags [B, R].
        played: Acting seats and original played card IDs, each [B].

    Returns:
        Agreed supplier bits [B, V, R] and proof overflow [B, V].
    """
    # Ordinary turns bypass the extra proof entirely, retaining no history.
    variants = views.variant_active.shape[1]
    enabled = views.variant_active & ~views.capacity_overflow
    enabled &= views.outer_observer != played[0][:, None]
    membership = observer_state.variant_membership(state.route_variant_bits, variants)
    enabled &= ~state.capacity_overflow[:, None] & jnp.any(
        membership & eligible[:, None], axis=-1
    )
    empty = jnp.zeros(state.route_identity_mask.shape[1:], jnp.uint8)

    def visit(index):
        """Read one original observer without copying the bank across variants.

        Args:
            index: Flattened original game and observer coordinate.

        Returns:
            This observer's compact supplier agreement and traversal overflow.
        """
        # Each scalar repair finishes before the next observer is considered.
        game, variant = index // variants, index % variants
        return jax.lax.cond(
            enabled[game, variant],
            lambda: _deferred_support(state, views, eligible, played, game, variant),
            lambda: (empty, jnp.asarray(False)),
        )

    def collect():
        """Complete supplier agreement only when an original play needs proof.

        Returns:
            Candidate agreement and overflow on original observer coordinates.
        """
        # Ordinary actions need neither observer visits nor consensus reduction.
        evidence, overflow = jax.lax.map(visit, jnp.arange(enabled.size))
        evidence = evidence.reshape(enabled.shape + empty.shape)
        agreed = _agreed_deferred_candidates(evidence, views)
        return agreed, overflow.reshape(enabled.shape)

    return jax.lax.cond(
        jnp.any(enabled), collect,
        lambda: (jnp.zeros(enabled.shape + empty.shape, jnp.uint8),
                 jnp.zeros(enabled.shape, jnp.bool_)),
    )


def _agreed_deferred_candidates(evidence, views):
    """Require an observer's live interpretations to agree on the supplier.

    Args:
        evidence: Complete explanation agreement for each original variant.
        views: Original active variants and their physical outer observers.

    Returns:
        Supplier bits [B, V, R], empty where any live interpretation disagrees.
    """
    # Each observer has one public conclusion, even when their hidden hand still
    # admits several variants. A live interpretation without this duty vetoes it.
    variants = evidence.shape[1]

    def agree(index):
        """Intersect one observer's original live proofs without expanding banks.

        Args:
            index: Original flattened game and variant coordinate.

        Returns:
            Supplier bits shared by every live interpretation of this observer.
        """
        # Inactive interpretations are neutral, while overflow proves nothing.
        game, variant = index // variants, index % variants
        same = views.variant_active[game] & (
            views.outer_observer[game] == views.outer_observer[game, variant]
        )
        agreed = jnp.bitwise_and.reduce(jnp.where(
            same[:, None], evidence[game], jnp.uint8(255)
        ), axis=0)
        complete = jnp.any(same) & ~jnp.any(same & views.capacity_overflow[game])
        return jnp.where(complete, agreed, jnp.uint8(0))

    indices = jnp.arange(evidence.shape[0] * variants)
    return jax.lax.map(agree, indices).reshape(evidence.shape)
