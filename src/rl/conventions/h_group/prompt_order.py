# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Constrain the safe attempts preceding a Prompt's chosen connector."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions

_COLOR_SUBSET_MASKS = tuple(
    sum(31 << (5 * color) for color in range(5) if subset & (1 << color))
    for subset in range(32)
)


def stage_unavailable_mask(state, route, position, unreachable):
    """Find unavailable identities before one selected prerequisite.

    Args:
        state: One-game route bank with ordered prerequisite identities.
        route: Selected route row.
        position: Prerequisite about to be attempted.
        unreachable: Public played or blocked identities for that game.

    Returns:
        Unavailable identity mask at this prerequisite boundary.
    """
    # Earlier prerequisites advance the stack before a waiting response is due.
    required = state.route_prerequisite_identity_masks[0, route]
    positions = jnp.arange(required.shape[-1])
    completed = mask_reductions.union(
        jnp.where(positions < position, required, jnp.uint32(0)), -1
    )
    return unreachable | completed


def playable_mask(unavailable):
    """Find each colour's next useful identity at an attempt boundary.

    Args:
        unavailable: Publicly blocked or already completed identity masks.

    Returns:
        The next playable identity in each unfinished colour.
    """
    useful = hsm_types.FULL_IDENTITY_MASK & ~unavailable

    # Each colour's useful ranks form an interval whose first rank is next.
    first_ranks = jnp.uint32(sum(1 << (color * 5) for color in range(5)))
    return useful & (~(useful << jnp.uint32(1)) | first_ranks)


def attempt_masks(attempted, selected, required, playable):
    """Restrict the original response sequence through its chosen connector.

    Args:
        attempted: Candidates still eligible before choosing a connector.
        selected: The chosen original candidate position, as a Boolean mask.
        required: Identity supplied by the chosen connector.
        playable: Safe identities at this prerequisite stage.

    Returns:
        Allowed identities and attempted-position flags for this response.
    """
    # The connector ends the response, so later candidates receive no restriction.
    before = jnp.cumsum(selected, dtype=jnp.int32) == 0
    preceding = attempted & before
    # A useful prefix card cannot duplicate the connector played after it.
    restrictions = jnp.where(
        preceding, playable & ~required, hsm_types.FULL_IDENTITY_MASK
    )
    return jnp.where(selected, required, restrictions), preceding | selected


def _prefix_outcome(prefix, domains, playable, ordinal):
    """Choose a complete set of successful incidental colour plays.

    Args:
        prefix: Original candidates played before the connector.
        domains: Independently restricted identities at those positions.
        playable: Next playable identities excluding the connector.
        ordinal: Position among structurally compatible success sets.

    Returns:
        Selected identity set and number of available sets.
    """
    # A rank-clued prefix can advance each other colour once. Compile its
    # safety constraint as sets; the existing matcher still assigns the cards.
    playable &= mask_reductions.union(jnp.where(prefix, domains, 0), -1)
    colors = jnp.arange(5, dtype=jnp.uint32)
    color_bits = jnp.uint32(1) << colors
    identities = playable & (jnp.uint32(31) << (colors * 5))
    available_colors = mask_reductions.union(
        jnp.where(identities != 0, color_bits, 0), -1
    )
    subsets = jnp.arange(32, dtype=jnp.uint32)
    masks = playable & jnp.asarray(_COLOR_SUBSET_MASKS, jnp.uint32)

    # Useful-copy uniqueness turns equal card/set sizes into a bijection.
    compatible = (subsets & ~available_colors) == 0
    compatible &= jax.lax.population_count(subsets) == jnp.sum(prefix)
    compatible &= jnp.all(
        ~prefix[None] | ((masks[:, None] & domains[None]) != 0), axis=-1
    )
    selected = compatible & (jnp.cumsum(compatible) - 1 == ordinal)
    return mask_reductions.union(jnp.where(selected, masks, 0), -1), jnp.sum(
        compatible, dtype=jnp.int32
    )


def _live_prefix_union(prefix, domains, playable):
    """Fold unused live outcomes while preserving their original existence guard.

    Args:
        prefix: Actual unconsumed original cards preceding the connector.
        domains: Current stage domains after ordinary attempt restrictions.
        playable: Current playable identities excluding the connector.

    Returns:
        Union restriction and zero-or-one structural outcome count.
    """
    # An assignment uses at most one colour per prefix card. Its used colours
    # extend to an old size-m outcome exactly when at least m colours are available.
    # Do not impose distinctness: weak live prefixes may use duplicate identities.
    playable &= mask_reductions.union(jnp.where(prefix, domains, 0), -1)
    colors = jnp.arange(5, dtype=jnp.uint32)
    available = (playable & (jnp.uint32(31) << (colors * 5))) != 0
    possible = jnp.sum(available) >= jnp.sum(prefix)
    possible &= jnp.all(~prefix | ((domains & playable) != 0))
    return playable, possible.astype(jnp.int32)


def _live_stage_attempts(
    attempted, selected, required, unavailable, domains, ordinal, later,
    fold_live_prefix=False,
):
    """Keep a prefix's successful plays paired with all later prerequisites.

    Args:
        attempted: Supplier-eligible, unconsumed original candidate positions.
        selected: Chosen connector position.
        required: Connector identity prescribed by the route.
        unavailable: Identities unavailable before this stage.
        domains: Current identity domains for original candidate positions.
        ordinal: Selected prefix success-set alternative.
        later: Whether another prerequisite still follows this stage.
        fold_live_prefix: Proven absence of later consumers of the outcome set.

    Returns:
        Restrictions, played positions, completed identities, and outcome count.
    """
    playable = playable_mask(unavailable)
    restrictions, played = attempt_masks(attempted, selected, required, playable)
    prefix = played & ~selected
    paired = later & jnp.any(prefix)

    # Only an intermediate prefix needs an exact success set. A final response
    # can retain its ordinary union because no later stage depends on its colour.
    # An empty or final prefix cannot affect a later stage. Its single empty
    # outcome needs no colour-set enumeration inside each complete choice.
    outcome, count = jax.lax.cond(
        paired,
        lambda: jax.lax.cond(
            fold_live_prefix,
            lambda: _live_prefix_union(prefix, domains & restrictions, playable & ~required),
            lambda: _prefix_outcome(
                prefix, domains & restrictions, playable & ~required, ordinal,
            ),
        ),
        lambda: (jnp.uint32(0), jnp.int32(1)),
    )
    restrictions = jnp.where(paired & prefix, outcome, restrictions)
    # Folded colours have no downstream board consumer; only prescribed connector
    # identities advance the remaining fixed stages. Terminal guards stay absent.
    completed = jnp.where(fold_live_prefix, jnp.uint32(0), outcome) | required
    return restrictions, played, completed, count


def _historical_stage_attempts(
    attempted, selected, required, unavailable, domains, ordinal,
):
    """Recover each completed-identity set from the prefix's original board facts.

    Args:
        attempted: Original eligible candidate positions.
        selected: Original connector selected in this complete explanation.
        required: Connector identity prescribed by the retained relation.
        unavailable: Historical unavailable identities before this stage.
        domains: Retained domains for the original candidate cards.
        ordinal: Compatible completed-identity set requested by the caller.

    Returns:
        Restrictions, played positions, completed identities, and alternative count.
    """
    # The caller retains distinctness even after usefulness ends. Every bijection
    # onto one success set has the same completed identities and consumed cards,
    # so later stages can share that set without selecting a card permutation.
    playable = playable_mask(unavailable)
    restrictions, played = attempt_masks(attempted, selected, required, playable)
    prefix = played & ~selected
    completed, count = _prefix_outcome(
        prefix, domains & restrictions, playable & ~required, ordinal,
    )
    restrictions = jnp.where(prefix, completed, restrictions)
    return restrictions, played, completed | required, count


def _terminal_historical_attempts(attempted, selected, required, unavailable):
    """Leave terminal prefix identities paired in the caller's occurrence factor.

    Args:
        attempted: Original eligible candidate positions.
        selected: Fixed original connector position.
        required: Connector identity supplied by this stage.
        unavailable: Historical completed or blocked identities before the stage.

    Returns:
        Prefix domains, played positions, the connector identity, and one outcome.
    """
    # No later stage consumes incidental colours. The joint query will enforce
    # their distinctness without choosing a particular prefix assignment here.
    restrictions, played = attempt_masks(
        attempted, selected, required, playable_mask(unavailable)
    )
    return restrictions, played, required, jnp.int32(1)


def stage_attempts(
    attempted, selected, required, unavailable, domains, ordinal, later,
    *, historical=False, fold_live_prefix=False,
):
    """Apply live response safety or preserve an exact historical relation.

    Args:
        attempted: Supplier-eligible, unconsumed original candidate positions.
        selected: Chosen connector position.
        required: Connector identity prescribed by the route.
        unavailable: Identities unavailable before the applicable stage boundary.
        domains: Retained domains for original candidate positions.
        ordinal: Selected prefix alternative in deterministic traversal order.
        later: Whether a live stage has another prerequisite after it.
        historical: Whether the relation describes previously established facts.
        fold_live_prefix: Proven live outcome union, disabled for certainty queries.

    Returns:
        Restrictions, played positions, completed identities, and alternative count.
    """
    # The joint caller must conjoin every historical prefix's all-different
    # factor. Domain masks alone cannot retain those successful original plays.
    # Ordinary callers retain their existing inexpensive live calculation.
    arguments = (attempted, selected, required, unavailable, domains, ordinal)
    if historical is False:
        return _live_stage_attempts(*arguments, later, fold_live_prefix)
    return jax.lax.cond(
        historical,
        lambda: jax.lax.cond(
            ~later,
            lambda: _terminal_historical_attempts(attempted, selected, required, unavailable),
            lambda: _historical_stage_attempts(*arguments),
        ),
        lambda: _live_stage_attempts(*arguments, later, fold_live_prefix),
    )
