# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain the exact successful prefix of an expired Prompt relation."""

import itertools

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import prompt_order


@pytest.mark.jax
def test_historical_prompt_keeps_distinct_prefix_identities_after_expiry():
    """Keep both successful prefix orders without admitting a repeated identity."""
    # Two original prefix cards played G2/B2 before the selected R2 connector.
    red_two, green_two, blue_two = 1 << 1, 1 << 11, 1 << 21
    prefix = green_two | blue_two
    domains = jnp.asarray([prefix, prefix, red_two], dtype=jnp.uint32)
    unavailable = hsm_types.FULL_IDENTITY_MASK ^ jnp.uint32(prefix | red_two)
    outcomes = []
    for ordinal in range(2):
        restrictions, played, completed, count = prompt_order.stage_attempts(
            jnp.asarray([True, True, True]), jnp.asarray([False, False, True]),
            jnp.uint32(red_two), unavailable, domains, jnp.int32(ordinal),
            jnp.asarray(False), historical=True,
        )
        outcomes.append(tuple(restrictions.tolist()))
        assert played.tolist() == [True, True, True]
        assert int(completed) == prefix | red_two
        assert int(count) == 2

    # The final stage also retains the bijection; neither prefix can repeat G2.
    assert set(outcomes) == {
        (green_two, blue_two, red_two), (blue_two, green_two, red_two),
    }


def _enumerated_prefixes(domains, attempted, selected, playable, required):
    """Compute retained prefix assignments with an independent permutation oracle.

    Args:
        domains: Five original candidate identity masks.
        attempted: Original supplier-eligible candidate flags.
        selected: Position of the selected connector.
        playable: Historical playable identity bits.
        required: Selected connector's exact identity bit.

    Returns:
        Set of complete five-position restrictions for compatible prefix bijections.
    """
    # Only eligible positions before the connector participated in this history.
    positions = [position for position in range(selected) if attempted[position]]
    choices = [1 << identity for identity in range(25)
               if playable & (1 << identity) and required != (1 << identity)]
    outcomes = set()
    for assignment in itertools.permutations(choices, len(positions)):
        if not all(domains[position] & identity
                   for position, identity in zip(positions, assignment)):
            continue
        restrictions = [int(hsm_types.FULL_IDENTITY_MASK)] * 5
        restrictions[selected] = required
        for position, identity in zip(positions, assignment):
            restrictions[position] = identity
        outcomes.add(tuple(restrictions))
    return outcomes


@jax.jit
def _historical_outcomes(domains, attempted, selected, playable, required):
    """Read every possible retained prefix ordinal through the production seam.

    Args:
        domains: Five original candidate domains.
        attempted: Eligibility flags for those original positions.
        selected: Boolean flags selecting exactly one connector position.
        playable: Historical next-playable identities.
        required: Connector identity bit.

    Returns:
        Restrictions and outcome counts for all 24 possible prefix ordinals.
    """
    # Five candidates leave at most four prefix positions and four other colours.
    def outcome(ordinal):
        """Read one ordinal without sharing any oracle assignment with production.

        Args:
            ordinal: Requested retained prefix alternative.

        Returns:
            Complete candidate restrictions and total compatible alternative count.
        """
        # Every read uses the same original board and candidate coordinates.
        result = prompt_order.stage_attempts(
            attempted, selected, required,
            hsm_types.FULL_IDENTITY_MASK ^ playable, domains, ordinal,
            jnp.asarray(False), historical=True,
        )
        return result[0], result[-1]

    return jax.vmap(outcome)(jnp.arange(24, dtype=jnp.int32))


@pytest.mark.jax
@pytest.mark.parametrize("case", ("heterogeneous", "empty", "impossible", "partial"))
def test_historical_prefix_matches_independent_permutations(case):
    """Preserve complete deterministic bijections for each small prefix shape.

    Args:
        case: Domain and eligibility pattern exercised by this independent oracle.
    """
    # Each colour contributes its rank one; blue is the final selected connector.
    red, yellow, green, white, blue = (1 << (5 * colour) for colour in range(5))
    others = red | yellow | green | white
    examples = {
        "heterogeneous": ((red | yellow, others, yellow | green, blue, others),
                          (True, False, True, True, False), 3, others | blue),
        "empty": ((blue, others, others, others, others),
                  (True, True, True, True, True), 0, others | blue),
        "impossible": ((red, red, blue, others, others),
                       (True, True, True, False, False), 2, red | blue),
        "partial": ((others, others, others, blue, others),
                    (True, True, True, True, False), 3, others | blue),
    }
    domains, attempted, selected, playable = examples[case]
    expected = _enumerated_prefixes(domains, attempted, selected, playable, blue)
    inputs = (
        jnp.asarray(domains, jnp.uint32), jnp.asarray(attempted),
        jnp.arange(5) == selected, jnp.uint32(playable), jnp.uint32(blue),
    )
    restrictions, counts = _historical_outcomes(*inputs)
    repeated, repeated_counts = _historical_outcomes(*inputs)

    assert counts.tolist() == [len(expected)] * 24
    assert repeated_counts.tolist() == counts.tolist()
    assert repeated.tolist() == restrictions.tolist()
    assert set(map(tuple, restrictions[:len(expected)].tolist())) == expected
