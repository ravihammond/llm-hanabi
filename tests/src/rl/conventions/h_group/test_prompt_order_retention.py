# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Retain historical Prompt bijections through the complete grounding contract."""

import itertools

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import route_constraints
from tests.src.rl.conventions.h_group import test_retained_prompt_prefix


def _enumerated_prefixes(domains, attempted, selected, playable, required):
    """Compute complete first-hand assignments with independent prefix permutations.

    Args:
        domains: Five original candidate identity masks.
        attempted: Original supplier-eligible candidate flags.
        selected: Position of the selected connector.
        playable: Historical playable identity bits.
        required: Selected connector's exact identity bit.

    Returns:
        Physically feasible first-hand assignments satisfying the historical prefix.
    """
    # The second hidden hand can fill the remaining two-copy rank-two capacity.
    identities = [1 << (5 * colour + 1) for colour in range(5)]
    positions = [position for position in range(selected) if attempted[position]]
    choices = [identity for identity in identities if playable & identity and identity != required]
    outcomes = set()
    for prefix in itertools.permutations(choices, len(positions)):
        fixed = dict(zip(positions, prefix))
        fixed[selected] = required
        alternatives = [
            [identity for identity in identities
             if domains[position] & identity
             and (position not in fixed or fixed[position] == identity)]
            for position in range(5)
        ]
        for assignment in itertools.product(*alternatives):
            if all(assignment.count(identity) <= 2 for identity in identities):
                outcomes.add(assignment)
    return outcomes


def _prefix_query(domains, attempted, selected, playable, required):
    """Put an original Prompt window into the existing complete query fixture.

    Args:
        domains: Five literal hidden-card identity masks.
        attempted: Original candidate positions retained in the window.
        selected: Original connector position.
        playable: Historical playable identity bits.
        required: Connector identity bit.

    Returns:
        Arguments for production repair_query_frame with one historical relation.
    """
    # Keep the actual query's physical copies and visible focus, while making
    # the second hidden hand unconstrained except for its rank-two domains.
    state, frame, _, physical, unavailable, owner = (
        test_retained_prompt_prefix._two_terminal_prefix_query()
    )
    rank_twos = sum(1 << (5 * colour + 1) for colour in range(5))
    values = jnp.asarray(list(domains) + [rank_twos] * 5, jnp.uint32)
    frame = frame._replace(domains=values.reshape(frame.domains.shape))
    literal = copy_grounding.ground_domains(frame.domains, frame.valid, frame.capacities)
    cards = jnp.where(jnp.asarray(attempted), state.hand_card_ids[0, 0], -1)
    colour = (required.bit_length() - 1) // 5
    state = candidate_storage.update(state,
        route_variant_bits=state.route_variant_bits.at[0, 1].set(0),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(state.hand_card_ids[0, 2, colour]),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(required << 1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[0, 0, 0].set(required),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0].set(cards),
        route_candidate_eligibility=state.route_candidate_eligibility.at[0, 0].set(1 << selected),
        route_constraint_unavailable=state.route_constraint_unavailable.at[0, 0].set(
            (hsm_types.FULL_IDENTITY_MASK ^ jnp.uint32(playable))
            | route_constraints.FROZEN | jnp.uint32(1 << 25)
        ),
    )
    return state, frame, literal, physical, unavailable, owner


def _enumerated_support(assignments):
    """Project complete oracle assignments through the two-copy physical balance.

    Args:
        assignments: Complete first-hand assignments accepted by the prefix oracle.

    Returns:
        Ten expected masks for the first hand and unrestricted second hand.
    """
    # Every second-hand position can hold any identity with a remaining copy.
    # Its other positions then fill the remaining capacities in any order.
    support = [0] * 10
    for assignment in assignments:
        for position, identity in enumerate(assignment):
            support[position] |= identity
        for colour in range(5):
            identity = 1 << (5 * colour + 1)
            if assignment.count(identity) < 2:
                for position in range(5, 10):
                    support[position] |= identity
    return support


@pytest.mark.jax
@pytest.mark.parametrize("case", ("two_colours", "heterogeneous", "empty", "impossible", "partial"))
def test_historical_prefix_matches_independent_permutations(case):
    """Preserve complete historical support without imposing permutation ordinals.

    Args:
        case: Domain and eligibility pattern exercised by the independent oracle.
    """
    # These synthetic windows check the retained-record grammar, rather than
    # claiming each arrangement occurs in a reachable played game.
    red, yellow, green, white, blue = (1 << (5 * colour + 1) for colour in range(5))
    others = red | yellow | green | white
    examples = {
        "two_colours": ((green | blue, green | blue, red, others, others),
                        (True, True, True, False, False), 2, red | green | blue, red),
        "heterogeneous": ((red | yellow, others, yellow | green, blue, others),
                          (True, False, True, True, False), 3, others | blue, blue),
        "empty": ((blue, others, others, others, others),
                  (True, True, True, True, True), 0, others | blue, blue),
        "impossible": ((red, red, blue, others, others),
                       (True, True, True, False, False), 2, red | blue, blue),
        "partial": ((others, others, others, blue, others),
                    (True, True, True, True, False), 3, others | blue, blue),
    }
    arguments = examples[case]
    assignments = _enumerated_prefixes(*arguments)
    inputs = _prefix_query(*arguments)
    assert bool(inputs[2].feasible[0, 0, 0])
    result = grouped_grounding.repair_query_frame(*inputs)
    repeated = grouped_grounding.repair_query_frame(*inputs)

    # Repeated physical identities remain possible literally, but only the
    # complete historical bijections contribute convention-supported masks.
    assert not bool(result.overflow | repeated.overflow)
    assert bool(result.grounding.feasible) == bool(assignments)
    assert result.grounding.identity_masks.tolist() == _enumerated_support(assignments)
    assert bool(repeated.grounding.feasible) == bool(result.grounding.feasible)
    assert repeated.grounding.identity_masks.tolist() == result.grounding.identity_masks.tolist()
