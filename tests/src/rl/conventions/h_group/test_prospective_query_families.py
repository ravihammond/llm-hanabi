# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep proposed clue meanings independent across games and owner hand widths."""

import gc
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import batching
from rl.conventions.h_group import connection_semantics
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import prospective_groups
from tests.src.rl.conventions.h_group import test_query_demands as query_cases


class _ClueView(NamedTuple):
    """Provide the original cards and observer consumed by clue validation.

    Attributes:
        hand_card_ids: Original stable cards by action row, player and slot.
        outer_observer: Observer whose knowledge supplies each proposed meaning.
    """

    hand_card_ids: jax.Array
    outer_observer: jax.Array


class _ClueAction(NamedTuple):
    """Retain only the already classified action data consumed by this boundary.

    Attributes:
        view: Original stable cards and observer.
        target_player: Recipient of the proposed clue.
        active: Whether this action row should be considered.
        action_kind: Original clue action kind.
        focus_card_id: Stable card receiving the proposed meaning.
    """

    view: _ClueView
    target_player: jax.Array
    active: jax.Array
    action_kind: jax.Array
    focus_card_id: jax.Array


class _ClueAnalysis(NamedTuple):
    """Keep the original proposed connections together.

    Attributes:
        connection_plan: Complete proposed prerequisite and focus geometry.
    """

    connection_plan: connection_semantics.ConnectionPlan


class _ClueGrounding(NamedTuple):
    """Pair each recipient's literal witness with the original shared game bank.

    Attributes:
        program: Original state, physical cards and publicly unusable identities.
        query_coordinates: Original game and interpretation coordinates.
        recipient_domains: Original complete literal identity support.
        recipient_valid: Occupied frame positions.
        recipient_capacities: Original physical-copy capacities.
        recipient_feasible: Original literal possibility.
        recipient_matching: Complete original preferred assignment.
    """

    program: hsm_types.GroundingProgram
    query_coordinates: jax.Array
    recipient_domains: jax.Array
    recipient_valid: jax.Array
    recipient_capacities: jax.Array
    recipient_feasible: jax.Array
    recipient_matching: jax.Array


def _connection_plan():
    """Propose an R1-to-R2 connection and a conflicting Y1-to-Y2 neighbour.

    Returns:
        Real connection-plan geometry for two games and one clue per game.
    """
    # The first focus permits R2. The second focus is known Y3, so its Y2
    # connection cannot borrow feasibility from the independently valid Y3 meaning.
    shape = (2, 1, hsm_types.MAX_CONNECTION_LANES)
    valid = jnp.zeros(shape, jnp.bool_).at[:, 0, 0].set(True)
    masks = jnp.zeros(shape, jnp.uint32).at[:, 0, 0].set(jnp.asarray([2, 64], jnp.uint32))
    stages = shape + (hsm_types.MAX_PREREQUISITES,)
    cards = jnp.full(stages + (5,), -1, jnp.int8).at[:, 0, 0, 0, 0].set(jnp.asarray([1, 5], jnp.int8))
    return connection_semantics.ConnectionPlan(
        identity=jnp.zeros(shape, jnp.int32).at[:, 0, 0].set(jnp.asarray([1, 6])),
        identity_mask=masks, valid=valid, giver_valid=valid,
        prerequisite_count=valid.astype(jnp.int8),
        prerequisite_masks=jnp.zeros(stages, jnp.uint32).at[:, 0, 0, 0].set(jnp.asarray([1, 32], jnp.uint32)),
        candidate_card_ids=cards,
        candidate_counts=jnp.zeros(stages, jnp.int8).at[:, 0, 0, 0].set(1),
        prerequisite_kinds=jnp.zeros(stages, jnp.uint8).at[:, 0, 0, 0].set(hsm_types.RouteKind.PLAY),
        prerequisite_owners=jnp.full(stages, -1, jnp.int8).at[:, 0, 0, 0].set(jnp.asarray([0, 1], jnp.int8)),
    )


def _clue_inputs():
    """Prepare independent own-hand and foreign-hand recipient questions.

    Returns:
        Public clue-validation inputs on game and original action-row axes.
    """
    # These component premises use real card/Route geometry and known literal
    # witnesses. They do not substitute for a full action-classification test.
    state, grid, literal, physical, unreachable = query_cases._owner_phase_inputs()
    owners = jnp.asarray([0, 1], jnp.int32)
    domains = literal.identity_masks[jnp.arange(2), 0, owners][:, None]
    feasible = literal.feasible[jnp.arange(2), 0, owners][:, None]
    matching = literal.matching[jnp.arange(2), 0, owners][:, None]
    grounding = _ClueGrounding(
        hsm_types.GroundingProgram(state, physical, unreachable),
        jnp.zeros((2, 1, 2), jnp.int32), domains,
        grid.valid[jnp.arange(2), 0, owners][:, None],
        grid.capacities[jnp.arange(2), 0, owners][:, None], feasible, matching,
    )
    pre = _ClueAction(
        _ClueView(state.hand_card_ids[:, None], jnp.zeros((2, 1), jnp.int32)),
        owners[:, None], jnp.ones((2, 1), jnp.bool_), jnp.full((2, 1), 2, jnp.int32),
        jnp.asarray([[0], [7]], jnp.int32),
    )
    masks = jnp.asarray([[2], [128]], jnp.uint32)
    touches = jnp.zeros((2, 1, 2, 5), jnp.uint32)
    return (
        pre, _ClueAnalysis(_connection_plan()), grounding,
        copy_grounding.GroundedDomains(domains, feasible, matching), touches,
        jnp.full((2, 1, 1), hsm_types.FULL_IDENTITY_MASK, jnp.uint32), masks,
        (masks, jnp.ones((2, 1), jnp.bool_)), jnp.ones_like(touches, jnp.bool_),
    )


def _accept_one_game(pre, analysis, grounding, *arguments):
    """Call the existing flattened-action interface inside its real game map.

    Args:
        pre: This game's original action rows with a singleton game axis.
        analysis: This game's already proposed connection plans.
        grounding: Original shared bank and recipient witnesses.
        *arguments: Other public clue inputs on the same game/action axes.

    Returns:
        Accepted meanings and admission results, restoring the singleton game axis.
    """
    # The shared program keeps its game axis while action fields become flat,
    # exactly as required by the existing production clue-validation boundary.
    local = _ClueGrounding(grounding.program, *(value[0] for value in grounding[1:]))
    pre, analysis, arguments = jax.tree.map(lambda value: value[0], (pre, analysis, arguments))
    result = prospective_groups.accepted_meanings(pre, analysis, local, *arguments)
    return jax.tree.map(lambda value: value[None], result)


def _check_meanings(result, *, first_enabled=True):
    """Require each connection's own proof and preserve inactive baselines.

    Args:
        result: Actual accepted meanings, connection masks, touch validity and overflow.
        first_enabled: Whether the first clue's connection should be evaluated.
    """
    # The valid Y3 direct meaning cannot make its incompatible Y2 connection true.
    direct, connections, touches, overflow = result
    np.testing.assert_array_equal(direct, [[2], [128]])
    expected = np.zeros((2, 1, hsm_types.MAX_CONNECTION_LANES), np.uint32)
    expected[0, 0, 0] = 2 if first_enabled else 0
    np.testing.assert_array_equal(connections, expected)
    np.testing.assert_array_equal(touches, True)
    np.testing.assert_array_equal(overflow, False)


@pytest.mark.jax
def test_proposed_clues_preserve_each_games_independent_meanings():
    """Keep own/foreign clues, disabled neighbours and incompatible meanings separate."""
    inputs = jax.jit(_clue_inputs)()
    jax.clear_caches()
    gc.collect()
    lowered = jax.jit(lambda *values: batching.map_games(_accept_one_game, *values)).lower(*inputs)
    jax.clear_caches()
    gc.collect()
    operation = lowered.compile()
    result = jax.block_until_ready(operation(*inputs))
    _check_meanings(result)
    reordered = operation(*jax.tree.map(lambda value: value[::-1], inputs))
    for observed, original in zip(jax.tree.leaves(reordered), jax.tree.leaves(result), strict=True):
        np.testing.assert_array_equal(observed, original[::-1])

    # An inactive own-hand question retains its ordinary direct baseline while
    # the neighbouring foreign-hand calculation still checks its full frame.
    disabled = (inputs[0]._replace(active=inputs[0].active.at[0].set(False)), *inputs[1:])
    _check_meanings(jax.block_until_ready(operation(*disabled)), first_enabled=False)
