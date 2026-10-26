"""Keep genuine original response conditions independent across batch lanes."""

import copy
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


_prepare_five = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(5)))


@pytest.fixture(scope="module")
def original_conditional_boundaries():
    """Reach actual absent, active and finished original Red response windows.

    Returns:
        Four original controls, with observer exclusion explicitly supplied.
    """
    # This existing lifecycle deal leaves Bob's own Y1 hidden and two actual
    # later R1 candidates visible. Alice's real Red clue earns the connection;
    # Bob's following Save passes his window before Cathy reveals actual R1.
    absent = scenario_support.Scenario(5, {
        0: (6, 11, 16, 21), 1: (7, 12, 17, 5),
        2: (8, 13, 18, 0), 3: (9, 14, 19, 0),
        4: (1, 22, 23, 24),
    }, draws=(1, 0))
    active = copy.copy(absent)
    admitted = active.advance(23)
    assert admitted.follows.tolist() == [True]
    assert admitted.violations.tolist() == [False]
    assert admitted.capacity_overflow.tolist() == admitted.unresolved.tolist() == [False]
    finished = copy.copy(active)
    for action in (44, 7):
        response = finished.advance(action)
        # Bob earns the pass through his known Save. Cathy's still conditional
        # own card is not certified for play; its actual R1 reveal is public
        # progress, without pretending that her violating response was trusted.
        assert response.follows.tolist() == [action == 44]
        assert response.violations.tolist() == [action != 44]
        assert response.capacity_overflow.tolist() == response.unresolved.tolist() == [False]
    assert int(finished.state.revealed_identities[0, 11]) == 0
    assert int(finished.authority.fireworks[0, 0].sum()) == 1

    # The archive's unselected control supplied observer membership separately.
    # Keep the genuinely admitted original routes and public literals intact;
    # only Bob's current accepted-membership input differs in this component.
    unselected = copy.copy(active)
    bank = active.state.clues
    assert bool(bank.accepted[0, 1, 0])
    unselected.state = active.state.replace(clues=bank.replace(
        accepted=bank.accepted.at[0, 1, 0].set(False)))
    prepared = _prepare_five(unselected.state, unselected.authority)
    assert prepared.unresolved.tolist() == [False]
    unselected.state = unselected.state.replace(ready=prepared.ready,
                                                unresolved=prepared.unresolved)
    return {"absent": absent, "finished": finished,
            "unselected": unselected, "active": active}


def _assert_original_arrays(actual, expected):
    """Compare all returned response fields and their original array dtypes.

    Args:
        actual: Public inspection from a mixed or reordered game batch.
        expected: Independently inspected original boundaries in the same order.
    """
    # Conditions, original stable IDs and completeness travel together. Their
    # sentinels are part of the result, rather than a separate proof fixture.
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for observed, reference in zip(jax.tree.leaves(actual),
                                   jax.tree.leaves(expected), strict=True):
        assert observed.dtype == reference.dtype
        np.testing.assert_array_equal(observed, reference)


@pytest.mark.jax
@pytest.mark.parametrize("control", ("absent", "finished", "unselected", "active"))
def test_conditional_inspection_keeps_original_activity_beside_an_active_neighbor(
        original_conditional_boundaries, control):
    """Retain the four controls through the actual public inspector.

    Args:
        original_conditional_boundaries: Real groups and declared scope exclusion.
        control: Absent, genuinely completed, observer-unselected or active group.
    """
    # The neighboring active game must perform real conditional inference even
    # when this original game has no selected unfinished response to report.
    game = original_conditional_boundaries[control]
    neighbor = original_conditional_boundaries["active"]
    own = game.inspect_cards()
    other = neighbor.inspect_cards()
    operation = game.operations.inspect_cards
    arguments = jax.tree.map(lambda *fields: jnp.concatenate(fields),
        (game.state, game.authority), (neighbor.state, neighbor.authority))
    expected = jax.tree.map(lambda *fields: jnp.concatenate(fields), own, other)
    together = operation(*arguments)
    _assert_original_arrays(together, expected)
    moved = operation(*jax.tree.map(lambda field: field[::-1], arguments))
    _assert_original_arrays(moved, jax.tree.map(lambda field: field[::-1], expected))
    assert bool((other.conditional_finesses.identity_masks != 0).any())
    assert own.required_finesse_card_ids.tolist() == [[-1] * 4]
    assert own.prioritized_finesse_card_id.tolist() == [-1]
    assert bool(own.complete.conditions.all())
    assert bool(own.complete.responses.all())
    conditions = own.conditional_finesses
    if control == "active":
        assert bool((conditions.identity_masks != 0).any())
    else:
        assert not bool(conditions.identity_masks.any())
        assert bool((conditions.card_ids == -1).all())
        assert bool((conditions.blocker_card_ids == -1).all())
