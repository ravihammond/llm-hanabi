"""Retain possible hidden duties before observing an outside original supplier.

These are the declared component relationships. Their original local
windows are retained without generating joint live-prefix interpretations.
"""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import matching, provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import observer_attribution_test_support as cases


def _original_hidden_duty_groups(blocking):
    """Keep all three original groups and the two conditional Green2 windows.

    Args:
        blocking: Accept the original hidden-only Green2 window when true.

    Returns:
        Current native records containing the unchanged original supplier IDs.
    """
    # Prefix x precedes fixed Red2, then visible Red3 before focus9 Red4.
    # The two other windows share original10 Green3, counting its focus once.
    bank = records.empty(1, Topology.standard(3))
    old = bank.play_routes
    masks = old.stage_identity_masks.at[0, 0, 0, 0, :2].set(
        jnp.asarray((2, 4), jnp.uint32)).at[0, 0, 1:3, 0, 0].set(2048)
    roles = old.stage_roles.at[0, 0, 0, 0, :2].set(
        jnp.asarray((2, 3), jnp.uint8)).at[0, 0, 1:3, 0, 0].set(3)
    candidates = old.candidate_ids.at[0, 0, 0, 0, 0, :2].set(
        jnp.asarray((0, 3), jnp.int32)).at[0, 0, 0, 0, 1, 0].set(8)
    candidates = candidates.at[0, 0, 1, 0, 0, :2].set(
        jnp.asarray((1, 7), jnp.int32)).at[0, 0, 2, 0, 0, :2].set(
            jnp.asarray((1, 2), jnp.int32))
    routes = records.make_play_routes(
        old.identities.at[0, 0, :3, 0].set(jnp.asarray((3, 12, 12), jnp.int8)),
        old.alive.at[0, 0, :3, 0].set(True), masks, roles, candidates,
        old.conditional.at[0, 0, 1:3, 0, 0].set(True))
    return bank.replace(count=bank.count.at[0].set(3),
        focus_card_ids=bank.focus_card_ids.at[0, 0, :3].set(jnp.asarray((9, 10, 10))),
        accepted=bank.accepted.at[0, 0, :3].set(jnp.asarray((True, True, blocking))),
        play_routes=routes)


def _original_hidden_duty_scope():
    """Preserve the old two possible hidden duties and visible copy charges.

    Returns:
        Current SELF inputs containing x, h, z and every original visible card.
    """
    # Public Ones and the two visible hands consume their real standard copies.
    # Exactly one hidden copy each of Yellow2, Blue2 and Green2 remains.
    visible = (6, 21, 11, 2, 3, 12, 18, 7, 17, 22)
    words = (2 | 64 | 2097152, 64 | 2048, 2097152 | 2048, 2, 16)
    words += tuple(1 << identity for identity in visible)
    raw = jnp.asarray(words, jnp.uint32)
    cards = jnp.arange(15, dtype=jnp.int32)
    hidden = cards < 5
    counts = [3, 2, 2, 2, 1] * 5
    for identity in (0, 5, 10, 15, 20) + visible:
        counts[identity] -= 1
    capacity = jnp.asarray(counts, jnp.int32)
    physical = matching.support(raw, hidden, capacity)
    assert bool(physical.feasible)
    ground = jnp.where(hidden, physical.masks, raw)
    return scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), raw, ground,
        jnp.zeros(15, jnp.uint32), jnp.zeros(15, jnp.bool_),
        jnp.zeros((15, 2), jnp.uint32), hidden, hidden, capacity,
        jnp.uint32(1082401), jnp.uint32(2164802), provenance.card_bits(cards))


@pytest.mark.jax
@pytest.mark.parametrize("blocking", (True, False), ids=("original-hidden-duty", "rejected-blocker"))
def test_two_original_hidden_duties_cannot_manufacture_a_visible_green_two(blocking):
    """Retain the original hidden counterexamples before observation.

    Args:
        blocking: Retain the hidden-only original window, or reject that one input.
    """
    # These three supplied groups keep their original chronology and readers.
    # No exact joint x/h/z marginal is needed to rule out a false observation.
    bank, scope = _original_hidden_duty_groups(blocking), _original_hidden_duty_scope()
    assert bank.focus_card_ids[0, 0, :3].tolist() == [9, 10, 10]
    assert bank.play_routes.candidate_ids[0, 0, 0, 0, 0, :2].tolist() == [0, 3]
    assert int(bank.play_routes.candidate_ids[0, 0, 0, 0, 1, 0]) == 8
    assert bank.play_routes.candidate_ids[0, 0, 1:3, 0, 0, :2].tolist() == [[1, 7], [1, 2]]
    assert bank.play_routes.conditional[0, 0, 1:3, 0, 0].tolist() == [True, True]
    assert scope.raw[:5].tolist() == [2097218, 2112, 2099200, 2, 16]
    assert scope.capacity[jnp.asarray((6, 21, 11))].tolist() == [1, 1, 1]
    support, proof, _ = scope_records.advance(
        scope.raw & scope.ground, scope.original_dependencies, bank, 0, 0, scope)
    current = matching.support(support, scope.hidden, scope.capacity)
    assert bool(current.feasible)
    assert int(support[1]) & 2048 and int(support[2]) & 2048
    actual = cases.collect_observation(cases.ObservationCase(bank, scope, support, proof))
    expected = [0] * 15
    if not blocking:
        # Rejecting just the hidden-only duty restores the real positive. Its
        # physical Green2 is unchanged; the earlier hidden h can now defer.
        expected[7] = 2048
        assert actual.dependencies[7].tolist() == [1026, 0]
        assert actual.readers[7].tolist() == [1152, 0]
    assert actual.masks.tolist() == expected
