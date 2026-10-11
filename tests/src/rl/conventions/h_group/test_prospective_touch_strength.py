# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep equal positive masks paired with their distinct prospective guarantees."""

import gc
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import grouped_grounding
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import prospective_groups
from rl.conventions.h_group import query_frames


def _incoming_bank():
    """Retain one strong R1 beside a new focus and its R1 side touch.

    Returns:
        Scalar query bank containing an incoming R2-or-R3 direct Play Route.
    """
    # Reset reads only the hand geometry and literal knowledge. Keep its actual
    # default storage without importing every environment from the game registry.
    authority = SimpleNamespace(
        player_hands=jnp.zeros((1, 2, 5, 5, 5), jnp.int8),
        card_knowledge=jnp.ones((1, 2, 5, 25), jnp.bool_),
    )
    state = h_group.HSM(game_topology.Topology.standard(2)).initialize(authority)
    # Only three real cards are needed: an ambiguous focus and two physical R1s.
    hands = jnp.full_like(state.hand_card_ids, -1).at[0, 0, :3].set(
        state.hand_card_ids[0, 0, :3]
    )
    state = candidate_storage.update(state,hand_card_ids=hands, **{
        name: getattr(state, name)[:, :0]
        for name in state.__dataclass_fields__ if name.startswith("route_")
    })
    state = observer_state.insert_good_touch_facts(
        state, valid=jnp.asarray([True]), card_id=hands[:, 0, 2],
        identity_mask=jnp.asarray([1], jnp.uint32),
        variant_bits=jnp.asarray([1], jnp.uint32),
    )
    bank = grouped_grounding.prepare_query_bank(state, jnp.int32(0), jnp.int32(0))

    # The reserved first Route is immediate; all connection lanes stay inactive.
    return bank.replace(
        route_focus_card_id=bank.route_focus_card_id.at[0, 0].set(hands[0, 0, 0]),
        route_group_id=bank.route_group_id.at[0, 0].set(0),
        route_identity_mask=bank.route_identity_mask.at[0, 0].set(6),
        route_final_kind=bank.route_final_kind.at[0, 0].set(hsm_types.RouteKind.PLAY),
        route_variant_bits=bank.route_variant_bits.at[0, 0].set(1),
    )


def _literal_query(bank):
    """Prepare the two possible literal assignments without useful-copy limits.

    Args:
        bank: Scalar production bank whose first hand contains the three cards.

    Returns:
        Prepared matching frame and witness, plus physical identity masks.
    """
    # The only complete assignments are (R2, R1, R1) and (R3, R1, R1).
    # Physical R1 capacity is three, so both assignments are literally possible.
    width = 2 * bank.hand_card_ids.shape[-1]
    domains = jnp.zeros((width,), jnp.uint32).at[:3].set(
        jnp.asarray([6, 1, 1], jnp.uint32)
    )
    capacities = jnp.zeros((25,), jnp.int8).at[:3].set(jnp.asarray([3, 2, 2], jnp.int8))
    literal = copy_grounding.ground_domains(domains, domains != 0, capacities)
    query = query_frames.MatchingQuery(
        jnp.asarray([0, 0], jnp.int32), jnp.int32(0), domains, domains != 0,
        capacities, literal.feasible, literal.matching,
    )
    physical = jnp.zeros(bank.hand_card_ids.shape, jnp.uint32).at[0, 0, :3].set(
        jnp.asarray([2, 1, 1], jnp.uint32)
    )
    return query_frames.prepare_query(bank, query), physical


@pytest.mark.jax
@pytest.mark.parametrize("weak_group", (0, 1))
def test_equal_side_masks_keep_only_the_compatible_strength_group(weak_group):
    """Reject a duplicated strong promise without losing its weak alternative.

    Args:
        weak_group: Whether the R2 or R3 focus alternative has the weak side fact.
    """
    # Both meaning groups and the independent lane posit exactly the same R1 side.
    bank = jax.jit(_incoming_bank)()
    prepared, physical = jax.jit(_literal_query)(bank)
    cards = bank.hand_card_ids[0, 0]
    touches = jnp.zeros((3, cards.size), jnp.uint32).at[:, 1].set(1)
    strengths = jnp.ones_like(touches, jnp.bool_).at[weak_group, 1].set(False)
    filters = jnp.asarray([2, 4], jnp.uint32)
    forced = jnp.ones(bank.route_identity_mask.shape[1:], jnp.bool_)
    repair = jax.jit(
        prospective_groups._repair_incoming_queries,
        static_argnames=("retained_routes", "self_hand_size"),
    )
    lowered = repair.lower(
        bank, prepared.frame, prepared.witness, physical,
        jnp.asarray([0], jnp.uint32), jnp.int32(0), 0, forced,
        jnp.bool_(False), jnp.bool_(True), cards, touches, filters, cards[0], strengths,
        self_hand_size=cards.size,
    )
    # The fixture executables and completed traces have no remaining consumer.
    # Release them before building the unchanged production query.
    jax.clear_caches()
    gc.collect()
    result = lowered.compile()(
        bank, prepared.frame, prepared.witness, physical,
        jnp.asarray([0], jnp.uint32), jnp.int32(0), forced,
        jnp.bool_(False), jnp.bool_(True), cards, touches, filters, cards[0], strengths,
    )

    # Two useful R1 commitments exceed the one-useful-copy limit. A weak R1
    # restriction permits both physical copies, so only its paired focus survives.
    supported, connections, touch_feasible, overflow = result
    assert int(supported) == int(filters[weak_group])
    assert not bool(jnp.any(connections))
    assert bool(touch_feasible)
    assert not bool(overflow)
