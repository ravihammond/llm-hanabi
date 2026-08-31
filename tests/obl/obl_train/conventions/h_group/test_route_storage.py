"""Compact observer-membership Route storage behavior."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.perspective_state import (
    merge_variants,
    split_all_variants_with_membership,
)
from obl.obl_train.conventions.h_group.relationship_lifecycle import (
    advance_route_lifecycle,
)
from obl.obl_train.conventions.h_group.route_store import (
    clear_route_membership,
    insert_route,
)
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.route_state import current_routes
from obl.obl_train.conventions.h_group.types import (
    ActionKind,
    RouteKind,
    _PublicTransition,
)


def _state() -> object:
    """Return one reset lane with two Route rows."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(0))
    authority = jax.tree.map(lambda value: value[None], authority)
    return HSM(Topology.standard(2), route_capacity=2).initialize(authority)


def _insert_play_route(state: object, identity_mask: int, variant_bits: int) -> object:
    """Insert one otherwise-identical direct Play Route."""

    topology = Topology.standard(2)
    prerequisites = (1, 4)
    candidates = prerequisites + (topology.hand_size,)
    return insert_route(
        state,
        valid=jnp.asarray([True]),
        variant_bits=jnp.asarray([variant_bits], dtype=jnp.uint32),
        focus_card_id=jnp.asarray([5], dtype=jnp.int8),
        identity_mask=jnp.asarray([identity_mask], dtype=jnp.uint32),
        final_kind=jnp.asarray([int(RouteKind.PLAY)], dtype=jnp.int8),
        prerequisite_masks=jnp.zeros(prerequisites, dtype=jnp.uint32),
        candidate_card_ids=jnp.full(candidates, -1, dtype=jnp.int8),
        candidate_counts=jnp.zeros(prerequisites, dtype=jnp.int8),
        candidate_indices=jnp.zeros(prerequisites, dtype=jnp.int8),
        prerequisite_kinds=jnp.zeros(prerequisites, dtype=jnp.int8),
        prerequisite_owners=jnp.full(prerequisites, -1, dtype=jnp.int8),
        prerequisite_count=jnp.zeros((1,), dtype=jnp.int8),
    )


def _connection_route(state: object, candidates: tuple[int, ...]) -> object:
    """Insert one R1 Prompt route ending in a direct Play."""

    hand_size = Topology.standard(2).hand_size
    cards = jnp.full((1, 4, hand_size), -1, dtype=jnp.int8)
    cards = cards.at[0, 0, : len(candidates)].set(
        jnp.asarray(candidates, dtype=jnp.int8)
    )
    return insert_route(
        state,
        valid=jnp.asarray([True]),
        variant_bits=jnp.asarray([1], dtype=jnp.uint32),
        focus_card_id=jnp.asarray([5], dtype=jnp.int8),
        identity_mask=jnp.asarray([1], dtype=jnp.uint32),
        final_kind=jnp.asarray([int(RouteKind.PLAY)], dtype=jnp.int8),
        prerequisite_masks=jnp.asarray([[1, 0, 0, 0]], dtype=jnp.uint32),
        candidate_card_ids=cards,
        candidate_counts=jnp.asarray([[len(candidates), 0, 0, 0]], dtype=jnp.int8),
        candidate_indices=jnp.zeros((1, 4), dtype=jnp.int8),
        prerequisite_kinds=jnp.asarray(
            [[int(RouteKind.PROMPT), 0, 0, 0]], dtype=jnp.int8
        ),
        prerequisite_owners=jnp.asarray([[0, -1, -1, -1]], dtype=jnp.int8),
        prerequisite_count=jnp.asarray([1], dtype=jnp.int8),
    )


def _transition(
    *, revealed: int, successful: bool, fireworks: int
) -> _PublicTransition:
    """Build the public fields needed by compact Route lifecycle tests."""

    return _PublicTransition(
        accepted=jnp.asarray([True]),
        next_player=jnp.asarray([1], dtype=jnp.int8),
        next_hand_card_ids=jnp.zeros((1, 2, 5), dtype=jnp.int8),
        owner_identity_masks=jnp.full((1, 2, 5), (1 << 25) - 1, dtype=jnp.uint32),
        removed_card_id=jnp.asarray([0], dtype=jnp.int8),
        removed_slot=jnp.asarray([0], dtype=jnp.int8),
        public_fireworks=jnp.asarray([[fireworks, 0, 0, 0, 0]], dtype=jnp.int8),
        public_discards=jnp.zeros((1, 25), dtype=jnp.int8),
        public_tokens=jnp.asarray([8], dtype=jnp.int8),
        terminal=jnp.asarray([False]),
        revealed_identity=jnp.asarray([revealed], dtype=jnp.int8),
        play_successful=jnp.asarray([successful]),
        drawn_card_id=jnp.asarray([-1], dtype=jnp.int8),
    )


@pytest.mark.jax
def test_compatible_identity_lanes_share_one_variant_tagged_route() -> None:
    """Equal future behavior and membership share one compact Route row."""

    merged = _insert_play_route(_insert_play_route(_state(), 1, 1), 1 << 5, 1)

    assert int(jnp.sum(merged.route_variant_bits != 0)) == 1
    assert int(merged.route_variant_bits[0, 0]) == 1
    assert int(merged.route_identity_mask[0, 0]) == (1 | (1 << 5))
    assert not bool(merged.capacity_overflow[0])


@pytest.mark.jax
def test_exactly_converged_variants_reclaim_the_later_row() -> None:
    """Equal guards with equal semantic membership converge exactly."""

    state = _state()
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 1].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 1].set(
            state.variant_guard_masks[0, 0]
        ),
    )
    state = _insert_play_route(state, 1, 3)

    merged = merge_variants(state)

    assert merged.variant_outer[0, :2].tolist() == [0, -1]
    assert int(merged.route_variant_bits[0, 0]) == 1
    assert int(jnp.sum(merged.variant_outer >= 0)) == 1


@pytest.mark.jax
def test_one_slot_sibling_guards_recombine_without_losing_correlation() -> None:
    """Exhausted semantic siblings union only their one differing guard slot."""

    state = _state()
    red_one = jnp.uint32(1)
    blue_one = jnp.uint32(1 << 20)
    first = state.variant_guard_masks[0, 0].at[0].set(red_one)
    second = first.at[0].set(blue_one)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 1].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 0]
        .set(first)
        .at[0, 1]
        .set(second),
    )

    merged = merge_variants(state)

    assert merged.variant_outer[0, :2].tolist() == [0, -1]
    assert int(merged.variant_guard_masks[0, 0, 0]) == int(red_one | blue_one)
    assert merged.variant_guard_masks[0, 0, 1:].tolist() == first[1:].tolist()


@pytest.mark.jax
def test_hall_infeasible_parent_is_retracted_without_capacity_overflow() -> None:
    """A zero-world guard is removed rather than reported as exhausted storage."""

    state = _state()
    partitions = jnp.full((1, 32, 1, 5), (1 << 25) - 1, dtype=jnp.uint32)
    valid = jnp.zeros((1, 32, 1), dtype=jnp.bool_).at[0, 0, 0].set(True)
    selected = jnp.zeros((1, 32), dtype=jnp.bool_).at[0, 0].set(True)
    capacities = jnp.zeros((1, 32, 25), dtype=jnp.int8)

    retracted, memberships = split_all_variants_with_membership(
        state,
        partition_guard_masks=partitions,
        partition_valid=valid,
        selected_parents=selected,
        remaining_copy_capacities=capacities,
    )

    assert int(retracted.variant_outer[0, 0]) == -1
    assert not bool(retracted.capacity_overflow[0])
    assert not bool(jnp.any(memberships))


@pytest.mark.jax
def test_route_membership_clears_partially_then_reclaims_completely() -> None:
    """Ending one guarded view preserves others until the final bit clears."""

    shared = _insert_play_route(_state(), 1, 3)
    partial = clear_route_membership(shared, jnp.asarray([1], dtype=jnp.uint32))
    reclaimed = clear_route_membership(partial, jnp.asarray([2], dtype=jnp.uint32))

    assert int(partial.route_variant_bits[0, 0]) == 2
    assert int(partial.route_focus_card_id[0, 0]) == 5
    assert int(reclaimed.route_variant_bits[0, 0]) == 0
    assert int(reclaimed.route_focus_card_id[0, 0]) == -1


@pytest.mark.jax
def test_incompatible_guard_memberships_never_merge() -> None:
    """Equal future plans with different guard applicability remain separate."""

    guarded = _insert_play_route(_insert_play_route(_state(), 1, 1), 1, 2)

    assert int(jnp.sum(guarded.route_variant_bits != 0)) == 2
    assert guarded.route_variant_bits[0, :2].tolist() == [1, 2]


@pytest.mark.jax
def test_successful_prompt_advances_to_the_publicly_ready_focus() -> None:
    """Completing a prerequisite exposes the final focus prescription."""

    advanced = advance_route_lifecycle(
        _connection_route(_state(), (0,)),
        jnp.asarray([0]),
        jnp.asarray([int(ActionKind.PLAY)]),
        jnp.asarray([0]),
        _transition(revealed=0, successful=True, fireworks=1),
    )
    routes = current_routes(advanced, jnp.asarray([0]))

    assert int(advanced.route_cursor[0, 0]) == 1
    assert int(routes.kind[0, 0]) == int(RouteKind.PLAY)
    assert int(routes.priority[0, 0]) == 2
    assert int(routes.owner[0, 0]) == 1
    assert int(routes.candidate_card_id[0, 0]) == 5


@pytest.mark.jax
def test_wrong_successful_prompt_advances_to_the_next_candidate() -> None:
    """A wrong Prompt play keeps the route and advances its candidate cursor."""

    advanced = advance_route_lifecycle(
        _connection_route(_state(), (0, 1)),
        jnp.asarray([0]),
        jnp.asarray([int(ActionKind.PLAY)]),
        jnp.asarray([0]),
        _transition(revealed=5, successful=True, fireworks=0),
    )
    routes = current_routes(advanced, jnp.asarray([0]))

    assert int(advanced.route_candidate_indices[0, 0, 0]) == 1
    assert int(advanced.route_variant_bits[0, 0]) == 1
    assert int(routes.candidate_card_id[0, 0]) == 1
    assert int(routes.priority[0, 0]) == 4
