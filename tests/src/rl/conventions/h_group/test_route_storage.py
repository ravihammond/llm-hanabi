# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check stored routes as views merge and cards leave hands.

Build small states with shared route records and chosen card possibilities.
Insert, split, advance, and clear those records, then compare their memberships,
card notes, and saved reasons.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import card_notes
from rl.conventions.h_group import clue_partition_search
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import observer_state
from rl.conventions.h_group import relationship_lifecycle
from rl.conventions.h_group import route_state
from rl.conventions.h_group import route_prescriptions
from rl.conventions.h_group import route_store


@pytest.mark.jax
@pytest.mark.parametrize(
    "trailing_shape, dtype", [((), np.int8), ((4,), np.uint32), ((4, 5), np.bool_)]
)
@pytest.mark.parametrize(
    "enabled", [(False, False, False), (True, False, True), (True, True, True)]
)
def test_write_slot_preserves_disabled_games_and_casts(trailing_shape, dtype, enabled):
    """Match ordinary indexed writes across scalar and complete Route fields.

    Args:
        trailing_shape: Scalar, prerequisite, or candidate-card field dimensions.
        dtype: Stored Route field type receiving cast replacement values.
        enabled: Three independent game write flags.
    """
    # Exercise first, last, and interior slots with distinct existing values.
    shape = (3, 70) + trailing_shape
    stored = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
    slots = np.asarray([0, 69, 35], dtype=np.int32)
    values = np.full((3,) + trailing_shape, 257, dtype=np.int32)
    expected = stored.copy()
    for game, active in enumerate(enabled):
        if active:
            expected[game, slots[game]] = values[game].astype(dtype)

    # NumPy updates only enabled games; production must preserve every other byte.
    actual = jax.jit(route_store._write_slot)(
        jnp.asarray(stored), jnp.asarray(slots),
        jnp.asarray(enabled), jnp.asarray(values)
    )
    np.testing.assert_array_equal(np.asarray(actual), expected)
    assert actual.dtype == stored.dtype


def _state() -> object:
    """Initialize a two-player state with room for two routes.

    Reset a seed-zero game with fixed player order and add a leading batch axis.
    Initialize the HSM with the standard two-player layout and a route capacity
    of two.

    Returns:
        An initialized HSM state for one two-player game.
    """

    # Initialize two-player memory with the original two-route capacity.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(0))
    authority = jax.tree.map(lambda value: value[None], authority)
    return h_group.HSM(
        game_topology.Topology.standard(2), route_capacity=2
    ).initialize(authority)


def _insert_play_route(
    state: object,
    identity_mask: int,
    variant_bits: int,
    final_kind: int = int(hsm_types.RouteKind.PLAY),
) -> object:
    """Insert a route to card five without prerequisites.

    Fill the unused prerequisite and candidate fields with empty values. Insert
    the supplied identity mask and variant membership for physical card five,
    using the requested final route kind.

    Args:
        state: HSM state in which to insert the route.
        identity_mask: Identity bits assigned to the route focus.
        variant_bits: Variant-membership bits assigned to the route.
        final_kind: Encoded final route kind, including any Save reason flags.

    Returns:
        The HSM state returned by route insertion, including any merged route or
        overflow flag.
    """

    # Store the Play focus on card five with no prerequisite supplier.
    fields = jax.tree.map(
        lambda value: value[:, 0], route_store.empty_routes(1, 1, state.hand_card_ids.shape[-1])
    )
    record = route_prescriptions.route_record(
        fields, variant_bits=jnp.asarray([variant_bits], jnp.uint32),
        focus_card_id=jnp.asarray([5], jnp.int8),
        identity_mask=jnp.asarray([identity_mask], jnp.uint32),
        final_kind=jnp.asarray([final_kind], jnp.int8),
    )
    return route_store.insert_route(state, valid=jnp.asarray([True]), record=record)


def _connection_route(
    state: object,
    candidates: tuple[int, ...],
    final_kind: int = int(hsm_types.RouteKind.PLAY),
) -> object:
    """Insert a route with one Prompt prerequisite.

    Place the supplied physical card IDs in the first prerequisite's candidate
    list for player zero. Connect that red-one prerequisite to focus card five
    and leave the other prerequisite fields empty.

    Args:
        state: HSM state in which to insert the connection.
        candidates: Ordered physical card IDs that can supply the red-one
            prerequisite.
        final_kind: Encoded final route kind, including any Save reason flags.

    Returns:
        The state returned after inserting the route for variant zero.
    """

    # Store the final focus with its one Prompt prerequisite.
    hand_size = game_topology.Topology.standard(2).hand_size
    cards = jnp.full((1, 4, hand_size), -1, dtype=jnp.int8)
    cards = cards.at[0, 0, : len(candidates)].set(
        jnp.asarray(candidates, dtype=jnp.int8)
    )
    fields = jax.tree.map(
        lambda value: value[:, 0], route_store.empty_routes(1, 1, hand_size)
    )
    fields.update(
        route_prerequisite_identity_masks=jnp.asarray([[1, 0, 0, 0]], jnp.uint32),
        route_candidate_card_ids=cards,
        route_candidate_counts=jnp.asarray([[len(candidates), 0, 0, 0]], jnp.int8),
        route_prerequisite_kinds=jnp.asarray(
            [[int(hsm_types.RouteKind.PROMPT), 0, 0, 0]], jnp.int8
        ),
        route_prerequisite_owners=jnp.asarray([[0, -1, -1, -1]], jnp.int8),
        route_prerequisite_count=jnp.asarray([1], jnp.int8),
    )
    record = route_prescriptions.route_record(
        fields, variant_bits=jnp.asarray([1], jnp.uint32),
        focus_card_id=jnp.asarray([5], jnp.int8),
        identity_mask=jnp.asarray([1], jnp.uint32),
        final_kind=jnp.asarray([final_kind], jnp.int8),
    )
    return route_store.insert_route(state, valid=jnp.asarray([True]), record=record)


def _transition(
    *, revealed: int, successful: bool, fireworks: int
) -> hsm_types.PublicTransition:
    """Build a public card-removal transition for route tests.

    Record an accepted removal of player zero's first card and a turn change to
    player one. Fill the chosen revealed identity, play result, and red firework
    height while keeping the remaining test fields fixed.

    Args:
        revealed: Revealed identity index for the removed card.
        successful: Whether the removed card was played successfully.
        fireworks: Red firework height after the removal.

    Returns:
        A one-game public transition with no draw, discards, or terminal flag.
    """

    # Build the public card-removal facts consumed by the route lifecycle.
    return hsm_types.PublicTransition(
        accepted=jnp.asarray([True]),
        next_player=jnp.asarray([1], dtype=jnp.int8),
        next_hand_card_ids=jnp.zeros((1, 2, 5), dtype=jnp.int8),
        owner_identity_masks=jnp.full(
            (1, 2, 5), (1 << 25) - 1, dtype=jnp.uint32
        ),
        removed_card_id=jnp.asarray([0], dtype=jnp.int8),
        removed_slot=jnp.asarray([0], dtype=jnp.int8),
        public_fireworks=jnp.asarray([[fireworks, 0, 0, 0, 0]], dtype=jnp.int8),
        public_discards=jnp.zeros((1, 25), dtype=jnp.int8),
        public_tokens=jnp.asarray([8], dtype=jnp.int8),
        terminal=jnp.asarray([False]),
        revealed_identity=jnp.asarray([revealed], dtype=jnp.int8),
        play_successful=jnp.asarray([successful]),
        drawn_card_id=jnp.asarray([-1], dtype=jnp.int8),
        discarded_unclued=jnp.asarray([False]),
        prior_owner_identity_masks=jnp.full(
            (1, 2, 5), hsm_types.FULL_IDENTITY_MASK, dtype=jnp.uint32
        ),
    )


def _card(identity: int) -> jax.Array:
    """Encode one identity as a color-by-rank card array.

    Create a length-25 one-hot vector for the requested identity. Reshape it
    into the five-color, five-rank layout used by the environment hands.

    Args:
        identity: Zero-based identity index in color-major order.

    Returns:
        A float32 array shaped [5, 5] with one entry set to one.
    """

    # Encode the requested color and rank into the physical card array.
    return jax.nn.one_hot(identity, 25, dtype=jnp.float32).reshape(5, 5)


def _reveal_case(revealed: int) -> tuple[h_group.HSM, object, object]:
    """Build a hand whose first reveal can remove an observer view.

    Set the first player's physical cards and restrict the first view's first
    slot to red two or red five. Fix the remaining slot masks so the test can
    detect conditioning before the hand shifts.

    Args:
        revealed: Identity placed in player zero's first physical hand slot.

    Returns:
        A tuple containing the HSM, the one-game authority state, and the
        initialized HSM state with the chosen guard masks.
    """

    # Prepare a first-card reveal that can distinguish the observer interpretations.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(7))
    hands = jnp.zeros_like(authority.player_hands)
    hands = hands.at[0].set(
        jnp.stack((_card(revealed), _card(1), _card(1), _card(2), _card(3)))
    )
    hands = hands.at[1].set(
        jnp.stack(tuple(_card(value) for value in range(10, 15)))
    )
    authority = jax.tree.map(
        lambda value: value[None], authority.replace(player_hands=hands)
    )
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)
    guards = state.variant_guard_masks[0, 0]
    guards = guards.at[0].set((1 << 1) | (1 << 4))
    guards = guards.at[1:3].set(jnp.uint32(1 << 1))
    guards = guards.at[3:].set(jnp.asarray((1 << 2, 1 << 3), dtype=jnp.uint32))
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0].set(guards),
    )
    return machine, authority, state


def _after_reveal(authority: object, *, draw: bool) -> object:
    """Shift the first hand and optionally add a replacement card.

    Remove player zero's first card and shift its literal knowledge and clue
    flags with the hand. Fill the last slot with a blue one or an empty card,
    advance the actor and turn, and increment the dealt count only for a draw.

    Args:
        authority: One-game authority state before the first card is removed.
        draw: Whether to place a blue one with unrestricted knowledge in the
            last slot.

    Returns:
        A replaced authority state containing the shifted hand and updated turn
        fields.
    """

    # Shift the first hand after removal and optionally append the replacement card.
    hands = authority.player_hands.at[:, 0, :-1].set(
        authority.player_hands[:, 0, 1:]
    )
    hands = hands.at[:, 0, -1].set(_card(20) if draw else 0)
    knowledge = authority.card_knowledge.at[:, 0, :-1].set(
        authority.card_knowledge[:, 0, 1:]
    )
    knowledge = knowledge.at[:, 0, -1].set(1 if draw else 0)
    colors = authority.colors_revealed.at[:, 0, :-1].set(
        authority.colors_revealed[:, 0, 1:]
    )
    colors = colors.at[:, 0, -1].set(0)
    ranks = authority.ranks_revealed.at[:, 0, :-1].set(
        authority.ranks_revealed[:, 0, 1:]
    )
    ranks = ranks.at[:, 0, -1].set(0)
    current = jnp.zeros_like(authority.cur_player_idx).at[:, 1].set(1)
    return authority.replace(
        player_hands=hands,
        card_knowledge=knowledge,
        colors_revealed=colors,
        ranks_revealed=ranks,
        cur_player_idx=current,
        num_cards_dealt=authority.num_cards_dealt + int(draw),
        turn=authority.turn + 1,
    )


@pytest.mark.jax
def test_compatible_identity_lanes_share_one_variant_tagged_route() -> None:
    """Check that compatible identity masks share one route row.

    Insert two no-prerequisite routes with the same focus and variant
    membership. Require one occupied row containing both identity bits and no
    capacity overflow.
    """

    # Insert compatible identity meanings and inspect their shared route row and variant
    # tags.
    merged = _insert_play_route(_insert_play_route(_state(), 1, 1), 1 << 5, 1)

    assert int(jnp.sum(merged.route_variant_bits != 0)) == 1
    assert int(merged.route_variant_bits[0, 0]) == 1
    assert int(merged.route_identity_mask[0, 0]) == (1 | (1 << 5))
    assert not bool(merged.capacity_overflow[0])


@pytest.mark.jax
def test_route_allocation_overflow_preserves_complete_existing_records():
    """Reject a third distinct prescription without partially replacing storage."""
    # Two unrelated memberships fill the bank; a third cannot merge either row.
    state = _insert_play_route(_insert_play_route(_state(), 1, 1), 32, 2)
    assert not bool(state.capacity_overflow[0])
    rejected = _insert_play_route(state, 1024, 4)

    # Only the sticky failure flag changes when no complete record can fit.
    assert bool(rejected.capacity_overflow[0])
    retained = rejected.replace(capacity_overflow=state.capacity_overflow)
    for original, actual in zip(jax.tree.leaves(state), jax.tree.leaves(retained)):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.jax
def test_prompt_and_finesse_project_to_distinct_authoritative_lanes() -> None:
    """Check that Prompt and Finesse routes produce separate notes.

    Insert routes of the two kinds with different identity masks and project
    their card notes. Require each note kind to contain only the mask assigned
    to its route.
    """

    # Project both connection kinds and inspect their separate authoritative notes.
    state = _insert_play_route(_state(), 1, 1, int(hsm_types.RouteKind.PROMPT))
    state = _insert_play_route(
        state, 1 << 5, 1, int(hsm_types.RouteKind.FINESSE)
    )
    domains = jnp.full((1, 1, 2, 5), (1 << 25) - 1, dtype=jnp.uint32)
    notes = card_notes.project_card_notes(
        state,
        grounded_masks=domains,
        semantic_identity_masks=domains,
        trash_identity_masks=jnp.zeros((1, 1, 2), dtype=jnp.uint32),
        hand_card_ids=state.hand_card_ids[:, None],
        active=jnp.asarray([[True]]),
        variant_limit=1,
    ).masks[0, 0, 1, 0]

    assert int(notes[int(hsm_types.CardNoteKind.PROMPT)]) == 1
    assert int(notes[int(hsm_types.CardNoteKind.FINESSE)]) == 1 << 5


@pytest.mark.jax
def test_distinct_save_provenance_uses_the_existing_route_byte() -> None:
    """Check how separate and combined Save reasons are stored.

    Insert separate five-Save and two-Save routes and compare their decoded
    reason flags with a combined route. Require the existing final-kind array to
    retain the same storage size.
    """

    # Store separate and combined Save reasons and inspect the original provenance byte.
    state = _insert_play_route(
        _state(),
        1 << 1,
        1,
        int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_FIVE_FLAG,
    )
    state = _insert_play_route(
        state,
        1 << 1,
        1,
        int(hsm_types.RouteKind.SAVE) | hsm_types.SAVE_TWO_FLAG,
    )
    routes = route_state.current_routes(state, jnp.asarray([0]))
    active = routes.active[0]
    combined = _insert_play_route(
        _state(),
        1 << 1,
        1,
        int(hsm_types.RouteKind.SAVE)
        | hsm_types.SAVE_FIVE_FLAG
        | hsm_types.SAVE_TWO_FLAG,
    )
    combined_routes = route_state.current_routes(combined, jnp.asarray([0]))

    assert int(jnp.sum(active)) == 2
    assert sorted(routes.save_reasons[0, active].tolist()) == [
        hsm_types.SAVE_FIVE_FLAG,
        hsm_types.SAVE_TWO_FLAG,
    ]
    assert int(combined_routes.save_reasons[0, 0]) == (
        hsm_types.SAVE_FIVE_FLAG | hsm_types.SAVE_TWO_FLAG
    )
    assert _state().route_final_kind.nbytes == state.route_final_kind.nbytes


@pytest.mark.jax
def test_exactly_converged_variants_reclaim_the_later_row() -> None:
    """Check that identical views merge into the earlier row.

    Give two variants the same observer and guard masks and attach one route to
    both. Merge them and require the later row to become inactive while the
    route keeps the earlier membership.
    """

    # Make two interpretations identical and require the later storage row to be
    # reclaimed.
    state = _state()
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 1].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 1].set(
            state.variant_guard_masks[0, 0]
        ),
    )
    state = _insert_play_route(state, 1, 3)

    merged = observer_state.merge_variants(state)

    assert merged.variant_outer[0, :2].tolist() == [0, -1]
    assert int(merged.route_variant_bits[0, 0]) == 1
    assert int(jnp.sum(merged.variant_outer >= 0)) == 1


@pytest.mark.jax
def test_one_slot_sibling_guards_recombine_without_losing_correlation() -> None:
    """Check that views differing in one slot merge their masks.

    Make two otherwise equal views differ between red one and blue one in their
    first slot. Merge them and require the first slot to keep both possibilities
    without changing the other slots.
    """

    # Merge sibling views differing in one slot and inspect the resulting correlated
    # masks.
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

    merged = observer_state.merge_variants(state)

    assert merged.variant_outer[0, :2].tolist() == [0, -1]
    assert int(merged.variant_guard_masks[0, 0, 0]) == int(red_one | blue_one)
    assert merged.variant_guard_masks[0, 0, 1:].tolist() == first[1:].tolist()


@pytest.mark.jax
def test_search_child_plan_remains_compact_through_commit():
    """Keep exact original observer guards in one compact bank through commit."""
    # An unchanged search retains both literal observers, including a route
    # belonging only to Alice, without reserving children beneath every parent.
    state = _insert_play_route(_state(), 1, 1)
    views = SimpleNamespace(
        grounding=SimpleNamespace(observer_domains=state.variant_guard_masks),
        variant_active=state.variant_outer >= 0,
    )
    projection = SimpleNamespace(
        valid=jnp.zeros((32, 1), dtype=jnp.bool_),
        guards=state.variant_guard_masks.reshape(32, 1, 5),
    )
    _, search = clue_partition_search.initialize_search(
        state, views, jnp.ones((1, 32, 1), dtype=jnp.uint32),
        jnp.zeros((1, 32, 1, 5), dtype=jnp.bool_),
        jnp.zeros((1, 32), dtype=jnp.bool_), projection,
    )

    assert search.plan.guards.shape == (1, 32, 5)
    assert search.plan.parents[0, :3].tolist() == [0, 1, -1]
    committed, memberships = observer_state.split_child_plan(
        state, search.plan, state.variant_outer >= 0
    )
    assert memberships[0, :3].tolist() == [1, 2, 0]
    for actual, expected in zip(jax.tree.leaves(committed), jax.tree.leaves(state)):
        assert jnp.array_equal(actual, expected)


@pytest.mark.jax
def test_compact_children_preserve_parent_order_and_exact_memberships():
    """Allocate interleaved compact children in deterministic parent order."""
    # Two parents arrive interleaved, but their first children keep their seats
    # and subsequent children inherit precisely the original parent's records.
    state = _insert_play_route(_state(), 1, 1)
    parents = jnp.full((1, 32), -1, dtype=jnp.int8)
    parents = parents.at[0, :4].set(jnp.asarray([1, 0, 1, 0], dtype=jnp.int8))
    guards = jnp.full((1, 32, 5), (1 << 25) - 1, dtype=jnp.uint32)
    guards = guards.at[0, :4, 0].set(jnp.asarray([1, 2, 4, 8], dtype=jnp.uint32))
    plan = observer_state.ChildPlan(parents, guards, jnp.asarray([False]))

    updated, memberships = jax.jit(observer_state.split_child_plan)(
        state, plan, jnp.asarray([[True, True]])
    )

    assert memberships[0, :4].tolist() == [2, 1, 8, 4]
    assert updated.variant_guard_masks[0, :4, 0].tolist() == [2, 1, 8, 4]
    assert int(updated.route_variant_bits[0, 0]) == 5
    assert not bool(updated.capacity_overflow[0])


@pytest.mark.jax
def test_infeasible_parent_retracts_without_capacity_overflow() -> None:
    """Check that an unsatisfiable selected view is removed.

    Select a parent variant and supply no valid child partition. Require its row
    to become inactive, its returned memberships to be empty, and its capacity
    flag to remain clear.
    """

    # Make the selected parent unsatisfiable and require retraction without a false
    # overflow.
    state = _state()
    partitions = jnp.full((1, 32, 1, 5), (1 << 25) - 1, dtype=jnp.uint32)
    valid = jnp.zeros((1, 32, 1), dtype=jnp.bool_)
    selected = jnp.zeros((1, 32), dtype=jnp.bool_).at[0, 0].set(True)

    retracted, memberships = observer_state.split_all_variants_with_membership(
        state,
        partition_guard_masks=partitions,
        partition_valid=valid,
        selected_parents=selected,
    )

    assert int(retracted.variant_outer[0, 0]) == -1
    assert not bool(retracted.capacity_overflow[0])
    assert not bool(jnp.any(memberships))


@pytest.mark.jax
@pytest.mark.parametrize("children", (31, 32))
def test_partition_guards_fill_available_slots_or_fail_atomically(children):
    """Preserve distinct child guards up to capacity and reject excess children.

    Args:
        children: Number of children requested while another observer stays put.
    """
    # Alice can occupy her original slot and the thirty currently unused slots.
    state = _insert_play_route(_state(), 1, 1)
    state = state.replace(
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(1)
    )
    full = (1 << 25) - 1
    partitions = jnp.full((1, 2, 32, 5), full, dtype=jnp.uint32)
    identities = jnp.left_shift(jnp.uint32(1), jnp.arange(32, dtype=jnp.uint32) % 25)
    partitions = partitions.at[0, 0, :, 0].set(identities)
    valid = jnp.zeros((1, 2, 32), dtype=jnp.bool_)
    valid = valid.at[0, 0, :children].set(True)
    updated, memberships = jax.jit(
        observer_state.split_all_variants_with_membership
    )(
        state, partition_guard_masks=partitions, partition_valid=valid,
        selected_parents=jnp.asarray([[True, False]]),
    )

    # An overflowing split cannot publish even its otherwise valid first child.
    assert bool(updated.capacity_overflow[0]) is (children == 32)
    if children == 32:
        assert not bool(jnp.any(memberships))
        retained = updated.replace(capacity_overflow=state.capacity_overflow)
        assert all(jnp.array_equal(a, b) for a, b in zip(
            jax.tree.leaves(retained), jax.tree.leaves(state)
        ))
        return

    # Successful allocation preserves each distinct guard and the other observer.
    slots = [0] + list(range(2, 32))
    expected = [[1 << (child % 25)] + [full] * 4 for child in range(31)]
    assert updated.variant_guard_masks[0, jnp.asarray(slots)].tolist() == expected
    assert jnp.array_equal(
        updated.variant_guard_masks[0, 1], state.variant_guard_masks[0, 1]
    )
    assert memberships[0, 0].tolist() == [1 << slot for slot in slots] + [0]
    assert int(updated.route_variant_bits[0, 0]) == (1 << 32) - 3
    assert int(updated.good_touch_variant_bits[0, 0]) == (1 << 32) - 3


@pytest.mark.jax
def test_revealed_identity_retracts_exactly_unsupported_outer_variant() -> None:
    """Check that a reveal removes only the unsupported observer view.

    Attach route and Good Touch records to the first variant, then compare a
    supported reveal with an unsupported one. Require the unsupported view and
    its memberships to be cleared while the other observer survives.
    """

    # Reveal the physical identity and remove only the outside interpretation that
    # excludes it.
    state = _insert_play_route(_state(), 1, 1)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(0),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(1),
    )
    observer_domains = jnp.zeros((1, 2, 10), dtype=jnp.uint32)
    observer_domains = observer_domains.at[0, 0, 0].set(1 << 1)

    supported = observer_state.condition_revealed_variants(
        state,
        actor=jnp.asarray([0], dtype=jnp.int8),
        removed_slot=jnp.asarray([0], dtype=jnp.int8),
        revealed_identity=jnp.asarray([1], dtype=jnp.int8),
        accepted=jnp.asarray([True]),
        observer_domains=observer_domains,
        variant_limit=2,
    )

    conditioned = observer_state.condition_revealed_variants(
        state,
        actor=jnp.asarray([0], dtype=jnp.int8),
        removed_slot=jnp.asarray([0], dtype=jnp.int8),
        revealed_identity=jnp.asarray([0], dtype=jnp.int8),
        accepted=jnp.asarray([True]),
        observer_domains=observer_domains,
        variant_limit=2,
    )

    assert supported.variant_outer[0, :2].tolist() == [0, 1]
    assert int(supported.good_touch_variant_bits[0, 0]) == 1
    assert int(supported.route_variant_bits[0, 0]) == 1
    assert conditioned.variant_outer[0, :2].tolist() == [-1, 1]
    assert int(conditioned.good_touch_variant_bits[0, 0]) == 0
    assert int(conditioned.route_variant_bits[0, 0]) == 0
    assert not bool(conditioned.capacity_overflow[0])


@pytest.mark.jax
@pytest.mark.parametrize(
    ("action_id", "revealed", "draw", "variant_survives"),
    ((0, 1, False, False), (5, 4, True, True)),
)
def test_selected_card_action_conditions_reveal_before_compaction(
    action_id: int,
    revealed: int,
    draw: bool,
    variant_survives: bool,
) -> None:
    """Check reveal filtering before hand slots shift.

    Apply a selected card action to a hand with restricted first-slot
    possibilities. Compare variant survival, shifted card IDs, and the surviving
    or cleared guard masks, including the optional new card.

    Args:
        action_id: Environment action ID: discard slot zero or play slot zero.
        revealed: Identity index of the card removed from the first slot.
        draw: Whether the following authority state includes a replacement card.
        variant_survives: Expected survival of the restricted observer variant
            after the reveal.
    """

    # Apply the reveal restriction before checking the shifted hand slots and route
    # references.
    machine, before, state = _reveal_case(revealed)
    drawn_card_id = int(before.num_cards_dealt[0])

    update = machine.step_selected(
        state,
        before,
        _after_reveal(before, draw=draw),
        jnp.asarray([action_id], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert bool(update.next_state.variant_outer[0, 0] >= 0) is variant_survives
    expected_hand = [1, 2, 3, 4, drawn_card_id if draw else -1]
    assert update.next_state.hand_card_ids[0, 0].tolist() == expected_hand
    if variant_survives:
        assert update.next_state.variant_guard_masks[0, 0].tolist() == [
            1 << 1,
            1 << 1,
            1 << 2,
            1 << 3,
            (1 << 25) - 1 if draw else 0,
        ]
    else:
        assert not bool(jnp.any(update.next_state.variant_guard_masks[0, 0]))
    assert not bool(update.next_state.capacity_overflow[0])


@pytest.mark.jax
def test_save_provenance_survives_split_lifecycle_and_clear() -> None:
    """Check Save reasons while route memberships split and clear.

    Split a route's parent view, satisfy its Prompt prerequisite, and read the
    final Save from each child. Clear the child memberships in turn and require
    the last removal to reset the route fields.
    """

    # Split and clear route memberships while inspecting the retained Save reasons.
    encoded = (
        int(hsm_types.RouteKind.SAVE)
        | hsm_types.SAVE_FIVE_FLAG
        | hsm_types.SAVE_TWO_FLAG
    )
    state = _connection_route(_state(), (0,), encoded)
    partitions = jnp.full((1, 2, 2, 5), (1 << 25) - 1, dtype=jnp.uint32)
    partitions = partitions.at[0, 0, 0, 0].set(1)
    partitions = partitions.at[0, 0, 1, 0].set(1 << 5)
    valid = jnp.zeros((1, 2, 2), dtype=jnp.bool_).at[0, 0].set(True)
    selected = jnp.asarray([[True, False]])
    split, memberships = observer_state.split_all_variants_with_membership(
        state,
        partition_guard_masks=partitions,
        partition_valid=valid,
        selected_parents=selected,
    )
    child_bits = int(jnp.bitwise_or.reduce(memberships[0, 0]))

    advanced = relationship_lifecycle.advance_route_lifecycle(
        split,
        jnp.asarray([0]),
        jnp.asarray([int(hsm_types.ActionKind.PLAY)]),
        jnp.asarray([0]),
        _transition(revealed=0, successful=True, fireworks=1),
        effective_indices=jnp.zeros((1, 3, 2), dtype=jnp.int8),
        variant_active=split.variant_outer[:, :3] >= 0,
    )
    first = route_state.current_routes(advanced, jnp.asarray([0]))
    second = route_state.current_routes(advanced, jnp.asarray([2]))
    partial = route_store.clear_route_membership(
        advanced, jnp.asarray([1], dtype=jnp.uint32)
    )
    reclaimed = route_store.clear_route_membership(
        partial, jnp.asarray([4], dtype=jnp.uint32)
    )

    assert child_bits == 5
    assert int(advanced.route_variant_bits[0, 0]) == child_bits
    for routes in (first, second):
        assert int(routes.kind[0, 0]) == int(hsm_types.RouteKind.SAVE)
        assert (
            int(routes.save_reasons[0, 0])
            == hsm_types.SAVE_FIVE_FLAG | hsm_types.SAVE_TWO_FLAG
        )
    assert int(partial.route_variant_bits[0, 0]) == 4
    assert int(partial.route_final_kind[0, 0]) == encoded
    assert int(reclaimed.route_variant_bits[0, 0]) == 0
    assert int(reclaimed.route_focus_card_id[0, 0]) == -1
    assert int(reclaimed.route_final_kind[0, 0]) == 0


@pytest.mark.jax
def test_incompatible_guard_memberships_never_merge() -> None:
    """Check that different variant memberships keep separate routes.

    Insert otherwise equal routes for different variant bits. Require two
    occupied rows with their original memberships intact.
    """

    # Give the routes incompatible interpretation memberships and retain their separate
    # records.
    guarded = _insert_play_route(_insert_play_route(_state(), 1, 1), 1, 2)

    assert int(jnp.sum(guarded.route_variant_bits != 0)) == 2
    assert guarded.route_variant_bits[0, :2].tolist() == [1, 2]


@pytest.mark.jax
def test_successful_prompt_advances_to_the_publicly_ready_focus() -> None:
    """Check that a successful Prompt exposes the final Play.

    Play the route's only red-one candidate successfully and advance the red
    firework. Require the route cursor, final kind, priority, owner, and focus
    card to identify the resulting Play.
    """

    # Accept the successful Prompt supplier and inspect the now-ready final Play focus.
    advanced = relationship_lifecycle.advance_route_lifecycle(
        _connection_route(_state(), (0,)),
        jnp.asarray([0]),
        jnp.asarray([int(hsm_types.ActionKind.PLAY)]),
        jnp.asarray([0]),
        _transition(revealed=0, successful=True, fireworks=1),
        effective_indices=jnp.zeros((1, 2, 2), dtype=jnp.int8),
        variant_active=jnp.asarray([[True, True]]),
    )
    routes = route_state.current_routes(advanced, jnp.asarray([0]))

    assert int(advanced.route_cursor[0, 0]) == 1
    assert int(routes.kind[0, 0]) == int(hsm_types.RouteKind.PLAY)
    assert int(routes.priority[0, 0]) == 2
    assert int(routes.owner[0, 0]) == 1
    assert int(routes.candidate_card_id[0, 0]) == 5


@pytest.mark.jax
def test_wrong_successful_prompt_advances_to_the_next_candidate() -> None:
    """Check that a different successful card advances the candidate.

    Reveal a yellow one from the first candidate of a red-one Prompt route.
    Require the route to keep its membership and move to the second candidate
    with Prompt priority.
    """

    # Play a different successful card and inspect advancement to the next supplier
    # candidate.
    advanced = relationship_lifecycle.advance_route_lifecycle(
        _connection_route(_state(), (0, 1)),
        jnp.asarray([0]),
        jnp.asarray([int(hsm_types.ActionKind.PLAY)]),
        jnp.asarray([0]),
        _transition(revealed=5, successful=True, fireworks=0),
        effective_indices=jnp.zeros((1, 2, 2), dtype=jnp.int8),
        variant_active=jnp.asarray([[True, True]]),
    )
    routes = route_state.current_routes(advanced, jnp.asarray([0]))

    assert int(advanced.route_candidate_indices[0, 0, 0]) == 1
    assert int(advanced.route_variant_bits[0, 0]) == 1
    assert int(routes.candidate_card_id[0, 0]) == 1
    assert int(routes.priority[0, 0]) == 4


@pytest.mark.jax
def test_public_prompt_progress_preserves_both_supported_memberships() -> None:
    """Advance both surviving views when a public play supplies the prerequisite.

    Share a two-candidate Prompt route between two variants and give only the
    second variant the played card as its effective candidate. The other view
    defers its candidate, and public stack progress advances both memberships.
    """

    # Both views survive even though they originally selected different suppliers.
    base = _state()
    state = _connection_route(base, (0, 1)).replace(
        variant_outer=base.variant_outer.at[0, 1].set(0),
        route_variant_bits=jnp.asarray([[3, 0]], dtype=jnp.uint32),
    )
    effective = jnp.zeros((1, 2, 2), dtype=jnp.int8).at[0, 1, 0].set(1)
    advanced = relationship_lifecycle.advance_route_lifecycle(
        state,
        jnp.asarray([0]),
        jnp.asarray([int(hsm_types.ActionKind.PLAY)]),
        jnp.asarray([1]),
        _transition(revealed=0, successful=True, fireworks=1),
        effective,
        jnp.asarray([[True, True]]),
    )

    assert int(advanced.route_variant_bits[0, 0]) == 3
    assert int(advanced.route_cursor[0, 0]) == 1


@pytest.mark.jax
def test_prompt_advance_reclaims_unprojectable_shared_membership() -> None:
    """Check that advancing a Prompt drops an unavailable view.

    Share a route between two variants but mark only the first as available for
    projection. Play the first candidate with the wrong identity and require the
    route to advance its candidate index with only the available membership.
    """

    # Advance the shared Prompt and inspect removal of the interpretation that can no
    # longer project it.
    base = _state()
    state = _connection_route(base, (0, 1)).replace(
        variant_outer=base.variant_outer.at[0, 1].set(0),
        route_variant_bits=jnp.asarray([[3, 0]], dtype=jnp.uint32),
    )
    advanced = relationship_lifecycle.advance_route_lifecycle(
        state,
        jnp.asarray([0]),
        jnp.asarray([int(hsm_types.ActionKind.PLAY)]),
        jnp.asarray([0]),
        _transition(revealed=1, successful=True, fireworks=0),
        jnp.zeros((1, 2, 2), dtype=jnp.int8),
        jnp.asarray([[True, False]]),
    )

    assert int(advanced.route_variant_bits[0, 0]) == 1
    assert int(advanced.route_candidate_indices[0, 0, 0]) == 1


@pytest.mark.jax
@pytest.mark.parametrize(
    "action_kind",
    [
        hsm_types.ActionKind.PLAY,
        hsm_types.ActionKind.DISCARD,
        hsm_types.ActionKind.REVEAL_COLOR,
        hsm_types.ActionKind.REVEAL_RANK,
    ],
)
def test_other_actions_preserve_observer_prompts(action_kind):
    """Defer each observer's prompt when its owner chooses another action.

    Args:
        action_kind: Unrelated play, discard, or clue chosen by the prompt owner.
    """
    # Keep the original supplier and focus while another card or clue is chosen.
    state = _connection_route(_state(), (0, 1))
    is_play = action_kind == hsm_types.ActionKind.PLAY
    card_id = 2 if action_kind <= hsm_types.ActionKind.PLAY else -1
    transition = _transition(revealed=5, successful=is_play, fireworks=0).replace(
        removed_card_id=jnp.asarray([card_id], dtype=jnp.int8),
        removed_slot=jnp.asarray([card_id], dtype=jnp.int8),
    )
    advanced = relationship_lifecycle.advance_route_lifecycle(
        state, jnp.asarray([0]), jnp.asarray([int(action_kind)]),
        jnp.asarray([card_id]), transition,
        effective_indices=jnp.zeros((1, 2, 2), dtype=jnp.int8),
        variant_active=jnp.asarray([[True, True]]),
    )
    routes = route_state.current_routes(advanced, jnp.asarray([0]))

    # Deferral changes neither membership, candidate ordering, nor readiness.
    assert int(advanced.route_variant_bits[0, 0]) == 1
    assert int(advanced.route_cursor[0, 0]) == 0
    assert int(advanced.route_candidate_indices[0, 0, 0]) == 0
    assert int(advanced.route_focus_card_id[0, 0]) == 5
    assert int(routes.candidate_card_id[0, 0]) == 0
    assert int(routes.kind[0, 0]) == int(hsm_types.RouteKind.PROMPT)


@pytest.mark.jax
@pytest.mark.parametrize("revealed, successful", [(5, True), (0, False)])
def test_failed_or_exhausted_prompts_still_end(revealed, successful):
    """Retire a failed prescribed play or an exhausted wrong candidate.

    Args:
        revealed: Identity revealed by the only original prompt candidate.
        successful: Whether that candidate actually played successfully.
    """
    # Deferral applies to other choices, not an unsuccessful prescribed response.
    state = _connection_route(_state(), (0,))
    advanced = relationship_lifecycle.advance_route_lifecycle(
        state, jnp.asarray([0]), jnp.asarray([int(hsm_types.ActionKind.PLAY)]),
        jnp.asarray([0]),
        _transition(revealed=revealed, successful=successful, fireworks=0),
        effective_indices=jnp.zeros((1, 2, 2), dtype=jnp.int8),
        variant_active=jnp.asarray([[True, True]]),
    )
    assert int(advanced.route_variant_bits[0, 0]) == 0
    assert int(advanced.route_focus_card_id[0, 0]) == -1


@pytest.mark.jax
@pytest.mark.parametrize(
    "removed, survives", [((0,), True), ((0, 1), False), ((5,), False)]
)
def test_prompt_survives_only_with_its_focus_and_an_original_supplier(
    removed, survives
):
    """Remove impossible connections while keeping an available original supplier.

    Args:
        removed: Stable card IDs no longer present after public hand updates.
        survives: Whether the original connection still has both endpoints.
    """
    # New draws cannot replace the original candidates or the promised focus.
    state = _connection_route(_state(), (0, 1))
    missing = jnp.isin(state.hand_card_ids, jnp.asarray(removed))
    state = state.replace(hand_card_ids=jnp.where(missing, -1, state.hand_card_ids))
    remaining = relationship_lifecycle.retract_impossible_routes(state)

    assert bool(remaining.route_variant_bits[0, 0]) is survives
