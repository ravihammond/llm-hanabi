# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check what each observer may infer from the game state.

Build games with controlled cards and saved meanings, then compare the projected
identities and action results. Check that hidden cards cannot leak into an
observer's deductions and that literal knowledge survives failed convention
interpretations.
"""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from rl.game import game_seed
from rl.conventions import h_group
from rl.conventions.h_group import action_projection
from rl.conventions.h_group import authority as authority_lib
from rl.conventions.h_group import copy_grounding
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import good_touch_semantics
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import profiler_evidence
from rl.conventions.h_group import semantic_model


def _brute_required_identity_mask(
    domains: list[int],
    valid: list[bool],
    capacities: list[int],
    gotten: list[bool],
) -> int:
    """Find identities present in gotten cards in every assignment.

    List the allowed identities of each present card and enumerate their
    combinations. Reject combinations that exceed copy counts, then intersect
    the identity sets carried by gotten cards in the remaining combinations.

    Args:
        domains: Identity bit masks for the card positions to enumerate.
        valid: Flags selecting present cards from those positions.
        capacities: Available physical copies for each of the 25 identities.
        gotten: Flags selecting the cards whose required identities are
            compared.

    Returns:
        An identity bit mask present among gotten cards in every complete
        assignment.

    Raises:
        AssertionError: No complete assignment satisfies the supplied physical
            copy limits.
    """

    # Enumerate valid assignments and intersect the identities present in gotten cards.
    cards = [card for card, is_valid in enumerate(valid) if is_valid]
    choices = [
        [identity for identity in range(25) if domains[card] & (1 << identity)]
        for card in cards
    ]
    required: set[int] | None = None
    for assignment in itertools.product(*choices):
        counts = [0] * 25
        for identity in assignment:
            counts[identity] += 1
        if any(count > capacity for count, capacity in zip(counts, capacities)):
            continue
        present = {
            identity
            for card, identity in zip(cards, assignment)
            if gotten[card]
        }
        required = present if required is None else required & present

    assert required is not None, "test relation must have a complete assignment"
    return sum(1 << identity for identity in required)


@pytest.mark.parametrize("num_players", (2, 3, 4, 5))
@pytest.mark.jax
def test_every_topology_projects_all_observer_owner_frames(
    num_players: int,
) -> None:
    """Check the observer and owner dimensions for each player count.

    Reset a game, initialize its HSM, and project all observers for one action.
    Check the hand and hidden-card array shapes and confirm that every starting
    observer is active.

    Args:
        num_players: Standard player count used to check all observer-owner
            combinations.
    """

    # Project each supported player count and inspect the observer-by-owner dimensions.
    environment = jaxmarl.make(
        "hanabi", num_agents=num_players, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(num_players))
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = game_topology.Topology.standard(num_players)
    state = h_group.HSM(topology).initialize(authority)

    views, _ = authority_lib.project_safe_actions(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=num_players,
    )

    assert views.grounded_masks.shape == (
        1,
        num_players,
        num_players,
        topology.hand_size,
    )
    assert views.grounding.subject_domains.shape == (
        1,
        num_players,
        2 * topology.hand_size,
    )
    assert views.variant_active.tolist() == [[True] * num_players]


@pytest.mark.jax
def test_initialize_retains_only_guarded_root_variants() -> None:
    """Check that initial memory stores knowledge without actual cards.

    Initialize two states that differ in another player's physical card. Check
    starting card IDs, observer slots, broad hand restrictions, and Early Game,
    then compare every stored array for equality.
    """

    # Initialize HSM memory and inspect guarded knowledge without exposing physical
    # hidden cards.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(0))
    authority_batch = jax.tree.map(lambda value: value[None], authority)

    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority_batch)
    changed_hands = authority.player_hands.at[1, 0].set(
        jax.nn.one_hot(24, 25, dtype=jnp.float32).reshape(5, 5)
    )
    changed = machine.initialize(
        jax.tree.map(
            lambda value: value[None],
            authority.replace(player_hands=changed_hands),
        )
    )

    assert state.hand_card_ids.tolist() == [
        [list(range(5)), list(range(5, 10))]
    ]
    assert state.hand_card_ids.shape == (1, 2, 5)
    assert state.variant_outer.shape == (1, 32)
    assert state.variant_outer[0, :2].tolist() == [0, 1]
    assert state.variant_outer[0, 2:].tolist() == [-1] * 30
    assert state.variant_guard_masks.shape == (1, 32, 5)
    assert (
        state.variant_guard_masks[0, :2].tolist() == [[(1 << 25) - 1] * 5] * 2
    )
    assert state.early_game_active.tolist() == [True]
    assert not hasattr(state, "literal_identity_masks")
    assert not hasattr(state, "meaning_identity_masks")
    assert not hasattr(state, "source_active")
    assert all(
        jnp.array_equal(left, right)
        for left, right in zip(jax.tree.leaves(state), jax.tree.leaves(changed))
    )


@pytest.mark.jax
def test_hidden_own_physical_identity_cannot_change_classification() -> None:
    """Check that changing the actor's hidden card preserves decisions.

    Replace one actor card with R1 or B5 while leaving knowledge and legal
    actions unchanged. Evaluate the full action list for both games and compare
    Follow, Violation, and overflow results.
    """

    # Change only the actor’s hidden physical identity and compare the resulting
    # decisions.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(17))
    red_one = jax.nn.one_hot(0, 25, dtype=jnp.float32).reshape(5, 5)
    blue_five = jax.nn.one_hot(24, 25, dtype=jnp.float32).reshape(5, 5)
    first = authority.replace(
        player_hands=authority.player_hands.at[0, 0].set(red_one)
    )
    second = authority.replace(
        player_hands=authority.player_hands.at[0, 0].set(blue_five)
    )
    first = jax.tree.map(lambda value: value[None], first)
    second = jax.tree.map(lambda value: value[None], second)
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    action_ids = jnp.arange(topology.action_count, dtype=jnp.int32)[None, :]
    legal = environment.get_legal_moves(authority)["agent_0"][None, :].astype(
        jnp.bool_
    )

    first_result = machine.evaluate_actions(
        machine.initialize(first), first, action_ids, legal
    )
    second_result = machine.evaluate_actions(
        machine.initialize(second), second, action_ids, legal
    )

    assert jnp.array_equal(first_result.follows, second_result.follows)
    assert jnp.array_equal(first_result.violations, second_result.violations)
    assert jnp.array_equal(
        first_result.capacity_overflow, second_result.capacity_overflow
    )


def _nested_same_touch_boundaries() -> tuple[object, ...]:
    """Build two games that differ in Bob's hidden rank-one color.

    Set Cathy as the actor and put either R1 or B1 in Bob's first slot. Batch
    the two game states separately and initialize the shared HSM state from the
    first one.

    Returns:
        A tuple (state, first, second, topology) with the shared HSM state, two
        size-one batched game states, and three-player layout.
    """

    # Prepare matching clue boundaries that differ only in Bob’s hidden rank-one color.
    environment = jaxmarl.make(
        "hanabi", num_agents=3, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(31))
    current = jnp.zeros_like(authority.cur_player_idx).at[2].set(1)
    red_one = jax.nn.one_hot(0, 25, dtype=jnp.float32).reshape(5, 5)
    blue_one = jax.nn.one_hot(20, 25, dtype=jnp.float32).reshape(5, 5)
    first = authority.replace(
        cur_player_idx=current,
        player_hands=authority.player_hands.at[1, 0].set(red_one),
    )
    second = authority.replace(
        cur_player_idx=current,
        player_hands=authority.player_hands.at[1, 0].set(blue_one),
    )
    first = jax.tree.map(lambda value: value[None], first)
    second = jax.tree.map(lambda value: value[None], second)
    topology = game_topology.Topology.standard(3)
    machine = h_group.HSM(topology)
    state = machine.initialize(first)
    return state, first, second, topology


@pytest.mark.jax
def test_outer_guard_blocks_same_touch_leak_into_nested_model() -> None:
    """Check that Bob's view ignores a hidden same-rank color change.

    Give the same rank-one clue in both controlled games. Check that its touches
    and Bob's modeled clue analysis stay equal, while Cathy's view can
    distinguish the visible card.
    """

    # Compare the hidden-color alternatives and require Bob’s nested view to remain
    # independent.
    state, first, second, topology = _nested_same_touch_boundaries()

    rank_one_to_bob = jnp.asarray([[25]], dtype=jnp.int32)
    first_views, first_actions = authority_lib.project_safe_actions(
        state, first, rank_one_to_bob, topology, all_outer=True
    )
    second_views, second_actions = authority_lib.project_safe_actions(
        state, second, rank_one_to_bob, topology, all_outer=True
    )
    bob_card = int(state.hand_card_ids[0, 1, 0])

    assert jnp.array_equal(
        first_actions.touched_slots, second_actions.touched_slots
    )
    assert (
        first_views.subject_identity_masks[0, 1, bob_card]
        == second_views.subject_identity_masks[0, 1, bob_card]
    )
    assert (
        first_views.subject_identity_masks[0, 2, bob_card]
        != second_views.subject_identity_masks[0, 2, bob_card]
    )

    first_work = semantic_model._classify_action_matrix(
        state,
        first,
        rank_one_to_bob,
        jnp.asarray([[True]]),
        topology,
        all_outer=True,
    )
    second_work = semantic_model._classify_action_matrix(
        state,
        second,
        rank_one_to_bob,
        jnp.asarray([[True]]),
        topology,
        all_outer=True,
    )
    assert all(
        jnp.array_equal(left[1], right[1])
        for left, right in zip(
            jax.tree.leaves(first_work.variants.analysis),
            jax.tree.leaves(second_work.variants.analysis),
        )
    )


def _hidden_donor_boundaries() -> tuple[object, object, game_topology.Topology]:
    """Build two games with different hidden donor colors.

    Give Bob an ambiguous useful R1/B1 promise, changing only the actual donor
    color between games. Stack the states and share the promise across all three
    starting observers.

    Returns:
        A tuple (state, boundaries, topology) with the two-game HSM and engine
        states and their three-player layout.
    """

    # Prepare paired boundaries with different hidden colors on the donor card.
    environment = jaxmarl.make(
        "hanabi", num_agents=3, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(75))
    identities = jnp.asarray(
        [[1, 6, 11, 16, 21], [0, 2, 7, 12, 17], [0, 3, 8, 13, 18]]
    )
    hands = jax.nn.one_hot(identities, 25).reshape(3, 5, 5, 5)
    rank_ones = (jnp.arange(25) % 5 == 0).astype(jnp.float32)
    first = authority.replace(
        player_hands=hands,
        card_knowledge=authority.card_knowledge.at[1, 0].set(rank_ones),
        ranks_revealed=authority.ranks_revealed.at[1, 0, 0].set(1),
    )
    second = first.replace(
        player_hands=hands.at[1, 0].set(jax.nn.one_hot(20, 25).reshape(5, 5))
    )
    boundaries = jax.tree.map(
        lambda left, right: jnp.stack((left, right)), first, second
    )
    topology = game_topology.Topology.standard(3)
    state = h_group.HSM(topology).initialize(boundaries)
    red_one, blue_one = 1, 1 << 20
    pair = red_one | blue_one
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[:, 0].set(
            state.hand_card_ids[:, 1, 0]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[:, 0].set(
            pair
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[:, 0].set(7),
    )
    return state, boundaries, topology


@pytest.mark.jax
def test_hidden_secured_donor_cannot_leak_into_owner_relative_trash() -> None:
    """Check that hidden donors do not reveal private duplication.

    Project both donor colors for all observers. Compare Bob's possibilities and
    Duplicated notes across games, then check that Alice's visible-card deductions
    can differ.
    """
    state, boundaries, topology = _hidden_donor_boundaries()
    red_one, blue_one = 1, 1 << 20
    pair = red_one | blue_one
    views, _ = authority_lib.project_safe_actions(
        state,
        boundaries,
        jnp.zeros((2, 1), dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=3,
    )
    duplicated = views.card_notes.masks[..., hsm_types.CardNoteKind.DUPLICATED]

    assert bool(jnp.all(views.variant_active[:, :3]))
    # Bob cannot distinguish the two donors, including when modeling Cathy.
    assert jnp.array_equal(duplicated[0, 1], duplicated[1, 1])
    assert duplicated[:, 1, 2, 0].tolist() == [0, 0]
    assert (views.semantic_identity_masks[:, 1, 2, 0] & pair).tolist() == [
        pair,
        pair,
    ]
    # Alice sees the donor, so Cathy's unknown card duplicates its visible
    # identity.
    assert duplicated[:, 0, 2, 0].tolist() == [red_one, blue_one]
    # The useful donor never establishes its own redundancy.
    assert duplicated[:, 1, 1, 0].tolist() == [0, 0]


@pytest.mark.jax
def test_selected_projection_contains_each_outer_model_once() -> None:
    """Check that a selected action includes each starting observer.

    Classify one play with all observers enabled in a three-player game. Check
    that the first three interpretation slots are active and every unused slot
    remains inactive.
    """

    # Project the selected action and count each original observer model exactly once.
    environment = jaxmarl.make(
        "hanabi", num_agents=3, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(41))
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = game_topology.Topology.standard(3)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    work = semantic_model._classify_action_matrix(
        state,
        authority,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        topology,
        all_outer=True,
    )
    active = work.variants.pre.active.reshape(work.shape)[0, 0]

    assert active[:3].tolist() == [True, True, True]
    assert not bool(jnp.any(active[3:]))


def _batched_subject_witness_case() -> tuple[object, ...]:
    """Build two reset games with different acting players.

    Reset two three-player games and set their actors to seats zero and one.
    Initialize one batched HSM state to test assignment shapes across games and
    observers.

    Returns:
        A tuple (state, authority, topology) with two-game HSM and engine states
        and their three-player layout.
    """

    # Reset two games and arrange different acting players for the batched witness
    # check.
    environment = jaxmarl.make(
        "hanabi", num_agents=3, shuffle_player_order=False
    )
    keys = jax.random.split(jax.random.PRNGKey(43), 2)
    _, authority = jax.vmap(environment.reset)(keys)
    authority = authority.replace(
        cur_player_idx=jax.nn.one_hot(jnp.asarray([0, 1]), 3, dtype=jnp.float32)
    )
    topology = game_topology.Topology.standard(3)
    state = h_group.HSM(topology).initialize(authority)
    return state, authority, topology


@pytest.mark.jax
def test_safe_projection_returns_batched_repairable_witnesses() -> None:
    """Check that saved card assignments can be repaired directly.

    Remove the first assigned identity from each subject's possible cards and
    compare repaired support with a fresh solve. Check the batch shapes and
    confirm that expanded action views omit unused assignment arrays.
    """

    # Project the batched boundaries and repair their saved card assignments directly.
    state, authority, topology = _batched_subject_witness_case()

    views, _ = authority_lib.project_safe_actions(
        state,
        authority,
        jnp.zeros((2, 1), dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=3,
    )

    grounding = views.grounding
    assert grounding.subject_domains.shape == (2, 3, 10)
    assert grounding.subject_matching.shape == (2, 3, 10)
    matched = grounding.subject_matching[..., 0].astype(jnp.int32)
    matched_bit = jnp.left_shift(
        jnp.uint32(1), jnp.maximum(matched, 0).astype(jnp.uint32)
    )
    restricted = grounding.subject_domains.at[..., 0].set(
        grounding.subject_domains[..., 0] & ~matched_bit
    )
    repaired = copy_grounding.repair_grounding(
        restricted,
        grounding.subject_valid,
        grounding.subject_capacities,
        grounding.subject_feasible,
        grounding.subject_matching,
        max_repairs=1,
    )
    fresh = copy_grounding.ground_domains(
        restricted,
        grounding.subject_valid,
        grounding.subject_capacities,
    )

    assert repaired.feasible.tolist() == fresh.feasible.tolist()
    assert repaired.identity_masks.tolist() == fresh.identity_masks.tolist()

    work = semantic_model._classify_action_matrix(
        state,
        authority,
        jnp.zeros((2, 1), dtype=jnp.int32),
        jnp.ones((2, 1), dtype=jnp.bool_),
        topology,
        all_outer=True,
        variant_limit=3,
    )
    action_grounding = work.variants.pre.view.grounding
    assert action_grounding.subject_domains.shape == (6, 0)
    assert action_grounding.subject_matching.shape == (6, 0)


def _required_identity_boundary() -> (
    tuple[object, object, game_topology.Topology]
):
    """Build five gotten cards sharing red and yellow rank-one copies.

    Give the actor five cards that could each be R1 or Y1 and make the other
    hand visibly blue. Mark every actor card as rank-clued and initialize the
    resulting two-player state.

    Returns:
        A tuple (state, authority, topology) with size-one batched HSM and
        engine states and their two-player layout.
    """

    # Prepare five gotten cards sharing the available red and yellow rank-one copies.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(47))
    red_or_yellow_one = jax.nn.one_hot(
        0, 25, dtype=jnp.float32
    ) + jax.nn.one_hot(5, 25, dtype=jnp.float32)
    visible_hand = jax.nn.one_hot(
        jnp.arange(20, 25), 25, dtype=jnp.float32
    ).reshape(5, 5, 5)
    authority = authority.replace(
        player_hands=authority.player_hands.at[1].set(visible_hand),
        card_knowledge=authority.card_knowledge.at[0].set(
            jnp.broadcast_to(red_or_yellow_one, (5, 25))
        ),
        ranks_revealed=authority.ranks_revealed.at[0, :, 0].set(1),
    )
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = game_topology.Topology.standard(2)
    state = h_group.HSM(topology).initialize(authority)
    return state, authority, topology


@pytest.mark.jax
def test_required_actor_identities_match_complete_assignments() -> None:
    """Check required identities against all complete assignments.

    Project the controlled hand and enumerate the possible card assignments
    independently. Check that both R1 and Y1 must occur among gotten cards and
    that the Good Touch calculation proves the same identities.
    """

    # Project required actor identities and compare them with complete card assignments.
    state, authority, topology = _required_identity_boundary()
    views, _ = authority_lib.project_safe_actions(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
        all_outer=True,
        variant_limit=1,
    )
    view = jax.tree.map(lambda value: value[:, 0], views)
    actor = jnp.zeros((1,), dtype=jnp.int8)
    context = good_touch_semantics.good_touch_context(
        view, action_projection._boundary_pre(view, actor)
    )
    grounding = view.grounding
    actor_cards = view.hand_card_ids[0, 0]
    actor_gotten = view.gotten[0, actor_cards]
    frame_gotten = jnp.concatenate(
        (actor_gotten, jnp.zeros_like(actor_gotten)), axis=0
    )
    expected = _brute_required_identity_mask(
        [int(mask) for mask in grounding.subject_domains[0]],
        [bool(value) for value in grounding.subject_valid[0]],
        [int(value) for value in grounding.subject_capacities[0]],
        [bool(value) for value in frame_gotten],
    )
    both_identities = (1 << 0) | (1 << 5)

    assert grounding.subject_domains[0, :5].tolist() == [both_identities] * 5
    assert expected == both_identities
    assert int(context.actor_required_identity_mask[0]) == expected


@pytest.mark.jax
def test_profiler_separates_literal_grounding_from_semantic_guards() -> None:
    """Check that hand restrictions do not narrow displayed Grounded.

    Restrict one actor card to R1/B1 through a saved interpretation. Compare the
    profiler's notes with the current projection and check that internal
    possibilities narrow while literal Grounded remains broad.
    """

    # Apply semantic hand restrictions and inspect the independently displayed literal
    # Grounded notes.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(53))
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    red_or_blue_one = (1 << 0) | (1 << 20)
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0, 0].set(
            red_or_blue_one
        )
    )

    profiled = semantic_model.evaluate_actions_profiled(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        topology,
    )
    views, _ = authority_lib.project_safe_actions(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        topology,
    )
    expected = jnp.bitwise_or.reduce(
        jnp.where(
            views.variant_active[..., None, None, None],
            views.card_notes.masks,
            jnp.uint32(0),
        ),
        axis=1,
    )

    notes = profiled.evidence.card_note_masks
    assert jnp.array_equal(notes, expected)
    assert (
        int(notes[0, 0, 0, int(hsm_types.CardNoteKind.GROUNDED)])
        == (1 << 25) - 1
    )
    assert int(views.semantic_identity_masks[0, 0, 0, 0]) == red_or_blue_one
    assert (
        int(notes[0, 1, 0, int(hsm_types.CardNoteKind.GROUNDED)])
        == (1 << 25) - 1
    )


def _ambiguous_promise_variants() -> (
    tuple[object, object, game_topology.Topology]
):
    """Build one exact Play interpretation and one broader alternative.

    Add two useful B4/B5 promises to both actor interpretations, then give only
    the first interpretation a B4 Play Route. Keep the second interpretation
    free to assign either useful identity to either card.

    Returns:
        A tuple (state, authority, topology) with the alternative meanings,
        size-one batched engine state, and two-player layout.
    """

    # Store one exact Play interpretation alongside a broader alternative.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(59))
    visible = jnp.stack(
        tuple(jax.nn.one_hot(index, 25).reshape(5, 5) for index in range(5))
    )
    authority = authority.replace(
        player_hands=authority.player_hands.at[1].set(visible)
    )
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = game_topology.Topology.standard(2)
    state = h_group.HSM(topology).initialize(authority)
    blue_four_five = (1 << 23) | (1 << 24)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0]
        ),
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(
            jnp.asarray([0, 1], dtype=jnp.int8)
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(
            blue_four_five
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(5),
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(0),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 23),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
    )
    return state, authority, topology


@pytest.mark.jax
def test_variants_union_support_and_intersect_convention_trash() -> None:
    """Check that alternative interpretations preserve useful identities.

    Project the exact and ambiguous Play interpretations and combine their notes
    for display. Check their differing card possibilities and require a useful
    alternative to prevent an identity from being labeled Duplicated.
    """

    # Compare alternative interpretations and inspect useful support versus certain
    # duplication.
    state, authority, topology = _ambiguous_promise_variants()
    blue_four_five = (1 << 23) | (1 << 24)
    views, _ = authority_lib.project_safe_actions(
        state, authority, jnp.asarray([[0]]), topology, all_outer=False
    )
    notes, _ = profiler_evidence.profile_card_notes(views)

    assert views.semantic_identity_masks[0, 0, 0, :2].tolist() == [
        1 << 23,
        1 << 24,
    ]
    assert (
        views.semantic_identity_masks[0, 2, 0, :2].tolist()
        == [blue_four_five] * 2
    )
    assert jnp.array_equal(
        views.grounded_masks[0, 0], views.grounded_masks[0, 2]
    )
    assert (
        int(notes[0, 0, 1, int(hsm_types.CardNoteKind.GOOD_TOUCH)])
        == blue_four_five
    )
    assert (
        int(notes[0, 0, 1, int(hsm_types.CardNoteKind.DUPLICATED)] & (1 << 23)) == 0
    )
    assert int(notes[0, 0, 2, int(hsm_types.CardNoteKind.DUPLICATED)]) == 1 << 23


def _conditional_duplicate_case(
    first_supports_red: bool, second_supports_red: bool
) -> tuple[object, object, game_topology.Topology]:
    """Build two interpretations with different support for a red two.

    Restrict another card to consume R2 or leave its copy available in each
    interpretation. Add the corresponding useful promises so the target can be
    impossible, useful, or a duplicate depending on the chosen case.

    Args:
        first_supports_red: Whether the target may be R2 in the first actor
            interpretation.
        second_supports_red: Whether the target may be R2 in the second actor
            interpretation.

    Returns:
        A tuple (state, authority, topology) with the two actor interpretations,
        size-one batched engine state, and two-player layout.
    """

    # Prepare two interpretations with different useful support for the red two.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(59))
    visible = jax.nn.one_hot(jnp.asarray([6, 11, 16, 21, 23]), 25).reshape(
        5, 5, 5
    )
    target = jax.nn.one_hot(1, 25) + jax.nn.one_hot(15, 25)
    authority = authority.replace(
        player_hands=authority.player_hands.at[1].set(visible),
        card_knowledge=authority.card_knowledge.at[0, 1].set(target),
    )
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = game_topology.Topology.standard(2)
    state = h_group.HSM(topology).initialize(authority)
    red_two, yellow_one, yellow_three = 1 << 1, 1 << 5, 1 << 7
    guards = state.variant_guard_masks.at[0, 2].set(
        state.variant_guard_masks[0, 0]
    )
    guards = guards.at[0, 0, 2].set(
        yellow_three if first_supports_red else red_two
    )
    guards = guards.at[0, 2, 2].set(
        yellow_three if second_supports_red else red_two
    )
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=guards,
        good_touch_card_id=state.good_touch_card_id.at[0, :2].set(0),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, :2].set(
            jnp.asarray(
                [red_two, yellow_one if second_supports_red else red_two],
                dtype=jnp.uint32,
            )
        ),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, :2].set(
            jnp.asarray([1, 4], dtype=jnp.uint32)
        ),
    )
    return state, authority, topology


@pytest.mark.parametrize(
    ("first_supports_red", "second_supports_red", "expected_duplicated"),
    ((True, False, 1 << 1), (True, True, 0), (False, False, 0)),
    ids=("duplicate-or-impossible", "duplicate-or-useful", "always-impossible"),
)
@pytest.mark.jax
def test_duplicate_trash_is_certain_where_the_identity_is_possible(
    first_supports_red: bool, second_supports_red: bool, expected_duplicated: int
) -> None:
    """Check duplication only across interpretations that allow the identity.

    Project both controlled interpretations and combine their card notes. Check
    the target's R2 support in each view, its expected Duplicated mask, and its
    unchanged literal R2/W1 possibilities.

    Args:
        first_supports_red: Whether the target may be R2 in the first actor
            interpretation.
        second_supports_red: Whether the target may be R2 in the second actor
            interpretation.
        expected_duplicated: Expected combined Duplicated mask for the target.
    """

    # Inspect duplication only in interpretations where the identity remains
    # possible.
    state, authority, topology = _conditional_duplicate_case(
        first_supports_red, second_supports_red
    )
    views, _ = authority_lib.project_safe_actions(
        state, authority, jnp.asarray([[0]]), topology, variant_limit=3
    )
    notes, _ = profiler_evidence.profile_card_notes(views)

    assert bool(views.variant_active[0, 0]) and bool(views.variant_active[0, 2])
    assert (
        (views.semantic_identity_masks[0, [0, 2], 0, 1] & (1 << 1)) != 0
    ).tolist() == [first_supports_red, second_supports_red]
    assert int(notes[0, 0, 1, hsm_types.CardNoteKind.DUPLICATED]) == expected_duplicated
    assert int(notes[0, 0, 1, hsm_types.CardNoteKind.GROUNDED]) == (1 << 1) | (
        1 << 15
    )


@pytest.mark.parametrize("known_before", (False, True))
@pytest.mark.jax
def test_good_touch_uses_pre_clue_recipient_trash_knowledge(
    known_before: bool,
) -> None:
    """Keep prior-trash Good Touch separate from independent chop protection.

    Give a red clue touching an R2 focus and a played R1 side card. Vary whether
    the recipient already knows the side is Trash. Prior knowledge determines
    Good Touch, while the valid chop Play permits either clue.

    Args:
        known_before: Whether the side card is already known to be the played R1
            before the clue.
    """

    # Preserve the recipient's uncertainty until the proposed red clue is assessed.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(72))
    identities = jnp.asarray([[6, 7, 12, 17, 22], [1, 0, 13, 18, 23]])
    hands = jax.nn.one_hot(identities, 25).reshape(2, 5, 5, 5)
    side = jax.nn.one_hot(0, 25)
    if not known_before:
        side += jax.nn.one_hot(10, 25)
    authority = authority.replace(
        player_hands=hands,
        fireworks=authority.fireworks.at[0, 0].set(1),
        card_knowledge=authority.card_knowledge.at[1, 1].set(side),
    )
    authority = jax.tree.map(lambda value: value[None], authority)
    machine = h_group.HSM(game_topology.Topology.standard(2))
    state = machine.initialize(authority)

    profiled = jax.jit(
        semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
    )(
        state, authority, jnp.asarray([[10]]), jnp.asarray([[True]]),
        machine.topology,
    )

    # Chop protection excuses bad side touch without rewriting its independent fact.
    assert profiled.evidence.good_touch.tolist() == [[known_before]]
    assert profiled.evidence.save_principle.tolist() == [[True]]
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]


def _duplicate_discard_case(mixed_support: bool) -> tuple[object, ...]:
    """Build a useful R1 donor beside a possible duplicate discard.

    Set up two physical R1s, promise the first as useful, and give the second
    exact R1 or R1/B1 knowledge. Remove one clue token so discards are available
    and return the game and HSM inputs for real transitions.

    Args:
        mixed_support: Whether the duplicate target may also be B1 instead of
            being known R1.

    Returns:
        A tuple (environment, authority, before, topology, machine, state): the
        engine, unbatched and batched game states, game layout, HSM instance,
        and stored donor promise.
    """

    # Place the useful red-one donor beside the possible duplicate discard.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(73))
    identities = jnp.asarray([[0, 0, 6, 12, 18], [1, 7, 13, 19, 21]])
    hands = jax.nn.one_hot(identities, 25).reshape(2, 5, 5, 5)
    target = jax.nn.one_hot(0, 25)
    if mixed_support:
        target += jax.nn.one_hot(20, 25)
    knowledge = (
        authority.card_knowledge.at[0, 0]
        .set((jnp.arange(25) % 5 == 0).astype(jnp.float32))
        .at[0, 1]
        .set(target)
    )
    authority = authority.replace(
        player_hands=hands,
        info_tokens=authority.info_tokens.at[-1].set(0),
        card_knowledge=knowledge,
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0].set(1),
    )
    before = jax.tree.map(lambda value: value[None], authority)
    topology = game_topology.Topology.standard(2)
    machine = h_group.HSM(topology)
    state = machine.initialize(before)
    state = state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, 0].set(0),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, 0].set(1),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, 0].set(1),
    )
    return environment, authority, before, topology, machine, state


def _assert_duplicate_discard_ends_early_game(
    environment, authority, state, before, topology, step_selected
) -> None:
    """Check that discarding the unclued duplicate ends Early Game.

    Execute the target's discard in the game engine and pass its before and
    after states to the selected HSM step. Check that the returned public Early
    Game flag is false.

    Args:
        environment: Unbatched Hanabi engine used to execute the discard.
        authority: Game-engine state supplying the current hands and public
            facts.
        state: HSM state holding the useful donor promise.
        before: Batched game-engine state before the discard.
        topology: Player, hand, and action sizes for the controlled game.
        step_selected: Compiled HSM selected-action update used for the real
            discard.
    """

    # Accept the unclued duplicate discard and inspect the public Early Game transition.
    actions = {
        "agent_0": jnp.asarray(1),
        "agent_1": jnp.asarray(topology.noop_action_id),
    }
    _, after_target, _, _, _ = environment.step_env(
        jax.random.PRNGKey(74), authority, actions
    )
    target_update = step_selected(
        state,
        before,
        jax.tree.map(lambda value: value[None], after_target),
        jnp.asarray([1]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    assert target_update.next_state.early_game_active.tolist() == [False]


def _assert_retracted_donor_frees_copy(state, authority, topology) -> None:
    """Check that removing a donor promise clears duplication.

    Clear all Good Touch memberships without changing the game state. Project
    the discard target again and check that it no longer has a Duplicated identity
    note.

    Args:
        state: HSM state holding the useful donor promise.
        authority: Batched game-engine state for the unchanged donor and target
            cards.
        topology: Player, hand, and action sizes for the controlled game.
    """

    # Remove the donor promise and check that its duplicate regains usefulness.
    retracted = state.replace(
        good_touch_variant_bits=jnp.zeros_like(state.good_touch_variant_bits)
    )
    views, _ = authority_lib.project_safe_actions(
        retracted, authority, jnp.asarray([[1]]), topology
    )
    assert (
        int(views.card_notes.masks[0, 0, 0, 1, hsm_types.CardNoteKind.DUPLICATED])
        == 0
    )


@pytest.mark.parametrize("mixed_support", (False, True))
@pytest.mark.jax
def test_duplicate_discard_knowledge_is_recomputed_when_its_source_leaves(
    mixed_support: bool,
) -> None:
    """Check that removing a donor restores the duplicate's possibilities.

    Classify the duplicate's discard, then really discard the promised donor.
    Check the shifted card's IDs, restored R1 support, and cleared duplication, and
    verify the separate Early Game and promise-retraction cases.

    Args:
        mixed_support: Whether the duplicate target may also be B1 instead of
            being known R1.
    """

    # Remove the supporting donor and re-evaluate the duplicate card’s remaining
    # possibilities.
    environment, authority, before, topology, machine, state = (
        _duplicate_discard_case(mixed_support)
    )

    actions = {
        "agent_0": jnp.asarray(0),
        "agent_1": jnp.asarray(topology.noop_action_id),
    }
    _, after, _, _, _ = environment.step_env(
        jax.random.PRNGKey(74), authority, actions
    )
    after = jax.tree.map(lambda value: value[None], after)

    classification = jax.jit(machine.evaluate_actions)(
        state, before, jnp.asarray([[1]]), jnp.asarray([[True]])
    )
    step_selected = jax.jit(machine.step_selected)
    update = step_selected(
        state,
        before,
        after,
        jnp.asarray([0]),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    views, _ = authority_lib.project_safe_actions(
        update.next_state, after, jnp.asarray([[0]]), topology, all_outer=True
    )

    assert classification.follows.tolist() == [[not mixed_support]]
    assert classification.violations.tolist() == [[mixed_support]]
    assert int(update.next_state.hand_card_ids[0, 0, 0]) == 1
    assert (
        int(views.card_notes.masks[0, 0, 0, 0, hsm_types.CardNoteKind.DUPLICATED])
        == 0
    )
    assert int(views.semantic_identity_masks[0, 0, 0, 0]) & 1

    _assert_duplicate_discard_ends_early_game(
        environment, authority, state, before, topology, step_selected
    )
    _assert_retracted_donor_frees_copy(state, before, topology)


@pytest.mark.jax
def test_profiler_retains_literal_beliefs_without_a_semantic_variant() -> None:
    """Check that literal notes survive an empty interpretation table.

    Mark R1 as played, then remove every saved observer interpretation. Evaluate
    an action with profiler evidence and check that Grounded possibilities and
    public R1 Trash remain available.
    """

    # Empty the semantic interpretation table and inspect the surviving literal card
    # notes.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(61))
    authority = authority.replace(fireworks=authority.fireworks.at[0, 0].set(1))
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = game_topology.Topology.standard(2)
    state = (
        h_group.HSM(topology)
        .initialize(authority)
        .replace(
            variant_outer=jnp.full((1, 32), -1, dtype=jnp.int8),
            variant_guard_masks=jnp.zeros((1, 32, 5), dtype=jnp.uint32),
        )
    )

    profiled = semantic_model.evaluate_actions_profiled(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        topology,
    )

    notes = profiled.evidence.card_note_masks[0, 0]
    assert bool(jnp.all(notes[..., int(hsm_types.CardNoteKind.GROUNDED)] != 0))
    assert bool(
        jnp.all(
            notes[:, int(hsm_types.CardNoteKind.TRASH)] & jnp.uint32(1) != 0
        )
    )


@pytest.mark.jax
def test_every_observer_subject_frame_grounds_the_visible_unique_copy() -> None:
    """Check unique-copy knowledge for every observer and subject pair.

    Reset the five-player game containing Donald's B5 and try every acting seat.
    Check copy capacities and each modeled hand's B5 support according to
    whether Donald's hand is hidden in that view.
    """

    # Project every observer-subject pair and inspect knowledge of the visible unique
    # copy.
    environment = jaxmarl.make("hanabi", num_agents=5)
    _, authority = environment.reset(game_seed.key_from_game_seed(1))
    topology = game_topology.Topology.standard(5)
    batched = jax.tree.map(lambda value: value[None], authority)
    state = h_group.HSM(topology).initialize(batched)
    blue_five = 1 << 24
    holder = 3

    for subject in range(5):
        subject_state = authority.replace(
            cur_player_idx=jax.nn.one_hot(subject, 5, dtype=jnp.float32)
        )
        subject_batch = jax.tree.map(lambda value: value[None], subject_state)
        views, _ = authority_lib.project_safe_actions(
            state,
            subject_batch,
            jnp.asarray([[0]], dtype=jnp.int32),
            topology,
            all_outer=True,
        )
        for observer in range(5):
            assert bool(views.variant_active[0, observer])
            assert int(
                views.grounding.subject_capacities[0, observer, 24]
            ) == int(holder in (observer, subject))
            assert int(
                views.grounding.observer_capacities[0, observer, 24]
            ) == int(observer == holder)
            for modeled_owner in range(5):
                masks = views.grounded_masks[0, observer, modeled_owner]
                expected = observer == holder or modeled_owner == holder
                assert bool(jnp.all((masks & blue_five != 0) == expected))
