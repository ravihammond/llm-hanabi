"""Public authority projection tests for the forward HSM."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import key_from_game_seed
from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.authority import _project_safe_actions
from obl.obl_train.conventions.h_group.machine import (
    _classify_action_matrix,
    _evaluate_actions_profiled,
)
from obl.obl_train.conventions.h_group.topology import Topology


def test_standard_topologies_have_exact_action_geometry() -> None:
    """Each player count has its own standard hand and action axes."""

    observed = {
        players: (
            Topology.standard(players).hand_size,
            Topology.standard(players).action_count,
            Topology.standard(players).noop_action_id,
        )
        for players in range(2, 6)
    }

    assert observed == {
        2: (5, 21, 20),
        3: (5, 31, 30),
        4: (4, 39, 38),
        5: (4, 49, 48),
    }


@pytest.mark.jax
def test_initialize_retains_only_guarded_root_variants() -> None:
    """Initial state stores no outsider Physical Card Identities."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(0))
    authority_batch = jax.tree.map(lambda value: value[None], authority)

    topology = Topology.standard(2)
    machine = HSM(topology)
    state = machine.initialize(authority_batch)
    changed_hands = authority.player_hands.at[1, 0].set(
        jax.nn.one_hot(24, 25, dtype=jnp.float32).reshape(5, 5)
    )
    changed = machine.initialize(
        jax.tree.map(
            lambda value: value[None], authority.replace(player_hands=changed_hands)
        )
    )

    assert state.hand_card_ids.tolist() == [[list(range(5)), list(range(5, 10))]]
    assert state.hand_card_ids.shape == (1, 2, 5)
    assert state.variant_outer.shape == (1, 32)
    assert state.variant_outer[0, :2].tolist() == [0, 1]
    assert state.variant_outer[0, 2:].tolist() == [-1] * 30
    assert state.variant_guard_masks.shape == (1, 32, 5)
    assert state.variant_guard_masks[0, :2].tolist() == [[(1 << 25) - 1] * 5] * 2
    assert state.variant_early_game[0, :2].tolist() == [True, True]
    assert not hasattr(state, "literal_identity_masks")
    assert not hasattr(state, "meaning_identity_masks")
    assert not hasattr(state, "source_active")
    assert all(
        jnp.array_equal(left, right)
        for left, right in zip(jax.tree.leaves(state), jax.tree.leaves(changed))
    )


@pytest.mark.jax
def test_hidden_own_physical_identity_cannot_change_classification() -> None:
    """Classification uses owner knowledge rather than hidden physical truth."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(17))
    red_one = jax.nn.one_hot(0, 25, dtype=jnp.float32).reshape(5, 5)
    blue_five = jax.nn.one_hot(24, 25, dtype=jnp.float32).reshape(5, 5)
    first = authority.replace(player_hands=authority.player_hands.at[0, 0].set(red_one))
    second = authority.replace(
        player_hands=authority.player_hands.at[0, 0].set(blue_five)
    )
    first = jax.tree.map(lambda value: value[None], first)
    second = jax.tree.map(lambda value: value[None], second)
    topology = Topology.standard(2)
    machine = HSM(topology)
    action_ids = jnp.arange(topology.action_count, dtype=jnp.int32)[None, :]
    legal = environment.get_legal_moves(authority)["agent_0"][None, :].astype(jnp.bool_)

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


@pytest.mark.jax
def test_outer_guard_blocks_same_touch_identity_leak_into_nested_model() -> None:
    """Bob's Cathy-model is invariant while Cathy's permitted view can change."""

    environment = jaxmarl.make("hanabi", num_agents=3, shuffle_player_order=False)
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
    topology = Topology.standard(3)
    machine = HSM(topology)
    state = machine.initialize(first)
    rank_one_to_bob = jnp.asarray([[25]], dtype=jnp.int32)
    first_views, first_actions = _project_safe_actions(
        state, first, rank_one_to_bob, topology, all_outer=True
    )
    second_views, second_actions = _project_safe_actions(
        state, second, rank_one_to_bob, topology, all_outer=True
    )
    bob_card = int(state.hand_card_ids[0, 1, 0])

    assert jnp.array_equal(first_actions.touched_slots, second_actions.touched_slots)
    assert (
        first_views.identity_masks[0, 1, bob_card]
        == second_views.identity_masks[0, 1, bob_card]
    )
    assert (
        first_views.identity_masks[0, 2, bob_card]
        != second_views.identity_masks[0, 2, bob_card]
    )

    first_work = _classify_action_matrix(
        state,
        first,
        rank_one_to_bob,
        jnp.asarray([[True]]),
        topology,
        all_outer=True,
    )
    second_work = _classify_action_matrix(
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


@pytest.mark.jax
def test_selected_all_observer_projection_contains_each_outer_model_once() -> None:
    """One selected projection contains actor and non-actor outer models."""

    environment = jaxmarl.make("hanabi", num_agents=3, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(41))
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = Topology.standard(3)
    machine = HSM(topology)
    state = machine.initialize(authority)
    work = _classify_action_matrix(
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


@pytest.mark.jax
def test_profiler_marginal_uses_actor_guards_and_other_owner_beliefs() -> None:
    """Presentation projects exact actor variants without exposing other hands."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(53))
    authority = jax.tree.map(lambda value: value[None], authority)
    topology = Topology.standard(2)
    machine = HSM(topology)
    state = machine.initialize(authority)
    red_or_blue_one = (1 << 0) | (1 << 20)
    state = state.replace(
        variant_guard_masks=state.variant_guard_masks.at[0, 0, 0].set(red_or_blue_one)
    )

    profiled = _evaluate_actions_profiled(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        topology,
    )

    assert int(profiled.evidence.belief_identity_masks[0, 0, 0]) == red_or_blue_one
    assert int(profiled.evidence.belief_identity_masks[0, 1, 0]) == (1 << 25) - 1


@pytest.mark.jax
def test_every_observer_subject_frame_grounds_the_visible_unique_copy() -> None:
    """All O/S frames retain B5 exactly when Donald's hand is uncertain."""

    environment = jaxmarl.make("hanabi", num_agents=5)
    _, authority = environment.reset(key_from_game_seed(1))
    topology = Topology.standard(5)
    batched = jax.tree.map(lambda value: value[None], authority)
    state = HSM(topology).initialize(batched)
    blue_five = 1 << 24
    holder = 3

    for subject in range(5):
        subject_state = authority.replace(
            cur_player_idx=jax.nn.one_hot(subject, 5, dtype=jnp.float32)
        )
        subject_batch = jax.tree.map(lambda value: value[None], subject_state)
        views, _ = _project_safe_actions(
            state,
            subject_batch,
            jnp.asarray([[0]], dtype=jnp.int32),
            topology,
            all_outer=True,
        )
        for observer in range(5):
            assert bool(views.variant_active[0, observer])
            assert int(views.frame_copy_capacities[0, observer, 24]) == int(
                holder in (observer, subject)
            )
            assert int(views.observer_copy_capacities[0, observer, 24]) == int(
                observer == holder
            )
            for modeled_owner in range(5):
                cards = state.hand_card_ids[0, modeled_owner]
                masks = views.belief_masks[0, observer, cards]
                expected = observer == holder or modeled_owner == holder
                assert bool(jnp.all((masks & blue_five != 0) == expected))
