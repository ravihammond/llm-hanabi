# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check batched HSM action results and selected-state updates.

Evaluate action lists and execute real selected actions through the public HSM
methods. Check result dimensions, agreement across interpretations, isolated
game updates, reset behavior, and storage-overflow handling.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import compilation
from tests.src.rl.conventions.h_group.discard_test_support import saved_two_boundary
from tests.src.rl.conventions.h_group import test_discard_inference as discard_cases


_PROFILE_ACTIONS = jax.jit(
    semantic_model.evaluate_actions_profiled, static_argnames=("topology",)
)


def _reset_batch(num_players: int, batch_size: int):
    """Reset a deterministic batch of standard Hanabi games.

    Create an engine without shuffled player order and split a fixed key across
    the requested games. Reset all games together and return their stacked
    states.

    Args:
        num_players: Number of players in each reset game.
        batch_size: Number of independent games to reset together.

    Returns:
        A tuple (environment, authority) containing the engine and reset state
        with a leading batch_size game dimension.
    """

    # Reset the fixed Hanabi seeds together and initialize their batched HSM memory.
    environment = jaxmarl.make(
        "hanabi", num_agents=num_players, shuffle_player_order=False
    )
    keys = jax.random.split(jax.random.PRNGKey(7), batch_size)
    _, authority = jax.vmap(environment.reset)(keys)
    return environment, authority


def _first_legal_clue(
    environment, authority, topology: game_topology.Topology
) -> int:
    """Find the first legal clue in the first game.

    Read agent zero's legal actions from the first batch entry. Keep the color
    and rank clue ranges, excluding NOOP, and return the first allowed ID.

    Args:
        environment: Hanabi engine used to read legal actions.
        authority: Batched reset state whose first game is inspected.
        topology: Game layout used to identify clue and NOOP action ranges.

    Returns:
        The integer ID of the first legal color or rank clue in the first game.
    """

    # Inspect the first game’s legal-action mask and select its earliest clue.
    legal = environment.get_legal_moves(
        jax.tree.map(lambda value: value[0], authority)
    )["agent_0"].astype(jnp.bool_)
    clue_axis = jnp.arange(topology.action_count) >= 2 * topology.hand_size
    clue_axis &= jnp.arange(topology.action_count) < topology.noop_action_id
    return int(jnp.nonzero(legal & clue_axis, size=1)[0][0])


@pytest.mark.jax
def test_catalogue_returns_masks_only_and_silences_illegal_actions() -> None:
    """Check full action-list shapes and illegal-action masking.

    Evaluate every action at reset using the engine's legality mask. Check the
    three result-array shapes, require false values for illegal actions, and
    confirm that the result contains no next state.
    """

    # Evaluate the action catalogue and inspect its mask shapes and illegal-action
    # suppression.
    topology = game_topology.Topology.standard(2)
    environment, authority = _reset_batch(2, 1)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    action_ids = jnp.arange(topology.action_count, dtype=jnp.int32)[None, :]
    legal = environment.get_legal_moves(
        jax.tree.map(lambda value: value[0], authority)
    )["agent_0"][None, :].astype(jnp.bool_)

    result = machine.evaluate_actions(state, authority, action_ids, legal)

    assert isinstance(result, h_group.HSMClassification)
    assert result.follows.shape == (1, topology.action_count)
    assert result.violations.shape == (1, topology.action_count)
    assert result.capacity_overflow.shape == (1, topology.action_count)
    assert not jnp.any(result.follows[~legal])
    assert not jnp.any(result.violations[~legal])
    assert not jnp.any(result.capacity_overflow[~legal])
    assert not hasattr(result, "next_state")


@pytest.mark.jax
def test_hypothetical_discard_preserves_retained_knowledge_across_catalogues() -> None:
    """Consider a teaching-capable discard without learning from its inspection."""
    # A real slot-two discard reserves one spare B1, ruling out three original
    # B1s in Bob's hand. Merely inspecting it must leave that possibility open.
    machine, authority, state = discard_cases._positive_earlier_witness_boundary(False)
    snapshot = [leaf.tolist() for leaf in jax.tree.leaves((state, authority))]
    assert discard_cases._bob_source_assignment_is_feasible(
        machine, authority, state, (20, 20, 20), slots=(0, 1, 3)
    )
    actions = jnp.asarray([[2, 0, 2, 1]], jnp.int32)
    legal = jnp.ones_like(actions, jnp.bool_)
    evaluate = jax.jit(machine.evaluate_actions)
    first = evaluate(state, authority, actions, legal)
    repeated = evaluate(state, authority, actions, legal)
    reversed_result = evaluate(state, authority, actions[:, ::-1], legal)

    # Repeated and reordered candidates return only the same verdicts. Neither
    # the retained records nor the underlying game can advance without an action.
    assert first.follows[0, jnp.asarray([0, 2])].tolist() == [True, True]
    assert first.violations[0, jnp.asarray([0, 2])].tolist() == [False, False]
    assert not bool(jnp.any(first.capacity_overflow))
    assert not hasattr(first, "next_state")
    for original, again, backward in zip(
        jax.tree.leaves(first), jax.tree.leaves(repeated), jax.tree.leaves(reversed_result)
    ):
        assert original.tolist() == again.tolist() == backward[:, ::-1].tolist()
    assert snapshot == [leaf.tolist() for leaf in jax.tree.leaves((state, authority))]
    assert discard_cases._bob_source_assignment_is_feasible(
        machine, authority, state, (20, 20, 20), slots=(0, 1, 3)
    )


@pytest.mark.jax
def test_heterogeneous_selected_learning_matches_individual_and_reordered_games():
    """Keep different retained deductions independent of game batching and order."""
    # One discard teaches a physical copy limit; the other identifies a saved
    # supplier. Their existing individual tests establish both deductions.
    machine, first_authority, first_state = (
        discard_cases._positive_earlier_witness_boundary(False)
    )
    _, second_authority, second_state = saved_two_boundary()
    state, before = jax.tree.map(
        lambda left, right: jnp.concatenate((left, right)),
        (first_state, first_authority), (second_state, second_authority),
    )
    selected = jnp.asarray([2, 1], jnp.int32)
    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    assert jnp.argmax(before.cur_player_idx, axis=1).tolist() == [0, 0]
    legal_moves = jax.vmap(environment.get_legal_moves)(before)["agent_0"]
    legal = legal_moves[jnp.arange(2), selected].astype(jnp.bool_)
    actions = {
        "agent_0": selected,
        "agent_1": jnp.full_like(selected, machine.topology.noop_action_id),
    }
    keys = jax.random.split(jax.random.PRNGKey(29), 2)
    _, after, _, dones, _ = jax.vmap(environment.step_env)(keys, before, actions)
    arguments = (state, before, after, selected, legal, dones["__all__"])

    # Reuse the same real transitions in every comparison, so random keys and
    # card draws cannot change when a game moves to a different batch position.
    # Compile each batch shape through the production preparation policy.
    started = time.perf_counter()
    step = compilation.compile_selected_step(machine, state, before)
    batched = jax.block_until_ready(step(*arguments))
    print(f"Batched ready after {time.perf_counter() - started:.2f}s", flush=True)

    # Finish each independent update before starting the next comparison run.
    started = time.perf_counter()
    single_step = compilation.compile_selected_step(machine, first_state, first_authority)
    individual = []
    for lane in range(2):
        selected_arguments = jax.tree.map(lambda value: value[lane:lane + 1], arguments)
        individual.append(jax.block_until_ready(single_step(*selected_arguments)))
    print(f"Singletons ready after {time.perf_counter() - started:.2f}s", flush=True)
    expected = jax.tree.map(lambda *values: np.concatenate(values), *individual)
    started = time.perf_counter()
    reversed_result = jax.block_until_ready(
        step(*jax.tree.map(lambda value: value[::-1], arguments))
    )
    print(f"Reversed ready after {time.perf_counter() - started:.2f}s", flush=True)

    # Compare the complete update, including every retained identity and stable
    # card record, rather than checking only the two action verdicts.
    assert legal.tolist() == [True, True]
    assert batched.follows.tolist() == [True, True]
    assert batched.violations.tolist() == [False, False]
    assert batched.capacity_overflow.tolist() == [False, False]
    for actual, wanted, backward in zip(
        jax.tree.leaves(batched), jax.tree.leaves(expected),
        jax.tree.leaves(reversed_result),
    ):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(wanted))
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(backward)[::-1])


@pytest.mark.jax
def test_catalogue_preserves_game_order_repeated_queries_and_masks() -> None:
    """Keep independent games and repeated action columns in caller order."""
    # Unknown plays violate, while masked queries contribute no classification.
    topology = game_topology.Topology.standard(2)
    _, authority = _reset_batch(2, 2)
    machine = h_group.HSM(topology)
    play, noop = topology.hand_size, topology.noop_action_id
    actions = jnp.asarray([[play, noop, play], [noop, play + 1, play]])
    legal = jnp.asarray([[True, False, True], [False, True, True]])

    # A catalogue must retain both the game axis and the requested column order.
    result = machine.evaluate_actions(
        machine.initialize(authority), authority, actions, legal
    )

    assert result.follows.tolist() == [[False] * 3, [False] * 3]
    assert result.violations.tolist() == [[True, False, True], [False, True, True]]
    assert result.capacity_overflow.tolist() == [[False] * 3, [False] * 3]


@pytest.mark.jax
@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "mixed"])
@pytest.mark.parametrize("width", [3, 5], ids=["three-columns", "five-columns"])
def test_profiled_catalogue_matches_individual_queries_with_disabled_columns(
    enabled: bool,
    width: int,
) -> None:
    """Preserve all public evidence when disabled columns bypass clue work.

    Args:
        enabled: Whether some queries remain legal in the reordered catalogue.
        width: Odd number of requested columns, including repeated queries.
    """
    # Mix real clues and plays across games, retaining duplicates and overflow.
    topology = game_topology.Topology.standard(2)
    environment, authority = _reset_batch(2, 2)
    state = h_group.HSM(topology).initialize(authority).replace(
        capacity_overflow=jnp.asarray([False, True])
    )
    available = jax.vmap(environment.get_legal_moves)(authority)["agent_0"]
    action_axis = jnp.arange(topology.action_count)
    clue_axis = (action_axis >= 2 * topology.hand_size) & (
        action_axis < topology.noop_action_id
    )
    clues = jnp.argmax(available.astype(jnp.bool_) & clue_axis, axis=-1)
    play = topology.hand_size
    actions = jnp.asarray([
        [play, clues[0], play, clues[0], clues[0]],
        [clues[1], play, clues[1], play, play],
    ], dtype=jnp.int32)[:, :width]
    legal = jnp.asarray([
        [True, False, True, False, False], [False, False, True, True, False]
    ])[:, :width] & enabled
    actual = _PROFILE_ACTIONS(state, authority, actions, legal, topology)

    # Single-column queries use the ordinary path and serve as the public oracle.
    for column in range(actions.shape[1]):
        expected = _PROFILE_ACTIONS(
            state, authority, actions[:, column:column + 1],
            legal[:, column:column + 1], topology,
        )
        for (path, observed), wanted in zip(
            jax.tree_util.tree_flatten_with_path(actual)[0], jax.tree.leaves(expected)
        ):
            # Shared boundary facts retain their shape; action facts select one column.
            selected = (
                observed if observed.shape == wanted.shape
                else observed[:, column:column + 1]
            )
            location = (column, jax.tree_util.keystr(path))
            assert selected.dtype == wanted.dtype, location
            assert jnp.array_equal(selected, wanted), location


@pytest.mark.jax
def test_selected_matrix_rejects_unsupported_legal_plays() -> None:
    """Check that an unsupported play violates in every game.

    Ask for one legal play in each of three reset games. Check the one-action
    dimensions, false Follow and overflow flags, and true Violation flags for
    all games.
    """

    # Select unsupported legal plays across the batch and require a violation in every
    # game.
    topology = game_topology.Topology.standard(2)
    _, authority = _reset_batch(2, 3)
    machine = h_group.HSM(topology)
    legal = jnp.ones((3, 1), dtype=jnp.bool_)

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.full((3, 1), topology.hand_size, dtype=jnp.int32),
        legal,
    )

    assert result.follows.shape == (3, 1)
    assert result.violations.shape == (3, 1)
    assert result.capacity_overflow.shape == (3, 1)
    assert legal.tolist() == [[True], [True], [True]]
    assert result.follows.tolist() == [[False], [False], [False]]
    assert result.violations.tolist() == [[True], [True], [True]]
    assert result.capacity_overflow.tolist() == [[False], [False], [False]]


@pytest.mark.jax
def test_actor_variants_require_universal_follow_and_any_violation() -> None:
    """Check that every actor interpretation must support a play.

    Give both actor interpretations the same Play Route, then remove it from
    one. Compare the results and check that the remaining disagreement changes
    Follow into Violation.
    """

    # Compare actor interpretations and inspect universal follow versus any-
    # interpretation violation.
    topology = game_topology.Topology.standard(2)
    _, authority = _reset_batch(2, 1)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0]
        ),
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1 | (1 << 2)),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(0),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(
            (1 << 25) - 1
        ),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
    )
    play = jnp.asarray([[topology.hand_size]], dtype=jnp.int32)
    legal = jnp.asarray([[True]])

    universal = machine.evaluate_actions(state, authority, play, legal)
    mixed = machine.evaluate_actions(
        state.replace(
            route_variant_bits=state.route_variant_bits.at[0, 0].set(1)
        ),
        authority,
        play,
        legal,
    )

    assert universal.follows.tolist() == [[True]]
    assert universal.violations.tolist() == [[False]]
    assert mixed.follows.tolist() == [[False]]
    assert mixed.violations.tolist() == [[True]]


@pytest.mark.jax
def test_only_final_following_alternative_blocks_early_game_chop() -> None:
    """Check that a disputed play cannot block an Early Game discard.

    Disable clues and give only one actor interpretation a Play meaning. Check
    that no play follows across all interpretations and that the requested Chop
    discard remains allowed.
    """

    # Keep the play disputed across interpretations and check that it cannot block Chop.
    topology = game_topology.Topology.standard(2)
    _, authority = _reset_batch(2, 1)
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens)
    )
    machine = h_group.HSM(topology)
    state = machine.initialize(authority)
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0]
        ),
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(0),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(
            (1 << 25) - 1
        ),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
    )

    result = machine.evaluate_actions(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )
    plays = machine.evaluate_actions(
        state,
        authority,
        jnp.arange(topology.hand_size, 2 * topology.hand_size)[None],
        jnp.ones((1, topology.hand_size), dtype=jnp.bool_),
    )

    assert not bool(jnp.any(plays.follows))
    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_selected_batch_advances_one_real_state_per_game() -> None:
    """Check real card movement across a selected-action batch.

    Play the first card in two games through the engine and update their HSM
    states. Check per-game result shapes and the shifted hand IDs with the newly
    drawn card appended.
    """

    # Apply the selected actions and inspect each game’s real card movement.
    topology = game_topology.Topology.standard(2)
    environment, before = _reset_batch(2, 2)
    selected = jnp.full((2,), topology.hand_size, dtype=jnp.int32)
    actions = {
        "agent_0": selected,
        "agent_1": jnp.full((2,), topology.noop_action_id, dtype=jnp.int32),
    }
    keys = jax.random.split(jax.random.PRNGKey(11), 2)
    _, after, _, dones, _ = jax.vmap(environment.step)(keys, before, actions)
    machine = h_group.HSM(topology)

    result = machine.step_selected(
        machine.initialize(before),
        before,
        after,
        selected,
        jnp.ones((2,), dtype=jnp.bool_),
        dones["__all__"],
    )

    assert isinstance(result, h_group.HSMUpdate)
    assert result.follows.shape == (2,)
    assert result.violations.shape == (2,)
    assert result.capacity_overflow.shape == (2,)
    assert result.next_state.hand_card_ids.shape == (2, 2, 5)
    assert result.next_state.hand_card_ids[:, 0].tolist() == [
        [1, 2, 3, 4, 10],
        [1, 2, 3, 4, 10],
    ]


@pytest.mark.jax
def test_selected_step_uses_one_full_width_compiled_path() -> None:
    """Check one executable with both initial and later variant slots.

    Compile a selected update using only starting interpretations. Run it again
    with an active interpretation in slot ten and compare both compiled results
    with their ordinary HSM calls.
    """

    # Reuse the same compiled update across initial and later interpretation occupancy.
    topology = game_topology.Topology.standard(2)
    environment, before = _reset_batch(2, 1)
    selected = jnp.asarray([topology.hand_size], dtype=jnp.int32)
    actions = {
        "agent_0": selected,
        "agent_1": jnp.asarray([topology.noop_action_id], dtype=jnp.int32),
    }
    keys = jax.random.split(jax.random.PRNGKey(13), 1)
    _, after, _, dones, _ = jax.vmap(environment.step)(keys, before, actions)
    machine = h_group.HSM(topology)
    root_state = machine.initialize(before)
    state = root_state.replace(
        variant_outer=root_state.variant_outer.at[0, 10].set(0),
        variant_guard_masks=root_state.variant_guard_masks.at[0, 10].set(
            root_state.variant_guard_masks[0, 0]
        ),
    )
    arguments = (
        state,
        before,
        after,
        selected,
        jnp.asarray([True]),
        dones["__all__"],
    )
    root_arguments = (
        root_state,
        before,
        after,
        selected,
        jnp.asarray([True]),
        dones["__all__"],
    )

    executable = jax.jit(machine.step_selected).lower(*root_arguments).compile()
    compiled_root = executable(*root_arguments)
    compiled_high = executable(*arguments)

    for compiled, inputs in (
        (compiled_root, root_arguments),
        (compiled_high, arguments),
    ):
        expected = machine.step_selected(*inputs)
        assert all(
            jnp.array_equal(actual, wanted)
            for actual, wanted in zip(
                jax.tree.leaves(compiled), jax.tree.leaves(expected)
            )
        )


@pytest.mark.jax
def test_selected_classification_depends_only_on_pre_action_boundary() -> None:
    """Check that after-state changes cannot alter action classification.

    Execute a discard, then replace the resulting public board fields with
    different values. Pass both after-states through the same selected update
    and compare Follow, Violation, and overflow flags.
    """

    # Change the supplied after-state and require the pre-action classification to stay
    # identical.
    topology = game_topology.Topology.standard(2)
    environment, before = _reset_batch(2, 1)
    selected = jnp.asarray([0], dtype=jnp.int32)
    actions = {
        "agent_0": selected,
        "agent_1": jnp.asarray([topology.noop_action_id], dtype=jnp.int32),
    }
    keys = jax.random.split(jax.random.PRNGKey(19), 1)
    _, after, _, _, _ = jax.vmap(environment.step)(keys, before, actions)
    changed_after = after.replace(
        fireworks=jnp.ones_like(after.fireworks),
        info_tokens=jnp.zeros_like(after.info_tokens),
        discard_pile=jnp.zeros_like(after.discard_pile),
    )
    machine = h_group.HSM(topology)
    state = machine.initialize(before)
    arguments = (
        state,
        before,
        selected,
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    original = machine.step_selected(
        arguments[0], arguments[1], after, *arguments[2:]
    )
    changed = machine.step_selected(
        arguments[0], arguments[1], changed_after, *arguments[2:]
    )

    assert changed.follows.tolist() == original.follows.tolist()
    assert changed.violations.tolist() == original.violations.tolist()
    assert (
        changed.capacity_overflow.tolist()
        == original.capacity_overflow.tolist()
    )


@pytest.mark.jax
def test_selected_games_retain_independent_persistent_state() -> None:
    """Check that an inactive game's HSM state stays unchanged.

    Select the same clue in two games but enable it only in the first. Compare
    every stored array in the disabled game with its initial value.
    """

    # Advance the active game while checking that the inactive game’s persistent state
    # is untouched.
    topology = game_topology.Topology.standard(2)
    environment, authority = _reset_batch(2, 2)
    machine = h_group.HSM(topology)
    clue = _first_legal_clue(environment, authority, topology)

    initial = machine.initialize(authority)
    result = machine.step_selected(
        initial,
        authority,
        authority,
        jnp.asarray([clue, clue], dtype=jnp.int32),
        jnp.asarray([True, False]),
        jnp.asarray([False, False]),
    )

    assert all(
        jnp.array_equal(observed[1], expected[1])
        for observed, expected in zip(
            jax.tree.leaves(result.next_state), jax.tree.leaves(initial)
        )
    )


@pytest.mark.jax
def test_terminal_lane_resets_from_auto_reset_authority_state() -> None:
    """Check that a selected reset replaces all old HSM memory.

    Fill an old state with stale Good Touch, ended Early Game, and overflow
    facts. Select a fresh reset state and compare every returned array with a
    direct initialization from that reset.
    """

    # Finish a game and compare its new HSM memory with the auto-reset authority state.
    topology = game_topology.Topology.standard(2)
    _, before = _reset_batch(2, 1)
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, fresh = environment.reset(jax.random.PRNGKey(101))
    fresh = jax.tree.map(lambda value: value[None], fresh)
    machine = h_group.HSM(topology)
    stale = machine.initialize(before).replace(
        early_game_active=jnp.zeros((1,), dtype=jnp.bool_),
        capacity_overflow=jnp.asarray([True]),
        good_touch_variant_bits=jnp.ones((1, 64), dtype=jnp.uint32),
    )

    result = machine.step_selected(
        stale,
        before,
        fresh,
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([True]),
    )
    expected = machine.initialize(fresh)

    assert all(
        jnp.array_equal(observed, wanted)
        for observed, wanted in zip(
            jax.tree.leaves(result.next_state), jax.tree.leaves(expected)
        )
    )


@pytest.mark.jax
def test_catalogue_reports_capacity_overflow_without_mutation() -> None:
    """Check that a candidate clue reports overflow without storing it.

    Fill Good Touch storage and evaluate a legal clue. Check that the result
    reports overflow with neither Follow nor Violation and that the input
    state's overflow flag stays false.
    """

    # Inspect an overflowing candidate clue and require the persistent state to remain
    # unchanged.
    topology = game_topology.Topology.standard(2)
    environment, authority = _reset_batch(2, 1)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority).replace(
        good_touch_variant_bits=jnp.ones((1, 64), dtype=jnp.uint32)
    )
    clue = _first_legal_clue(environment, authority, topology)

    result = machine.evaluate_actions(
        state,
        authority,
        jnp.asarray([[clue]], dtype=jnp.int32),
        jnp.ones((1, 1), dtype=jnp.bool_),
    )

    assert result.capacity_overflow.tolist() == [[True]]
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[False]]
    assert not bool(state.capacity_overflow[0])


@pytest.mark.jax
def test_sticky_overflow_does_not_mark_masked_actions() -> None:
    """Check that illegal actions suppress even stored overflow.

    Set the state's overflow flag and query a disabled action. Require false
    Follow, Violation, and overflow flags for that action.
    """

    # Start with stored overflow and require masked actions to suppress that diagnostic.
    topology = game_topology.Topology.standard(2)
    _, authority = _reset_batch(2, 1)
    machine = h_group.HSM(topology)
    state = machine.initialize(authority).replace(
        capacity_overflow=jnp.asarray([True])
    )

    result = machine.evaluate_actions(
        state,
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[False]]),
    )

    assert result.capacity_overflow.tolist() == [[False]]
    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_selected_capacity_overflow_is_sticky_in_state_and_result() -> None:
    """Check that a real failed allocation records overflow.

    Execute a legal clue with all Good Touch rows occupied, then update the HSM.
    Check that overflow appears in both the returned classification and next
    state while Follow and Violation remain false.
    """

    # Accept an action whose allocation fails and inspect persistent and returned
    # overflow flags.
    topology = game_topology.Topology.standard(2)
    environment, before = _reset_batch(2, 1)
    clue = _first_legal_clue(environment, before, topology)
    actions = {
        "agent_0": jnp.asarray([clue], dtype=jnp.int32),
        "agent_1": jnp.asarray([topology.noop_action_id], dtype=jnp.int32),
    }
    key = jax.random.PRNGKey(23)[None, :]
    _, after, _, dones, _ = jax.vmap(environment.step)(key, before, actions)
    machine = h_group.HSM(topology)
    state = machine.initialize(before).replace(
        good_touch_variant_bits=jnp.ones((1, 64), dtype=jnp.uint32)
    )

    result = machine.step_selected(
        state,
        before,
        after,
        jnp.asarray([clue], dtype=jnp.int32),
        jnp.ones((1,), dtype=jnp.bool_),
        dones["__all__"],
    )

    assert result.capacity_overflow.tolist() == [True]
    assert result.follows.tolist() == [False]
    assert result.violations.tolist() == [False]
    assert result.next_state.capacity_overflow.tolist() == [True]


def test_standard_topologies_have_exact_action_geometry() -> None:
    """Check the hand sizes and action counts for every player count.

    Build the standard layouts for two through five players. Compare their hand
    sizes, total action counts, and final NOOP IDs with the explicit expected
    table.
    """

    # Build every supported player count and compare exact hand sizes and action counts.
    observed = {
        players: (
            game_topology.Topology.standard(players).hand_size,
            game_topology.Topology.standard(players).action_count,
            game_topology.Topology.standard(players).noop_action_id,
        )
        for players in range(2, 6)
    }

    assert observed == {
        2: (5, 21, 20),
        3: (5, 31, 30),
        4: (4, 39, 38),
        5: (4, 49, 48),
    }
