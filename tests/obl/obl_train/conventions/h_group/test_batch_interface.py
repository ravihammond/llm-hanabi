"""Batch-native public interface tests for the forward HSM."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM, HSMClassification, HSMUpdate
from obl.obl_train.conventions.h_group.topology import Topology


def _reset_batch(num_players: int, batch_size: int):
    """Return one deterministic batched raw JAXMARL reset state."""

    environment = jaxmarl.make(
        "hanabi", num_agents=num_players, shuffle_player_order=False
    )
    keys = jax.random.split(jax.random.PRNGKey(7), batch_size)
    _, authority = jax.vmap(environment.reset)(keys)
    return environment, authority


def _first_legal_clue(environment, authority, topology: Topology) -> int:
    """Return the first authority-legal clue at one reset boundary."""

    legal = environment.get_legal_moves(jax.tree.map(lambda value: value[0], authority))[
        "agent_0"
    ].astype(jnp.bool_)
    clue_axis = jnp.arange(topology.action_count) >= 2 * topology.hand_size
    clue_axis &= jnp.arange(topology.action_count) < topology.noop_action_id
    return int(jnp.nonzero(legal & clue_axis, size=1)[0][0])


@pytest.mark.jax
def test_catalogue_returns_masks_only_and_silences_illegal_actions() -> None:
    """A full catalogue has exact masks and no hypothetical next state."""

    topology = Topology.standard(2)
    environment, authority = _reset_batch(2, 1)
    machine = HSM(topology)
    state = machine.initialize(authority)
    action_ids = jnp.arange(topology.action_count, dtype=jnp.int32)[None, :]
    legal = environment.get_legal_moves(jax.tree.map(lambda value: value[0], authority))[
        "agent_0"
    ][None, :].astype(jnp.bool_)

    result = machine.evaluate_actions(state, authority, action_ids, legal)

    assert isinstance(result, HSMClassification)
    assert result.follows.shape == (1, topology.action_count)
    assert result.violations.shape == (1, topology.action_count)
    assert result.capacity_overflow.shape == (1, topology.action_count)
    assert not jnp.any(result.follows[~legal])
    assert not jnp.any(result.violations[~legal])
    assert not jnp.any(result.capacity_overflow[~legal])
    assert not hasattr(result, "next_state")


@pytest.mark.jax
def test_selected_action_matrix_keeps_legal_unclassified_rows_distinguishable() -> None:
    """A `[B,1]` catalogue preserves shape and legal `False/False` plays."""

    topology = Topology.standard(2)
    _, authority = _reset_batch(2, 3)
    machine = HSM(topology)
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
    assert result.violations.tolist() == [[False], [False], [False]]
    assert result.capacity_overflow.tolist() == [[False], [False], [False]]


@pytest.mark.jax
def test_selected_batch_advances_one_real_state_per_game() -> None:
    """A `[B,1]` selected call classifies and advances independent games."""

    topology = Topology.standard(2)
    environment, before = _reset_batch(2, 2)
    selected = jnp.full((2,), topology.hand_size, dtype=jnp.int32)
    actions = {
        "agent_0": selected,
        "agent_1": jnp.full((2,), topology.noop_action_id, dtype=jnp.int32),
    }
    keys = jax.random.split(jax.random.PRNGKey(11), 2)
    _, after, _, dones, _ = jax.vmap(environment.step)(keys, before, actions)
    machine = HSM(topology)

    result = machine.step_selected(
        machine.initialize(before),
        before,
        after,
        selected,
        jnp.ones((2,), dtype=jnp.bool_),
        dones["__all__"],
    )

    assert isinstance(result, HSMUpdate)
    assert result.follows.shape == (2,)
    assert result.violations.shape == (2,)
    assert result.capacity_overflow.shape == (2,)
    assert result.next_state.hand_card_ids.shape == (2, 2, 5)
    assert result.next_state.hand_card_ids[:, 0].tolist() == [
        [1, 2, 3, 4, 10],
        [1, 2, 3, 4, 10],
    ]


@pytest.mark.jax
def test_selected_classification_depends_only_on_pre_action_boundary() -> None:
    """Changing only post-state public fields cannot change classification."""

    topology = Topology.standard(2)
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
    machine = HSM(topology)
    state = machine.initialize(before)
    arguments = (
        state,
        before,
        selected,
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    original = machine.step_selected(arguments[0], arguments[1], after, *arguments[2:])
    changed = machine.step_selected(
        arguments[0], arguments[1], changed_after, *arguments[2:]
    )

    assert changed.follows.tolist() == original.follows.tolist()
    assert changed.violations.tolist() == original.violations.tolist()
    assert changed.capacity_overflow.tolist() == original.capacity_overflow.tolist()


@pytest.mark.jax
def test_selected_games_retain_independent_persistent_state() -> None:
    """A clue in one active lane cannot allocate state in an inactive lane."""

    topology = Topology.standard(2)
    environment, authority = _reset_batch(2, 2)
    machine = HSM(topology)
    clue = _first_legal_clue(environment, authority, topology)

    result = machine.step_selected(
        machine.initialize(authority),
        authority,
        authority,
        jnp.asarray([clue, clue], dtype=jnp.int32),
        jnp.asarray([True, False]),
        jnp.asarray([False, False]),
    )

    assert jnp.sum(result.next_state.source_active, axis=1).tolist() == [1, 0]
    assert result.next_state.early_game.tolist() == [True, True]


@pytest.mark.jax
def test_terminal_lane_resets_from_auto_reset_authority_state() -> None:
    """Terminal selection replaces all persistent fields with fresh-game state."""

    topology = Topology.standard(2)
    _, before = _reset_batch(2, 1)
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, fresh = environment.reset(jax.random.PRNGKey(101))
    fresh = jax.tree.map(lambda value: value[None], fresh)
    machine = HSM(topology)
    stale = machine.initialize(before).replace(
        early_game=jnp.asarray([False]),
        capacity_overflow=jnp.asarray([True]),
        source_active=jnp.ones((1, 64), dtype=jnp.bool_),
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
def test_catalogue_reports_capacity_overflow_as_unclassified() -> None:
    """A legal clue that cannot allocate a Source returns overflow only."""

    topology = Topology.standard(2)
    environment, authority = _reset_batch(2, 1)
    machine = HSM(topology)
    state = machine.initialize(authority).replace(
        source_active=jnp.ones((1, 64), dtype=jnp.bool_)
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


@pytest.mark.jax
def test_selected_capacity_overflow_is_sticky_in_state_and_result() -> None:
    """A real clue allocation failure marks both selected output and state."""

    topology = Topology.standard(2)
    environment, before = _reset_batch(2, 1)
    clue = _first_legal_clue(environment, before, topology)
    actions = {
        "agent_0": jnp.asarray([clue], dtype=jnp.int32),
        "agent_1": jnp.asarray([topology.noop_action_id], dtype=jnp.int32),
    }
    key = jax.random.PRNGKey(23)[None, :]
    _, after, _, dones, _ = jax.vmap(environment.step)(key, before, actions)
    machine = HSM(topology)
    state = machine.initialize(before).replace(
        source_active=jnp.ones((1, 64), dtype=jnp.bool_)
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
