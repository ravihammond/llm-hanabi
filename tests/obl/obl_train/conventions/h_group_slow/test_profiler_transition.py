"""Profiler-private accepted-transition contract."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from obl.obl_train.conventions.h_group.profiler.boundary_catalogue import (
    BoundaryCatalogueInspectionConfig,
)
from obl.obl_train.conventions.h_group.profiler.preset import (
    initialize_profile_environment,
    make_replay_scan,
)
from obl.obl_train.conventions.h_group.profiler.transition import accept_transition
from obl.obl_train.conventions.h_group.projections.selected import (
    evaluate_selected_action,
)


def _initialized_transition():
    """Return one real two-player authority and matching archive boundary."""

    return initialize_profile_environment(
        BoundaryCatalogueInspectionConfig(
            replay_boundary=0, preset_action_ids=(), num_players=2
        )
    )


def _accept(environment, replay, state, action_id: int):
    """Attempt one action through the profiler-private production seam."""

    return accept_transition(
        environment,
        replay,
        authority_state=state.authority_state,
        hsm_lane=state.hsm_lane,
        rng=state.rng,
        action_id=jnp.asarray(action_id, dtype=jnp.int32),
    )


def _invalid_play_action(environment, authority_state) -> int:
    """Select a currently held card that cannot extend its firework."""

    actor = int(jnp.argmax(authority_state.cur_player_idx))
    hand = np.asarray(authority_state.player_hands[actor])
    fireworks = np.asarray(authority_state.fireworks)
    for slot, card in enumerate(hand):
        color, rank = (axis.item() for axis in np.nonzero(card))
        if rank > int(fireworks[color].sum()):
            return environment.hand_size + slot
    raise AssertionError("expected a currently unplayable card")


def _assert_same_tree(actual, expected) -> None:
    """Require two authority/archive/RNG carries to match exactly."""

    actual_leaves = jax.tree_util.tree_leaves(actual)
    expected_leaves = jax.tree_util.tree_leaves(expected)
    assert len(actual_leaves) == len(expected_leaves)
    for actual_leaf, expected_leaf in zip(actual_leaves, expected_leaves, strict=True):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def test_legal_action_advances_authority_and_archive_once() -> None:
    """One accepted action retains matching actor, action, and chronology evidence."""

    environment, replay, state = _initialized_transition()

    result = _accept(environment, replay, state, 5)

    evidence = result.evidence
    assert bool(evidence.accepted)
    assert bool(evidence.physical_actor_valid)
    assert bool(evidence.roster_mapping_valid)
    assert bool(evidence.action_in_range)
    assert bool(evidence.authority_action_legal)
    assert bool(evidence.chronology_valid)
    assert int(evidence.pre_authority_turn) == 0
    assert int(evidence.post_authority_turn) == 1
    assert int(evidence.pre_transition_count) == 0
    assert int(evidence.post_transition_count) == 1
    assert int(evidence.archived_action_id) == 5
    assert bool(evidence.post_actor_valid)
    assert bool(evidence.terminal_state_matches)
    assert bool(evidence.archive_consistent)
    assert int(result.authority_state.turn) == 1
    assert int(result.hsm_lane.archive.transition_count) == 1


def test_compiled_preset_traversal_uses_accepted_transition_contract() -> None:
    """The Boundary Catalogue prefix keeps exact dual-owner advance evidence."""

    environment, replay, state = _initialized_transition()
    replay_scan = jax.jit(make_replay_scan(environment, replay))

    next_state, metrics = replay_scan(
        state, jnp.asarray([5], dtype=jnp.int32)
    )

    assert bool(metrics.step_executed[0])
    assert bool(metrics.transition_valid[0])
    assert int(next_state.authority_state.turn) == 1
    assert int(next_state.hsm_lane.archive.transition_count) == 1


def test_empty_preset_retains_boundary_zero() -> None:
    """The exact legacy empty history performs no authority or archive step."""

    environment, replay, state = _initialized_transition()

    next_state, metrics = jax.jit(make_replay_scan(environment, replay))(
        state, jnp.asarray([], dtype=jnp.int32)
    )

    assert metrics.step_executed.shape == (0,)
    assert bool(next_state.replay_valid)
    assert int(next_state.authority_state.turn) == 0
    assert int(next_state.hsm_lane.archive.transition_count) == 0


def test_illegal_history_suffix_preserves_first_failure_semantics() -> None:
    """A rejected preset action cannot advance either owner or enter the archive."""

    environment, replay, state = _initialized_transition()

    next_state, metrics = jax.jit(make_replay_scan(environment, replay))(
        state, jnp.asarray([5, 0], dtype=jnp.int32)
    )

    assert metrics.step_executed.tolist() == [True, False]
    assert metrics.authority_action_legal.tolist() == [True, False]
    assert not bool(next_state.replay_valid)
    assert int(next_state.authority_state.turn) == 1
    assert int(next_state.hsm_lane.archive.transition_count) == 1


def test_legal_suffix_after_rejection_or_terminal_keeps_inactive_carry_inert() -> None:
    """Inactive suffixes preserve authority, archive, and RNG without adoption."""

    environment, replay, initial_state = _initialized_transition()
    replay_scan = jax.jit(make_replay_scan(environment, replay))
    rejected_state, _ = replay_scan(
        initial_state, jnp.asarray([5, 0], dtype=jnp.int32)
    )
    rejected_suffix_state, rejected_metrics = replay_scan(
        initial_state, jnp.asarray([5, 0, 5], dtype=jnp.int32)
    )

    terminal_actions = []
    terminal_setup_state = initial_state
    for _ in range(3):
        action_id = _invalid_play_action(
            environment, terminal_setup_state.authority_state
        )
        terminal_actions.append(action_id)
        result = _accept(environment, replay, terminal_setup_state, action_id)
        terminal_setup_state = terminal_setup_state._replace(
            authority_state=result.authority_state,
            hsm_lane=result.hsm_lane,
            rng=result.rng,
        )
    assert bool(result.evidence.returned_episode)
    terminal_state, _ = replay_scan(
        initial_state, jnp.asarray(terminal_actions, dtype=jnp.int32)
    )
    terminal_suffix_state, terminal_metrics = replay_scan(
        initial_state, jnp.asarray([*terminal_actions, 5], dtype=jnp.int32)
    )

    assert rejected_metrics.step_executed.tolist() == [True, False, False]
    _assert_same_tree(rejected_suffix_state, rejected_state)
    assert terminal_metrics.step_executed.tolist() == [True, True, True, False]
    assert terminal_metrics.returned_episode.tolist() == [False, False, True, False]
    _assert_same_tree(terminal_suffix_state, terminal_state)


@pytest.mark.parametrize("action_id", (-1, 20, 21))
def test_noncanonical_action_ids_are_rejected_without_advancement(action_id: int) -> None:
    """Negative, NOOP, and beyond-axis IDs cannot become accepted transitions."""

    environment, replay, state = _initialized_transition()

    result = _accept(environment, replay, state, action_id)

    assert not bool(result.evidence.accepted)
    assert not bool(result.evidence.action_in_range)
    assert int(result.authority_state.turn) == 0
    assert int(result.hsm_lane.archive.transition_count) == 0


def test_raw_authority_illegality_is_rejected_without_advancement() -> None:
    """A geometrically valid discard is rejected while information is full."""

    environment, replay, state = _initialized_transition()

    result = _accept(environment, replay, state, 0)

    assert bool(result.evidence.action_in_range)
    assert not bool(result.evidence.authority_action_legal)
    assert not bool(result.evidence.accepted)
    assert int(result.authority_state.turn) == 0
    assert int(result.hsm_lane.archive.transition_count) == 0


def test_actor_and_chronology_divergence_are_rejected() -> None:
    """Physical actor and pre-action boundary mismatches fail closed."""

    environment, replay, state = _initialized_transition()
    archive = state.hsm_lane.archive
    mismatched_lane = state.hsm_lane.replace(
        archive=archive.replace(current_player=archive.current_player.at[0].set(1))
    )
    actor_result = accept_transition(
        environment,
        replay,
        authority_state=state.authority_state,
        hsm_lane=mismatched_lane,
        rng=state.rng,
        action_id=jnp.asarray(5, dtype=jnp.int32),
    )
    chronology_state = state._replace(
        authority_state=state.authority_state.replace(turn=jnp.asarray(1))
    )
    chronology_result = _accept(environment, replay, chronology_state, 5)

    assert not bool(actor_result.evidence.physical_actor_valid)
    assert not bool(actor_result.evidence.accepted)
    assert not bool(chronology_result.evidence.chronology_valid)
    assert not bool(chronology_result.evidence.accepted)


def test_invalid_roster_player_mapping_is_rejected() -> None:
    """Physical seats must map bijectively to configured Roster Players."""

    environment, replay, state = _initialized_transition()
    invalid_state = state._replace(
        authority_state=state.authority_state.replace(
            seat_order=jnp.zeros_like(state.authority_state.seat_order)
        )
    )

    result = _accept(environment, replay, invalid_state, 5)

    assert not bool(result.evidence.roster_mapping_valid)
    assert not bool(result.evidence.accepted)
    assert int(result.authority_state.turn) == 0
    assert int(result.hsm_lane.archive.transition_count) == 0


def test_terminal_action_is_classified_then_retained_without_reset() -> None:
    """The terminal action receives semantics and remains in the same generation."""

    environment, replay, state = _initialized_transition()
    generation_id = int(state.hsm_lane.archive.generation_id)
    for _ in range(2):
        result = _accept(
            environment,
            replay,
            state,
            _invalid_play_action(environment, state.authority_state),
        )
        assert not bool(result.evidence.returned_episode)
        state = state._replace(
            authority_state=result.authority_state,
            hsm_lane=result.hsm_lane,
            rng=result.rng,
        )
    action_id = _invalid_play_action(environment, state.authority_state)

    classification = jax.jit(
        lambda lane, action: evaluate_selected_action(
            lane, selected_action_id=action, num_players=2
        )
    )(state.hsm_lane, jnp.asarray(action_id, dtype=jnp.int32))
    result = _accept(environment, replay, state, action_id)

    assert not (bool(classification.follows) and bool(classification.violates))
    assert bool(result.evidence.accepted)
    assert bool(result.evidence.returned_episode)
    assert bool(result.evidence.terminal_state_matches)
    assert bool(result.evidence.archive_consistent)
    assert int(result.hsm_lane.archive.generation_id) == generation_id
    assert int(result.hsm_lane.archive.transition_count) == 3
    assert bool(result.hsm_lane.archive.terminal[3])
