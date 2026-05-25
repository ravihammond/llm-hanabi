"""Initialization tests for Milestone 2 semantic-memory observer batches.

This suite covers the slice-4 and slice-5 initialization contract. It verifies
that root initialization produces the observer-batched state described in the
Milestone 2 plan, and that derived caches are recomputed from current state
without introducing semantic note meaning.
"""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.public_state import initialize_public_state
from src.obl.obl_train.conventions.h_group.semantic_memory import (
    initialize_hgroup_state,
    initialize_observer_batch,
    recompute_derived_caches,
    update_hgroup_state,
)
from src.obl.obl_train.conventions.h_group.types import (
    HGroupConfig,
    HGroupObserverBatchState,
    HGroupState,
    NoteStatus,
    ProjectedNoteKind,
)
from tests.obl.obl_train.conventions.h_group.fixtures.hidden_info_cases import (
    make_observer_visibility_reset_case,
)
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import make_step_case


def _make_config(case, deck_size: int = 50) -> HGroupConfig:
    """Return the Milestone 2 config for a deterministic StepCase."""

    return HGroupConfig.from_layout(
        case.layout,
        deck_size=deck_size,
        max_info_tokens=int(case.env.max_info_tokens),
    )


def test_initialize_observer_batch_returns_typed_observer_state_with_contract_shapes() -> None:
    """Observer-batch initialization should produce the exact batch-oriented schema."""

    case = make_step_case(num_players=4)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    observers = initialize_observer_batch(case.state, public_state, registry, config)

    assert isinstance(observers, HGroupObserverBatchState)
    assert np.asarray(observers.observer_index).shape == (config.num_players,)
    assert np.asarray(observers.visible_to_observer).shape == (config.num_players, config.deck_size)
    assert np.asarray(observers.visible_identity_mask).shape == (
        config.num_players,
        config.deck_size,
        config.num_identities,
    )
    assert np.asarray(observers.base_possible).shape == (
        config.num_players,
        config.deck_size,
        config.num_identities,
    )
    assert np.asarray(observers.active_possible_cache).shape == (
        config.num_players,
        config.deck_size,
        config.num_identities,
    )
    assert np.asarray(observers.active_inferred_cache).shape == (
        config.num_players,
        config.deck_size,
        config.num_identities,
    )
    assert np.asarray(observers.note_status).shape == (config.num_players, config.deck_size)


def test_initialize_observer_batch_keeps_semantic_stores_empty_and_caches_equal_to_base() -> None:
    """Slice 4 initialization must not create semantic rows or derived meaning."""

    case = make_step_case(num_players=3)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    observers = initialize_observer_batch(case.state, public_state, registry, config)

    assert np.array_equal(
        np.asarray(observers.active_possible_cache),
        np.asarray(observers.base_possible),
    )
    assert np.array_equal(
        np.asarray(observers.active_inferred_cache),
        np.asarray(observers.base_possible),
    )
    assert np.count_nonzero(np.asarray(observers.note_kind_masks)) == 0
    assert np.asarray(observers.note_kind_masks).shape == (
        config.num_players,
        config.deck_size,
        len(ProjectedNoteKind),
        config.num_identities,
    )

    assert np.count_nonzero(np.asarray(observers.families.active)) == 0
    assert np.count_nonzero(np.asarray(observers.exclusions.active)) == 0
    assert np.count_nonzero(np.asarray(observers.obligations.active)) == 0
    assert np.count_nonzero(np.asarray(observers.supports.active)) == 0
    assert np.count_nonzero(np.asarray(observers.contradictions.active)) == 0


def test_initialize_hgroup_state_builds_root_state_with_clear_fault_and_initialized_public_layer() -> None:
    """Root initialization should orchestrate public and observer initialization."""

    case = make_step_case(num_players=5)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)

    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    assert isinstance(hgroup_state, HGroupState)
    assert int(hgroup_state.public.turn_index) == 0
    assert int(hgroup_state.public.current_player) == 0
    assert bool(hgroup_state.public.early_game_active) is True
    assert bool(hgroup_state.fault.has_capacity_fault) is False


@pytest.mark.parametrize("num_players", [2, 5])
def test_initialize_hgroup_state_assigns_visible_and_hidden_note_statuses_per_observer(
    num_players: int,
) -> None:
    """Reset-time note status should distinguish visible and hidden cards in 2-player and 5-player games."""

    reset_case = make_observer_visibility_reset_case(num_players=num_players)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)

    hgroup_state = initialize_hgroup_state(case.state, registry, config)
    note_status = np.asarray(hgroup_state.observers.note_status)

    visible_card_id = registry.card_at(reset_case.owner, reset_case.slot)
    hidden_card_id = registry.card_at(reset_case.hidden_observer, 0)
    assert visible_card_id is not None
    assert hidden_card_id is not None

    assert int(note_status[reset_case.observer, visible_card_id]) == int(NoteStatus.VISIBLE_EXACT)
    assert int(note_status[reset_case.hidden_observer, visible_card_id]) == int(NoteStatus.HIDDEN_BASE_ONLY)
    assert int(note_status[reset_case.hidden_observer, hidden_card_id]) == int(NoteStatus.HIDDEN_BASE_ONLY)


def test_initialize_hgroup_state_marks_future_card_ids_as_empty() -> None:
    """Unassigned future card ids should have empty note status for every observer."""

    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)

    hgroup_state = initialize_hgroup_state(case.state, registry, config)
    note_status = np.asarray(hgroup_state.observers.note_status)

    future_card_ids = list(range(registry.next_card_id, config.deck_size))
    assert future_card_ids
    assert np.all(note_status[:, future_card_ids] == int(NoteStatus.EMPTY))


@pytest.mark.parametrize("num_players", [2, 5])
def test_recompute_derived_caches_rebuilds_cache_fields_from_current_state_only(
    num_players: int,
) -> None:
    """Derived caches should restore the required 2-player and 5-player reset note statuses after corruption."""

    reset_case = make_observer_visibility_reset_case(num_players=num_players)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    corrupted_observers = replace(
        hgroup_state.observers,
        active_possible_cache=np.zeros_like(np.asarray(hgroup_state.observers.active_possible_cache)),
        active_inferred_cache=np.zeros_like(np.asarray(hgroup_state.observers.active_inferred_cache)),
        note_kind_masks=np.ones_like(np.asarray(hgroup_state.observers.note_kind_masks), dtype=bool),
        note_status=np.full_like(
            np.asarray(hgroup_state.observers.note_status),
            int(NoteStatus.EMPTY),
        ),
    )
    corrupted_state = replace(hgroup_state, observers=corrupted_observers)

    recomputed_state = recompute_derived_caches(corrupted_state)

    assert np.array_equal(
        np.asarray(recomputed_state.observers.active_possible_cache),
        np.asarray(recomputed_state.observers.base_possible),
    )
    assert np.array_equal(
        np.asarray(recomputed_state.observers.active_inferred_cache),
        np.asarray(recomputed_state.observers.base_possible),
    )
    assert np.count_nonzero(np.asarray(recomputed_state.observers.note_kind_masks)) == 0

    visible_card_id = registry.card_at(reset_case.owner, reset_case.slot)
    assert visible_card_id is not None
    note_status = np.asarray(recomputed_state.observers.note_status)
    assert int(note_status[reset_case.observer, visible_card_id]) == int(NoteStatus.VISIBLE_EXACT)
    assert int(note_status[reset_case.hidden_observer, visible_card_id]) == int(NoteStatus.HIDDEN_BASE_ONLY)


def test_recompute_derived_caches_restores_note_status_but_not_visibility_after_visibility_corruption() -> None:
    """Cache recompute must trust existing visibility inputs rather than repairing them."""

    reset_case = make_observer_visibility_reset_case(num_players=5)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    corrupted_observers = replace(
        hgroup_state.observers,
        visible_to_observer=np.zeros_like(np.asarray(hgroup_state.observers.visible_to_observer), dtype=bool),
    )
    corrupted_state = replace(hgroup_state, observers=corrupted_observers)

    recomputed_state = recompute_derived_caches(corrupted_state)
    card_id = registry.card_at(reset_case.owner, reset_case.slot)
    assert card_id is not None

    note_status = np.asarray(recomputed_state.observers.note_status)
    assert int(note_status[reset_case.observer, card_id]) == int(NoteStatus.HIDDEN_BASE_ONLY)


def test_update_hgroup_state_followed_by_recompute_recovers_correct_caches() -> None:
    """Reducer-updated visibility plus cache recompute must restore correct note status."""

    case = make_step_case(num_players=3)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    action_id = case.codec.encode_color_hint(relative_target=1, color_index=0)
    next_case, transition = case.step(action_id)
    next_registry = registry.apply_transition(transition)
    updated_state = update_hgroup_state(
        hgroup_state,
        registry,
        transition,
        next_case.state,
        next_registry,
    )

    corrupted_observers = replace(
        updated_state.observers,
        active_possible_cache=np.zeros_like(np.asarray(updated_state.observers.active_possible_cache)),
        active_inferred_cache=np.zeros_like(np.asarray(updated_state.observers.active_inferred_cache)),
        note_status=np.full_like(np.asarray(updated_state.observers.note_status), int(NoteStatus.EMPTY)),
    )
    recovered_state = recompute_derived_caches(replace(updated_state, observers=corrupted_observers))

    target = transition.hint.target_player
    card_id = int(updated_state.public.slot_card_ids[target, transition.hint.touched_slots[0]])
    note_status = np.asarray(recovered_state.observers.note_status)

    assert np.array_equal(
        np.asarray(recovered_state.observers.active_possible_cache),
        np.asarray(updated_state.observers.base_possible),
    )
    assert int(note_status[transition.actor, card_id]) == int(NoteStatus.VISIBLE_EXACT)


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_initialize_hgroup_state_succeeds_across_supported_topologies(
    num_players: int,
) -> None:
    """Root initialization must succeed for every supported player count.

    This parameterized test locks the full topology matrix (2P/3P/4P/5P) for
    ``initialize_hgroup_state`` and verifies that the resulting state has correct
    shapes and invariants for each topology.
    """
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)

    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    assert isinstance(hgroup_state, HGroupState)
    assert int(hgroup_state.public.turn_index) == 0
    assert bool(hgroup_state.fault.has_capacity_fault) is False

    obs = hgroup_state.observers
    assert np.asarray(obs.visible_to_observer).shape == (num_players, config.deck_size)
    assert np.asarray(obs.base_possible).shape == (num_players, config.deck_size, config.num_identities)
    assert np.asarray(obs.note_status).shape == (num_players, config.deck_size)

    # All caches equal base at reset.
    assert np.array_equal(
        np.asarray(obs.active_possible_cache),
        np.asarray(obs.base_possible),
    )
    assert np.array_equal(
        np.asarray(obs.active_inferred_cache),
        np.asarray(obs.base_possible),
    )
