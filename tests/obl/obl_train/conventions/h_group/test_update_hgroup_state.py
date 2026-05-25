"""Reducer-level tests for the ``update_hgroup_state`` entry point.

This suite exercises the full root-state reducer rather than the lower-level
public-state helpers. It verifies that the reducer updates the shared public
layer, recomputes observer-private caches from authoritative post-step inputs,
preserves fixed array shapes, and leaves semantic record stores unchanged on
non-clue transitions. Clue transitions are covered separately in
``test_notes_projection.py``.
"""

from __future__ import annotations

from dataclasses import fields
import numpy as np
import pytest

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.semantic_memory import (
    initialize_hgroup_state,
    update_hgroup_state,
)
from src.obl.obl_train.conventions.h_group.types import CardZone, HGroupConfig, NULL_CARD_ID
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    choose_deterministic_progress_action,
    choose_empty_deck_setup_action,
    choose_first_legal_hint_action,
    current_player,
    first_legal_discard_action,
    first_unplayable_play_action,
    make_step_case,
)


def _make_config(case, deck_size: int = 50) -> HGroupConfig:
    """Return the Milestone 2 config for a deterministic StepCase."""

    return HGroupConfig.from_layout(
        case.layout,
        deck_size=deck_size,
        max_info_tokens=int(case.env.max_info_tokens),
    )


def _store_arrays(store) -> dict[str, np.ndarray]:
    """Return all dataclass fields as NumPy arrays for equality checks."""

    return {
        field.name: np.asarray(getattr(store, field.name))
        for field in fields(type(store))
    }


def _advance_root_state(case, hgroup_state, registry, action_id):
    """Step the env once and advance the root H-group state in lockstep."""

    next_case, transition = case.step(action_id)
    next_registry = registry.apply_transition(transition)
    next_hgroup_state = update_hgroup_state(
        hgroup_state,
        registry,
        transition,
        next_case.state,
        next_registry,
    )
    return next_case, transition, next_registry, next_hgroup_state


def test_update_hgroup_state_advances_public_state_on_hint() -> None:
    """A hint transition must advance turn, spend an info token, and record touches."""

    hand_cards = (
        ((2, 2), (3, 2), (4, 2), (1, 2), (3, 3)),
        ((0, 1), (0, 2), (1, 1), (2, 1), (3, 1)),
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    action_id = case.codec.encode_color_hint(relative_target=1, color_index=0)
    next_case, transition, next_registry, next_state = _advance_root_state(
        case, hgroup_state, registry, action_id
    )

    assert transition.hint is not None
    assert int(next_state.public.turn_index) == 1
    assert int(next_state.public.info_tokens) == int(hgroup_state.public.info_tokens) - 1
    touched_card_id = int(hgroup_state.public.slot_card_ids[1, transition.hint.touched_slots[0]])
    assert bool(next_state.public.card_has_positive_clue[touched_card_id]) is True
    assert bool(next_state.public.touched_this_turn_mask[touched_card_id]) is True
    assert int(next_state.public.current_player) == current_player(next_case.state)
    assert next_registry.next_card_id == registry.next_card_id


def test_update_hgroup_state_advances_public_state_on_discard() -> None:
    """A discard transition must update zones, discard counts, and compact the hand."""

    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    hint_case, _, registry, hgroup_state = _advance_root_state(
        case, hgroup_state, registry, choose_first_legal_hint_action(case)
    )
    discard_action = first_legal_discard_action(hint_case)
    assert discard_action is not None

    actor = current_player(hint_case.state)
    slot = hint_case.codec.decode(discard_action).slot
    assert slot is not None
    removed_card_id = int(hgroup_state.public.slot_card_ids[actor, slot])

    next_case, transition, next_registry, next_state = _advance_root_state(
        hint_case, hgroup_state, registry, discard_action
    )

    revealed = transition.card_move.revealed_card
    identity_index = (revealed.color * config.num_ranks) + revealed.rank
    assert int(next_state.public.card_zone[removed_card_id]) == int(CardZone.DISCARD)
    assert int(next_state.public.discard_counts[identity_index]) == (
        int(hgroup_state.public.discard_counts[identity_index]) + 1
    )
    assert np.array_equal(
        np.asarray(next_state.public.slot_card_ids[actor]),
        np.array(
            [
                next_registry.hand_card_ids[actor][slot_idx]
                if next_registry.hand_card_ids[actor][slot_idx] is not None
                else NULL_CARD_ID
                for slot_idx in range(config.hand_size)
            ],
            dtype=np.int32,
        ),
    )
    assert int(next_state.public.current_player) == current_player(next_case.state)


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_update_hgroup_state_advances_public_state_on_no_draw_discard(num_players: int) -> None:
    """An empty-deck discard must pad the final slot and move the card to DISCARD."""

    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    for _ in range(512):
        remaining = int(np.asarray(case.state.remaining_deck_size).sum())
        discard_action = first_legal_discard_action(case)
        if remaining == 0 and discard_action is not None:
            break
        action_id = (
            choose_deterministic_progress_action(case)
            if remaining > 0
            else choose_empty_deck_setup_action(case)
        )
        case, _, registry, hgroup_state = _advance_root_state(case, hgroup_state, registry, action_id)
    else:
        raise RuntimeError("Could not reach an empty-deck state with a legal discard.")

    actor = current_player(case.state)
    slot = case.codec.decode(discard_action).slot
    assert slot is not None
    removed_card_id = int(hgroup_state.public.slot_card_ids[actor, slot])

    next_case, transition, _, next_state = _advance_root_state(case, hgroup_state, registry, discard_action)

    assert transition.draw is None
    assert int(next_state.public.slot_card_ids[actor, config.hand_size - 1]) == NULL_CARD_ID
    assert int(next_state.public.card_zone[removed_card_id]) == int(CardZone.DISCARD)
    assert int(next_state.public.turn_index) == int(hgroup_state.public.turn_index) + 1
    assert int(next_state.public.current_player) == current_player(next_case.state)


def test_update_hgroup_state_preserves_store_arrays_on_non_clue_action() -> None:
    """Non-clue transitions must not allocate any semantic store records.

    Clue transitions now write family and support rows (Milestone 3). Play and
    discard transitions must still leave all stores byte-for-byte unchanged.

    Setup: give one clue first so that (a) info tokens drop below max making
    discard legal, and (b) the stores already contain Milestone 3 rows that
    must survive the subsequent discard untouched.
    """

    case = make_step_case(num_players=3)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    # Spend one info token so discard is legal on the next turn.
    case, _, registry, hgroup_state = _advance_root_state(
        case, hgroup_state, registry, choose_first_legal_hint_action(case)
    )

    original_stores = {
        "families": _store_arrays(hgroup_state.observers.families),
        "exclusions": _store_arrays(hgroup_state.observers.exclusions),
        "obligations": _store_arrays(hgroup_state.observers.obligations),
        "supports": _store_arrays(hgroup_state.observers.supports),
        "contradictions": _store_arrays(hgroup_state.observers.contradictions),
    }

    discard_action = first_legal_discard_action(case)
    assert discard_action is not None, "Expected a legal discard after spending one info token."
    _, _, _, next_state = _advance_root_state(case, hgroup_state, registry, discard_action)

    for store_name, field_arrays in original_stores.items():
        updated_store = getattr(next_state.observers, store_name)
        for field_name, original_array in field_arrays.items():
            assert np.array_equal(np.asarray(getattr(updated_store, field_name)), original_array)


def test_update_hgroup_state_preserves_static_shapes_across_multistep_traces() -> None:
    """Five sequential reducer applications must preserve every array shape."""

    case = make_step_case(num_players=4)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    initial_shapes = {
        field.name: np.asarray(getattr(hgroup_state.public, field.name)).shape
        for field in fields(type(hgroup_state.public))
        if hasattr(getattr(hgroup_state.public, field.name), "shape")
    }
    initial_observer_shapes = {
        field.name: np.asarray(getattr(hgroup_state.observers, field.name)).shape
        for field in fields(type(hgroup_state.observers))
        if hasattr(getattr(hgroup_state.observers, field.name), "shape")
    }

    for _ in range(5):
        action_id = choose_deterministic_progress_action(case)
        case, _, registry, hgroup_state = _advance_root_state(case, hgroup_state, registry, action_id)

    for field_name, shape in initial_shapes.items():
        assert np.asarray(getattr(hgroup_state.public, field_name)).shape == shape
    for field_name, shape in initial_observer_shapes.items():
        assert np.asarray(getattr(hgroup_state.observers, field_name)).shape == shape


def test_update_hgroup_state_advances_without_replay() -> None:
    """Sequential reducer application must match a fresh replay over the same steps."""

    case_a = make_step_case(num_players=3)
    config_a = _make_config(case_a)
    registry_a = CardRegistry.from_initial_state(case_a.state)
    state_a = initialize_hgroup_state(case_a.state, registry_a, config_a)

    actions = []
    for _ in range(2):
        action_id = choose_deterministic_progress_action(case_a)
        actions.append(action_id)
        case_a, _, registry_a, state_a = _advance_root_state(case_a, state_a, registry_a, action_id)

    case_b = make_step_case(num_players=3)
    config_b = _make_config(case_b)
    registry_b = CardRegistry.from_initial_state(case_b.state)
    state_b = initialize_hgroup_state(case_b.state, registry_b, config_b)

    for action_id in actions:
        case_b, _, registry_b, state_b = _advance_root_state(case_b, state_b, registry_b, action_id)

    for field in fields(type(state_a.public)):
        assert np.array_equal(np.asarray(getattr(state_a.public, field.name)), np.asarray(getattr(state_b.public, field.name)))
    for field in fields(type(state_a.observers)):
        value_a = getattr(state_a.observers, field.name)
        value_b = getattr(state_b.observers, field.name)
        if hasattr(value_a, "shape"):
            assert np.array_equal(np.asarray(value_a), np.asarray(value_b))


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_update_hgroup_state_succeeds_across_topology_matrix(num_players: int) -> None:
    """The reducer must advance one real transition for every supported topology."""

    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    _, _, _, next_state = _advance_root_state(
        case, hgroup_state, registry, choose_first_legal_hint_action(case)
    )

    assert int(next_state.public.turn_index) == 1
    assert np.asarray(next_state.observers.base_possible).shape == (
        num_players,
        config.deck_size,
        config.num_identities,
    )
