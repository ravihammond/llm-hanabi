"""Tests for the Milestone 2 note-projection stub.

This suite locks the austere note-projection contract for slice 5. The
projection must remain a pure read over current caches and public slot order,
without adding semantic families, clue interpretation, or history-dependent
reason text.
"""

from __future__ import annotations

import numpy as np

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.notes import project_notes_stub
from src.obl.obl_train.conventions.h_group.semantic_memory import initialize_hgroup_state
from src.obl.obl_train.conventions.h_group.types import HGroupConfig, ProjectedNoteKind
from tests.obl.obl_train.conventions.h_group.fixtures.hidden_info_cases import (
    make_observation_equivalent_reset_pair,
    make_observer_visibility_reset_case,
)


def _make_config(case, deck_size: int = 50) -> HGroupConfig:
    """Return the Milestone 2 config for a deterministic StepCase."""

    return HGroupConfig.from_layout(
        case.layout,
        deck_size=deck_size,
        max_info_tokens=int(case.env.max_info_tokens),
    )


def test_project_notes_stub_matches_current_public_slots_and_observer_caches() -> None:
    """The projection should expose only the selected observer's current derived view."""

    reset_case = make_observer_visibility_reset_case(num_players=3)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    projection = project_notes_stub(hgroup_state, observer_index=reset_case.observer)

    assert np.array_equal(
        np.asarray(projection.slot_card_ids),
        np.asarray(hgroup_state.public.slot_card_ids),
    )
    assert np.array_equal(
        np.asarray(projection.possible_identities_by_card),
        np.asarray(hgroup_state.observers.active_inferred_cache[reset_case.observer]),
    )
    assert np.array_equal(
        np.asarray(projection.note_kind_masks_by_card),
        np.asarray(hgroup_state.observers.note_kind_masks[reset_case.observer]),
    )
    assert np.array_equal(
        np.asarray(projection.note_status_by_card),
        np.asarray(hgroup_state.observers.note_status[reset_case.observer]),
    )


def test_project_notes_stub_is_observer_stable_under_observation_equivalent_hidden_changes() -> None:
    """Observation-equivalent hidden changes must not perturb the actor projection."""

    pair = make_observation_equivalent_reset_pair(num_players=2)

    config_a = _make_config(pair.case_a)
    registry_a = CardRegistry.from_initial_state(pair.case_a.state)
    hgroup_state_a = initialize_hgroup_state(pair.case_a.state, registry_a, config_a)
    projection_a = project_notes_stub(hgroup_state_a, observer_index=pair.actor)

    config_b = _make_config(pair.case_b)
    registry_b = CardRegistry.from_initial_state(pair.case_b.state)
    hgroup_state_b = initialize_hgroup_state(pair.case_b.state, registry_b, config_b)
    projection_b = project_notes_stub(hgroup_state_b, observer_index=pair.actor)

    assert np.array_equal(
        np.asarray(projection_a.slot_card_ids),
        np.asarray(projection_b.slot_card_ids),
    )
    assert np.array_equal(
        np.asarray(projection_a.possible_identities_by_card),
        np.asarray(projection_b.possible_identities_by_card),
    )
    assert np.array_equal(
        np.asarray(projection_a.note_kind_masks_by_card),
        np.asarray(projection_b.note_kind_masks_by_card),
    )
    assert np.array_equal(
        np.asarray(projection_a.note_status_by_card),
        np.asarray(projection_b.note_status_by_card),
    )


def test_project_notes_stub_keeps_note_kind_masks_zeroed_with_fixed_milestone_3_slots() -> None:
    """The stub must keep widened note-category slots zeroed before reducer wiring."""

    reset_case = make_observer_visibility_reset_case(num_players=3)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    projection = project_notes_stub(hgroup_state, observer_index=reset_case.hidden_observer)

    assert np.asarray(projection.note_kind_masks_by_card).shape == (
        config.deck_size,
        len(ProjectedNoteKind),
        config.num_identities,
    )
    assert np.count_nonzero(np.asarray(projection.note_kind_masks_by_card)) == 0
