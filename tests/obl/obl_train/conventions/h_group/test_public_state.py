"""Tests for the Milestone 2 public-state initialization and transition updates.

This suite covers ``initialize_public_state`` and ``apply_public_transition`` from
``public_state.py``, using deterministic real-env fixtures from Milestone 1.

Tests verify reset invariants, clue-mask bookkeeping by stable card id,
play/discard zone updates, early-game flag transitions, slot compaction, and
action-trace recording across supported player-count topologies.
"""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.config import HanabiGameLayout
from src.obl.obl_train.conventions.h_group.public_state import (
    apply_public_transition,
    initialize_public_state,
)
from src.obl.obl_train.conventions.h_group.types import (
    CardZone,
    HGroupConfig,
    HGroupPublicState,
    NULL_BUNDLE_ID,
    NULL_CARD_ID,
    NULL_DESTINATION_INDEX,
    NULL_OWNER,
    NULL_SLOT,
    PublicActionKind,
)
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    advance_empty_deck_until_discard_is_legal,
    choose_empty_deck_setup_action,
    choose_first_legal_hint_action,
    choose_deterministic_progress_action,
    current_player,
    first_legal_discard_action,
    first_unplayable_play_action,
    make_step_case,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(case, deck_size: int = 50) -> HGroupConfig:
    """Return the Milestone 2 config for a StepCase."""
    return HGroupConfig.from_layout(
        case.layout,
        deck_size=deck_size,
        max_info_tokens=int(case.env.max_info_tokens),
    )


def _make_registry(case) -> CardRegistry:
    """Return a CardRegistry seeded from the reset-time StepCase state."""
    return CardRegistry.from_initial_state(case.state)


def _make_discard_ready_state(num_players: int = 2):
    """Return (case, ps, registry, config) after one hint, making discarding legal.

    Standard Hanabi starts at maximum info tokens, so the first actor cannot
    legally discard. This helper spends one info token via a hint, advances the
    public state accordingly, and returns the state ready for a discard test.
    """
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    hint_action = choose_first_legal_hint_action(case)
    next_case, transition = case.step(hint_action)
    updated_registry = registry.apply_transition(transition)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert first_legal_discard_action(next_case) is not None, (
        "Expected a legal discard after spending one info token."
    )
    return next_case, updated_ps, updated_registry, config


def _make_deterministic_color_clue_case():
    """Return a clue scenario with a guaranteed legal color clue."""

    hand_cards = (
        ((2, 2), (3, 2), (4, 2), (1, 2), (3, 3)),
        ((0, 1), (0, 2), (1, 1), (2, 1), (3, 1)),
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)
    action_id = case.codec.encode_color_hint(relative_target=1, color_index=0)
    return case, ps, registry, config, action_id


def _make_deterministic_rank_clue_case():
    """Return a clue scenario with a guaranteed legal rank clue."""

    hand_cards = (
        ((2, 2), (3, 2), (4, 2), (1, 2), (3, 3)),
        ((0, 0), (1, 0), (2, 1), (3, 1), (4, 1)),
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)
    action_id = case.codec.encode_rank_hint(relative_target=1, rank_index=0)
    return case, ps, registry, config, action_id


def _make_successful_play_case():
    """Return a deterministic opening state with a guaranteed successful play."""

    hand_cards = (
        ((0, 0), (1, 1), (2, 1), (3, 1), (4, 1)),
        ((0, 2), (1, 2), (2, 2), (3, 2), (4, 2)),
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)
    return case, ps, registry, config


def _single_color_mask(color_index: int, num_colors: int) -> np.ndarray:
    """Return a boolean mask with only the given color set."""
    mask = np.zeros(num_colors, dtype=bool)
    mask[color_index] = True
    return mask


def _single_rank_mask(rank_index: int, num_ranks: int) -> np.ndarray:
    """Return a boolean mask with only the given rank set."""
    mask = np.zeros(num_ranks, dtype=bool)
    mask[rank_index] = True
    return mask


# ---------------------------------------------------------------------------
# Reset initialization – schema and shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_initialize_public_state_returns_hgroup_public_state_instance(num_players: int) -> None:
    """Initialization must return a properly typed HGroupPublicState."""
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)

    ps = initialize_public_state(case.state, registry, config)

    assert isinstance(ps, HGroupPublicState)


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_initialize_public_state_field_shapes_match_config(num_players: int) -> None:
    """Every public-state field must have the exact shape derived from config."""
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)

    ps = initialize_public_state(case.state, registry, config)

    D = config.deck_size
    P = config.num_players
    HS = config.hand_size
    NC = config.num_colors
    NR = config.num_ranks
    NI = config.num_identities
    MT = config.max_turns
    MTC = config.max_touched_cards

    assert np.asarray(ps.slot_card_ids).shape == (P, HS)
    assert np.asarray(ps.card_owner).shape == (D,)
    assert np.asarray(ps.card_slot).shape == (D,)
    assert np.asarray(ps.card_zone).shape == (D,)
    assert np.asarray(ps.card_destination_index).shape == (D,)
    assert np.asarray(ps.card_has_positive_clue).shape == (D,)
    assert np.asarray(ps.card_color_possible_mask).shape == (D, NC)
    assert np.asarray(ps.card_rank_possible_mask).shape == (D, NR)
    assert np.asarray(ps.first_touch_bundle_id).shape == (D,)
    assert np.asarray(ps.last_touch_bundle_id).shape == (D,)
    assert np.asarray(ps.touch_count).shape == (D,)
    assert np.asarray(ps.touched_this_turn_mask).shape == (D,)
    assert np.asarray(ps.newly_touched_this_turn_mask).shape == (D,)
    assert np.asarray(ps.chop_when_first_touched).shape == (D,)
    assert np.asarray(ps.revealed_identity_mask).shape == (D, NI)
    assert np.asarray(ps.fireworks).shape == (NC,)
    assert np.asarray(ps.discard_counts).shape == (NI,)
    assert np.asarray(ps.action_trace_valid).shape == (MT,)
    assert np.asarray(ps.action_trace_bundle_id).shape == (MT,)
    assert np.asarray(ps.action_trace_actor).shape == (MT,)
    assert np.asarray(ps.action_trace_action_kind).shape == (MT,)
    assert np.asarray(ps.action_trace_target).shape == (MT,)
    assert np.asarray(ps.action_trace_focus_card_id).shape == (MT,)
    assert np.asarray(ps.action_trace_touched_card_ids).shape == (MT, MTC)


# ---------------------------------------------------------------------------
# Reset initialization – scalar invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_initialize_public_state_reset_scalar_invariants(num_players: int) -> None:
    """Scalar fields must match the Milestone 2 reset contract exactly."""
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)

    ps = initialize_public_state(case.state, registry, config)

    assert int(ps.turn_index) == 0
    assert int(ps.current_player) == 0
    assert bool(ps.early_game_active) is True
    assert int(ps.info_tokens) == int(np.asarray(case.state.info_tokens).sum())
    assert int(ps.life_tokens) == int(np.asarray(case.state.life_tokens).sum())
    assert int(ps.next_bundle_id) == 0

    assert np.all(np.asarray(ps.fireworks) == 0)
    assert np.all(np.asarray(ps.discard_counts) == 0)


# ---------------------------------------------------------------------------
# Reset initialization – card-level invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_initialize_public_state_slot_card_ids_match_registry(num_players: int) -> None:
    """slot_card_ids must mirror the CardRegistry exactly, with None → NULL_CARD_ID."""
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)

    ps = initialize_public_state(case.state, registry, config)

    for p in range(num_players):
        for s in range(config.hand_size):
            reg_cid = registry.hand_card_ids[p][s]
            expected = reg_cid if reg_cid is not None else NULL_CARD_ID
            assert int(ps.slot_card_ids[p, s]) == expected, (
                f"Player {p}, slot {s}: expected card id {expected}, "
                f"got {int(ps.slot_card_ids[p, s])}"
            )


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_initialize_public_state_live_cards_have_correct_zone_owner_slot(num_players: int) -> None:
    """Live dealt cards must carry HAND zone, correct owner, and correct slot."""
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)

    ps = initialize_public_state(case.state, registry, config)

    for tc in registry.cards:
        cid = tc.card_id
        assert int(ps.card_zone[cid]) == int(CardZone.HAND), (
            f"Card {cid}: expected HAND zone, got {ps.card_zone[cid]}"
        )
        assert int(ps.card_owner[cid]) == tc.owner
        assert int(ps.card_slot[cid]) == tc.slot


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_initialize_public_state_unassigned_cards_carry_unassigned_zone_and_null_indices(
    num_players: int,
) -> None:
    """Future card ids beyond next_card_id must be UNASSIGNED with null owner and slot."""
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)

    ps = initialize_public_state(case.state, registry, config)

    for cid in range(registry.next_card_id, config.deck_size):
        assert int(ps.card_zone[cid]) == int(CardZone.UNASSIGNED), (
            f"Card id {cid} should be UNASSIGNED but got zone {ps.card_zone[cid]}"
        )
        assert int(ps.card_owner[cid]) == NULL_OWNER
        assert int(ps.card_slot[cid]) == NULL_SLOT


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_initialize_public_state_live_cards_have_all_ones_clue_masks(num_players: int) -> None:
    """Live dealt cards must start with all-ones color and rank possible masks."""
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)

    ps = initialize_public_state(case.state, registry, config)

    for tc in registry.cards:
        cid = tc.card_id
        assert np.all(np.asarray(ps.card_color_possible_mask[cid])), (
            f"Card {cid} should have all-ones color mask at reset"
        )
        assert np.all(np.asarray(ps.card_rank_possible_mask[cid])), (
            f"Card {cid} should have all-ones rank mask at reset"
        )


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_initialize_public_state_unassigned_cards_have_zero_clue_masks(num_players: int) -> None:
    """Unassigned card ids must carry all-zero color and rank masks."""
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)

    ps = initialize_public_state(case.state, registry, config)

    for cid in range(registry.next_card_id, config.deck_size):
        assert not np.any(np.asarray(ps.card_color_possible_mask[cid]))
        assert not np.any(np.asarray(ps.card_rank_possible_mask[cid]))


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_initialize_public_state_clue_metadata_all_zero_at_reset(num_players: int) -> None:
    """All clue-history and touch-metadata fields must be zero or sentinel at reset."""
    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)

    ps = initialize_public_state(case.state, registry, config)

    assert not np.any(np.asarray(ps.card_has_positive_clue))
    assert not np.any(np.asarray(ps.touched_this_turn_mask))
    assert not np.any(np.asarray(ps.newly_touched_this_turn_mask))
    assert np.all(np.asarray(ps.touch_count) == 0)
    assert np.all(np.asarray(ps.first_touch_bundle_id) == NULL_BUNDLE_ID)
    assert np.all(np.asarray(ps.last_touch_bundle_id) == NULL_BUNDLE_ID)
    assert not np.any(np.asarray(ps.revealed_identity_mask))
    assert not np.any(np.asarray(ps.action_trace_valid))


# ---------------------------------------------------------------------------
# Reset initialization – negative tests
# ---------------------------------------------------------------------------


def test_initialize_public_state_rejects_non_reset_state() -> None:
    """Initialization must raise ValueError for states that are not at turn 0."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = _make_registry(case)

    # Advance one step to produce a non-reset state.
    hint_action = choose_first_legal_hint_action(case)
    next_case, _ = case.step(hint_action)

    with pytest.raises(ValueError, match="turn"):
        initialize_public_state(next_case.state, registry, config)


# ---------------------------------------------------------------------------
# Clue transition tests
# ---------------------------------------------------------------------------


def test_apply_public_transition_clue_intersects_touched_card_color_masks() -> None:
    """A color clue must intersect positively touched cards' color masks with the hinted color."""
    case, ps, registry, config, hint_action = _make_deterministic_color_clue_case()
    next_case, transition = case.step(hint_action)
    assert transition.hint is not None
    assert transition.hint.attribute == "color"

    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    attr_index = transition.hint.attribute_index
    target = transition.hint.target_player
    touched_slots = set(transition.hint.touched_slots)

    for slot in range(config.hand_size):
        card_id = int(ps.slot_card_ids[target, slot])
        if card_id == NULL_CARD_ID:
            continue
        updated_mask = np.asarray(updated_ps.card_color_possible_mask[card_id])
        original_mask = np.asarray(ps.card_color_possible_mask[card_id])

        if slot in touched_slots:
            # Hinted color must still be possible; other colors may be narrowed.
            assert bool(updated_mask[attr_index])
            # Updated mask must be the intersection with the hinted singleton.
            expected = original_mask & _single_color_mask(attr_index, config.num_colors)
            assert np.array_equal(updated_mask, expected)
        else:
            # Untouched: hinted color must be ruled out.
            assert not bool(updated_mask[attr_index])


def test_apply_public_transition_clue_intersects_touched_card_rank_masks() -> None:
    """A rank clue must intersect positively touched cards' rank masks with the hinted rank."""
    case, ps, registry, config, rank_hint_action = _make_deterministic_rank_clue_case()
    next_case, transition = case.step(rank_hint_action)
    assert transition.hint is not None
    assert transition.hint.attribute == "rank"

    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    attr_index = transition.hint.attribute_index
    target = transition.hint.target_player
    touched_slots = set(transition.hint.touched_slots)

    for slot in range(config.hand_size):
        card_id = int(ps.slot_card_ids[target, slot])
        if card_id == NULL_CARD_ID:
            continue
        updated_mask = np.asarray(updated_ps.card_rank_possible_mask[card_id])
        original_mask = np.asarray(ps.card_rank_possible_mask[card_id])

        if slot in touched_slots:
            assert bool(updated_mask[attr_index])
            expected = original_mask & _single_rank_mask(attr_index, config.num_ranks)
            assert np.array_equal(updated_mask, expected)
        else:
            assert not bool(updated_mask[attr_index])


def test_apply_public_transition_clue_updates_touch_metadata() -> None:
    """Clue transition must update card_has_positive_clue, touch_count, and bundle ids."""
    case = make_step_case(num_players=3)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    hint_action = choose_first_legal_hint_action(case)
    next_case, transition = case.step(hint_action)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    target = transition.hint.target_player
    touched_slots = set(transition.hint.touched_slots)

    for slot in range(config.hand_size):
        card_id = int(ps.slot_card_ids[target, slot])
        if card_id == NULL_CARD_ID:
            continue

        if slot in touched_slots:
            assert bool(updated_ps.card_has_positive_clue[card_id])
            assert int(updated_ps.touch_count[card_id]) == 1
            assert bool(updated_ps.touched_this_turn_mask[card_id])
            # First-ever touch: newly_touched_this_turn_mask and first_touch_bundle_id must be set.
            assert bool(updated_ps.newly_touched_this_turn_mask[card_id])
            assert int(updated_ps.first_touch_bundle_id[card_id]) == 0
            assert int(updated_ps.last_touch_bundle_id[card_id]) == 0
        else:
            assert not bool(updated_ps.card_has_positive_clue[card_id])
            assert not bool(updated_ps.touched_this_turn_mask[card_id])
            assert not bool(updated_ps.newly_touched_this_turn_mask[card_id])


def test_apply_public_transition_clue_increments_bundle_id() -> None:
    """Each clue must increment next_bundle_id by exactly one."""
    case = make_step_case(num_players=3)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    assert int(ps.next_bundle_id) == 0

    hint_action = choose_first_legal_hint_action(case)
    next_case, transition = case.step(hint_action)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert int(updated_ps.next_bundle_id) == 1


def test_apply_public_transition_clue_records_action_trace_row() -> None:
    """Clue transition must record a valid action-trace row at the current turn index."""
    case = make_step_case(num_players=3)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    hint_action = choose_first_legal_hint_action(case)
    next_case, transition = case.step(hint_action)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert bool(updated_ps.action_trace_valid[0])
    assert int(updated_ps.action_trace_actor[0]) == transition.actor
    assert int(updated_ps.action_trace_target[0]) == transition.hint.target_player
    assert int(updated_ps.action_trace_action_kind[0]) == int(PublicActionKind.CLUE)
    assert int(updated_ps.action_trace_focus_card_id[0]) != NULL_CARD_ID
    # All subsequent rows must remain invalid.
    assert not np.any(np.asarray(updated_ps.action_trace_valid[1:]))


def test_apply_public_transition_clue_advances_turn_and_player() -> None:
    """Clue transition must advance turn_index by one and update current_player."""
    case = make_step_case(num_players=3)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    hint_action = choose_first_legal_hint_action(case)
    next_case, transition = case.step(hint_action)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert int(updated_ps.turn_index) == 1
    assert int(updated_ps.current_player) == transition.next_player


def test_apply_public_transition_clue_preserves_early_game_flag() -> None:
    """Hint actions must not flip early_game_active."""
    case = make_step_case(num_players=3)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    hint_action = choose_first_legal_hint_action(case)
    next_case, transition = case.step(hint_action)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert bool(updated_ps.early_game_active) is True


def test_apply_public_transition_second_clue_touch_count_increments_for_repeat_touch() -> None:
    """A second clue touching the same card must increment touch_count to 2.

    Uses a deterministic 3P fixture where player 2 has color-0 rank-0 at
    slot 0 and color-0 rank-1 at slot 1. Player 0 gives a color-0 clue to
    player 2 (touches slots 0 and 1), then player 1 gives a rank-0 clue to
    player 2 (touches slot 0 only, which was already touched). This guarantees
    a repeat-touch overlap without any skip path.
    """
    # Deterministic hands: player 2's slot 0 is (color=0, rank=0), slot 1 is (color=0, rank=1).
    # Both are touched by a color-0 clue from player 0, and slot 0 is re-touched
    # by a rank-0 clue from player 1.
    hand_cards = (
        ((2, 2), (3, 2), (4, 2), (1, 2), (3, 3)),   # player 0
        ((1, 3), (2, 3), (3, 4), (4, 4), (2, 4)),   # player 1
        ((0, 0), (0, 1), (1, 1), (2, 1), (3, 1)),   # player 2
    )
    case = make_step_case(num_players=3, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    # Player 0 (actor) gives a color-0 clue to player 2 (relative target 2).
    # This touches player 2 slots 0 and 1 (both are color-0).
    color0_hint_action = case.codec.encode_color_hint(relative_target=2, color_index=0)
    next_case1, transition1 = case.step(color0_hint_action)
    updated_registry1 = registry.apply_transition(transition1)
    ps1 = apply_public_transition(ps, transition1, registry, next_case1.state, config)

    assert transition1.hint is not None
    assert transition1.hint.target_player == 2
    assert 0 in transition1.hint.touched_slots  # slot 0 (color 0, rank 0) must be touched

    first_touched_ids = {
        int(ps.slot_card_ids[2, s]) for s in transition1.hint.touched_slots
        if int(ps.slot_card_ids[2, s]) != NULL_CARD_ID
    }
    slot0_card_id = int(ps.slot_card_ids[2, 0])
    assert slot0_card_id in first_touched_ids

    # Player 1 (now actor) gives a rank-0 clue to player 2 (relative target 1).
    # This re-touches slot 0 (which is rank-0) and verifies repeat-touch behavior.
    rank0_hint_action = next_case1.codec.encode_rank_hint(relative_target=1, rank_index=0)
    next_case2, transition2 = next_case1.step(rank0_hint_action)
    ps2 = apply_public_transition(ps1, transition2, updated_registry1, next_case2.state, config)

    assert transition2.hint is not None
    assert transition2.hint.target_player == 2
    assert 0 in transition2.hint.touched_slots  # slot 0 is rank-0, must be touched again

    # Slot 0 of player 2 was touched by both clues: touch_count must be 2.
    assert int(ps2.touch_count[slot0_card_id]) == 2
    # newly_touched_this_turn_mask must be False for slot 0 (already touched before turn 2).
    assert not bool(ps2.newly_touched_this_turn_mask[slot0_card_id])
    # first_touch_bundle_id must remain from clue 1, not overwritten by clue 2.
    assert int(ps2.first_touch_bundle_id[slot0_card_id]) == int(ps1.first_touch_bundle_id[slot0_card_id])


# ---------------------------------------------------------------------------
# Discard transition tests
# ---------------------------------------------------------------------------


def test_apply_public_transition_discard_moves_card_to_discard_zone() -> None:
    """Discard must move the removed card to DISCARD zone with null owner and slot."""
    case, ps, registry, config = _make_discard_ready_state(num_players=2)

    discard_action = first_legal_discard_action(case)
    assert discard_action is not None

    next_case, transition = case.step(discard_action)
    slot = transition.action.slot
    discarded_card_id = int(np.asarray(ps.slot_card_ids)[transition.actor, slot])

    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert int(updated_ps.card_zone[discarded_card_id]) == int(CardZone.DISCARD)
    assert int(updated_ps.card_owner[discarded_card_id]) == NULL_OWNER
    assert int(updated_ps.card_slot[discarded_card_id]) == NULL_SLOT
    assert int(updated_ps.card_destination_index[discarded_card_id]) != NULL_DESTINATION_INDEX


def test_apply_public_transition_discard_sets_revealed_identity_mask() -> None:
    """Discarded card must have a singleton revealed_identity_mask with the correct identity."""
    case, ps, registry, config = _make_discard_ready_state(num_players=2)

    discard_action = first_legal_discard_action(case)
    assert discard_action is not None
    next_case, transition = case.step(discard_action)

    slot = transition.action.slot
    discarded_card_id = int(np.asarray(ps.slot_card_ids)[transition.actor, slot])
    revealed = transition.card_move.revealed_card

    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    revealed_mask = np.asarray(updated_ps.revealed_identity_mask[discarded_card_id])
    assert np.sum(revealed_mask) == 1, "Revealed identity mask must be singleton."
    identity_index = revealed.color * config.num_ranks + revealed.rank
    assert bool(revealed_mask[identity_index])


def test_apply_public_transition_discard_increments_discard_counts() -> None:
    """Discard must increment discard_counts for the revealed card identity."""
    case, ps, registry, config = _make_discard_ready_state(num_players=2)

    discard_action = first_legal_discard_action(case)
    assert discard_action is not None
    next_case, transition = case.step(discard_action)
    revealed = transition.card_move.revealed_card
    identity_index = revealed.color * config.num_ranks + revealed.rank

    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert int(updated_ps.discard_counts[identity_index]) == 1


def test_apply_public_transition_discard_of_actual_chop_flips_early_game_flag() -> None:
    """Discarding the actual pre-discard chop must end the early game."""

    hand_cards = (
        ((2, 2), (3, 2), (4, 2), (1, 2), (3, 3)),
        ((0, 1), (1, 1), (2, 1), (3, 1), (4, 1)),
        ((0, 0), (1, 3), (2, 3), (3, 3), (4, 3)),
    )
    case = make_step_case(num_players=3, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    hint_action = case.codec.encode_color_hint(relative_target=2, color_index=0)
    case1, transition1 = case.step(hint_action)
    registry1 = registry.apply_transition(transition1)
    ps1 = apply_public_transition(ps, transition1, registry, case1.state, config)

    discard_action = first_legal_discard_action(case1)
    assert discard_action is not None
    assert case1.codec.decode(discard_action).slot == 0
    next_case, transition2 = case1.step(discard_action)
    updated_ps = apply_public_transition(ps1, transition2, registry1, next_case.state, config)

    assert bool(ps1.early_game_active) is True
    assert bool(updated_ps.early_game_active) is False


def test_apply_public_transition_discard_clears_touched_this_turn_masks() -> None:
    """Play/discard transition must clear touched_this_turn and newly_touched_this_turn."""
    case = make_step_case(num_players=3)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    # Apply a clue first to set touched masks.
    hint_action = choose_first_legal_hint_action(case)
    next_case1, transition1 = case.step(hint_action)
    updated_registry1 = registry.apply_transition(transition1)
    ps1 = apply_public_transition(ps, transition1, registry, next_case1.state, config)

    # Verify at least some touched masks are set after the clue.
    assert np.any(np.asarray(ps1.touched_this_turn_mask))

    # Now apply a discard.
    discard_action = first_legal_discard_action(next_case1)
    assert discard_action is not None
    next_case2, transition2 = next_case1.step(discard_action)
    ps2 = apply_public_transition(ps1, transition2, updated_registry1, next_case2.state, config)

    assert not np.any(np.asarray(ps2.touched_this_turn_mask))
    assert not np.any(np.asarray(ps2.newly_touched_this_turn_mask))


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_apply_public_transition_discard_slot_card_ids_match_updated_registry(
    num_players: int,
) -> None:
    """After a discard, slot_card_ids must exactly match the updated CardRegistry."""
    case, ps, registry, config = _make_discard_ready_state(num_players=num_players)

    discard_action = first_legal_discard_action(case)
    assert discard_action is not None

    next_case, transition = case.step(discard_action)
    updated_registry = registry.apply_transition(transition)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    actor = transition.actor
    for slot in range(config.hand_size):
        reg_cid = updated_registry.hand_card_ids[actor][slot]
        expected = reg_cid if reg_cid is not None else NULL_CARD_ID
        assert int(updated_ps.slot_card_ids[actor, slot]) == expected, (
            f"Post-discard actor slot {slot}: expected {expected}, "
            f"got {int(updated_ps.slot_card_ids[actor, slot])}"
        )


def test_apply_public_transition_discard_preserves_clue_masks_for_surviving_cards() -> None:
    """Clue masks must remain attached to card ids, not slots, after compaction."""
    case = make_step_case(num_players=3)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    # Clue a non-acting player's hand.
    hint_action = choose_first_legal_hint_action(case)
    next_case1, transition1 = case.step(hint_action)
    updated_registry1 = registry.apply_transition(transition1)
    ps1 = apply_public_transition(ps, transition1, registry, next_case1.state, config)

    # Record pre-discard clue masks for touched cards.
    target = transition1.hint.target_player
    touched_ids = {
        int(ps.slot_card_ids[target, s])
        for s in transition1.hint.touched_slots
        if int(ps.slot_card_ids[target, s]) != NULL_CARD_ID
    }
    pre_masks = {
        cid: (
            np.copy(np.asarray(ps1.card_color_possible_mask[cid])),
            np.copy(np.asarray(ps1.card_rank_possible_mask[cid])),
        )
        for cid in touched_ids
    }

    # Actor (player 0) discards – does not change the target's hand structure.
    discard_action = first_legal_discard_action(next_case1)
    assert discard_action is not None
    next_case2, transition2 = next_case1.step(discard_action)
    ps2 = apply_public_transition(ps1, transition2, updated_registry1, next_case2.state, config)

    for cid, (color_mask, rank_mask) in pre_masks.items():
        if int(ps2.card_zone[cid]) != int(CardZone.HAND):
            continue  # Card left the hand for some reason; skip identity check.
        assert np.array_equal(np.asarray(ps2.card_color_possible_mask[cid]), color_mask), (
            f"Card {cid} color mask changed after unrelated compaction"
        )
        assert np.array_equal(np.asarray(ps2.card_rank_possible_mask[cid]), rank_mask), (
            f"Card {cid} rank mask changed after unrelated compaction"
        )


def test_apply_public_transition_discard_draw_initializes_new_card_with_all_ones_masks() -> None:
    """A drawn card must have all-ones clue masks and no positive-clue metadata."""
    case, ps, registry, config = _make_discard_ready_state(num_players=2)

    discard_action = first_legal_discard_action(case)
    assert discard_action is not None
    next_case, transition = case.step(discard_action)
    assert transition.draw is not None

    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    # Pre-transition registry's next_card_id is the id assigned to the drawn card.
    new_card_id = registry.next_card_id
    assert int(updated_ps.card_zone[new_card_id]) == int(CardZone.HAND)
    assert np.all(np.asarray(updated_ps.card_color_possible_mask[new_card_id]))
    assert np.all(np.asarray(updated_ps.card_rank_possible_mask[new_card_id]))
    assert not bool(updated_ps.card_has_positive_clue[new_card_id])
    assert int(updated_ps.touch_count[new_card_id]) == 0
    assert int(updated_ps.first_touch_bundle_id[new_card_id]) == NULL_BUNDLE_ID
    assert int(updated_ps.last_touch_bundle_id[new_card_id]) == NULL_BUNDLE_ID


def test_apply_public_transition_discard_records_action_trace_row() -> None:
    """Discard must record a DISCARD-kind action-trace row at the current turn index."""
    case, ps, registry, config = _make_discard_ready_state(num_players=2)

    discard_action = first_legal_discard_action(case)
    assert discard_action is not None
    turn_before = int(ps.turn_index)
    next_case, transition = case.step(discard_action)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert bool(updated_ps.action_trace_valid[turn_before])
    assert int(updated_ps.action_trace_actor[turn_before]) == transition.actor
    assert int(updated_ps.action_trace_action_kind[turn_before]) == int(PublicActionKind.DISCARD)


# ---------------------------------------------------------------------------
# Successful play tests
# ---------------------------------------------------------------------------


def test_apply_public_transition_successful_play_moves_card_to_fireworks_zone() -> None:
    """A successful play must move the card to FIREWORKS zone and update the height."""
    case, ps, registry, config = _make_successful_play_case()
    actor = current_player(case.state)
    play_action = case.codec.encode_play(0)
    played_card_id = int(ps.slot_card_ids[actor, 0])
    next_case, transition = case.step(play_action)
    assert transition.card_move is not None
    assert transition.card_move.play_successful is True
    play_color = transition.card_move.revealed_card.color
    play_rank = transition.card_move.revealed_card.rank

    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert int(updated_ps.card_zone[played_card_id]) == int(CardZone.FIREWORKS)
    assert int(updated_ps.card_owner[played_card_id]) == NULL_OWNER
    assert int(updated_ps.card_slot[played_card_id]) == NULL_SLOT
    assert int(updated_ps.fireworks[play_color]) == play_rank + 1


def test_apply_public_transition_successful_play_records_play_trace_row() -> None:
    """A successful play must record a PLAY-kind action-trace row."""
    case, ps, registry, config = _make_successful_play_case()
    play_action = case.codec.encode_play(0)
    next_case, transition = case.step(play_action)
    assert transition.card_move is not None
    assert transition.card_move.play_successful is True

    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert bool(updated_ps.action_trace_valid[0])
    assert int(updated_ps.action_trace_action_kind[0]) == int(PublicActionKind.PLAY)
    assert int(updated_ps.action_trace_actor[0]) == transition.actor


# ---------------------------------------------------------------------------
# Failed play tests
# ---------------------------------------------------------------------------


def test_apply_public_transition_failed_play_moves_card_to_discard_zone() -> None:
    """A failed play must move the card to DISCARD zone and update discard counts.

    Uses a deterministic 2P fixture where player 0's slot 0 holds color-0 rank-1
    (which requires color-0 rank-0 on the fireworks stack before it can succeed).
    Playing it at the start, when fireworks[0] == 0, guarantees a failed play
    with no skip path.
    """
    # Player 0 slot 0: (color=0, rank=1) — unplayable since fireworks[0] starts at 0.
    hand_cards = (
        ((0, 1), (1, 1), (2, 1), (3, 1), (4, 1)),
        ((0, 2), (1, 2), (2, 2), (3, 2), (4, 2)),
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    actor = current_player(case.state)
    assert actor == 0  # Player 0 acts first.

    # Play slot 0 (color-0 rank-1); must fail because fireworks[0] == 0.
    fail_play_action = case.codec.encode_play(0)
    played_card_id = int(ps.slot_card_ids[actor, 0])

    next_case, transition = case.step(fail_play_action)
    assert transition.card_move is not None
    assert transition.card_move.play_successful is False, (
        "Expected a failed play for color-0 rank-1 on empty fireworks."
    )

    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert int(updated_ps.card_zone[played_card_id]) == int(CardZone.DISCARD)
    assert int(updated_ps.card_owner[played_card_id]) == NULL_OWNER
    assert int(updated_ps.card_slot[played_card_id]) == NULL_SLOT
    revealed = transition.card_move.revealed_card
    identity_index = revealed.color * config.num_ranks + revealed.rank
    assert int(updated_ps.discard_counts[identity_index]) == 1
    # Life tokens must decrease by one on a failed play.
    assert int(updated_ps.life_tokens) == int(ps.life_tokens) - 1


# ---------------------------------------------------------------------------
# No-draw (empty deck) tests
# ---------------------------------------------------------------------------


def _replay_to_empty_deck(
    num_players: int,
) -> tuple:
    """Replay transitions to an empty-deck state, returning (case, ps, registry, config).

    Steps the game forward using ``step()`` (with full transition extraction) to
    build up synchronized public state and registry objects. Returns the first
    empty-deck state where a legal discard is available.
    """
    from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
        choose_deterministic_progress_action,
    )

    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    max_steps = 200
    for _ in range(max_steps):
        remaining = int(np.asarray(case.state.remaining_deck_size).sum())
        if remaining == 0 and first_legal_discard_action(case) is not None:
            return case, ps, registry, config
        action_id = choose_deterministic_progress_action(case)
        next_case, transition = case.step(action_id)
        ps = apply_public_transition(ps, transition, registry, next_case.state, config)
        registry = registry.apply_transition(transition)
        case = next_case

    raise RuntimeError("Could not reach an empty-deck discard-legal state within the step budget.")


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_apply_public_transition_no_draw_pads_vacated_slot_with_null_card_id(num_players: int) -> None:
    """A no-draw discard must place NULL_CARD_ID in the vacated hand slot.

    Replays transitions from reset to an empty-deck state with synchronized
    public state and registry, then applies the no-draw discard through
    ``apply_public_transition`` and asserts the slot is padded correctly.
    """
    case, ps, registry, config = _replay_to_empty_deck(num_players=num_players)

    discard_action = first_legal_discard_action(case)
    assert discard_action is not None

    next_case, transition = case.step(discard_action)
    assert transition.draw is None, "Expected a no-draw discard from the empty-deck state."
    assert transition.deck_size_before == 0
    assert transition.deck_size_after == 0

    actor = transition.actor
    slot = transition.action.slot
    discarded_card_id = int(np.asarray(ps.slot_card_ids)[actor, slot])

    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    # The vacated slot must be padded with NULL_CARD_ID, not retain the old card id.
    assert int(updated_ps.slot_card_ids[actor, config.hand_size - 1]) == NULL_CARD_ID
    # The discarded card must have moved to the DISCARD zone.
    assert int(updated_ps.card_zone[discarded_card_id]) == int(CardZone.DISCARD)
    # Turn index must advance.
    assert int(updated_ps.turn_index) == int(ps.turn_index) + 1


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_apply_public_transition_no_draw_failed_play_updates_public_state(num_players: int) -> None:
    """A failed empty-deck play must discard the card, lose a life, and pad the hand."""

    case = make_step_case(num_players=num_players)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    for _ in range(512):
        remaining = int(np.asarray(case.state.remaining_deck_size).sum())
        play_action = first_unplayable_play_action(case)
        if remaining == 0 and play_action is not None:
            break
        action_id = (
            choose_deterministic_progress_action(case)
            if remaining > 0
            else choose_empty_deck_setup_action(case)
        )
        next_case, transition = case.step(action_id)
        ps = apply_public_transition(ps, transition, registry, next_case.state, config)
        registry = registry.apply_transition(transition)
        case = next_case
    else:
        raise RuntimeError("Could not reach an empty-deck state with a legal failed-play action.")

    assert play_action is not None
    actor = current_player(case.state)
    slot = case.codec.decode(play_action).slot
    assert slot is not None
    failed_card_id = int(np.asarray(ps.slot_card_ids)[actor, slot])

    next_case, transition = case.step(play_action)
    assert transition.draw is None
    assert transition.card_move is not None
    assert transition.card_move.play_successful is False

    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)
    revealed = transition.card_move.revealed_card
    identity_index = revealed.color * config.num_ranks + revealed.rank

    assert int(updated_ps.card_zone[failed_card_id]) == int(CardZone.DISCARD)
    assert int(updated_ps.discard_counts[identity_index]) == int(ps.discard_counts[identity_index]) + 1
    assert int(updated_ps.life_tokens) == int(ps.life_tokens) - 1
    assert int(updated_ps.slot_card_ids[actor, config.hand_size - 1]) == NULL_CARD_ID


# ---------------------------------------------------------------------------
# M3-critical substrate metadata tests (M2-AUDIT-007)
# ---------------------------------------------------------------------------


def test_apply_public_transition_records_chop_when_first_touched_for_actual_chop_slot() -> None:
    """A first touch on the actual chop must set chop_when_first_touched=True."""
    hand_cards = (
        ((2, 2), (3, 2), (4, 2), (1, 2), (3, 3)),   # player 0
        ((0, 0), (0, 1), (1, 1), (2, 1), (3, 1)),   # player 1: slot 0 is rank-0
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    # Player 0 gives a rank-0 clue to player 1 (relative target 1).
    # Player 1's slot 0 is (0,0) which is rank 0, so it will be touched.
    rank0_hint = case.codec.encode_rank_hint(relative_target=1, rank_index=0)
    next_case, transition = case.step(rank0_hint)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert transition.hint is not None
    assert 0 in transition.hint.touched_slots

    slot0_card_id = int(ps.slot_card_ids[1, 0])
    assert slot0_card_id != NULL_CARD_ID
    assert bool(updated_ps.chop_when_first_touched[slot0_card_id]) is True


def test_apply_public_transition_chop_when_first_touched_remains_sticky_on_retouch() -> None:
    """First-touch chop metadata must not be overwritten by later clues."""

    hand_cards = (
        ((2, 2), (3, 2), (4, 2), (1, 2), (3, 3)),
        ((1, 3), (2, 3), (3, 4), (4, 4), (2, 4)),
        ((0, 0), (0, 1), (1, 1), (2, 1), (3, 1)),
    )
    case = make_step_case(num_players=3, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    first_hint = case.codec.encode_rank_hint(relative_target=2, rank_index=0)
    case1, transition1 = case.step(first_hint)
    registry1 = registry.apply_transition(transition1)
    ps1 = apply_public_transition(ps, transition1, registry, case1.state, config)

    slot0_card_id = int(ps.slot_card_ids[2, 0])
    assert bool(ps1.chop_when_first_touched[slot0_card_id]) is True

    second_hint = case1.codec.encode_color_hint(relative_target=1, color_index=0)
    case2, transition2 = case1.step(second_hint)
    ps2 = apply_public_transition(ps1, transition2, registry1, case2.state, config)

    assert bool(ps2.chop_when_first_touched[slot0_card_id]) is True


def test_apply_public_transition_records_chop_when_first_touched_false_for_non_chop_slot() -> None:
    """A first touch off the actual chop must keep chop_when_first_touched=False."""
    hand_cards = (
        ((2, 2), (3, 2), (4, 2), (1, 2), (3, 3)),   # player 0
        ((1, 3), (0, 1), (0, 0), (2, 1), (3, 1)),   # player 1: slot 2 is (0,0) = rank-0, not chop
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    # Player 0 gives a rank-0 clue to player 1.
    # Player 1's slot 2 has rank-0. Slot 0 is unclued, so slot 2 is not chop.
    rank0_hint = case.codec.encode_rank_hint(relative_target=1, rank_index=0)
    next_case, transition = case.step(rank0_hint)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert transition.hint is not None
    assert 2 in transition.hint.touched_slots

    slot2_card_id = int(ps.slot_card_ids[1, 2])
    assert slot2_card_id != NULL_CARD_ID
    assert bool(updated_ps.chop_when_first_touched[slot2_card_id]) is False


def test_apply_public_transition_records_chop_when_first_touched_for_actual_nonzero_chop() -> None:
    """A non-zero actual chop slot must be recorded correctly on first touch."""

    hand_cards = (
        ((2, 2), (3, 2), (4, 2), (1, 2), (3, 3)),
        ((1, 3), (1, 1), (0, 0), (2, 1), (3, 1)),
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    clue_mask = np.asarray(ps.card_has_positive_clue).copy()
    clue_mask[int(ps.slot_card_ids[1, 0])] = True
    clue_mask[int(ps.slot_card_ids[1, 1])] = True
    ps_with_nonzero_chop = replace(ps, card_has_positive_clue=clue_mask)

    rank0_hint = case.codec.encode_rank_hint(relative_target=1, rank_index=0)
    case1, transition = case.step(rank0_hint)
    updated_ps = apply_public_transition(
        ps_with_nonzero_chop,
        transition,
        registry,
        case1.state,
        config,
    )

    slot2_card_id = int(ps_with_nonzero_chop.slot_card_ids[1, 2])
    assert slot2_card_id != NULL_CARD_ID
    assert bool(updated_ps.chop_when_first_touched[slot2_card_id]) is True


def test_apply_public_transition_discard_of_non_chop_preserves_early_game_flag() -> None:
    """Discarding a non-chop card must not end the early game."""

    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    hint_action = choose_first_legal_hint_action(case)
    case1, transition1 = case.step(hint_action)
    registry1 = registry.apply_transition(transition1)
    ps1 = apply_public_transition(ps, transition1, registry, case1.state, config)

    clue_slot0 = case1.codec.encode_rank_hint(relative_target=1, rank_index=0)
    case2, transition2 = case1.step(clue_slot0)
    registry2 = registry1.apply_transition(transition2)
    ps2 = apply_public_transition(ps1, transition2, registry1, case2.state, config)

    discard_action = case2.codec.encode_discard(1)
    next_case, transition3 = case2.step(discard_action)
    updated_ps = apply_public_transition(ps2, transition3, registry2, next_case.state, config)

    assert bool(ps2.early_game_active) is True
    assert bool(updated_ps.early_game_active) is True


def test_apply_public_transition_fill_touched_card_ids_ordered_by_slot_and_padded() -> None:
    """Touched-card trace row must write card ids in slot order and pad with NULL_CARD_ID."""
    # Player 1 has rank-0 at slots 0 and 2.  A rank-0 clue touches both.
    hand_cards = (
        ((2, 2), (3, 2), (4, 2), (1, 2), (3, 3)),   # player 0
        ((0, 0), (0, 1), (1, 0), (2, 1), (3, 1)),   # player 1: slots 0,2 are rank-0
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    rank0_hint = case.codec.encode_rank_hint(relative_target=1, rank_index=0)
    next_case, transition = case.step(rank0_hint)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    assert transition.hint is not None
    touched_slots_sorted = sorted(transition.hint.touched_slots)

    trace_row = np.asarray(updated_ps.action_trace_touched_card_ids[0])
    # First entries must match card ids at touched slots in slot order.
    num_touched = len(touched_slots_sorted)
    for write_pos, slot in enumerate(touched_slots_sorted):
        expected_card_id = int(ps.slot_card_ids[1, slot])
        assert int(trace_row[write_pos]) == expected_card_id

    # Remaining entries must be NULL_CARD_ID padding.
    for write_pos in range(num_touched, config.max_touched_cards):
        assert int(trace_row[write_pos]) == NULL_CARD_ID


def test_apply_public_transition_surviving_actor_cards_keep_masks_after_discard() -> None:
    """Actor surviving cards must retain their clue masks unchanged after compaction."""
    # Give player 0's card at slot 1 a color clue first, then have player 0 discard slot 0.
    # After compaction, slot 0 becomes the old slot 1 card; its color mask must be preserved.
    hand_cards = (
        ((3, 3), (0, 2), (1, 2), (2, 2), (4, 2)),   # player 0: slot 1 is (0,2) = color-0
        ((1, 3), (2, 3), (3, 4), (4, 4), (2, 4)),   # player 1
    )
    case = make_step_case(num_players=2, hand_cards=hand_cards)
    config = _make_config(case)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    # Player 0 gives a color-0 clue to player 1 (relative target 1).
    # After this we need to update registry/ps.
    # For simplicity: use a hint first to make a discard legal, then discard.
    hint_action = choose_first_legal_hint_action(case)
    next_case1, transition1 = case.step(hint_action)
    updated_registry1 = registry.apply_transition(transition1)
    ps1 = apply_public_transition(ps, transition1, registry, next_case1.state, config)

    # Now give player 0's slot-1 card (color=0) a color clue — but player 1 is acting.
    # Player 1 gives a color-0 clue to player 0 (relative target 1 from player 1's perspective).
    color0_hint_to_p0 = next_case1.codec.encode_color_hint(relative_target=1, color_index=0)
    next_case2, transition2 = next_case1.step(color0_hint_to_p0)
    updated_registry2 = updated_registry1.apply_transition(transition2)
    ps2 = apply_public_transition(ps1, transition2, updated_registry1, next_case2.state, config)

    slot1_card_id = int(ps.slot_card_ids[0, 1])  # Original slot 1 card of player 0.
    assert slot1_card_id != NULL_CARD_ID
    # Verify the color mask was narrowed by the clue.
    color_mask_after_clue = np.asarray(ps2.card_color_possible_mask[slot1_card_id])
    assert int(color_mask_after_clue.sum()) == 1  # Singleton color-0.
    assert bool(color_mask_after_clue[0]) is True

    # Player 0 now discards slot 0, causing compaction.
    discard_slot0_action = next_case2.codec.encode_discard(0)
    next_case3, transition3 = next_case2.step(discard_slot0_action)
    ps3 = apply_public_transition(ps2, transition3, updated_registry2, next_case3.state, config)

    # After compaction, slot1_card_id must retain its color-0 singleton mask.
    color_mask_after_discard = np.asarray(ps3.card_color_possible_mask[slot1_card_id])
    assert int(color_mask_after_discard.sum()) == 1
    assert bool(color_mask_after_discard[0]) is True
    assert bool(ps3.card_has_positive_clue[slot1_card_id]) is True
    assert int(ps3.touch_count[slot1_card_id]) == 1


def test_apply_public_transition_play_discard_trace_row_has_correct_bundle_and_kind() -> None:
    """Play/discard rows must keep the pre-transition bundle id and correct kind."""

    case, ps, registry, config = _make_discard_ready_state(num_players=2)
    discard_action = first_legal_discard_action(case)
    assert discard_action is not None

    expected_bundle_id = int(ps.next_bundle_id)
    next_case, transition = case.step(discard_action)
    updated_ps = apply_public_transition(ps, transition, registry, next_case.state, config)

    row = int(ps.turn_index)
    assert int(updated_ps.action_trace_action_kind[row]) == int(PublicActionKind.DISCARD)
    assert int(updated_ps.action_trace_bundle_id[row]) == expected_bundle_id


def test_apply_public_transition_max_turns_saturation_silently_ignores_extra_turns() -> None:
    """Trace writes must stop at max_turns while turn_index itself keeps advancing."""

    case = make_step_case(num_players=2)
    base_config = _make_config(case)
    config = replace(base_config, max_turns=3)
    registry = _make_registry(case)
    ps = initialize_public_state(case.state, registry, config)

    for step_index in range(4):
        action_id = choose_first_legal_hint_action(case)
        next_case, transition = case.step(action_id)
        ps = apply_public_transition(ps, transition, registry, next_case.state, config)
        registry = registry.apply_transition(transition)
        case = next_case
        assert int(ps.turn_index) == step_index + 1

    assert np.all(np.asarray(ps.action_trace_valid[:3]))
    assert np.array_equal(
        np.asarray(ps.action_trace_actor[:3]),
        np.array([0, 1, 0], dtype=np.int32),
    )
    assert np.count_nonzero(np.asarray(ps.action_trace_valid)) == 3
