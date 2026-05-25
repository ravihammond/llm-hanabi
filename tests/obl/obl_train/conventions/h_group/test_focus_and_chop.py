"""Pure Milestone 3 focus and chop rule tests.

This suite locks the doc-faithful rule helpers introduced for Milestone 3. It
covers the single-card-focus algorithm, public chop resolution, and the
early-game-facing distinction between actual chop and non-chop discards.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.public_state import initialize_public_state
from src.obl.obl_train.conventions.h_group.rules.chop import (
    is_discard_of_actual_chop,
    resolve_public_chop,
)
from src.obl.obl_train.conventions.h_group.rules.focus import resolve_clue_focus
from src.obl.obl_train.conventions.h_group.transition import PublicHintEvent
from src.obl.obl_train.conventions.h_group.types import (
    HGroupConfig,
    HGroupPublicState,
    NULL_CARD_ID,
    NULL_SLOT,
)
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import make_step_case


def _make_public_state(num_players: int, hand_cards) -> tuple[HGroupPublicState, HGroupConfig]:
    """Return an initialized public state for a deterministic opening layout."""

    case = make_step_case(num_players=num_players, hand_cards=hand_cards)
    config = HGroupConfig.from_layout(
        case.layout,
        deck_size=50,
        max_info_tokens=int(case.env.max_info_tokens),
    )
    registry = CardRegistry.from_initial_state(case.state)
    return initialize_public_state(case.state, registry, config), config


def _with_clued_slots(public_state, player_index: int, slots: tuple[int, ...]):
    """Return a copy of ``public_state`` with the given slots marked positively clued."""

    clue_mask = np.asarray(public_state.card_has_positive_clue).copy()
    for slot in slots:
        card_id = int(public_state.slot_card_ids[player_index, slot])
        if card_id != NULL_CARD_ID:
            clue_mask[card_id] = True
    return replace(public_state, card_has_positive_clue=clue_mask)


def test_resolve_public_chop_matches_docs_without_clues() -> None:
    """The rightmost unclued card is slot 0 when no cards are clued."""

    hand_cards = (
        ((4, 4), (1, 0), (1, 1), (1, 2), (2, 0)),
        ((0, 1), (0, 2), (1, 1), (2, 1), (3, 1)),
    )
    public_state, _ = _make_public_state(num_players=2, hand_cards=hand_cards)

    chop = resolve_public_chop(public_state, player_index=0)

    assert chop.chop_slot == 0
    assert chop.chop_card_id == int(public_state.slot_card_ids[0, 0])


def test_resolve_public_chop_matches_docs_with_lower_slots_clued() -> None:
    """Clued lower slots move the actual chop to the next unclued slot."""

    hand_cards = (
        ((1, 1), (0, 2), (2, 1), (3, 2), (4, 0)),
        ((0, 1), (0, 2), (1, 1), (2, 1), (3, 1)),
    )
    public_state, _ = _make_public_state(num_players=2, hand_cards=hand_cards)
    public_state = _with_clued_slots(public_state, player_index=0, slots=(0, 1, 2))

    chop = resolve_public_chop(public_state, player_index=0)

    assert chop.chop_slot == 3
    assert chop.chop_card_id == int(public_state.slot_card_ids[0, 3])


def test_resolve_public_chop_matches_docs_with_interleaved_clues() -> None:
    """Interleaved clue status must still resolve the next unclued slot as chop."""

    hand_cards = (
        ((4, 4), (0, 2), (1, 1), (3, 2), (4, 0)),
        ((0, 1), (0, 2), (1, 1), (2, 1), (3, 1)),
    )
    public_state, _ = _make_public_state(num_players=2, hand_cards=hand_cards)
    public_state = _with_clued_slots(public_state, player_index=0, slots=(0, 1, 3))

    chop = resolve_public_chop(public_state, player_index=0)

    assert chop.chop_slot == 2
    assert chop.chop_card_id == int(public_state.slot_card_ids[0, 2])


def test_resolve_public_chop_returns_no_chop_when_all_cards_are_clued() -> None:
    """A fully clued hand has no actual chop."""

    public_state, _ = _make_public_state(
        num_players=5,
        hand_cards=(
            ((0, 0), (1, 0), (2, 0), (3, 0)),
            ((0, 1), (1, 1), (2, 1), (3, 1)),
            ((0, 2), (1, 2), (2, 2), (3, 2)),
            ((0, 3), (1, 3), (2, 3), (3, 3)),
            ((0, 4), (1, 4), (2, 4), (3, 4)),
        ),
    )
    public_state = _with_clued_slots(public_state, player_index=0, slots=(0, 1, 2, 3))

    chop = resolve_public_chop(public_state, player_index=0)

    assert chop.chop_slot == NULL_SLOT
    assert chop.chop_card_id == NULL_CARD_ID


def test_is_discard_of_actual_chop_distinguishes_chop_from_non_chop() -> None:
    """Discard helpers must distinguish actual chop from a non-chop slot."""

    public_state, _ = _make_public_state(
        num_players=2,
        hand_cards=(
            ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
            ((0, 1), (1, 1), (2, 1), (3, 1), (4, 1)),
        ),
    )
    public_state = _with_clued_slots(public_state, player_index=0, slots=(0,))

    assert is_discard_of_actual_chop(public_state, player_index=0, slot=1) is True
    assert is_discard_of_actual_chop(public_state, player_index=0, slot=2) is False


def test_resolve_clue_focus_prefers_leftmost_retouched_when_no_cards_are_new() -> None:
    """A clue with no new cards focuses the leftmost re-touched card."""

    public_state, _ = _make_public_state(
        num_players=3,
        hand_cards=(
            ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
            ((0, 1), (1, 1), (2, 1), (3, 1), (4, 1)),
            ((0, 2), (1, 2), (2, 2), (3, 2), (4, 2)),
        ),
    )
    public_state = _with_clued_slots(public_state, player_index=1, slots=(0, 2, 3))
    hint = PublicHintEvent(
        target_player=1,
        relative_target=1,
        attribute="color",
        attribute_index=0,
        touched_slots=(0, 2, 3),
    )

    focus = resolve_clue_focus(public_state, hint)

    assert focus.focus_slot == 3
    assert focus.focus_card_id == int(public_state.slot_card_ids[1, 3])


def test_resolve_clue_focus_prefers_the_only_new_card() -> None:
    """A clue with exactly one new card focuses that card."""

    public_state, _ = _make_public_state(
        num_players=3,
        hand_cards=(
            ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
            ((0, 1), (1, 1), (2, 1), (3, 1), (4, 1)),
            ((0, 2), (1, 2), (2, 2), (3, 2), (4, 2)),
        ),
    )
    public_state = _with_clued_slots(public_state, player_index=1, slots=(0, 3))
    hint = PublicHintEvent(
        target_player=1,
        relative_target=1,
        attribute="rank",
        attribute_index=1,
        touched_slots=(0, 2, 3),
    )

    focus = resolve_clue_focus(public_state, hint)

    assert focus.focus_slot == 2
    assert focus.focus_card_id == int(public_state.slot_card_ids[1, 2])


def test_resolve_clue_focus_gives_chop_precedence_when_multiple_new_cards_include_chop() -> None:
    """Chop-focus takes precedence when multiple newly touched cards include chop."""

    public_state, _ = _make_public_state(
        num_players=3,
        hand_cards=(
            ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
            ((0, 1), (1, 1), (2, 1), (3, 1), (4, 1)),
            ((0, 2), (1, 2), (2, 2), (3, 2), (4, 2)),
        ),
    )
    hint = PublicHintEvent(
        target_player=1,
        relative_target=1,
        attribute="color",
        attribute_index=2,
        touched_slots=(0, 3, 4),
    )

    focus = resolve_clue_focus(public_state, hint)

    assert focus.chop_slot_before_clue == 0
    assert focus.focus_slot == 0
    assert focus.focus_card_id == int(public_state.slot_card_ids[1, 0])


def test_resolve_clue_focus_prefers_leftmost_new_when_multiple_new_cards_do_not_touch_chop() -> None:
    """Multiple newly touched non-chop cards focus the leftmost new card."""

    public_state, _ = _make_public_state(
        num_players=3,
        hand_cards=(
            ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
            ((0, 1), (1, 1), (2, 1), (3, 1), (4, 1)),
            ((0, 2), (1, 2), (2, 2), (3, 2), (4, 2)),
        ),
    )
    hint = PublicHintEvent(
        target_player=1,
        relative_target=1,
        attribute="color",
        attribute_index=1,
        touched_slots=(1, 3, 4),
    )

    focus = resolve_clue_focus(public_state, hint)

    assert focus.chop_slot_before_clue == 0
    assert focus.focus_slot == 4
    assert focus.focus_card_id == int(public_state.slot_card_ids[1, 4])
