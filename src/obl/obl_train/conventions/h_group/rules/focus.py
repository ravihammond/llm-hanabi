"""Pure clue-focus resolution helpers for Milestone 3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..transition import PublicHintEvent
from ..types import HGroupPublicState, NULL_CARD_ID, NULL_SLOT
from .chop import resolve_public_chop


@dataclass(frozen=True)
class FocusResolution:
    """Resolved focus metadata for one public clue.

    Attributes:
        target_player: Absolute seat index receiving the clue.
        focus_slot: Focused slot index.
        focus_card_id: Stable ``card_id`` for the focused card.
        newly_touched_slots: Sorted tuple of newly touched slots before the clue.
        retouched_slots: Sorted tuple of positively re-touched slots.
        chop_slot_before_clue: The target hand's actual chop slot before the clue,
            or ``NULL_SLOT`` when the hand has no chop.
        chop_card_id_before_clue: Stable ``card_id`` for that pre-clue chop.
    """

    target_player: int
    focus_slot: int
    focus_card_id: int
    newly_touched_slots: tuple[int, ...]
    retouched_slots: tuple[int, ...]
    chop_slot_before_clue: int
    chop_card_id_before_clue: int


def resolve_clue_focus(
    public_state: HGroupPublicState,
    hint_event: PublicHintEvent,
) -> FocusResolution:
    """Resolve the focused card using the 4-step single-card-focus algorithm."""

    slot_card_ids = np.asarray(public_state.slot_card_ids[hint_event.target_player])
    positive_clue = np.asarray(public_state.card_has_positive_clue)
    touched_slots = tuple(sorted(hint_event.touched_slots))

    newly_touched_slots = []
    retouched_slots = []
    for slot in touched_slots:
        card_id = int(slot_card_ids[slot])
        if card_id == NULL_CARD_ID:
            continue
        if bool(positive_clue[card_id]):
            retouched_slots.append(slot)
        else:
            newly_touched_slots.append(slot)

    chop_resolution = resolve_public_chop(public_state, hint_event.target_player)

    if not newly_touched_slots:
        focus_slot = max(retouched_slots)
    elif len(newly_touched_slots) == 1:
        focus_slot = newly_touched_slots[0]
    elif chop_resolution.has_chop and chop_resolution.chop_slot in newly_touched_slots:
        focus_slot = chop_resolution.chop_slot
    else:
        focus_slot = max(newly_touched_slots)

    focus_card_id = int(slot_card_ids[focus_slot]) if focus_slot != NULL_SLOT else NULL_CARD_ID
    return FocusResolution(
        target_player=hint_event.target_player,
        focus_slot=focus_slot,
        focus_card_id=focus_card_id,
        newly_touched_slots=tuple(newly_touched_slots),
        retouched_slots=tuple(retouched_slots),
        chop_slot_before_clue=chop_resolution.chop_slot,
        chop_card_id_before_clue=chop_resolution.chop_card_id,
    )
