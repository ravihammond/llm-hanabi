"""Pure public chop-resolution helpers for Milestone 3."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import HGroupPublicState, NULL_CARD_ID, NULL_SLOT


@dataclass(frozen=True)
class ChopResolution:
    """The public chop identity for one hand.

    Attributes:
        player_index: Absolute seat index whose hand was inspected.
        chop_slot: The actual chop slot, or ``NULL_SLOT`` when all cards are
            clued and the hand has no chop.
        chop_card_id: The stable ``card_id`` at ``chop_slot``, or
            ``NULL_CARD_ID`` when no chop exists.
    """

    player_index: int
    chop_slot: int
    chop_card_id: int

    @property
    def has_chop(self) -> bool:
        """Whether this hand currently has an actual chop card."""

        return self.chop_slot != NULL_SLOT and self.chop_card_id != NULL_CARD_ID


def resolve_public_chop(public_state: HGroupPublicState, player_index: int) -> ChopResolution:
    """Resolve the rightmost unclued public chop card for one player.

    The Milestone 3 docs define chop as the rightmost unclued card, not as a
    fixed slot number. Because the environment compacts hands toward lower slot
    indices, the rightmost card in the rendered docs corresponds to the lowest
    surviving slot index in the public state.
    """

    slot_card_ids = np.asarray(public_state.slot_card_ids[player_index])
    positive_clue = np.asarray(public_state.card_has_positive_clue)

    for slot, card_id in enumerate(slot_card_ids):
        if int(card_id) == NULL_CARD_ID:
            continue
        if not bool(positive_clue[int(card_id)]):
            return ChopResolution(
                player_index=player_index,
                chop_slot=slot,
                chop_card_id=int(card_id),
            )

    return ChopResolution(
        player_index=player_index,
        chop_slot=NULL_SLOT,
        chop_card_id=NULL_CARD_ID,
    )


def is_discard_of_actual_chop(
    public_state: HGroupPublicState,
    player_index: int,
    slot: int,
) -> bool:
    """Return whether discarding ``slot`` would discard the actual chop card."""

    return resolve_public_chop(public_state, player_index).chop_slot == slot
