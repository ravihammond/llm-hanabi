"""Stable card-id tracking for Milestone 1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np

from .action_codec import ActionKind
from .transition import PublicTransition


@dataclass(frozen=True)
class TrackedCard:
    """Public physical card tracking independent of current hand slot.

    ``public_destination_index`` uses the same zone-relative indexing as
    ``PublicCardMove.destination_index``:
    - discard cards store their discard-pile insertion index
    - fireworks cards store their completed rank index
    """

    card_id: int
    zone: Literal["hand", "discard", "fireworks"]
    owner: Optional[int]
    slot: Optional[int]
    public_destination_index: Optional[int] = None


@dataclass(frozen=True)
class CardRegistry:
    """Deal-order card ids and public locations for Milestone 1."""

    hand_card_ids: Tuple[Tuple[Optional[int], ...], ...]
    cards: Tuple[TrackedCard, ...]
    next_card_id: int
    hand_size: int

    @classmethod
    def from_initial_state(cls, state) -> "CardRegistry":
        """Seed the registry from a true reset-time state.

        Raises ``ValueError`` if the state is not a fresh reset: the registry
        contract requires deal-order ids to be assigned at first reset only.
        """
        player_hands = np.asarray(state.player_hands)
        num_players, hand_size = player_hands.shape[:2]

        if int(state.turn) != 0:
            raise ValueError(
                f"CardRegistry must be seeded from a reset state (turn=0), "
                f"got turn={int(state.turn)}."
            )
        if int(state.num_cards_discarded) != 0:
            raise ValueError(
                "CardRegistry must be seeded from a reset state "
                f"(num_cards_discarded=0), got {int(state.num_cards_discarded)}."
            )
        expected_dealt = num_players * hand_size
        actual_dealt = int(state.num_cards_dealt)
        if actual_dealt != expected_dealt:
            raise ValueError(
                f"CardRegistry must be seeded from a reset state with exactly "
                f"{expected_dealt} dealt cards ({num_players} players × {hand_size} "
                f"cards), got num_cards_dealt={actual_dealt}."
            )

        hand_rows = []
        cards = []
        next_card_id = 0

        for player in range(num_players):
            row = []
            for slot in range(hand_size):
                if np.any(player_hands[player, slot]):
                    row.append(next_card_id)
                    cards.append(TrackedCard(card_id=next_card_id, zone="hand", owner=player, slot=slot))
                    next_card_id += 1
                else:
                    row.append(None)
            hand_rows.append(tuple(row))

        return cls(
            hand_card_ids=tuple(hand_rows),
            cards=tuple(cards),
            next_card_id=next_card_id,
            hand_size=hand_size,
        )

    def card_at(self, player: int, slot: int) -> Optional[int]:
        """Return the stable card id currently occupying one hand slot."""

        return self.hand_card_ids[player][slot]

    def tracked_card(self, card_id: int) -> TrackedCard:
        """Return the tracked public location record for one stable card id."""

        return self.cards[card_id]

    def apply_transition(self, transition: PublicTransition) -> "CardRegistry":
        """Advance registry locations using one validated public transition.

        The registry tracks physical cards by deal-order ``card_id``. Play and
        discard transitions remove one existing id from the actor's hand, shift
        surviving ids left with slot compaction, and append a fresh id only when
        the public transition reports a draw.

        Args:
            transition: The public transition to apply.

        Returns:
            A new ``CardRegistry``. Hint-only transitions are identity updates
            and therefore leave the registry unchanged.

        Raises:
            ValueError: If the transition metadata is inconsistent with the
                registry's stable-card tracking contract.
        """

        if transition.action.kind not in (ActionKind.DISCARD, ActionKind.PLAY):
            return self

        actor = transition.actor
        slot = transition.action.slot
        if slot is None:
            raise ValueError("Play and discard transitions require a slot.")

        hand_rows = [list(row) for row in self.hand_card_ids]
        row = hand_rows[actor]
        removed_card_id = row.pop(slot)
        if removed_card_id is None:
            raise ValueError(f"No tracked card at player {actor}, slot {slot}")

        cards = list(self.cards)
        if transition.card_move is None:
            raise ValueError("Play and discard transitions require a card-move record.")
        if transition.card_move.player != actor:
            raise ValueError(
                f"Card-move actor mismatch: transition actor={actor}, card_move.player={transition.card_move.player}"
            )
        if transition.card_move.source_slot != slot:
            raise ValueError(
                f"Card-move source-slot mismatch: action slot={slot}, card_move.source_slot={transition.card_move.source_slot}"
            )
        self._validate_card_move_metadata(transition)
        self._validate_draw_metadata(transition)

        play_successful = transition.card_move.play_successful
        if transition.action.kind == ActionKind.DISCARD or play_successful is False:
            cards[removed_card_id] = TrackedCard(
                card_id=removed_card_id,
                zone="discard",
                owner=None,
                slot=None,
                public_destination_index=transition.card_move.destination_index,
            )
        else:
            cards[removed_card_id] = TrackedCard(
                card_id=removed_card_id,
                zone="fireworks",
                owner=None,
                slot=None,
                public_destination_index=transition.card_move.destination_index,
            )

        next_card_id = self.next_card_id
        if transition.draw is not None:
            new_card_id = next_card_id
            next_card_id += 1
            # The draw always appends at the rightmost live slot after public
            # compaction, so stable ids for surviving cards stay attached to
            # their shifted positions rather than being rewritten wholesale.
            row.append(new_card_id)
            cards.append(
                TrackedCard(
                    card_id=new_card_id,
                    zone="hand",
                    owner=transition.draw.player,
                    slot=transition.draw.to_slot,
                    public_destination_index=None,
                )
            )
        else:
            row.append(None)

        hand_rows[actor] = row

        for player, player_row in enumerate(hand_rows):
            for new_slot, card_id in enumerate(player_row):
                if card_id is None:
                    continue
                cards[card_id] = TrackedCard(
                    card_id=card_id,
                    zone="hand",
                    owner=player,
                    slot=new_slot,
                    public_destination_index=None,
                )

        return CardRegistry(
            hand_card_ids=tuple(tuple(player_row) for player_row in hand_rows),
            cards=tuple(cards),
            next_card_id=next_card_id,
            hand_size=self.hand_size,
        )

    def _validate_card_move_metadata(self, transition: PublicTransition) -> None:
        """Reject contradictory public card-move metadata before mutating the registry."""

        assert transition.card_move is not None  # Narrow for static readers after the caller check.
        card_move = transition.card_move

        if card_move.destination_index is None:
            raise ValueError("Play and discard transitions require a destination index.")

        if transition.action.kind == ActionKind.DISCARD:
            if card_move.destination_zone != "discard":
                raise ValueError("Discard actions must report a discard destination zone.")
            if card_move.play_successful is not None:
                raise ValueError("Discard actions must not report play_successful metadata.")
            if card_move.destination_index != transition.discard_count_before:
                raise ValueError(
                    "Discard destination index must match the pre-step discard count."
                )
            return

        if card_move.play_successful is True:
            if card_move.destination_zone != "fireworks":
                raise ValueError("Successful plays must report a fireworks destination zone.")
            if card_move.revealed_card is None:
                raise ValueError("Successful plays require the revealed card identity.")
            if card_move.destination_index != card_move.revealed_card.rank:
                raise ValueError("Successful play destination index must match the completed rank.")
            return

        if card_move.play_successful is False:
            if card_move.destination_zone != "discard":
                raise ValueError("Failed plays must report a discard destination zone.")
            if card_move.destination_index != transition.discard_count_before:
                raise ValueError(
                    "Failed play destination index must match the pre-step discard count."
                )
            return

        raise ValueError("Play actions must explicitly report whether they succeeded.")

    def _validate_draw_metadata(self, transition: PublicTransition) -> None:
        """Reject contradictory draw metadata before mutating the registry."""

        if transition.draw is None:
            if transition.deck_size_after != transition.deck_size_before:
                raise ValueError("Missing draw metadata for a transition that changed the deck size.")
            return

        if transition.draw.player != transition.actor:
            raise ValueError(
                f"Draw actor mismatch: transition actor={transition.actor}, draw.player={transition.draw.player}"
            )
        if transition.draw.to_slot != self.hand_size - 1:
            raise ValueError(
                f"Draw slot mismatch: expected {self.hand_size - 1}, got {transition.draw.to_slot}"
            )
        if transition.deck_size_before <= 0:
            raise ValueError("Draw metadata is invalid when the pre-step deck is already empty.")
        if transition.deck_size_after != transition.deck_size_before - 1:
            raise ValueError("Draw metadata requires the deck size to decrease by exactly one.")
