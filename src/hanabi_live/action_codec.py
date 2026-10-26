"""Translate canonical action IDs and live actions using shared hand geometry."""

from collections.abc import Iterable, Sequence

from hanabi_live.layout import (
    hanabi_live_suit_from_jaxmarl_color,
    jaxmarl_color_from_hanabi_live_suit,
)


class ActionCodec:
    """Track physical hands while translating one chronological action stream."""

    def __init__(self, num_players: int, deck_size: int = 50) -> None:
        """Initialize standard Hanabi hands in the authority's deal order."""
        if not 2 <= num_players <= 6:
            raise ValueError("Canonical actions require 2 through 6 players.")
        self.num_players = num_players
        self.deck_size = deck_size
        self.hand_size = 5 if num_players <= 3 else 4
        self.hands: list[list[int | None]] = [
            [seat * self.hand_size + slot for slot in range(self.hand_size)]
            for seat in range(num_players)
        ]
        self.next_draw_order = num_players * self.hand_size

    def encode(self, action: dict, *, actor: int) -> int:
        """Translate an accepted live action and advance its card-order history."""
        action_type = int(action["type"])
        target = int(action["target"])
        if action_type in {0, 1}:
            slot = self.hands[actor].index(target)
            self._draw_after_removal(actor, slot)
            return slot + (self.hand_size if action_type == 0 else 0)
        relative_target = (target - actor - 1) % self.num_players
        if action_type == 2:
            value = jaxmarl_color_from_hanabi_live_suit(int(action["value"]))
            return 2 * self.hand_size + relative_target * 5 + value
        if action_type == 3:
            return (
                2 * self.hand_size
                + (self.num_players - 1) * 5
                + relative_target * 5
                + int(action["value"])
                - 1
            )
        raise ValueError(f"Unsupported live action type {action_type}.")

    def decode(self, action_id: int, *, actor: int) -> dict[str, int]:
        """Translate a canonical action and advance the same card-order history."""
        action = describe_action(action_id, actor=actor, hands=self.hands)
        if action["type"] in {0, 1}:
            self._draw_after_removal(actor, action_id % self.hand_size)
        return action

    def _draw_after_removal(self, actor: int, slot: int) -> None:
        """Shift the remaining hand and append the next card or exhausted slot."""
        hand = self.hands[actor]
        hand.pop(slot)
        next_card = None
        if self.next_draw_order < self.deck_size:
            next_card = self.next_draw_order
            self.next_draw_order += 1
        hand.append(next_card)


def decode_action_prefix(
    action_ids: Iterable[int],
    *,
    num_players: int,
    deck_size: int = 50,
) -> list[dict[str, int]]:
    """Decode a preset prefix in physical turn order for the live authority."""
    codec = ActionCodec(num_players, deck_size)
    return [
        codec.decode(action_id, actor=turn % num_players)
        for turn, action_id in enumerate(action_ids)
    ]


def describe_action(
    action_id: int, *, actor: int, hands: Sequence[Sequence[int | None]]
) -> dict[str, int]:
    """Describe a canonical action without changing its boundary hands.

    Args:
        action_id: Canonical action ID in the standard topology.
        actor: Physical seat taking the action.
        hands: Boundary hands containing stable card orders and exhausted slots.

    Returns:
        The native action type, target, and value.

    Raises:
        ValueError: The action is outside the catalogue or targets an empty slot.
    """
    num_players = len(hands)
    hand_size = 5 if num_players <= 3 else 4
    maximum = 2 * hand_size + (num_players - 1) * 10
    if not 0 <= action_id < maximum:
        raise ValueError(f"Canonical action ID {action_id} is out of range.")
    if action_id < 2 * hand_size:
        slot = action_id % hand_size
        target = hands[actor][slot]
        if target is None:
            raise ValueError("Canonical action targets an empty hand slot.")
        return {
            "type": int(action_id < hand_size),
            "target": target,
            "value": 0,
        }
    clue = action_id - 2 * hand_size
    color_count = (num_players - 1) * 5
    action_type = 2 if clue < color_count else 3
    relative_target, value = divmod(clue % color_count, 5)
    return {
        "type": action_type,
        "target": (actor + relative_target + 1) % num_players,
        "value": (
            hanabi_live_suit_from_jaxmarl_color(value)
            if action_type == 2
            else value + 1
        ),
    }
