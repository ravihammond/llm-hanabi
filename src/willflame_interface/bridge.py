"""Pure-Python translation helpers for the WillFlame adapter protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

NUM_PLAYERS = 2
HAND_SIZE = 5
NUM_COLORS = 5
NUM_RANKS = 5
NOOP_ACTION = 20

ACTION_PLAY = 0
ACTION_DISCARD = 1
ACTION_COLOUR = 2
ACTION_RANK = 3
ACTION_END = 4

BotAction = dict[str, int]
CardPair = tuple[int, int]


def _one_hot_to_pair(card: Any) -> CardPair:
    card_array = np.asarray(card)
    if card_array.shape != (NUM_COLORS, NUM_RANKS):
        raise ValueError(f"Expected card shape {(NUM_COLORS, NUM_RANKS)}, got {card_array.shape}.")
    if not np.any(card_array):
        raise ValueError("Cannot convert an empty card tensor to a card identity.")

    flat_index = int(np.argmax(card_array))
    color, rank = divmod(flat_index, NUM_RANKS)
    return color, rank


def extract_deck_order(
    state: Any,
    *,
    num_players: int = NUM_PLAYERS,
    hand_size: int = HAND_SIZE,
) -> list[CardPair]:
    """Return JAXMARL's full initial deck order as zero-indexed pairs.

    JAXMARL removes the initially dealt cards from ``state.deck`` and exposes
    them through ``state.player_hands``. This reconstructs the original
    top-of-deck order by placing the sequentially dealt hands back before the
    draw pile, matching the existing replay recorder behavior.
    """

    player_hands = np.asarray(state.player_hands)
    deck = np.array(np.asarray(state.deck), copy=True)
    expected_hand_shape = (num_players, hand_size, NUM_COLORS, NUM_RANKS)
    if player_hands.shape != expected_hand_shape:
        raise ValueError(f"Expected player_hands shape {expected_hand_shape}, got {player_hands.shape}.")

    dealt_count = num_players * hand_size
    if deck.shape[0] < dealt_count:
        raise ValueError("Deck tensor is too short to contain the initially dealt cards.")

    deck[:dealt_count] = player_hands.reshape(dealt_count, NUM_COLORS, NUM_RANKS)
    return [_one_hot_to_pair(card) for card in deck]


def pairs_to_bot_deck(deck_pairs: Iterable[Sequence[int]]) -> list[dict[str, int]]:
    """Convert zero-indexed ``(color, rank)`` pairs to bot deck identities."""

    return [{"suitIndex": int(color), "rank": int(rank) + 1} for color, rank in deck_pairs]


def bot_deck_to_pairs(bot_deck: Iterable[Mapping[str, int]]) -> list[CardPair]:
    """Convert bot deck identities to zero-indexed ``(color, rank)`` pairs."""

    return [(int(card["suitIndex"]), int(card["rank"]) - 1) for card in bot_deck]


def fireworks_score(fireworks: Any) -> int:
    """Return the Hanabi fireworks total from a JAXMARL ``fireworks`` tensor.

    Each successfully played card sets one cell in JAXMARL's ``(num_colors,
    num_ranks)`` fireworks tensor, so the total stacked equals the tensor sum.
    Unlike ``state.score``, this ignores JAXMARL's bomb-out rule that zeroes the
    score once all life tokens are lost, so it reflects the cards actually
    stacked -- the quantity the native WillFlame self-play reports.

    Args:
        fireworks: A JAXMARL fireworks tensor (or any array-like of shape
            ``(num_colors, num_ranks)``).

    Returns:
        The number of cards stacked on the fireworks.
    """

    return int(np.asarray(fireworks).sum())


@dataclass
class HandOrderTracker:
    """Track WillFlame global card orders for JAXMARL hand-position actions."""

    deck_size: int = 50
    num_players: int = NUM_PLAYERS
    hand_size: int = HAND_SIZE
    hands: list[list[int]] = field(init=False)
    next_draw: int = field(init=False)

    def __post_init__(self) -> None:
        if not 2 <= self.num_players <= 5:
            raise ValueError("WillFlame hand tracking supports 2 through 5 players.")
        expected_hand_size = 5 if self.num_players < 4 else 4
        if self.hand_size != expected_hand_size:
            raise ValueError(
                f"Expected hand size {expected_hand_size} for {self.num_players} players."
            )
        self.hands = [
            [player * self.hand_size + slot for slot in range(self.hand_size)]
            for player in range(self.num_players)
        ]
        self.next_draw = self.num_players * self.hand_size

    def card_order_for_position(self, player: int, position: int) -> int:
        """Return the global card order currently occupying ``position``."""

        self._validate_player(player)
        if not 0 <= position < self.hand_size:
            raise ValueError(f"Expected hand position in [0, {self.hand_size}), got {position}.")
        order = self.hands[player][position]
        if order < 0:
            raise ValueError(f"Player {player} hand position {position} is empty.")
        return order

    def position_for_card_order(self, player: int, card_order: int) -> int:
        """Return the current hand position for ``card_order``."""

        self._validate_player(player)
        try:
            return self.hands[player].index(card_order)
        except ValueError as exc:
            raise ValueError(
                f"Card order {card_order} is not in player {player}'s hand {self.hands[player]}."
            ) from exc

    def apply_jax_action(self, *, actor: int, action_id: int) -> None:
        """Advance hand order after a JAXMARL action."""

        if 0 <= action_id < HAND_SIZE:
            self._remove_and_draw(actor, action_id)
        elif HAND_SIZE <= action_id < 2 * HAND_SIZE:
            self._remove_and_draw(actor, action_id - HAND_SIZE)

    def apply_bot_action(self, *, actor: int, action: Mapping[str, int]) -> None:
        """Advance hand order after a bot protocol action."""

        action_type = int(action["type"])
        if action_type in (ACTION_PLAY, ACTION_DISCARD):
            position = self.position_for_card_order(actor, int(action["target"]))
            self._remove_and_draw(actor, position)

    def _remove_and_draw(self, player: int, position: int) -> None:
        self._validate_player(player)
        del self.hands[player][position]
        if self.next_draw < self.deck_size:
            self.hands[player].append(self.next_draw)
            self.next_draw += 1
        else:
            self.hands[player].append(-1)

    def _validate_player(self, player: int) -> None:
        if not 0 <= player < self.num_players:
            raise ValueError(f"Expected player in [0, {self.num_players}), got {player}.")


def jax_action_to_bot(
    action_id: int,
    *,
    actor: int,
    tracker: HandOrderTracker | None = None,
) -> BotAction:
    """Convert a 2-player JAXMARL action id to a WillFlame perform action."""

    action_id = int(action_id)
    if 0 <= action_id < HAND_SIZE:
        if tracker is None:
            raise ValueError("A HandOrderTracker is required for discard actions.")
        return {
            "type": ACTION_DISCARD,
            "target": tracker.card_order_for_position(actor, action_id),
            "value": 0,
        }
    if HAND_SIZE <= action_id < 2 * HAND_SIZE:
        if tracker is None:
            raise ValueError("A HandOrderTracker is required for play actions.")
        return {
            "type": ACTION_PLAY,
            "target": tracker.card_order_for_position(actor, action_id - HAND_SIZE),
            "value": 0,
        }
    if 2 * HAND_SIZE <= action_id < 2 * HAND_SIZE + NUM_COLORS:
        return {
            "type": ACTION_COLOUR,
            "target": _other_player(actor),
            "value": action_id - (2 * HAND_SIZE),
        }
    if 2 * HAND_SIZE + NUM_COLORS <= action_id < NOOP_ACTION:
        return {
            "type": ACTION_RANK,
            "target": _other_player(actor),
            "value": action_id - (2 * HAND_SIZE + NUM_COLORS) + 1,
        }
    if action_id == NOOP_ACTION:
        return {"type": ACTION_END, "target": actor, "value": 0}
    raise ValueError(f"Unknown JAXMARL action id {action_id}.")


def bot_action_to_jax(
    action: Mapping[str, int],
    *,
    actor: int,
    tracker: HandOrderTracker | None = None,
    num_players: int = NUM_PLAYERS,
    hand_size: int = HAND_SIZE,
) -> int:
    """Convert a WillFlame perform action to a canonical JAXMARL action ID."""

    if tracker is not None:
        num_players = tracker.num_players
        hand_size = tracker.hand_size
    if not 2 <= num_players <= 5:
        raise ValueError("WillFlame action conversion supports 2 through 5 players.")
    expected_hand_size = 5 if num_players < 4 else 4
    if hand_size != expected_hand_size:
        raise ValueError(
            f"Expected hand size {expected_hand_size} for {num_players} players."
        )

    action_type = int(action["type"])
    if action_type == ACTION_DISCARD:
        if tracker is None:
            raise ValueError("A HandOrderTracker is required for discard actions.")
        return tracker.position_for_card_order(actor, int(action["target"]))
    if action_type == ACTION_PLAY:
        if tracker is None:
            raise ValueError("A HandOrderTracker is required for play actions.")
        return hand_size + tracker.position_for_card_order(actor, int(action["target"]))
    if action_type == ACTION_COLOUR:
        target_offset = _relative_target(actor, int(action["target"]), num_players)
        return 2 * hand_size + target_offset * NUM_COLORS + int(action["value"])
    if action_type == ACTION_RANK:
        target_offset = _relative_target(actor, int(action["target"]), num_players)
        rank_base = 2 * hand_size + (num_players - 1) * NUM_COLORS
        return rank_base + target_offset * NUM_RANKS + int(action["value"]) - 1
    if action_type == ACTION_END:
        return 2 * hand_size + (num_players - 1) * (NUM_COLORS + NUM_RANKS)
    raise ValueError(f"Unknown bot action type {action_type}.")


def _other_player(actor: int) -> int:
    if actor not in (0, 1):
        raise ValueError(f"WillFlame eval slice 1 supports player 0 or 1, got {actor}.")
    return 1 - actor


def _relative_target(actor: int, target: int, num_players: int) -> int:
    """Return JAXMARL's clockwise compact index among the other players."""

    if not 0 <= actor < num_players or not 0 <= target < num_players:
        raise ValueError(f"Actor and target must be valid {num_players}-player seats.")
    if actor == target:
        raise ValueError("A clue cannot target the acting player.")
    return (target - actor - 1) % num_players
