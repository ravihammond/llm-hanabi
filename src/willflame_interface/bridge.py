"""Pure-Python translation helpers for the WillFlame adapter protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from rl.game.game_layout import extract_deck_order as extract_initial_deck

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


def extract_deck_order(
    state: Any,
    *,
    num_players: int = NUM_PLAYERS,
    hand_size: int = HAND_SIZE,
) -> list[CardPair]:
    """Return JAXMARL's full initial deck order as zero-indexed pairs.

    Args:
        state: Unbatched reset authority containing dealt hands and draw pile.
        num_players: Number of seats; retains the adapter's two-player default.
        hand_size: Initial hand width; retains the adapter's five-card default.

    Returns:
        Complete original Deck Order, including cards already dealt to hands.

    Raises:
        ValueError: Initial hands or deck cannot represent complete card identities.
    """
    # Keep the bot's established interface while sharing reset reconstruction.
    return extract_initial_deck(state, num_players=num_players, hand_size=hand_size)


def pairs_to_bot_deck(deck_pairs: Iterable[Sequence[int]]) -> list[dict[str, int]]:
    """Convert zero-indexed ``(color, rank)`` pairs to bot deck identities.

    Args:
        deck_pairs: Zero-indexed color and rank pairs in deck order.

    Returns:
        Bot card identities with zero-based suits and one-based ranks.
    """

    # The bot uses one-based ranks while retaining the zero-based color index.
    return [{"suitIndex": int(color), "rank": int(rank) + 1} for color, rank in deck_pairs]


def bot_deck_to_pairs(bot_deck: Iterable[Mapping[str, int]]) -> list[CardPair]:
    """Convert bot deck identities to zero-indexed ``(color, rank)`` pairs.

    Args:
        bot_deck: Bot card identities in deck order.

    Returns:
        Zero-based color and rank pairs in the original order.
    """

    # Undo only the rank offset; preserve the original deck ordering.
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

    # Count occupied firework cells so a bomb-out does not erase cards already played.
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
        """Validate the game dimensions and initialize global hand orders.

        """

        # Validate hand width before assigning the initial global card orders to each
        # seat.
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
        """Return the global card order currently occupying ``position``.

        Args:
            player: Seat whose hand order is being inspected or updated.
            position: Zero-based hand position.

        Returns:
            Global order of the card currently in the requested slot.
        """

        # Reject invalid or empty slots before exposing a global card order to the bot.
        self._validate_player(player)
        if not 0 <= position < self.hand_size:
            raise ValueError(f"Expected hand position in [0, {self.hand_size}), got {position}.")
        order = self.hands[player][position]
        if order < 0:
            raise ValueError(f"Player {player} hand position {position} is empty.")

        return order

    def position_for_card_order(self, player: int, card_order: int) -> int:
        """Return the current hand position for ``card_order``.

        Args:
            player: Seat whose hand order is being inspected or updated.
            card_order: Global card order in the bot protocol.

        Returns:
            Current hand position of the requested global card order.
        """

        # Resolve against the current hand so earlier removals and draws are reflected.
        self._validate_player(player)
        try:
            return self.hands[player].index(card_order)
        except ValueError as exc:
            raise ValueError(
                f"Card order {card_order} is not in player {player}'s hand {self.hands[player]}."
            ) from exc

    def apply_jax_action(self, *, actor: int, action_id: int) -> None:
        """Advance hand order after a JAXMARL action.

        Args:
            actor: Seat taking the current action.
            action_id: Action identifier in the JAXMARL action space.
        """

        # Only discards and plays consume a card; clues leave the tracked hand
        # unchanged.
        if 0 <= action_id < HAND_SIZE:
            self._remove_and_draw(actor, action_id)
        elif HAND_SIZE <= action_id < 2 * HAND_SIZE:
            self._remove_and_draw(actor, action_id - HAND_SIZE)

    def apply_bot_action(self, *, actor: int, action: Mapping[str, int]) -> None:
        """Advance hand order after a bot protocol action.

        Args:
            actor: Seat taking the current action.
            action: Action expressed in the bot protocol.
        """

        # Resolve the global target order before removing the affected hand position.
        action_type = int(action["type"])
        if action_type in (ACTION_PLAY, ACTION_DISCARD):
            position = self.position_for_card_order(actor, int(action["target"]))
            self._remove_and_draw(actor, position)

    def _remove_and_draw(self, player: int, position: int) -> None:
        """Remove a used card and append the next global order or empty slot.

        Args:
            player: Seat whose hand order is being inspected or updated.
            position: Zero-based hand position.
        """

        # Keep hand positions compact, then append the next draw or an empty slot when
        # the deck is exhausted.
        self._validate_player(player)
        del self.hands[player][position]
        if self.next_draw < self.deck_size:
            self.hands[player].append(self.next_draw)
            self.next_draw += 1
        else:
            self.hands[player].append(-1)

    def _validate_player(self, player: int) -> None:
        """Reject a player index outside this tracker game.

        Args:
            player: Seat whose hand order is being inspected or updated.
        """

        # Check the seat against this tracker game before accessing its hand.
        if not 0 <= player < self.num_players:
            raise ValueError(f"Expected player in [0, {self.num_players}), got {player}.")


def jax_action_to_bot(
    action_id: int,
    *,
    actor: int,
    tracker: HandOrderTracker | None = None,
) -> BotAction:
    """Convert a 2-player JAXMARL action id to a WillFlame perform action.

    Args:
        action_id: Action identifier in the JAXMARL action space.
        actor: Seat taking the current action.
        tracker: Current mapping between hand positions and bot card orders.

    Returns:
        Equivalent action in the bot protocol.
    """

    # Translate discard, play, clue, and end ranges using the existing two-player action
    # layout.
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
    """Convert a WillFlame perform action to a canonical JAXMARL action ID.

    Args:
        action: Action expressed in the bot protocol.
        actor: Seat taking the current action.
        tracker: Current mapping between hand positions and bot card orders.
        num_players: Number of players in the game.
        hand_size: Initial number of cards dealt to each player.

    Returns:
        Equivalent action identifier for the configured player count.
    """

    # A tracker supplies the actual game dimensions before card orders and clue targets
    # are translated.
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
    """Return the other seat in the two-player adapter protocol.

    Args:
        actor: Seat taking the current action.

    Returns:
        The other seat, either zero or one.
    """

    # This protocol helper intentionally retains the existing two-player validation.
    if actor not in (0, 1):
        raise ValueError(f"WillFlame eval slice 1 supports player 0 or 1, got {actor}.")

    return 1 - actor


def _relative_target(actor: int, target: int, num_players: int) -> int:
    """Return JAXMARL's clockwise compact index among the other players.

    Args:
        actor: Seat taking the current action.
        target: Seat receiving the clue.
        num_players: Number of players in the game.

    Returns:
        Clockwise target index among seats other than the actor.
    """

    # Exclude the actor and count clue targets clockwise in the compact JAXMARL
    # ordering.
    if not 0 <= actor < num_players or not 0 <= target < num_players:
        raise ValueError(f"Actor and target must be valid {num_players}-player seats.")
    if actor == target:
        raise ValueError("A clue cannot target the acting player.")

    return (target - actor - 1) % num_players
