"""Real-environment fixture helpers for Milestone 1 H-Group tests.

Positive-path helpers in this module always build legal standard Hanabi decks
and reach scenarios by stepping ``HanabiEnv`` itself. Tests that need malformed
or contradictory state should corrupt a real baseline state explicitly at the
call site instead of routing that behavior through these helpers.

Two stepping paths are available on ``StepCase``:

- ``step(action_id)`` — steps the env **and** extracts a public transition.
  Use this in tests that explicitly validate transition extraction.
- ``step_env_only(action_id)`` — steps the env **without** calling
  ``extract_public_transition``.  Use this for fixture preparation (deck
  draining, advancing to specific states) so that fixture setup does not
  depend on the correctness of the subsystem under test.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from src.obl.obl_train.conventions.h_group.action_codec import HanabiActionCodec
from src.obl.obl_train.conventions.h_group.config import HanabiGameLayout
from src.obl.obl_train.conventions.h_group.transition import PublicTransition, extract_public_transition

CardPair = Tuple[int, int]
HandCards = Sequence[Sequence[CardPair]]

_STANDARD_NUM_COLORS = 5
_STANDARD_NUM_RANKS = 5
_STANDARD_DECK_SIZE = 50
_STANDARD_NUM_CARDS_OF_RANK: Tuple[int, ...] = (3, 2, 2, 2, 1)

_DETERMINISTIC_PREFIX_CARD_PAIRS: Tuple[CardPair, ...] = (
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (0, 1),
    (0, 2),
    (2, 1),
    (0, 3),
    (4, 1),
    (1, 1),
    (3, 1),
    (2, 2),
    (4, 2),
    (1, 2),
    (3, 2),
    (0, 4),
    (2, 3),
    (4, 3),
    (1, 3),
    (3, 3),
    (2, 4),
    (4, 4),
    (1, 4),
    (0, 0),
    (2, 0),
    (3, 4),
    (1, 0),
    (4, 2),
    (0, 1),
)


def _standard_legal_card_pairs() -> Tuple[CardPair, ...]:
    """Return a canonical standard Hanabi deck as ``(color, rank)`` pairs."""

    deck = []
    for color in range(_STANDARD_NUM_COLORS):
        for rank, copies in enumerate(_STANDARD_NUM_CARDS_OF_RANK):
            deck.extend([(color, rank)] * copies)
    return tuple(deck)


_STANDARD_LEGAL_DECK_PAIRS = _standard_legal_card_pairs()


def default_hand_size(num_players: int) -> int:
    """Mirror ``env.hanabi.HanabiEnv`` hand-size defaults."""

    return 5 if num_players < 4 else 4


def default_layout(num_players: int) -> HanabiGameLayout:
    """Static topology helper for tests that do not need a live env instance."""

    return HanabiGameLayout(num_players=num_players, hand_size=default_hand_size(num_players), num_colors=5, num_ranks=5)


def _require_standard_layout(layout: HanabiGameLayout) -> None:
    """Reject non-standard layouts that the Milestone 1 env tests do not target."""

    if layout.num_colors != _STANDARD_NUM_COLORS or layout.num_ranks != _STANDARD_NUM_RANKS:
        raise ValueError(
            "Real-env Milestone 1 fixtures only support the standard 5-color, 5-rank Hanabi deck."
        )


def standard_legal_deck_pairs() -> Tuple[CardPair, ...]:
    """Return the standard legal Hanabi deck in deterministic order."""

    return _STANDARD_LEGAL_DECK_PAIRS


def default_hand_cards(layout: HanabiGameLayout) -> Tuple[Tuple[CardPair, ...], ...]:
    """Return deterministic opening hands for the requested table size."""

    _require_standard_layout(layout)
    hands = []
    cursor = 0
    for _player in range(layout.num_players):
        next_cursor = cursor + layout.hand_size
        hands.append(tuple(_DETERMINISTIC_PREFIX_CARD_PAIRS[cursor:next_cursor]))
        cursor = next_cursor
    return tuple(hands)


def default_draw_cards(layout: HanabiGameLayout, *, count: int = 10) -> Tuple[CardPair, ...]:
    """Return deterministic draw cards after the dealt prefix."""

    _require_standard_layout(layout)
    start = layout.num_players * layout.hand_size
    stop = start + count
    return _DETERMINISTIC_PREFIX_CARD_PAIRS[start:stop]


def rotated_legal_deck_pairs(*, start_offset: int) -> np.ndarray:
    """Return a rotated legal deck for topology-invariance integration tests."""

    deck = standard_legal_deck_pairs()
    offset = start_offset % len(deck)
    rotated = deck[offset:] + deck[:offset]
    return np.asarray(rotated, dtype=np.int32)


def _normalize_hand_cards(layout: HanabiGameLayout, hand_cards: HandCards) -> Tuple[Tuple[CardPair, ...], ...]:
    """Validate and normalize explicit hand cards for a deterministic reset."""

    normalized = tuple(tuple(player_hand) for player_hand in hand_cards)
    if len(normalized) != layout.num_players:
        raise ValueError(f"Expected {layout.num_players} player hands, got {len(normalized)}.")
    for player, player_hand in enumerate(normalized):
        if len(player_hand) != layout.hand_size:
            raise ValueError(
                f"Expected player {player} to have {layout.hand_size} cards, got {len(player_hand)}."
            )
    return normalized


def _validate_legal_prefix(prefix_cards: Sequence[CardPair]) -> None:
    """Reject prefixes that overuse any standard Hanabi card identity."""

    available = Counter(standard_legal_deck_pairs())
    for index, card in enumerate(prefix_cards):
        if available[card] <= 0:
            raise ValueError(
                f"Prefix card at index {index} exceeds legal multiplicity for card {card}."
            )
        available[card] -= 1


def validate_legal_deck_pairs(layout: HanabiGameLayout, deck_pairs: Sequence[CardPair]) -> np.ndarray:
    """Validate that a full injected deck matches the legal standard Hanabi multiset."""

    _require_standard_layout(layout)
    normalized = tuple((int(color), int(rank)) for color, rank in deck_pairs)
    if len(normalized) != _STANDARD_DECK_SIZE:
        raise ValueError(f"Expected a {_STANDARD_DECK_SIZE}-card deck, got {len(normalized)} cards.")

    expected_counts = Counter(standard_legal_deck_pairs())
    actual_counts = Counter(normalized)
    if actual_counts != expected_counts:
        raise ValueError("Injected deck does not match the legal standard Hanabi card multiplicities.")
    return np.asarray(normalized, dtype=np.int32)


def build_legal_deck_from_prefix(
    layout: HanabiGameLayout,
    *,
    prefix_cards: Sequence[CardPair],
) -> np.ndarray:
    """Fill a deterministic legal deck from a validated explicit prefix."""

    _require_standard_layout(layout)
    normalized_prefix = tuple((int(color), int(rank)) for color, rank in prefix_cards)
    if len(normalized_prefix) > _STANDARD_DECK_SIZE:
        raise ValueError(
            f"Deck prefix cannot be longer than {_STANDARD_DECK_SIZE} cards, got {len(normalized_prefix)}."
        )
    _validate_legal_prefix(normalized_prefix)

    remaining = Counter(standard_legal_deck_pairs())
    for card in normalized_prefix:
        remaining[card] -= 1

    suffix = []
    for card in standard_legal_deck_pairs():
        if remaining[card] > 0:
            suffix.append(card)
            remaining[card] -= 1

    return np.asarray(normalized_prefix + tuple(suffix), dtype=np.int32)


def make_legal_deck_pairs(
    layout: HanabiGameLayout,
    *,
    hand_cards: Optional[HandCards] = None,
    draw_cards: Optional[Sequence[CardPair]] = None,
) -> np.ndarray:
    """Build a deterministic legal deck from explicit hands and optional draws."""

    _require_standard_layout(layout)
    normalized_hands = _normalize_hand_cards(layout, hand_cards or default_hand_cards(layout))
    if draw_cards is None:
        draw_prefix = default_draw_cards(layout) if hand_cards is None else ()
    else:
        draw_prefix = draw_cards
    normalized_draws = tuple((int(color), int(rank)) for color, rank in draw_prefix)
    prefix_cards = tuple(card for player_hand in normalized_hands for card in player_hand) + normalized_draws
    return build_legal_deck_from_prefix(layout, prefix_cards=prefix_cards)


def current_player(state) -> int:
    """Return the absolute index of the current real-env actor."""

    return int(np.flatnonzero(np.asarray(state.cur_player_idx))[0])


def _legal_moves_for_current_player(case: "StepCase") -> np.ndarray:
    """Return the current actor's legal moves as a NumPy array."""

    actor = current_player(case.state)
    return np.asarray(case.env.get_legal_moves(case.state)[case.env.agents[actor]])


def choose_first_legal_hint_action(case: "StepCase") -> int:
    """Return the first legal hint action for the current actor."""

    legal_moves = _legal_moves_for_current_player(case)
    hint_start = int(case.codec.color_hint_range.start)
    noop_action = case.codec.encode_noop()
    for action_id in range(hint_start, noop_action):
        if legal_moves[action_id]:
            return action_id
    raise ValueError("Expected the current actor to have at least one legal hint action.")


def first_legal_discard_action(case: "StepCase") -> Optional[int]:
    """Return the first legal discard for the current actor, if one exists."""

    legal_moves = _legal_moves_for_current_player(case)
    for slot in range(case.layout.hand_size):
        action_id = case.codec.encode_discard(slot)
        if legal_moves[action_id]:
            return action_id
    return None


def first_unplayable_play_action(case: "StepCase") -> Optional[int]:
    """Return a legal play action that will fail under the current public fireworks."""

    actor = current_player(case.state)
    legal_moves = _legal_moves_for_current_player(case)
    hand = np.asarray(case.state.player_hands[actor])
    fireworks = np.asarray(case.state.fireworks)

    for slot, card in enumerate(hand):
        if not np.any(card):
            continue
        color, rank = np.argwhere(card == 1)[0]
        action_id = case.codec.encode_play(slot)
        if legal_moves[action_id] and int(rank) != int(fireworks[color].sum()):
            return action_id
    return None


def choose_empty_deck_setup_action(case: "StepCase") -> int:
    """Choose a real-env action that advances an empty-deck setup with minimal side effects.

    Preference order is:

    1. a legal hint, which preserves all hands and fireworks
    2. a legal discard, which changes only the acting player's hand and recovers a token
    3. any remaining legal play
    """

    legal_moves = _legal_moves_for_current_player(case)
    noop_action = case.codec.encode_noop()

    hint_start = int(case.codec.color_hint_range.start)
    for action_id in range(hint_start, noop_action):
        if legal_moves[action_id]:
            return action_id

    discard_action = first_legal_discard_action(case)
    if discard_action is not None:
        return discard_action

    for slot in range(case.layout.hand_size):
        action_id = case.codec.encode_play(slot)
        if legal_moves[action_id]:
            return action_id

    raise ValueError("Expected at least one legal non-noop action in the empty-deck setup state.")


def choose_deterministic_progress_action(case: "StepCase") -> int:
    """Choose a deterministic legal action that progresses toward deck exhaustion.

    The helper prioritizes:
    1. immediately playable cards
    2. legal discards when an info token can be recovered
    3. the first legal hint action
    """

    actor = current_player(case.state)
    legal_moves = _legal_moves_for_current_player(case)
    hand = np.asarray(case.state.player_hands[actor])
    fireworks = np.asarray(case.state.fireworks)

    for slot, card in enumerate(hand):
        if not np.any(card):
            continue
        color, rank = np.argwhere(card == 1)[0]
        play_action = case.codec.encode_play(slot)
        if int(rank) == int(fireworks[color].sum()) and legal_moves[play_action]:
            return play_action

    if int(np.asarray(case.state.info_tokens).sum()) < case.env.max_info_tokens:
        for slot in range(case.layout.hand_size):
            discard_action = case.codec.encode_discard(slot)
            if legal_moves[discard_action]:
                return discard_action

    return choose_first_legal_hint_action(case)


@dataclass(frozen=True)
class StepCase:
    """Deterministic real-env case for Milestone 1 tests."""

    env: Any
    layout: HanabiGameLayout
    state: Any
    codec: HanabiActionCodec

    def with_state(self, state) -> "StepCase":
        """Return a new case that reuses the same env and codec with a new state."""

        return StepCase(env=self.env, layout=self.layout, state=state, codec=self.codec)

    def _advance_env(self, action_id: int):
        """Advance the real env by one step; return ``(next_case, next_state)``."""

        import jax

        actor = current_player(self.state)
        actions = {agent: self.codec.encode_noop() for agent in self.env.agents}
        actions[self.env.agents[actor]] = int(action_id)
        _, next_state, _, _, _ = self.env.step_env(jax.random.PRNGKey(0), self.state, actions)
        return self.with_state(next_state), next_state

    def step(self, action_id: int) -> tuple["StepCase", PublicTransition]:
        """Step the real env once and extract the corresponding public transition.

        Use this method in tests that explicitly validate transition extraction.
        For fixture setup that must not depend on the extractor, use
        ``step_env_only`` instead.
        """

        next_case, next_state = self._advance_env(action_id)
        transition = extract_public_transition(self.state, int(action_id), next_state, self.codec)
        return next_case, transition

    def step_env_only(self, action_id: int) -> "StepCase":
        """Step the real env without invoking ``extract_public_transition``.

        Use this for fixture preparation helpers (deck draining, advancing to
        a desired game state) so that scenario setup is decoupled from the
        transition-extraction subsystem under test.
        """

        next_case, _ = self._advance_env(action_id)
        return next_case


def make_step_case(
    *,
    num_players: int,
    deck_pairs: Optional[Sequence[CardPair]] = None,
    hand_cards: Optional[HandCards] = None,
    draw_cards: Optional[Sequence[CardPair]] = None,
) -> StepCase:
    """Create a deterministic real-env test case from a legal standard deck."""

    from env.hanabi import HanabiEnv

    env = HanabiEnv(num_agents=num_players)
    layout = HanabiGameLayout.from_env(env)
    if deck_pairs is not None and (hand_cards is not None or draw_cards is not None):
        raise ValueError("Provide either an explicit deck or hand/draw prefix cards, but not both.")
    if deck_pairs is None:
        deck_pairs = make_legal_deck_pairs(layout, hand_cards=hand_cards, draw_cards=draw_cards)
    else:
        deck_pairs = validate_legal_deck_pairs(layout, deck_pairs)
    _, state = env.reset_from_deck_of_pairs(deck_pairs)
    codec = HanabiActionCodec.from_env(env)
    return StepCase(env=env, layout=layout, state=state, codec=codec)


def make_two_player_step_case() -> StepCase:
    """Return the deterministic default 2-player real-env test case."""

    return make_step_case(num_players=2)


def advance_until_deck_empty(case: StepCase, *, slot: int = 0) -> StepCase:
    """Advance through real env steps until the real deck is empty.

    Uses env-only stepping so that fixture setup is decoupled from
    ``extract_public_transition``.  The optional ``slot`` argument is retained
    for call-site compatibility only and is not used.
    """

    _ = slot
    current = case
    while int(np.asarray(current.state.remaining_deck_size).sum()) > 0:
        current = current.step_env_only(choose_deterministic_progress_action(current))
    return current


def advance_empty_deck_until_discard_is_legal(case: StepCase, *, max_steps: int = 128) -> StepCase:
    """Reach a deterministic empty-deck state where the next actor can legally discard.

    The helper controls the *last draw* turn rather than trying to repair the
    state after the deck is already empty. It drains to a one-card deck, spends
    hints until the current info-token count is at most ``max_info_tokens - 2``,
    then discards that last card. The resulting empty-deck state always has
    ``info_tokens < max_info_tokens``, so the following actor can take a real
    no-draw discard.
    """

    current = case
    for _ in range(max_steps):
        remaining = int(np.asarray(current.state.remaining_deck_size).sum())
        if remaining <= 1:
            break
        current = current.step_env_only(choose_deterministic_progress_action(current))
    else:
        raise RuntimeError("Could not drain the deck to a one-card state for no-draw discard setup.")

    if int(np.asarray(current.state.remaining_deck_size).sum()) != 1:
        raise RuntimeError("Expected to stop at a one-card deck before preparing the no-draw discard state.")

    max_info_tokens = int(current.env.max_info_tokens)
    while int(np.asarray(current.state.info_tokens).sum()) > (max_info_tokens - 2):
        current = current.step_env_only(choose_first_legal_hint_action(current))

    discard_id = first_legal_discard_action(current)
    if discard_id is None:
        raise RuntimeError("Expected a legal discard while one card remained in the deck.")

    current = current.step_env_only(discard_id)

    if int(np.asarray(current.state.remaining_deck_size).sum()) != 0:
        raise RuntimeError("Discarding the final card did not produce an empty-deck state.")
    if first_legal_discard_action(current) is None:
        raise RuntimeError("Prepared empty-deck state still has no legal discard for the current actor.")
    return current


def advance_empty_deck_until_unplayable_play_is_legal(case: StepCase, *, max_steps: int = 32) -> StepCase:
    """Advance an empty-deck state until the current actor has a legal failed-play action."""

    if int(np.asarray(case.state.remaining_deck_size).sum()) != 0:
        raise ValueError("Expected an empty-deck state before searching for a failed no-draw play.")

    current = case
    for _ in range(max_steps):
        if first_unplayable_play_action(current) is not None:
            return current
        if bool(np.asarray(current.state.terminal)):
            break
        current = current.step_env_only(choose_empty_deck_setup_action(current))

    raise RuntimeError("Could not reach an empty-deck state with a legal failed-play action for the current actor.")


def step_first_legal_hint(case: StepCase) -> tuple[StepCase, PublicTransition]:
    """Advance the real env by the first legal hint for the current actor."""

    return case.step(choose_first_legal_hint_action(case))
