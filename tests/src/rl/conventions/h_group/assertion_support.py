"""Read named current card facts without calculating convention expectations.

This host-only support selects supplied arrays. It never calls a deduction
producer, initializes a tracker or imports JAX.
"""

import numpy as np

_WORD_FIELDS = {
    "grounded": "grounded_masks", "support": "support_masks",
    "good_touch": "good_touch_masks", "duplicated": "duplicated_masks",
}
_ROLE_FIELDS = {
    "play": 0, "prompt": 1, "finesse": 2,
    "five_save": 3, "two_save": 4, "critical_save": 5,
}
_READY_FIELDS = {"ready_play": 0, "ready_prompt": 1, "ready_finesse": 2}


def identity_names(word: int) -> tuple[str, ...]:
    """Decode a supplied identity word without calculating its possibilities.

    Args:
        word: The low25 identity bits in Red, Yellow, Green, White, Blue order.

    Returns:
        Identity names in color then rank order, or an empty tuple.

    Raises:
        ValueError: The word contains bits outside the identity palette.
    """
    # These labels describe existing bits only. They never decide which bits
    # should be present or call the producer whose result a test checks.
    if not 0 <= word < 1 << 25:
        raise ValueError("Identity words contain only the low25 bits")
    return tuple(f"{'RYGWB'[identity // 5]}{identity % 5 + 1}"
                 for identity in range(25) if word & (1 << identity))


def card_location(state, card_id: int, *, game: int = 0) -> tuple[int, int]:
    """Find one held original in its current owner and hand position.

    Args:
        state: Current tracker or declared component with batched stable IDs.
        card_id: Nonnegative original card ID, independent of its current slot.
        game: Independent game row containing that original.

    Returns:
        The original card's current owner and slot.

    Raises:
        ValueError: The game is invalid or the original is absent or repeated.
    """
    # A replacement has its own ID, and each game has its own registry. Never
    # infer either coordinate from a card's numeric value or original deal.
    cards = np.asarray(state.hand_card_ids)
    if not 0 <= game < cards.shape[0] or card_id < 0:
        raise ValueError(f"Invalid game {game} or original card {card_id}")
    locations = np.argwhere(cards[game] == card_id)
    if locations.shape != (1, 2):
        raise ValueError(f"Game {game}: original card {card_id} must be held exactly once")
    return tuple(map(int, locations[0]))


def _read_fact(state, index, card_id, name):
    """Read one requested field without constructing unrelated facts.

    Args:
        state: Supplied current tracker arrays.
        index: Game, observer, current owner and current slot.
        card_id: Original stable ID selecting the shared literal ledger.
        name: Named literal, identity, role or response fact.

    Returns:
        The stored Python integer or Boolean, without any deduction.

    Raises:
        ValueError: The caller names an unsupported fact.
    """
    # Literal records follow original IDs. Prepared facts follow current slots
    # and observer scopes; keep those two forms of indexing distinct.
    if name == "literal":
        return int(state.literal_masks[index[0], card_id])
    if name == "positive":
        return bool(state.literal_positive[index[0], card_id])
    if name in _WORD_FIELDS:
        return int(getattr(state.ready, _WORD_FIELDS[name])[index])
    if name in _ROLE_FIELDS:
        return int(state.ready.role_masks[index + (_ROLE_FIELDS[name],)])
    if name in _READY_FIELDS:
        return int(state.ready.ready_masks[index + (_READY_FIELDS[name],)])
    if name == "condition":
        return bool(state.ready.condition_flags[index])
    if name == "required":
        return int(state.ready.required_masks[index[:-1]])
    raise ValueError(f"Unknown card fact {name!r}")


def assert_card_facts(state, observer, card_id, *, game=0, **expected):
    """Compare only named expected facts for one observer's held original.

    Args:
        state: Current tracker or explicitly declared component arrays.
        observer: Physical observer whose prepared knowledge is inspected.
        card_id: Original stable ID, independent of current hand position.
        game: Independent game containing the original.
        **expected: Independently specified literal, identity, role or reply facts.

    Raises:
        AssertionError: A stored fact differs from its independently stated value.
        ValueError: The original, observer or named fact is invalid.
    """
    # Resolve the original once, then read only what the test consumes. An
    # identity note never supplies a role or play permission by implication.
    owner, slot = card_location(state, card_id, game=game)
    if not 0 <= observer < state.ready.support_masks.shape[1]:
        raise ValueError(f"Invalid observer {observer}")
    index = (game, observer, owner, slot)
    for name, wanted in expected.items():
        actual = _read_fact(state, index, card_id, name)
        values = ((wanted, actual) if name in ("positive", "condition") else
                  (identity_names(int(wanted)), identity_names(int(actual))))
        assert actual == wanted, (
            f"Game {game}, observer {observer}, card {card_id} "
            f"(owner {owner}, slot {slot}): {name}: expected {values[0]!r}, got {values[1]!r}")
