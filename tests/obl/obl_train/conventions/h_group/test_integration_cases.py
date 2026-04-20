"""Regression tests for the real-env H-Group fixture helpers.

These tests keep positive-path scenario setup anchored to legal standard
Hanabi decks and to the real ``HanabiEnv`` stepping surface.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    advance_until_deck_empty,
    build_legal_deck_from_prefix,
    default_layout,
    make_step_case,
    rotated_legal_deck_pairs,
    standard_legal_deck_pairs,
    validate_legal_deck_pairs,
)


def _pairs_from_cards(cards: np.ndarray) -> list[tuple[int, int]]:
    """Decode non-empty one-hot cards into ``(color, rank)`` pairs."""

    pairs = []
    for card in np.asarray(cards).reshape(-1, cards.shape[-2], cards.shape[-1]):
        if not np.any(card):
            continue
        color, rank = np.argwhere(card == 1)[0]
        pairs.append((int(color), int(rank)))
    return pairs


def _all_state_pairs(state) -> list[tuple[int, int]]:
    """Return every physical card still present in hands, deck, or discard."""

    return (
        _pairs_from_cards(np.asarray(state.player_hands))
        + _pairs_from_cards(np.asarray(state.deck))
        + _pairs_from_cards(np.asarray(state.discard_pile))
    )


def test_standard_legal_deck_builder_uses_standard_hanabi_multiplicities() -> None:
    """Fixture regression guard: the canonical deck builder must stay legal."""

    expected_counts = Counter()
    for color in range(5):
        for rank, copies in enumerate((3, 2, 2, 2, 1)):
            expected_counts[(color, rank)] = copies

    assert Counter(standard_legal_deck_pairs()) == expected_counts


def test_build_legal_deck_from_prefix_rejects_illegal_prefixes() -> None:
    """Fixture hardening: explicit prefixes should fail fast when they overuse a card."""

    layout = default_layout(2)

    with pytest.raises(ValueError, match="exceeds legal multiplicity"):
        build_legal_deck_from_prefix(layout, prefix_cards=[(0, 4), (0, 4)])


def test_validate_legal_deck_pairs_rejects_illegal_full_decks() -> None:
    """Fixture hardening: full injected decks must match the legal standard multiset."""

    layout = default_layout(3)
    illegal_deck = [(0, 0)] * 50

    with pytest.raises(ValueError, match="does not match the legal standard Hanabi card multiplicities"):
        validate_legal_deck_pairs(layout, illegal_deck)


def test_rotated_legal_deck_pairs_preserve_standard_hanabi_multiplicities() -> None:
    """Fixture regression guard: rotated legal decks must stay fully legal."""

    rotated = [tuple(card) for card in rotated_legal_deck_pairs(start_offset=11).tolist()]

    assert Counter(rotated) == Counter(standard_legal_deck_pairs())


@pytest.mark.jax
def test_make_step_case_uses_a_legal_standard_deck_by_default() -> None:
    """Positive-path cases should reconstruct the standard deck after reset."""

    case = make_step_case(num_players=3)

    assert Counter(_all_state_pairs(case.state)) == Counter(standard_legal_deck_pairs())


@pytest.mark.jax
def test_make_step_case_is_backed_by_the_real_hanabi_env() -> None:
    """Positive-path helpers should keep using ``HanabiEnv`` as the integration surface."""

    from env.hanabi import HanabiEnv

    case = make_step_case(num_players=2)

    assert isinstance(case.env, HanabiEnv)
    assert case.codec.num_moves == case.env.num_moves


@pytest.mark.jax
@pytest.mark.parametrize("num_players", [4, 5])
def test_advance_until_deck_empty_reaches_real_empty_deck_on_a_legal_deck(num_players: int) -> None:
    """Positive-path no-draw setup should drain a legal deck without synthetic state patches."""

    case = advance_until_deck_empty(make_step_case(num_players=num_players))

    assert int(np.asarray(case.state.remaining_deck_size).sum()) == 0
    assert int(case.state.num_cards_dealt) == 50
    assert int(case.state.turn) > 0
