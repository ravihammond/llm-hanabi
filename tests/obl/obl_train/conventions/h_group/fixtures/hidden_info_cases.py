"""Hidden-information fixture builders for Milestone 2 H-Group tests.

This module provides deterministic real-environment setup helpers for
Milestone 2 tests that need observation-equivalence and per-observer
visibility cases. The helpers intentionally stay below the semantic-memory
layer. They construct legal Hanabi reset states using the existing Milestone 1
real-env fixtures so later Milestone 2 tests can compare observer-safe inputs
without depending on unimplemented HSM production code.
"""

from __future__ import annotations

from dataclasses import dataclass

from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import StepCase, make_step_case

CardPair = tuple[int, int]
HandCards = tuple[tuple[CardPair, ...], ...]


@dataclass(frozen=True)
class ObservationEquivalentResetPair:
    """Two reset cases that are equivalent for one actor's observation.

    Attributes:
        actor: The seat whose observation should remain unchanged.
        case_a: The first deterministic reset case.
        case_b: The second deterministic reset case.
        varied_card_slots: The actor-owned slots whose true identities differ
            between the two cases.
    """

    actor: int
    case_a: StepCase
    case_b: StepCase
    varied_card_slots: tuple[int, ...]


@dataclass(frozen=True)
class ObserverVisibilityResetCase:
    """A deterministic reset case plus observer/card indices of interest.

    Attributes:
        case: The deterministic reset case.
        owner: The seat that owns the referenced card.
        observer: A seat that can see the referenced card directly.
        hidden_observer: The owner seat, which cannot see the card identity.
        slot: The slot of the referenced live card.
    """

    case: StepCase
    owner: int
    observer: int
    hidden_observer: int
    slot: int


def make_observation_equivalent_reset_pair(num_players: int = 2) -> ObservationEquivalentResetPair:
    """Return two legal reset cases that differ only in actor-hidden cards.

    The chosen actor is always seat 0. Both cases keep all non-actor hands
    identical, so the actor's visible information and public state match
    exactly while the actor's own hidden cards change.
    """

    if num_players == 2:
        hand_cards_a: HandCards = (
            ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
            ((0, 1), (0, 2), (2, 1), (0, 3), (4, 1)),
        )
        hand_cards_b: HandCards = (
            ((0, 1), (1, 1), (2, 1), (3, 1), (4, 1)),
            ((0, 1), (0, 2), (2, 1), (0, 3), (4, 1)),
        )
    elif num_players == 4:
        hand_cards_a = (
            ((0, 0), (1, 0), (2, 0), (3, 0)),
            ((4, 0), (0, 1), (0, 2), (2, 1)),
            ((0, 3), (4, 1), (1, 1), (3, 1)),
            ((2, 2), (4, 2), (1, 2), (3, 2)),
        )
        hand_cards_b = (
            ((0, 1), (1, 1), (2, 1), (3, 1)),
            ((4, 0), (0, 1), (0, 2), (2, 1)),
            ((0, 3), (4, 1), (1, 1), (3, 1)),
            ((2, 2), (4, 2), (1, 2), (3, 2)),
        )
    else:
        raise ValueError("Observation-equivalent reset scaffolds are currently locked to 2P and 4P.")

    return ObservationEquivalentResetPair(
        actor=0,
        case_a=make_step_case(num_players=num_players, hand_cards=hand_cards_a),
        case_b=make_step_case(num_players=num_players, hand_cards=hand_cards_b),
        varied_card_slots=tuple(range(len(hand_cards_a[0]))),
    )


def make_observer_visibility_reset_case(num_players: int = 2) -> ObserverVisibilityResetCase:
    """Return a reset case with one live card visible to one observer but hidden to its owner.

    The reset-visibility scaffold explicitly covers 2-player and 5-player
    games because the Milestone 2 implementation plan requires direct proof of
    reset-time observer separation at those table sizes. A 3-player case is
    also retained for generic observer-separation tests that benefit from an
    intermediate topology.
    """

    if num_players == 2:
        hand_cards: HandCards = (
            ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
            ((0, 1), (0, 2), (2, 1), (0, 3), (4, 1)),
        )
        owner = 1
        observer = 0
        slot = 2
    elif num_players == 3:
        hand_cards: HandCards = (
            ((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
            ((0, 1), (0, 2), (2, 1), (0, 3), (4, 1)),
            ((1, 1), (3, 1), (2, 2), (4, 2), (1, 2)),
        )
        owner = 1
        observer = 0
        slot = 2
    elif num_players == 5:
        hand_cards = (
            ((0, 0), (1, 0), (2, 0), (3, 0)),
            ((4, 0), (0, 1), (0, 2), (2, 1)),
            ((0, 3), (4, 1), (1, 1), (3, 1)),
            ((2, 2), (4, 2), (1, 2), (3, 2)),
            ((0, 4), (2, 3), (4, 3), (1, 3)),
        )
        owner = 3
        observer = 1
        slot = 1
    else:
        raise ValueError("Observer-visibility reset scaffolds are currently locked to 2P, 3P, and 5P.")

    case = make_step_case(num_players=num_players, hand_cards=hand_cards)
    return ObserverVisibilityResetCase(
        case=case,
        owner=owner,
        observer=observer,
        hidden_observer=owner,
        slot=slot,
    )
