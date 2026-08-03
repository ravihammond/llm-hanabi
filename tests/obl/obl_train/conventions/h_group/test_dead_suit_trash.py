"""Dead-suit Trash reachability through the public HSM operation."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    STANDARD_IDENTITY_COPY_COUNTS,
    ActionKind,
    BoundaryZeroGame,
    CanonicalTransition,
    Classifier,
    EvidenceFlag,
)
from obl.obl_train.conventions.h_group.outcomes import (
    require_full_diagnostic_success,
)


class _DeadSuitScenario(NamedTuple):
    """Replay and public result after exhausting every Red 1 copy."""

    archive: h_group.HSMArchiveState
    result: h_group.HSMResult


def _game_with_initial_prefix(identities: tuple[int, ...]) -> BoundaryZeroGame:
    """Build a standard two-player deck with a controlled initial prefix."""

    deck = [
        identity
        for identity, copies in enumerate(STANDARD_IDENTITY_COPY_COUNTS)
        for _ in range(copies)
    ]
    for destination, identity in enumerate(identities):
        source = deck.index(identity, destination)
        deck[destination], deck[source] = deck[source], deck[destination]

    hand_size = 5
    dealt = 2 * hand_size
    hands = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8)
    hand_valid = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_)
    hands = hands.at[:2, :hand_size].set(
        jnp.asarray(deck[:dealt], dtype=jnp.uint8).reshape(2, hand_size)
    )
    hand_valid = hand_valid.at[:2, :hand_size].set(True)
    draw = jnp.zeros((MAX_CARDS,), dtype=jnp.uint8)
    draw_valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    draw = draw.at[: 50 - dealt].set(jnp.asarray(deck[dealt:], dtype=jnp.uint8))
    draw_valid = draw_valid.at[: 50 - dealt].set(True)
    return BoundaryZeroGame(
        num_players=jnp.asarray(2, dtype=jnp.int8),
        hand_size=jnp.asarray(hand_size, dtype=jnp.int8),
        first_player=jnp.asarray(0, dtype=jnp.int8),
        initial_hand_valid=hand_valid,
        initial_hand_identity=hands,
        draw_pile_valid=draw_valid,
        draw_pile_identity=draw,
    )


def _clue(target: int, value: int, *, color: bool = False) -> CanonicalTransition:
    """Build one public color or rank clue transition."""

    return CanonicalTransition(
        action_kind=jnp.asarray(
            ActionKind.REVEAL_COLOR if color else ActionKind.REVEAL_RANK,
            dtype=jnp.uint8,
        ),
        card_id=jnp.asarray(-1, dtype=jnp.int8),
        target_player=jnp.asarray(target, dtype=jnp.int8),
        clue_value=jnp.asarray(value, dtype=jnp.int8),
        clue_is_color=jnp.asarray(color, dtype=jnp.bool_),
    )


def _discard(card_id: int) -> CanonicalTransition:
    """Build one public discard transition for a Stable Card."""

    return CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
        card_id=jnp.asarray(card_id, dtype=jnp.int8),
        target_player=jnp.asarray(-1, dtype=jnp.int8),
        clue_value=jnp.asarray(-1, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )


@pytest.fixture(scope="module")
def dead_red_suit() -> _DeadSuitScenario:
    """Evaluate a turn after every Red 1 has entered the discard pile."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(146, dtype=jnp.uint32),
        boundary_zero_game=_game_with_initial_prefix(
            (
                0,
                4,
                10,
                15,
                20,
                0,
                3,
                1,
                2,
                5,
                0,
                6,
                7,
            )
        ),
    )
    for transition in (
        _clue(1, 0, color=True),
        _discard(5),
        _clue(1, 3),
        _discard(10),
        _clue(1, 2),
        _clue(0, 0),
        _discard(0),
    ):
        archive = h_group.record_transition(implementation, archive, transition)

    relevant_actions = (
        jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
        .at[0]
        .set(True)
        .at[19]
        .set(True)
    )
    outcome = h_group.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(7, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(7, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=relevant_actions,
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )
    result = require_full_diagnostic_success(
        outcome,
        consumer="dead-suit Trash test",
    )
    return _DeadSuitScenario(archive=archive, result=result)


def test_exhausted_predecessor_makes_every_higher_suit_identity_trash(
    dead_red_suit: _DeadSuitScenario,
) -> None:
    """Exhausting Red 1 propagates permanent unplayability through Red 2–5."""

    assert int(dead_red_suit.archive.discard_counts[7, 0]) == 3

    notes = dead_red_suit.result.card_notes
    unreachable_red = sum(1 << identity for identity in range(1, 5))
    projected_trash = int(jnp.bitwise_or.reduce(notes.trash_identity_mask))

    assert projected_trash & unreachable_red == unreachable_red
    assert int(notes.stable_card_id[0]) == 6
    assert int(notes.candidate_identity_mask[0]) == 1 << 3
    assert int(notes.trash_identity_mask[0]) == 1 << 3


def test_dead_suit_card_is_known_trash_before_chop(
    dead_red_suit: _DeadSuitScenario,
) -> None:
    """Discard classification consumes the same upward Trash reachability."""

    classification = dead_red_suit.result.action_classification

    assert bool(
        classification.semantic_evidence_mask[
            0,
            EvidenceFlag.KNOWN_TRASH_DISCARD,
        ]
    )
    assert not bool(
        classification.semantic_evidence_mask[0, EvidenceFlag.CHOP_DISCARD]
    )
    assert bool(
        classification.rule_follow_mask[Classifier.TRASH_BEFORE_CHOP, 0]
    )
    assert not bool(
        classification.rule_violation_mask[Classifier.TRASH_BEFORE_CHOP, 0]
    )
    assert bool(classification.rule_follow_mask[Classifier.EARLY_GAME, 0])
    assert not bool(
        classification.rule_violation_mask[Classifier.EARLY_GAME, 0]
    )
    assert bool(classification.final_follow_mask[0])
    assert not bool(classification.final_violation_mask[0])


def test_dead_suit_focus_is_bad_touch_and_not_save_eligible(
    dead_red_suit: _DeadSuitScenario,
) -> None:
    """An unreachable chop 5 is neither Good Touch nor a valid 5 Save."""

    classification = dead_red_suit.result.action_classification

    # Action 19 is Bob's rank-5 clue to Alice. Her untouched R5 is on chop,
    # but all Red cards became unreachable when the final R1 was discarded.
    assert int(classification.clue_focus_slot[19]) == 0
    assert not bool(jnp.any(classification.focused_meaning_mask[19]))
    assert not bool(classification.rule_follow_mask[Classifier.GOOD_TOUCH, 19])
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 19])
    assert not bool(
        classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 19]
    )
    assert not bool(classification.final_follow_mask[19])
    assert bool(classification.final_violation_mask[19])
