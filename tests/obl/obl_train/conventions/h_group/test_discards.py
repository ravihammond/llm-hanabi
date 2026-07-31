"""End-to-end discard scenarios through the public HSM operation."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.outcomes import (
    require_full_diagnostic_success,
)
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    ActionKind,
    BoundaryZeroGame,
    CanonicalTransition,
    Classifier,
    EvidenceFlag,
)

_public_evaluate_hsm = h_group.evaluate_hsm


def _evaluate_hsm(*args, **kwargs) -> h_group.HSMResult:
    """Evaluate the public full-diagnostic test contract."""

    outcome = _public_evaluate_hsm(
        *args,
        output_mode=h_group.FullDiagnosticMode(),
        **kwargs,
    )
    return require_full_diagnostic_success(outcome, consumer="discard test")


def _game(dealt_identities: tuple[int, ...], num_players: int = 2) -> BoundaryZeroGame:
    """Build a standard deck with the requested initial deal."""

    deck = [
        color * 5 + rank
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]
    for destination, identity in enumerate(dealt_identities):
        source = deck.index(identity, destination)
        deck[destination], deck[source] = deck[source], deck[destination]

    hand_size = 5 if num_players <= 3 else 4
    dealt = num_players * hand_size
    hands = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8)
    valid_hands = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_)
    hands = hands.at[:num_players, :hand_size].set(
        jnp.asarray(deck[:dealt], dtype=jnp.uint8).reshape(num_players, hand_size)
    )
    valid_hands = valid_hands.at[:num_players, :hand_size].set(True)
    draw = jnp.zeros((MAX_CARDS,), dtype=jnp.uint8)
    valid_draw = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    draw = draw.at[: 50 - dealt].set(jnp.asarray(deck[dealt:], dtype=jnp.uint8))
    valid_draw = valid_draw.at[: 50 - dealt].set(True)
    return BoundaryZeroGame(
        num_players=jnp.asarray(num_players, dtype=jnp.int8),
        hand_size=jnp.asarray(hand_size, dtype=jnp.int8),
        first_player=jnp.asarray(0, dtype=jnp.int8),
        initial_hand_valid=valid_hands,
        initial_hand_identity=hands,
        draw_pile_valid=valid_draw,
        draw_pile_identity=draw,
    )


def _clue(target: int, value: int, *, color: bool = False) -> CanonicalTransition:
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


def _play(card_id: int) -> CanonicalTransition:
    return CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.PLAY, dtype=jnp.uint8),
        card_id=jnp.asarray(card_id, dtype=jnp.int8),
        target_player=jnp.asarray(-1, dtype=jnp.int8),
        clue_value=jnp.asarray(-1, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )


def _discard(card_id: int) -> CanonicalTransition:
    return CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.DISCARD, dtype=jnp.uint8),
        card_id=jnp.asarray(card_id, dtype=jnp.int8),
        target_player=jnp.asarray(-1, dtype=jnp.int8),
        clue_value=jnp.asarray(-1, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )


def _archive_with_untouched_known_trash() -> h_group.HSMArchiveState:
    """Build a turn where negative clues identify untouched Trash."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                0,
                0,
                10,
                20,
                1,
                5,
                15,
                2,
                7,
                12,
                6,
                17,
                2,
                22,
                3,
                8,
                4,
                13,
                5,
                18,
                11,
            )
        ),
    )
    for transition in (
        _play(1),
        _play(5),
        _play(2),
        _play(6),
        _play(3),
        _clue(0, 1),
        _play(4),
        _clue(0, 2),
        _play(10),
        _clue(0, 3),
        _play(12),
        _clue(0, 4),
    ):
        archive = h_group.record_transition(implementation, archive, transition)
    return archive


def test_untouched_known_trash_does_not_become_or_move_chop() -> None:
    """Negative information can identify Trash without assigning it chop."""

    implementation = h_group.ArchiveReplaySpine()
    archive = _archive_with_untouched_known_trash()
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[:5].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(12, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(12, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    evidence = result.action_classification.semantic_evidence_mask
    chop_slots = jnp.where(evidence[:, EvidenceFlag.CHOP_DISCARD])[0].tolist()

    assert bool(evidence[0, EvidenceFlag.KNOWN_TRASH_DISCARD])
    assert not bool(evidence[0, EvidenceFlag.CHOP_DISCARD])
    assert len(chop_slots) == 1
    assert chop_slots[0] != 0


def test_untouched_known_trash_discard_does_not_end_early_game() -> None:
    """Action-time Trash knowledge keeps the next turn in Early Game."""

    implementation = h_group.ArchiveReplaySpine()
    archive = _archive_with_untouched_known_trash()
    archive = h_group.record_transition(implementation, archive, _discard(0))
    only_discard = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[0].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(13, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(13, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=only_discard,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert bool(classification.rule_follow_mask[Classifier.TRASH_BEFORE_CHOP, 0])
    assert bool(classification.rule_follow_mask[Classifier.EARLY_GAME, 0])


def test_every_known_trash_card_precedes_chop_without_becoming_chop() -> None:
    """Known Trash targets are equal and leave the ordinary chop unchanged."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 6, 7, 8, 9, 0, 0, 11, 12, 13)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 1))
    archive = h_group.record_transition(
        implementation, archive, _clue(1, 0, color=True)
    )
    archive = h_group.record_transition(implementation, archive, _clue(0, 1))
    archive = h_group.record_transition(implementation, archive, _play(0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[:5].set(True).at[10].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(5, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(5, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert classification.rule_follow_mask[
        Classifier.TRASH_BEFORE_CHOP, :2
    ].tolist() == [True, True]
    assert classification.rule_violation_mask[
        Classifier.TRASH_BEFORE_CHOP, 2:5
    ].tolist() == [True, True, True]
    assert classification.rule_follow_mask[Classifier.EARLY_GAME, :2].tolist() == [
        True,
        True,
    ]
    assert bool(classification.final_follow_mask[0])
    assert bool(classification.final_follow_mask[10])
    assert classification.semantic_evidence_mask[
        :2, EvidenceFlag.KNOWN_TRASH_DISCARD
    ].tolist() == [True, True]
    assert bool(classification.semantic_evidence_mask[2, EvidenceFlag.CHOP_DISCARD])
    assert not bool(classification.semantic_evidence_mask[0, EvidenceFlag.CHOP_DISCARD])


def test_duplicate_clued_copy_is_known_trash_before_chop() -> None:
    """Good Touch duplication makes an exactly known card a Trash target."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game((3, 5, 6, 7, 8, 3, 10, 11, 12, 13)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 3))
    archive = h_group.record_transition(implementation, archive, _clue(0, 3))
    archive = h_group.record_transition(
        implementation, archive, _clue(1, 0, color=True)
    )
    archive = h_group.record_transition(
        implementation, archive, _clue(0, 0, color=True)
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[0].set(True).at[1].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(4, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert bool(
        classification.semantic_evidence_mask[0, EvidenceFlag.KNOWN_TRASH_DISCARD]
    )
    assert bool(classification.rule_follow_mask[Classifier.TRASH_BEFORE_CHOP, 0])
    assert bool(classification.rule_violation_mask[Classifier.TRASH_BEFORE_CHOP, 1])


def test_early_game_chop_discard_violates_while_play_clue_remains() -> None:
    """A qualifying clue vetoes the otherwise-correct opening chop discard."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game((5, 6, 7, 8, 9, 0, 11, 12, 13, 14)),
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[0].set(True).at[10].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert bool(classification.rule_follow_mask[Classifier.TRASH_BEFORE_CHOP, 0])
    assert bool(classification.rule_violation_mask[Classifier.EARLY_GAME, 0])
    assert bool(classification.final_violation_mask[0])
    assert not bool(classification.final_follow_mask[0])
    assert bool(classification.semantic_evidence_mask[0, EvidenceFlag.CHOP_DISCARD])


def test_early_game_chop_discard_violates_while_save_clue_remains() -> None:
    """A surviving 5 Save vetoes the opening chop discard."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game((5, 6, 7, 8, 9, 4, 11, 12, 13, 14)),
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[0].set(True).at[19].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert bool(classification.final_follow_mask[19])
    assert bool(classification.rule_violation_mask[Classifier.EARLY_GAME, 0])
    assert bool(classification.final_violation_mask[0])


def test_chop_discard_follows_without_a_clue_and_ends_early_game() -> None:
    """The first non-Trash chop discard closes the opening period."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game((5, 6, 7, 8, 9, 10, 11, 12, 13, 14)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 4))
    only_discard = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[0].set(True)

    action_time = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=only_discard,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    assert bool(
        action_time.action_classification.rule_follow_mask[Classifier.EARLY_GAME, 0]
    )
    assert bool(action_time.action_classification.final_follow_mask[0])

    archive = h_group.record_transition(implementation, archive, _discard(5))
    later = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=only_discard,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert not bool(
        later.action_classification.rule_follow_mask[Classifier.EARLY_GAME, 0]
    )
    assert not bool(
        later.action_classification.rule_violation_mask[Classifier.EARLY_GAME, 0]
    )


def test_tempo_clue_does_not_block_early_game_chop_discard() -> None:
    """A surviving Tempo Play clue is excluded from remaining opening clues."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game((5, 6, 7, 8, 9, 1, 2, 0, 3, 4)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[0].set(True).at[15].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert bool(classification.final_follow_mask[15])
    assert bool(classification.semantic_evidence_mask[15, EvidenceFlag.TEMPO])
    assert bool(classification.rule_follow_mask[Classifier.EARLY_GAME, 0])
    assert bool(classification.final_follow_mask[0])


def test_trash_and_chop_preserve_stable_card_ids_after_compaction() -> None:
    """Discard and draw preserve Stable Card IDs and their semantic notes."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 6, 7, 8, 9, 0, 0, 11, 12, 13)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 1))
    archive = h_group.record_transition(
        implementation, archive, _clue(1, 0, color=True)
    )
    archive = h_group.record_transition(implementation, archive, _clue(0, 1))
    archive = h_group.record_transition(implementation, archive, _play(0))
    archive = h_group.record_transition(implementation, archive, _discard(5))
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[:5].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(7, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(7, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert int(result.card_notes.stable_card_id[0]) == 6
    assert bool(
        classification.semantic_evidence_mask[0, EvidenceFlag.KNOWN_TRASH_DISCARD]
    )
    assert int(result.card_notes.stable_card_id[1]) == 7
    assert bool(classification.semantic_evidence_mask[1, EvidenceFlag.CHOP_DISCARD])
    assert bool(classification.rule_follow_mask[Classifier.EARLY_GAME, 0])


def test_later_reveal_and_draw_do_not_rewrite_discard_classification() -> None:
    """Hindsight evidence cannot forgive or alter an action-time discard row."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 6, 7, 8, 9, 0, 0, 11, 12, 13)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 1))
    archive = h_group.record_transition(
        implementation, archive, _clue(1, 0, color=True)
    )
    archive = h_group.record_transition(implementation, archive, _clue(0, 1))
    archive = h_group.record_transition(implementation, archive, _play(0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[:5].set(True)

    def evaluate(evidence_boundary: int) -> h_group.HSMResult:
        return _evaluate_hsm(
            implementation,
            archive,
            target_boundary=jnp.asarray(5, dtype=jnp.int16),
            evidence_boundary=jnp.asarray(evidence_boundary, dtype=jnp.int16),
            perspective_player=jnp.asarray(1, dtype=jnp.int8),
            action_count=jnp.asarray(21, dtype=jnp.int8),
            noop_action_id=jnp.asarray(20, dtype=jnp.int8),
            legal_action_mask=legal,
            semantic_profile=h_group.semantic_profile_from_config({}),
        )

    action_time = evaluate(5)
    archive = h_group.record_transition(implementation, archive, _discard(5))
    hindsight = evaluate(6)

    assert (
        action_time.action_classification.rule_follow_mask.tolist()
        == hindsight.action_classification.rule_follow_mask.tolist()
    )
    assert (
        action_time.action_classification.rule_violation_mask.tolist()
        == hindsight.action_classification.rule_violation_mask.tolist()
    )
    assert (
        action_time.action_classification.semantic_evidence_mask.tolist()
        == hindsight.action_classification.semantic_evidence_mask.tolist()
    )


@pytest.mark.parametrize("num_players", (2, 3, 4, 5))
def test_chop_discard_uses_every_standard_hand_geometry(num_players: int) -> None:
    """The canonical oldest-slot chop is stable across all player counts."""

    deck = tuple(
        color * 5 + rank
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    )
    hand_size = 5 if num_players <= 3 else 4
    action_count = 2 * hand_size + 10 * (num_players - 1) + 1
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game(
            deck[: num_players * hand_size], num_players=num_players
        ),
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[:hand_size].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(action_count, dtype=jnp.int8),
        noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert bool(classification.rule_follow_mask[Classifier.TRASH_BEFORE_CHOP, 0])
    assert bool(classification.rule_follow_mask[Classifier.EARLY_GAME, 0])
    assert bool(classification.semantic_evidence_mask[0, EvidenceFlag.CHOP_DISCARD])
    assert not bool(
        jnp.any(
            classification.semantic_evidence_mask[
                1:hand_size, EvidenceFlag.CHOP_DISCARD
            ]
        )
    )


def test_fully_clued_hand_makes_every_legal_discard_violate() -> None:
    """A hand with every card touched has no permitted discard target."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 5, 10, 15, 20, 1, 6, 11, 16, 21)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 1))
    archive = h_group.record_transition(implementation, archive, _clue(0, 0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[:5].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert not bool(
        jnp.any(classification.rule_follow_mask[Classifier.TRASH_BEFORE_CHOP, :5])
    )
    assert bool(
        jnp.all(classification.rule_violation_mask[Classifier.TRASH_BEFORE_CHOP, :5])
    )
    assert bool(jnp.all(classification.final_violation_mask[:5]))
    assert not bool(jnp.any(classification.final_follow_mask[:5]))
    assert not bool(
        jnp.any(classification.semantic_evidence_mask[:5, EvidenceFlag.CHOP_DISCARD])
    )
