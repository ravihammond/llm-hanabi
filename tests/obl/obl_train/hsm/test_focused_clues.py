"""End-to-end focused-clue scenarios through the public HSM operation."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from obl.obl_train import hsm
from obl.obl_train.hsm.contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
    BoundaryZeroGame,
    CanonicalTransition,
    ActionKind,
)


def _game(
    dealt_identities: tuple[int, ...], num_players: int = 2
) -> BoundaryZeroGame:
    """Build a valid standard deck with the requested initial deal."""

    deck = [
        color * 5 + rank
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]
    for destination, identity in enumerate(dealt_identities):
        source = deck.index(identity, destination)
        deck[destination], deck[source] = deck[source], deck[destination]

    hands = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8)
    valid_hands = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_)
    hand_size = 5 if num_players <= 3 else 4
    for player in range(num_players):
        start = player * hand_size
        hands = hands.at[player, :hand_size].set(
            jnp.asarray(deck[start : start + hand_size], dtype=jnp.uint8)
        )
        valid_hands = valid_hands.at[player, :hand_size].set(True)

    draw = jnp.zeros((MAX_CARDS,), dtype=jnp.uint8)
    valid_draw = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    dealt = num_players * hand_size
    draw = draw.at[: 50 - dealt].set(
        jnp.asarray(deck[dealt:], dtype=jnp.uint8)
    )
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


def _evaluate(game: BoundaryZeroGame, action_id: int) -> hsm.HSMResult:
    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[action_id].set(True)
    return hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=hsm.semantic_profile_from_config({}),
    )


def _clue(target: int, rank: int) -> CanonicalTransition:
    return CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.REVEAL_RANK, dtype=jnp.uint8),
        card_id=jnp.asarray(-1, dtype=jnp.int8),
        target_player=jnp.asarray(target, dtype=jnp.int8),
        clue_value=jnp.asarray(rank, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )


def _color_clue(target: int, color: int) -> CanonicalTransition:
    return CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
        card_id=jnp.asarray(-1, dtype=jnp.int8),
        target_player=jnp.asarray(target, dtype=jnp.int8),
        clue_value=jnp.asarray(color, dtype=jnp.int8),
        clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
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


def test_immediate_play_clue_is_classified_and_projected() -> None:
    """A clue focused on a currently playable card has one ready Play meaning."""

    # Action 15 is a rank-1 clue from player 0 to player 1. It touches only
    # player 1's slot 2, whose color-1 rank-1 card is immediately playable.
    result = _evaluate(_game((5, 6, 7, 8, 9, 1, 2, 5, 3, 4)), 15)
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[15, FocusedMeaning.PLAY])
    assert not bool(classification.focused_meaning_mask[15, FocusedMeaning.FIVE_SAVE])
    assert bool(classification.semantic_evidence_mask[15, EvidenceFlag.PLAY_READY])
    assert bool(classification.rule_follow_mask[Classifier.FOCUSED_CLUE, 15])
    assert bool(classification.rule_follow_mask[Classifier.GOOD_TOUCH, 15])
    assert bool(classification.final_follow_mask[15])
    assert not bool(classification.final_violation_mask[15])


@pytest.mark.parametrize(
    ("num_players", "dealt_identities"),
    (
        (2, (5, 6, 7, 8, 9, 0, 10, 11, 12, 13)),
        (3, (5, 6, 7, 8, 9, 0, 10, 11, 12, 13, 15, 16, 17, 18, 19)),
        (4, (5, 6, 7, 8, 0, 10, 11, 12, 15, 16, 17, 18, 20, 21, 22, 23)),
        (
            5,
            (
                5,
                6,
                7,
                8,
                0,
                10,
                11,
                12,
                15,
                16,
                17,
                18,
                20,
                21,
                22,
                23,
                1,
                2,
                3,
                4,
            ),
        ),
    ),
)
def test_immediate_focused_play_uses_every_standard_action_geometry(
    num_players: int,
    dealt_identities: tuple[int, ...],
) -> None:
    """Focused Play classifies the first relative recipient in every topology."""

    hand_size = 5 if num_players <= 3 else 4
    action_count = 2 * hand_size + 10 * (num_players - 1) + 1
    action_id = 2 * hand_size
    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game(dealt_identities, num_players=num_players),
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[action_id].set(True)

    result = hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(action_count, dtype=jnp.int8),
        noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=hsm.semantic_profile_from_config({}),
    )

    assert bool(
        result.action_classification.focused_meaning_mask[
            action_id, FocusedMeaning.PLAY
        ]
    )
    assert bool(result.action_classification.final_follow_mask[action_id])


def test_five_save_is_a_peer_focused_meaning() -> None:
    """An unplayable chop 5 is saved only by its rank-5 clue."""

    # Player 1's slot 0 is the only 5 and therefore becomes clue focus/chop.
    result = _evaluate(_game((5, 6, 7, 8, 9, 4, 5, 6, 7, 8)), 19)
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[19, FocusedMeaning.FIVE_SAVE])
    assert not bool(classification.focused_meaning_mask[19, FocusedMeaning.PLAY])
    assert bool(classification.rule_follow_mask[Classifier.FOCUSED_CLUE, 19])
    assert bool(classification.final_follow_mask[19])


def test_waiting_play_projects_one_ordered_prerequisite() -> None:
    """A higher-rank Play uses one previously grounded lower-rank prerequisite."""

    game = _game(
        (10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 20, 21, 22, 23, 24),
        num_players=3,
    )
    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    archive = hsm.record_transition(implementation, archive, _clue(1, 0))
    archive = hsm.record_transition(implementation, archive, _clue(2, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[26].set(True)

    result = hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=hsm.semantic_profile_from_config({}),
    )

    assert bool(result.action_classification.focused_meaning_mask[26, FocusedMeaning.PLAY])
    assert bool(result.action_classification.semantic_evidence_mask[26, EvidenceFlag.PLAY_WAITING])
    assert bool(result.play_connections.valid[0])
    assert int(result.play_connections.focus_card_id[0]) == 6
    assert int(result.play_connections.prerequisite_count[0]) == 1
    assert int(result.play_connections.prerequisite_card_ids[0, 0]) == 5


def test_recorded_clue_projects_focused_play_into_recipient_card_notes() -> None:
    """Chronological replay retains a clue's accepted meaning on its focus card."""

    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 1, 2, 5, 3, 4)),
    )
    archive = hsm.record_transition(implementation, archive, _clue(1, 0))
    result = hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=hsm.semantic_profile_from_config({}),
    )

    playable_rank_mask = sum(1 << identity for identity in range(0, 25, 5))
    assert int(result.card_notes.play_identity_mask[2]) == playable_rank_mask
    assert int(result.card_notes.ready_play_identity_mask[2]) == playable_rank_mask
    assert int(result.card_notes.good_touch_identity_mask[2]) == playable_rank_mask


def test_recorded_clue_focus_prefers_chop_among_multiple_new_cards() -> None:
    """The chronological focus rule chooses chop before the leftmost new card."""

    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 0, 5, 1, 6, 2)),
    )
    archive = hsm.record_transition(implementation, archive, _color_clue(1, 0))
    result = hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=hsm.semantic_profile_from_config({}),
    )

    assert int(result.card_notes.play_identity_mask[0]) == 1
    assert int(result.card_notes.play_identity_mask[2]) == 0


def test_critical_two_uses_critical_save_instead_of_ordinary_two_save() -> None:
    """Once one 2 is discarded, its peer is protected as Critical Save."""

    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 2, 3, 4, 5, 1, 1, 10, 6, 7)),
    )
    archive = hsm.record_transition(implementation, archive, _color_clue(1, 2))
    archive = hsm.record_transition(implementation, archive, _discard(5))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[16].set(True)
    result = hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=hsm.semantic_profile_from_config({}),
    )
    meanings = result.action_classification.focused_meaning_mask[16]

    assert bool(meanings[FocusedMeaning.CRITICAL_SAVE])
    assert not bool(meanings[FocusedMeaning.TWO_SAVE])
    assert bool(result.action_classification.final_follow_mask[16])


def test_recorded_rank_two_clue_retains_play_or_save_ambiguity() -> None:
    """The receiver keeps peer Play and 2 Save identities until evidence resolves them."""

    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 5, 7, 8, 9, 6, 10, 12, 13, 14)),
    )
    archive = hsm.record_transition(implementation, archive, _play(0))
    archive = hsm.record_transition(implementation, archive, _color_clue(0, 1))
    archive = hsm.record_transition(implementation, archive, _clue(1, 1))

    result = hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(3, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(3, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=hsm.semantic_profile_from_config({}),
    )

    assert int(result.card_notes.ready_play_identity_mask[0]) & (1 << 1)
    assert int(result.card_notes.two_save_identity_mask[0]) & (1 << 6)
    assert int(result.card_notes.play_identity_mask[0]) & (1 << 1)
    assert int(result.card_notes.good_touch_identity_mask[0]) & (
        (1 << 1) | (1 << 6)
    )


def test_known_trash_side_touch_is_retained_without_future_play_promise() -> None:
    """A mixed clue accepts known Trash beside its ready Play focus."""

    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 1, 5, 0, 6, 10, 11, 12, 13, 14)),
    )
    archive = hsm.record_transition(implementation, archive, _play(0))
    archive = hsm.record_transition(implementation, archive, _color_clue(0, 0))
    result = hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=hsm.semantic_profile_from_config({}),
    )

    assert int(result.card_notes.ready_play_identity_mask[0]) == 1 << 1
    assert int(result.card_notes.trash_identity_mask[2]) == 1
    assert int(result.card_notes.good_touch_identity_mask[2]) == 0


def test_good_touch_rejects_side_card_without_prior_future_play_support() -> None:
    """A clue's own acceptance cannot manufacture support for a new side touch."""

    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 4, 5, 2, 0, 6)),
    )
    archive = hsm.record_transition(implementation, archive, _clue(1, 4))
    archive = hsm.record_transition(implementation, archive, _color_clue(0, 2))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[10].set(True)

    # Color red leaves the untouched slot 1 as chop, focuses the last new card
    # (the playable red 1), and also newly touches a red 3. No red 2 has
    # previously been obtained, so the red 3 has no independently supported
    # future-play path at the pre-clue boundary.
    result = hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=hsm.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[10, FocusedMeaning.PLAY])
    assert bool(classification.rule_follow_mask[Classifier.FOCUSED_CLUE, 10])
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 10])
    assert not bool(classification.final_follow_mask[10])
    assert bool(classification.final_violation_mask[10])


def test_tempo_is_default_legal_but_enabled_mcvp_rejects_it() -> None:
    """A pure re-touch Play is Tempo metadata and adds no new clue value."""

    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 0, 1, 2, 3, 4)),
    )
    archive = hsm.record_transition(implementation, archive, _clue(1, 0))
    archive = hsm.record_transition(implementation, archive, _clue(0, 0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[15].set(True)

    def evaluate(mcvp_enabled: bool) -> hsm.HSMResult:
        return hsm.evaluate_hsm(
            implementation,
            archive,
            target_boundary=jnp.asarray(2, dtype=jnp.int16),
            evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
            perspective_player=jnp.asarray(0, dtype=jnp.int8),
            action_count=jnp.asarray(21, dtype=jnp.int8),
            noop_action_id=jnp.asarray(20, dtype=jnp.int8),
            legal_action_mask=legal,
            semantic_profile=hsm.semantic_profile_from_config(
                {"HSM_ENABLE_MCVP": mcvp_enabled}
            ),
        )

    default = evaluate(False).action_classification
    enabled = evaluate(True).action_classification
    assert bool(default.semantic_evidence_mask[15, EvidenceFlag.TEMPO])
    assert bool(default.final_follow_mask[15])
    assert not bool(default.rule_follow_mask[Classifier.MCVP, 15])
    assert not bool(default.rule_violation_mask[Classifier.MCVP, 15])
    assert bool(enabled.rule_violation_mask[Classifier.MCVP, 15])
    assert bool(enabled.final_violation_mask[15])


def test_save_principle_neutralizes_bad_good_touch_for_urgent_chop_save() -> None:
    """An urgent 5 Save survives an unsupported newly touched side 5."""

    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 1, 2, 3, 5, 6, 6, 4, 9, 10)),
    )
    archive = hsm.record_transition(implementation, archive, _color_clue(1, 2))
    archive = hsm.record_transition(implementation, archive, _discard(5))
    archive = hsm.record_transition(implementation, archive, _color_clue(1, 2))
    archive = hsm.record_transition(implementation, archive, _discard(6))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[19].set(True)
    result = hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(4, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=hsm.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[19, FocusedMeaning.FIVE_SAVE])
    assert not bool(classification.rule_follow_mask[Classifier.GOOD_TOUCH, 19])
    assert not bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 19])
    assert bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 19])
    assert bool(
        classification.semantic_evidence_mask[
            19, EvidenceFlag.SAVE_PRINCIPLE_APPLIED
        ]
    )
    assert bool(classification.final_follow_mask[19])


def test_save_principle_does_not_override_when_known_trash_is_discard_target() -> None:
    """A protected chop is not urgent while the recipient can discard known Trash."""

    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 5, 6, 7, 8, 0, 9, 24, 6, 7)),
    )
    archive = hsm.record_transition(implementation, archive, _clue(1, 0))
    archive = hsm.record_transition(implementation, archive, _color_clue(0, 1))
    archive = hsm.record_transition(implementation, archive, _color_clue(1, 0))
    archive = hsm.record_transition(implementation, archive, _clue(0, 1))
    archive = hsm.record_transition(implementation, archive, _play(0))
    archive = hsm.record_transition(implementation, archive, _color_clue(0, 1))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[19].set(True)

    result = hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(6, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(6, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=hsm.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[19, FocusedMeaning.FIVE_SAVE])
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 19])
    assert not bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 19])
    assert bool(classification.final_violation_mask[19])


def test_save_principle_requires_playable_chop_to_be_unique_to_giver() -> None:
    """A second visible playable copy removes the emergency Play protection."""

    game = _game(
        (10, 11, 12, 13, 14, 0, 2, 5, 6, 7, 0, 15, 16, 17, 18),
        num_players=3,
    )
    implementation = hsm.ArchiveReplaySpine()
    archive = hsm.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[10].set(True)

    # The red clue focuses player 1's chop red 1 and newly touches an
    # unsupported red 3. Player 2 visibly holds the other red 1, so the focus
    # is not a unique playable card protected by Save Principle.
    result = hsm.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=hsm.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[10, FocusedMeaning.PLAY])
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 10])
    assert not bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 10])
    assert bool(classification.final_violation_mask[10])
