"""End-to-end focused-clue scenarios through the public HSM operation."""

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
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
    GroundedRepair,
    ObligationKind,
    BoundaryZeroGame,
    CanonicalTransition,
    ActionKind,
)

_public_evaluate_hsm = h_group.evaluate_hsm


def _evaluate_hsm(*args, **kwargs) -> h_group.HSMResult:
    """Evaluate the public full-diagnostic test contract."""

    outcome = _public_evaluate_hsm(
        *args,
        output_mode=h_group.FullDiagnosticMode(),
        **kwargs,
    )
    return require_full_diagnostic_success(outcome, consumer="focused-clue test")


def _game(dealt_identities: tuple[int, ...], num_players: int = 2) -> BoundaryZeroGame:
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


def _evaluate(game: BoundaryZeroGame, action_id: int) -> h_group.HSMResult:
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[action_id].set(True)
    return _evaluate_hsm(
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
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game(dealt_identities, num_players=num_players),
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[action_id].set(True)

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
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _clue(2, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[26].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert bool(
        result.action_classification.focused_meaning_mask[26, FocusedMeaning.PLAY]
    )
    assert bool(
        result.action_classification.semantic_evidence_mask[
            26, EvidenceFlag.PLAY_WAITING
        ]
    )
    assert bool(result.play_connections.valid[0])
    assert int(result.play_connections.focus_card_id[0]) == 6
    assert int(result.play_connections.prerequisite_count[0]) == 1
    assert int(result.play_connections.prerequisite_card_ids[0, 0]) == 5
    assert bool(result.obligations.valid[0])
    assert int(result.obligations.kind[0]) == int(ObligationKind.PROMPT)
    assert int(result.obligations.owner_player[0]) == 1
    assert int(result.obligations.focus_card_id[0]) == 6
    assert int(result.obligations.candidate_count[0]) == 1
    assert int(result.obligations.candidate_card_ids[0, 0]) == 5


def test_public_full_diagnostic_preserves_correlated_waiting_play_rows() -> None:
    """One source choice cannot union incompatible diagnosis payload rows."""

    game = _game(
        (10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 20, 21, 22, 23, 24),
        num_players=3,
    )
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _clue(2, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[26].set(True)

    outcome = _public_evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )

    assert bool(outcome.success_valid)
    diagnoses = outcome.success.diagnoses
    assert int(diagnoses.count) == 2
    trusted = int(jnp.argmin(diagnoses.relaxed_sources.count[:2]))
    untrusted = 1 - trusted

    assert int(jnp.sum(diagnoses.play_connections.valid[trusted])) == 2
    assert int(jnp.sum(diagnoses.play_connections.valid[untrusted])) == 1
    assert int(jnp.sum(diagnoses.obligations.valid[trusted])) == 1
    assert int(jnp.sum(diagnoses.obligations.valid[untrusted])) == 1
    assert bool(diagnoses.action_classification.final_follow_mask[trusted, 26])
    assert bool(diagnoses.action_classification.final_follow_mask[untrusted, 26])
    assert not bool(
        jnp.array_equal(
            diagnoses.semantic_output_active[trusted],
            diagnoses.semantic_output_active[untrusted],
        )
    )
    assert (
        diagnoses.card_notes.valid[trusted].tolist()
        == diagnoses.card_notes.valid[untrusted].tolist()
    )

    consensus = outcome.success.consensus
    assert int(jnp.sum(consensus.play_connections.valid)) == 1
    assert int(jnp.sum(consensus.obligations.valid)) == 1
    assert bool(consensus.action_classification.final_follow_mask[26])
    assert not bool(consensus.action_classification.final_violation_mask[26])
    assert jnp.all(
        jnp.where(
            consensus.play_connections.valid,
            diagnoses.play_connections.valid[trusted]
            & diagnoses.play_connections.valid[untrusted],
            True,
        )
    )


def test_waiting_play_is_independent_of_actor_hidden_card_truth() -> None:
    """Observer-equivalent hidden hands cannot change clue classification."""

    def evaluate(actor_hidden_rank_one: int) -> h_group.HSMResult:
        implementation = h_group.ArchiveReplaySpine()
        archive = h_group.initialize_archive(
            implementation,
            generation_id=jnp.asarray(130, dtype=jnp.uint32),
            boundary_zero_game=_game(
                (
                    actor_hidden_rank_one,
                    1,
                    2,
                    3,
                    4,
                    6,
                    9,
                    10,
                    11,
                    12,
                )
            ),
        )
        # Both histories expose the same literal clues and touched slots to
        # player 0. Only the hidden color of their rank-1 card differs.
        archive = h_group.record_transition(implementation, archive, _clue(1, 4))
        archive = h_group.record_transition(implementation, archive, _clue(0, 0))
        legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[16].set(True)
        return _evaluate_hsm(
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

    green_rank_one = evaluate(5).action_classification
    red_rank_one = evaluate(0).action_classification

    assert (
        green_rank_one.final_follow_mask.tolist()
        == red_rank_one.final_follow_mask.tolist()
    )
    assert (
        green_rank_one.final_violation_mask.tolist()
        == red_rank_one.final_violation_mask.tolist()
    )
    assert (
        green_rank_one.focused_meaning_mask.tolist()
        == red_rank_one.focused_meaning_mask.tolist()
    )


def test_play_or_save_ambiguity_cannot_license_a_waiting_play() -> None:
    """A protected ambiguous card is not a concrete Play prerequisite."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((5, 4, 0, 2, 3, 6, 7, 10, 11, 12)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 1))
    archive = h_group.record_transition(implementation, archive, _clue(0, 4))
    archive = h_group.record_transition(implementation, archive, _play(0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[17].set(True)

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

    assert not bool(classification.focused_meaning_mask[17, FocusedMeaning.PLAY])
    assert not bool(
        classification.semantic_evidence_mask[17, EvidenceFlag.PLAY_WAITING]
    )
    assert bool(classification.final_violation_mask[17])


def test_waiting_play_rejects_prompt_candidates_split_across_players() -> None:
    """A Prompt package requires one uniquely inferable owner."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                0,
                10,
                11,
                12,
                13,
                16,
                0,
                1,
                17,
                18,
                20,
                21,
                22,
                23,
                24,
            ),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[15].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert not bool(
        result.action_classification.focused_meaning_mask[15, FocusedMeaning.PLAY]
    )
    assert not bool(jnp.any(result.obligations.valid))
    assert bool(result.action_classification.final_violation_mask[15])


@pytest.mark.parametrize("num_players", (3, 4, 5))
def test_waiting_play_projects_a_concrete_finesse_obligation(
    num_players: int,
) -> None:
    """With no Prompt, the next player's finesse-position card can connect."""

    hand_size = 5 if num_players == 3 else 4
    hands = [
        [10, 11, 12, 13, 14][:hand_size],
        [15, 16, 17] + ([18] if hand_size == 5 else []) + [0],
        [5, 1, 6, 7, 8][:hand_size],
        [20, 21, 22, 23],
        [4, 9, 19, 24],
    ]
    dealt_identities = tuple(
        identity for hand in hands[:num_players] for identity in hand
    )
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game(dealt_identities, num_players=num_players),
    )
    action_id = 2 * hand_size + 5
    action_count = 2 * hand_size + 10 * (num_players - 1) + 1
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[action_id].set(True)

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

    assert bool(
        result.action_classification.focused_meaning_mask[
            action_id, FocusedMeaning.PLAY
        ]
    )
    assert bool(
        result.action_classification.semantic_evidence_mask[
            action_id, EvidenceFlag.PLAY_WAITING
        ]
    )
    assert bool(result.obligations.valid[0])
    assert int(result.obligations.kind[0]) == int(ObligationKind.FINESSE)
    assert int(result.obligations.owner_player[0]) == 1
    assert int(result.obligations.focus_card_id[0]) == 2 * hand_size + 1
    assert int(result.obligations.candidate_card_ids[0, 0]) == 2 * hand_size - 1

    # Two-player Hanabi has no third seat to own this concrete Finesse; its
    # distinctive connector limit is therefore not applicable to this scenario.


def test_finesse_position_skips_already_touched_leftmost_cards() -> None:
    """The Finesse position slides to the leftmost still-unclued card."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                0,
                4,
                5,
                1,
                6,
                7,
                8,
            ),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 4))
    archive = h_group.record_transition(implementation, archive, _clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[15].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(3, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(3, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert bool(
        result.action_classification.focused_meaning_mask[15, FocusedMeaning.PLAY]
    )
    assert int(result.obligations.kind[0]) == int(ObligationKind.FINESSE)
    assert int(result.obligations.candidate_card_ids[0, 0]) == 8


def test_recorded_clue_projects_focused_play_into_recipient_card_notes() -> None:
    """Chronological replay retains a clue's accepted meaning on its focus card."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 1, 2, 5, 3, 4)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    playable_rank_mask = sum(1 << identity for identity in range(0, 25, 5))
    assert int(result.card_notes.play_identity_mask[2]) == playable_rank_mask
    assert int(result.card_notes.ready_play_identity_mask[2]) == playable_rank_mask
    assert int(result.card_notes.good_touch_identity_mask[2]) == playable_rank_mask


def test_recorded_clue_focus_prefers_chop_among_multiple_new_cards() -> None:
    """The chronological focus rule chooses chop before the leftmost new card."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 0, 5, 1, 6, 2)),
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(1, 0))
    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert int(result.card_notes.play_identity_mask[0]) == 1
    assert int(result.card_notes.play_identity_mask[2]) == 0


def test_critical_two_uses_critical_save_instead_of_ordinary_two_save() -> None:
    """Once one 2 is discarded, its peer is protected as Critical Save."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 2, 3, 4, 5, 1, 1, 10, 6, 7)),
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(1, 2))
    archive = h_group.record_transition(implementation, archive, _discard(5))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[16].set(True)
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
    meanings = result.action_classification.focused_meaning_mask[16]

    assert bool(meanings[FocusedMeaning.CRITICAL_SAVE])
    assert not bool(meanings[FocusedMeaning.TWO_SAVE])
    assert bool(result.action_classification.final_follow_mask[16])


def test_recorded_rank_two_clue_retains_play_or_save_ambiguity() -> None:
    """The receiver keeps peer Play and 2 Save identities until evidence resolves them."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 5, 7, 8, 9, 6, 10, 12, 13, 14)),
    )
    archive = h_group.record_transition(implementation, archive, _play(0))
    archive = h_group.record_transition(implementation, archive, _color_clue(0, 1))
    archive = h_group.record_transition(implementation, archive, _clue(1, 1))

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(3, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(3, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert int(result.card_notes.ready_play_identity_mask[0]) & (1 << 1)
    assert int(result.card_notes.two_save_identity_mask[0]) & (1 << 6)
    assert int(result.card_notes.play_identity_mask[0]) & (1 << 1)
    assert int(result.card_notes.good_touch_identity_mask[0]) & ((1 << 1) | (1 << 6))


def test_known_trash_side_touch_is_retained_without_future_play_promise() -> None:
    """A mixed clue accepts known Trash beside its ready Play focus."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 1, 5, 0, 6, 10, 11, 12, 13, 14)),
    )
    archive = h_group.record_transition(implementation, archive, _play(0))
    archive = h_group.record_transition(implementation, archive, _color_clue(0, 0))
    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert int(result.card_notes.ready_play_identity_mask[0]) == 1 << 1
    assert int(result.card_notes.trash_identity_mask[2]) == 1
    assert int(result.card_notes.good_touch_identity_mask[2]) == 0


def test_good_touch_rejects_side_card_without_prior_future_play_support() -> None:
    """A clue's own acceptance cannot manufacture support for a new side touch."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 4, 5, 2, 0, 6)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 4))
    archive = h_group.record_transition(implementation, archive, _color_clue(0, 2))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[10].set(True)

    # Color red leaves the untouched slot 1 as chop, focuses the last new card
    # (the playable red 1), and also newly touches a red 3. No red 2 has
    # previously been obtained, so the red 3 has no independently supported
    # future-play path at the pre-clue boundary.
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

    assert bool(classification.focused_meaning_mask[10, FocusedMeaning.PLAY])
    assert bool(classification.rule_follow_mask[Classifier.FOCUSED_CLUE, 10])
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 10])
    assert not bool(classification.final_follow_mask[10])
    assert bool(classification.final_violation_mask[10])


def test_good_touch_requires_receiver_to_know_a_trash_side_touch() -> None:
    """Physical Trash alone cannot justify a newly touched side card."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 4, 5, 6, 7, 10, 0, 1, 11, 12)),
    )
    archive = h_group.record_transition(implementation, archive, _play(0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[10].set(True)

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

    assert bool(classification.focused_meaning_mask[10, FocusedMeaning.PLAY])
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 10])
    assert bool(classification.final_violation_mask[10])


def test_tempo_is_default_legal_but_enabled_mcvp_rejects_it() -> None:
    """A pure re-touch Play is Tempo metadata and adds no new clue value."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 0, 1, 2, 3, 4)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[15].set(True)

    def evaluate(mcvp_enabled: bool) -> h_group.HSMResult:
        return _evaluate_hsm(
            implementation,
            archive,
            target_boundary=jnp.asarray(2, dtype=jnp.int16),
            evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
            perspective_player=jnp.asarray(0, dtype=jnp.int8),
            action_count=jnp.asarray(21, dtype=jnp.int8),
            noop_action_id=jnp.asarray(20, dtype=jnp.int8),
            legal_action_mask=legal,
            semantic_profile=h_group.semantic_profile_from_config(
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

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 1, 2, 3, 5, 6, 6, 4, 9, 10)),
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(1, 2))
    archive = h_group.record_transition(implementation, archive, _discard(5))
    archive = h_group.record_transition(implementation, archive, _color_clue(1, 2))
    archive = h_group.record_transition(implementation, archive, _discard(6))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[19].set(True)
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

    assert bool(classification.focused_meaning_mask[19, FocusedMeaning.FIVE_SAVE])
    assert not bool(classification.rule_follow_mask[Classifier.GOOD_TOUCH, 19])
    assert not bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 19])
    assert bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 19])
    assert bool(
        classification.semantic_evidence_mask[19, EvidenceFlag.SAVE_PRINCIPLE_APPLIED]
    )
    assert bool(classification.final_follow_mask[19])


def test_save_principle_does_not_override_when_known_trash_is_discard_target() -> None:
    """A protected chop is not urgent while the recipient can discard known Trash."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 5, 6, 7, 8, 0, 9, 24, 6, 7)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _color_clue(0, 1))
    archive = h_group.record_transition(implementation, archive, _color_clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 1))
    archive = h_group.record_transition(implementation, archive, _play(0))
    archive = h_group.record_transition(implementation, archive, _color_clue(0, 1))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[19].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(6, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(6, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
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
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[10].set(True)

    # The red clue focuses player 1's chop red 1 and newly touches an
    # unsupported red 3. Player 2 visibly holds the other red 1, so the focus
    # is not a unique playable card protected by Save Principle.
    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[10, FocusedMeaning.PLAY])
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 10])
    assert not bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 10])
    assert bool(classification.final_violation_mask[10])


def test_hindsight_evidence_narrows_latent_meaning_without_rewriting_knowledge() -> (
    None
):
    """Later legal evidence narrows truth but not historical actor knowledge."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(133, dtype=jnp.uint32),
        boundary_zero_game=_game((5, 6, 7, 8, 9, 1, 2, 5, 3, 4)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[7].set(True)

    def evaluate(evidence_boundary: int) -> h_group.HSMResult:
        return _evaluate_hsm(
            implementation,
            archive,
            target_boundary=jnp.asarray(1, dtype=jnp.int16),
            evidence_boundary=jnp.asarray(evidence_boundary, dtype=jnp.int16),
            perspective_player=jnp.asarray(1, dtype=jnp.int8),
            action_count=jnp.asarray(21, dtype=jnp.int8),
            noop_action_id=jnp.asarray(20, dtype=jnp.int8),
            legal_action_mask=legal,
            semantic_profile=h_group.semantic_profile_from_config({}),
        )

    historical = evaluate(1)
    record = h_group.capture_action_time_classification(
        historical,
        selected_action_id=jnp.asarray(7, dtype=jnp.int8),
    )
    historical_candidates = int(historical.card_notes.candidate_identity_mask[2])
    historical_play = int(historical.card_notes.play_identity_mask[2])
    assert historical_play.bit_count() > 1

    archive = h_group.record_transition(implementation, archive, _play(7))
    public_reveal = evaluate(2)
    assert (
        int(public_reveal.card_notes.candidate_identity_mask[2])
        == historical_candidates
    )
    assert int(public_reveal.card_notes.play_identity_mask[2]) == 1 << 5

    archive = h_group.admit_grounded_repair(
        implementation,
        archive,
        GroundedRepair(
            generation_id=jnp.asarray(133, dtype=jnp.uint32),
            available_from_boundary=jnp.asarray(2, dtype=jnp.int16),
            card_id=jnp.asarray(7, dtype=jnp.int8),
            allowed_identity_mask=jnp.asarray(1 << 5, dtype=jnp.uint32),
            excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
        ),
    )
    hindsight = evaluate(2)

    assert int(hindsight.card_notes.candidate_identity_mask[2]) == historical_candidates
    assert int(hindsight.card_notes.play_identity_mask[2]) == 1 << 5
    connection_rows = jnp.where(
        hindsight.play_connections.valid
        & (hindsight.play_connections.focus_card_id == 7)
    )[0]
    assert connection_rows.size > 0
    assert jnp.all(
        hindsight.play_connections.focus_identity_mask[connection_rows] == 1 << 5
    )
    assert bool(record.final_follow) == bool(
        historical.action_classification.final_follow_mask[7]
    )


def test_ambiguous_hidden_focus_does_not_choose_one_physical_identity() -> None:
    """Historical semantics leave identity-dependent meanings unresolved."""

    implementation = h_group.ArchiveReplaySpine()
    game = _game(
        (
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            0,
            2,
            15,
            16,
            17,
            18,
        ),
        num_players=3,
    )
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(134, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 0))

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert int(result.card_notes.candidate_identity_mask[0]).bit_count() > 1
    assert not jnp.any(
        result.play_connections.valid & (result.play_connections.focus_card_id == 10)
    )
