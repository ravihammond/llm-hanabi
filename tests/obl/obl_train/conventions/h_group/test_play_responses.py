"""Chronological Play, Prompt, and Finesse response scenarios."""

from __future__ import annotations

import jax.numpy as jnp

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group import compiler as hsm_compiler
from obl.obl_train.conventions.h_group.archive import project_observer_replay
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
    HSMEvaluationRequest,
    ObligationKind,
    empty_hsm_result,
)

_public_evaluate_hsm = h_group.evaluate_hsm


def _evaluate_hsm(*args, **kwargs) -> h_group.HSMResult:
    """Evaluate the public full-diagnostic test contract."""

    outcome = _public_evaluate_hsm(
        *args,
        output_mode=h_group.FullDiagnosticMode(),
        **kwargs,
    )
    return require_full_diagnostic_success(outcome, consumer="play-response test")


def _game(dealt_identities: tuple[int, ...], num_players: int = 2) -> BoundaryZeroGame:
    """Build a standard game with the requested initial deal."""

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
    hands = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.uint8)
    hand_valid = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_)
    for player in range(num_players):
        start = player * hand_size
        hands = hands.at[player, :hand_size].set(
            jnp.asarray(deck[start : start + hand_size], dtype=jnp.uint8)
        )
        hand_valid = hand_valid.at[player, :hand_size].set(True)
    dealt = num_players * hand_size
    draw = jnp.zeros((MAX_CARDS,), dtype=jnp.uint8)
    draw_valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    draw = draw.at[: 50 - dealt].set(
        jnp.asarray(deck[dealt:], dtype=jnp.uint8)
    )
    draw_valid = draw_valid.at[: 50 - dealt].set(True)
    return BoundaryZeroGame(
        num_players=jnp.asarray(num_players, dtype=jnp.int8),
        hand_size=jnp.asarray(hand_size, dtype=jnp.int8),
        first_player=jnp.asarray(0, dtype=jnp.int8),
        initial_hand_valid=hand_valid,
        initial_hand_identity=hands,
        draw_pile_valid=draw_valid,
        draw_pile_identity=draw,
    )


def _rank_clue(target: int, rank: int) -> CanonicalTransition:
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


def test_unsupported_legal_play_is_a_closed_world_violation() -> None:
    """A game-legal play needs a Play, Prompt, or Finesse permission."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(138, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 0, 1, 2, 3, 4)),
    )
    legal_plays = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5:10].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal_plays,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    classification = result.action_classification
    assert not bool(
        jnp.any(
            classification.rule_follow_mask[
                jnp.asarray(
                    (
                        int(Classifier.PLAY_RESPONSE),
                        int(Classifier.PROMPT_RESPONSE),
                        int(Classifier.FINESSE_RESPONSE),
                    )
                ),
                5:10,
            ]
        )
    )
    assert bool(
        jnp.all(
            classification.rule_violation_mask[Classifier.PLAY_RESPONSE, 5:10]
        )
    )
    assert not bool(
        jnp.any(
            classification.rule_violation_mask[
                jnp.asarray(
                    (
                        int(Classifier.PROMPT_RESPONSE),
                        int(Classifier.FINESSE_RESPONSE),
                    )
                ),
                5:10,
            ]
        )
    )
    assert bool(jnp.all(classification.final_violation_mask[5:10]))
    assert not bool(jnp.any(classification.final_follow_mask[5:10]))


def test_good_touch_side_card_with_only_playable_identities_is_due_to_play() -> None:
    """A non-focus Good Touch deduction can establish an ordinary Play."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(139, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 0, 5, 1, 2, 3)),
    )
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 0))
    side_card_play = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[6].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=side_card_play,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    classification = result.action_classification
    assert not bool(
        jnp.any(
            result.play_connections.valid
            & (result.play_connections.focus_card_id == 6)
        )
    )
    assert int(result.card_notes.candidate_identity_mask[1]) == sum(
        1 << identity for identity in (0, 5, 10, 15, 20)
    )
    assert bool(classification.rule_follow_mask[Classifier.PLAY_RESPONSE, 6])
    assert not bool(
        classification.rule_violation_mask[Classifier.PLAY_RESPONSE, 6]
    )
    assert bool(classification.final_follow_mask[6])
    assert not bool(classification.final_violation_mask[6])


def test_recorded_ready_play_positively_classifies_the_response() -> None:
    """A recipient can follow an established ready Play without outcome leakage."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 1, 2, 5, 3, 4)),
    )
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 0))
    # Player 1's slot 2 contains the focused playable card, so action 7 is play slot 2.
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[7].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    classification = result.action_classification
    assert bool(classification.rule_follow_mask[Classifier.PLAY_RESPONSE, 7])
    assert bool(classification.final_follow_mask[7])
    assert not bool(classification.final_violation_mask[7])
    assert bool(result.play_connections.valid[0])
    assert int(result.play_connections.focus_card_id[0]) == 7
    assert int(result.play_connections.prerequisite_count[0]) == 0
    assert int(result.play_connections.source_transition_index[0]) == 0
    assert int(result.play_connections.available_from_boundary[0]) == 1
    assert int(result.play_connections.provenance_id[0]) >= 0


def test_ready_play_response_is_independent_of_hidden_focus_truth() -> None:
    """Observer-equivalent hidden cards receive the same action-time license."""

    implementation = h_group.ArchiveReplaySpine()
    ready_game = _game((10, 11, 12, 13, 14, 0, 5, 6, 7, 8))
    swapped_draw_index = ready_game.draw_pile_identity.tolist().index(2)
    waiting_game = ready_game.replace(
        initial_hand_identity=ready_game.initial_hand_identity.at[1, 0].set(2),
        draw_pile_identity=ready_game.draw_pile_identity.at[swapped_draw_index].set(0),
    )

    def evaluate(game: BoundaryZeroGame) -> h_group.HSMResult:
        archive = h_group.initialize_archive(
            implementation,
            generation_id=jnp.asarray(132, dtype=jnp.uint32),
            boundary_zero_game=game,
        )
        archive = h_group.record_transition(implementation, archive, _color_clue(1, 0))
        return _evaluate_hsm(
            implementation,
            archive,
            target_boundary=jnp.asarray(1, dtype=jnp.int16),
            evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
            perspective_player=jnp.asarray(1, dtype=jnp.int8),
            action_count=jnp.asarray(21, dtype=jnp.int8),
            noop_action_id=jnp.asarray(20, dtype=jnp.int8),
            legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[5]
            .set(True),
            semantic_profile=h_group.semantic_profile_from_config({}),
        )

    ready_truth = evaluate(ready_game)
    waiting_truth = evaluate(waiting_game)

    assert bool(
        ready_truth.action_classification.rule_follow_mask[Classifier.PLAY_RESPONSE, 5]
    )
    assert (
        ready_truth.action_classification.rule_follow_mask.tolist()
        == waiting_truth.action_classification.rule_follow_mask.tolist()
    )
    assert (
        ready_truth.action_classification.final_follow_mask.tolist()
        == waiting_truth.action_classification.final_follow_mask.tolist()
    )


def test_rejected_clue_does_not_establish_a_play_response() -> None:
    """A physically playable focus cannot survive a rejected source clue."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 4, 5, 2, 0, 6)),
    )
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 4))
    archive = h_group.record_transition(implementation, archive, _color_clue(0, 2))
    clue_legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[10].set(True)
    clue_result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=clue_legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    assert bool(clue_result.action_classification.final_violation_mask[10])

    archive = h_group.record_transition(implementation, archive, _color_clue(1, 0))
    play_legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[8].set(True)
    response_result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(3, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(3, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=play_legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert 2 not in [
        int(response_result.play_connections.source_transition_index[row])
        for row in jnp.where(response_result.play_connections.valid)[0].tolist()
    ]
    assert not bool(
        response_result.action_classification.rule_follow_mask[
            Classifier.PLAY_RESPONSE, 8
        ]
    )


def test_clue_recipient_owned_prompt_uses_the_shared_response_schema() -> None:
    """A clue-recipient Prompt survives and licenses its owner's candidate play."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 20, 21, 22, 23, 24),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 4))
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 1))
    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(4, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    connection_rows = jnp.where(result.play_connections.valid)[0].tolist()
    waiting_row = next(
        row
        for row in connection_rows
        if int(result.play_connections.source_transition_index[row]) == 2
    )
    assert int(result.play_connections.focus_card_id[waiting_row]) == 6
    assert int(result.play_connections.prerequisite_count[waiting_row]) == 1
    assert int(result.play_connections.prerequisite_card_ids[waiting_row, 0]) == 5
    obligation_rows = jnp.where(result.obligations.valid)[0].tolist()
    prompt_row = next(
        row
        for row in obligation_rows
        if int(result.obligations.source_transition_index[row]) == 2
    )
    assert int(result.obligations.owner_player[prompt_row]) == 1
    assert int(result.obligations.candidate_card_ids[prompt_row, 0]) == 5
    assert int(result.card_notes.prompt_identity_mask[0]) == 1
    assert bool(
        result.action_classification.rule_follow_mask[Classifier.PROMPT_RESPONSE, 5]
    )
    assert bool(result.action_classification.final_follow_mask[5])


def test_candidates_split_across_players_do_not_create_a_prompt() -> None:
    """A valid 2-Save does not invent a Play from split Prompt owners."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 0, 21, 22, 23, 24),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 1))
    archive = h_group.record_transition(implementation, archive, _play(0))

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(4, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert 2 not in [
        int(result.play_connections.source_transition_index[row])
        for row in jnp.where(result.play_connections.valid)[0].tolist()
    ]
    assert 2 not in [
        int(result.obligations.source_transition_index[row])
        for row in jnp.where(result.obligations.valid)[0].tolist()
    ]
    focus_note = next(
        row
        for row in jnp.where(result.card_notes.valid)[0].tolist()
        if int(result.card_notes.stable_card_id[row]) == 6
    )
    assert int(result.card_notes.two_save_identity_mask[focus_note]) & (1 << 1)
    assert int(result.card_notes.play_identity_mask[focus_note]) == 0
    assert int(result.card_notes.waiting_play_identity_mask[focus_note]) == 0
    assert not bool(
        jnp.any(
            result.mistaken_actions.valid
            & (result.mistaken_actions.transition_index == 2)
        )
    )


def test_prompt_is_preferred_when_finesse_could_explain_the_prerequisite() -> None:
    """One prerequisite receives Prompt, not a competing Finesse interpretation."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 0, 0, 1, 2, 3, 4, 20, 21, 22, 23, 24),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 4))
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 1))
    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 4))

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(4, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    source_rows = [
        row
        for row in jnp.where(result.obligations.valid)[0].tolist()
        if int(result.obligations.source_transition_index[row]) == 2
    ]
    assert len(source_rows) == 1
    assert int(result.obligations.kind[source_rows[0]]) == int(ObligationKind.PROMPT)


def test_independent_prompt_and_finesse_obligations_coexist_without_priority() -> None:
    """Independent obligations survive together and leave unrelated actions neutral."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 5, 6, 17, 18, 0, 1, 15, 16, 8, 9),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 4))
    archive = h_group.record_transition(implementation, archive, _color_clue(1, 1))
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 1))
    legal = (
        jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[jnp.asarray((2, 5, 9))].set(True)
    )

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(4, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    obligations = {
        int(result.obligations.source_transition_index[row]): (
            int(result.obligations.kind[row]),
            int(result.obligations.owner_player[row]),
        )
        for row in jnp.where(result.obligations.valid)[0].tolist()
    }
    assert obligations[0] == (int(ObligationKind.FINESSE), 1)
    assert obligations[3] == (int(ObligationKind.PROMPT), 1)
    assert bool(
        result.action_classification.rule_follow_mask[Classifier.PROMPT_RESPONSE, 5]
    )
    assert bool(
        result.action_classification.rule_follow_mask[Classifier.FINESSE_RESPONSE, 9]
    )
    assert not bool(
        result.action_classification.rule_follow_mask[Classifier.PROMPT_RESPONSE, 2]
    )
    assert not bool(
        result.action_classification.rule_follow_mask[Classifier.FINESSE_RESPONSE, 2]
    )
    assert bool(
        result.action_classification.rule_follow_mask[Classifier.TRASH_BEFORE_CHOP, 2]
    )
    assert bool(result.action_classification.final_follow_mask[2])


def test_recorded_finesse_positively_classifies_the_response() -> None:
    """The next player can follow a supported Level-1 Finesse."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 15, 16, 17, 18, 0, 5, 1, 6, 7, 8),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[jnp.asarray((0, 9))].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert bool(result.obligations.valid[0])
    assert int(result.obligations.owner_player[0]) == 1
    assert int(result.obligations.candidate_card_ids[0, 0]) == 9
    assert int(result.card_notes.finesse_identity_mask[4]) == 1
    assert bool(
        result.action_classification.rule_follow_mask[Classifier.FINESSE_RESPONSE, 9]
    )
    assert bool(result.action_classification.final_follow_mask[9])
    assert not bool(
        result.action_classification.rule_follow_mask[Classifier.FINESSE_RESPONSE, 0]
    )
    assert bool(
        result.action_classification.rule_follow_mask[Classifier.TRASH_BEFORE_CHOP, 0]
    )
    assert bool(result.action_classification.final_follow_mask[0])


def test_obligation_owner_has_no_hypothetical_response_rows_off_turn() -> None:
    """Obligations remain visible off-turn without fabricating action semantics."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 15, 16, 17, 18, 0, 5, 1, 6, 7, 8),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 1))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[9].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert not bool(result.action_classification.available)
    assert bool(jnp.any(result.obligations.valid))
    assert not bool(jnp.any(result.action_classification.rule_follow_mask))
    assert not bool(jnp.any(result.action_classification.rule_violation_mask))


def test_fulfilled_prerequisite_makes_the_waiting_play_ready() -> None:
    """Replay keeps the complete path while stack progress readies its focus."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 15, 16, 17, 18, 0, 5, 1, 6, 7, 8),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _play(9))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[6].set(True)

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

    connection_row = next(
        row
        for row in jnp.where(result.play_connections.valid)[0].tolist()
        if int(result.play_connections.source_transition_index[row]) == 0
    )
    assert int(result.play_connections.prerequisite_count[connection_row]) == 1
    assert not bool(jnp.any(result.obligations.valid))
    assert int(result.card_notes.ready_play_identity_mask[1]) & (1 << 1)
    assert int(result.card_notes.waiting_play_identity_mask[1]) == 0
    assert bool(
        result.action_classification.rule_follow_mask[Classifier.PLAY_RESPONSE, 6]
    )


def test_fulfilled_prerequisite_does_not_resolve_play_or_save_ambiguity() -> None:
    """Stack progress cannot turn an unresolved Save peer into a safe Play."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(132, dtype=jnp.uint32),
        boundary_zero_game=_game((0, 5, 7, 8, 9, 6, 10, 12, 13, 14)),
    )
    archive = h_group.record_transition(implementation, archive, _play(0))
    archive = h_group.record_transition(implementation, archive, _color_clue(0, 1))
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 1))
    archive = h_group.record_transition(implementation, archive, _rank_clue(0, 4))
    archive = h_group.record_transition(implementation, archive, _play(1))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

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

    assert not bool(
        result.action_classification.rule_follow_mask[Classifier.PLAY_RESPONSE, 5]
    )
    assert not bool(result.action_classification.final_follow_mask[5])


def test_second_unresolved_level_one_finesse_is_not_established() -> None:
    """Replay rejects a later Finesse for a player who already has one."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 15, 16, 17, 18, 0, 5, 1, 6, 7, 8),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 1))
    archive = h_group.record_transition(implementation, archive, _color_clue(0, 2))
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 0))

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(4, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    finesse_sources = [
        int(result.obligations.source_transition_index[row])
        for row in jnp.where(result.obligations.valid)[0].tolist()
        if int(result.obligations.kind[row]) == 2
    ]
    assert finesse_sources == [0]

    archive = h_group.record_transition(implementation, archive, _discard(9))
    archive = h_group.record_transition(implementation, archive, _color_clue(0, 2))
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 1))
    after_loss = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(7, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(7, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    assert 3 not in [
        int(after_loss.play_connections.source_transition_index[row])
        for row in jnp.where(after_loss.play_connections.valid)[0].tolist()
    ]


def test_removing_required_connector_drops_only_its_play_path() -> None:
    """A discarded connector removes its dependent path, not other Play evidence."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 15, 16, 17, 18, 0, 5, 1, 6, 7, 8),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _discard(9))

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert 0 not in [
        int(result.play_connections.source_transition_index[row])
        for row in jnp.where(result.play_connections.valid)[0].tolist()
    ]
    assert not bool(jnp.any(result.obligations.valid))


def test_prompt_candidates_are_ordered_left_to_right_within_unique_owner() -> None:
    """One Prompt owner retains every candidate in left-to-right order."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 0, 0, 1, 2, 3, 20, 21, 22, 23, 24),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 4))
    prompt_clue_action = 26
    action_time = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=(
            jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[prompt_clue_action]
            .set(True)
        ),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    action_connection = int(jnp.argmax(action_time.play_connections.valid))
    assert int(
        action_time.play_connections.prerequisite_card_ids[action_connection, 0]
    ) == 6
    assert action_time.obligations.candidate_card_ids[
        action_connection, :2
    ].tolist() == [6, 5]

    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 1))
    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[6].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(4, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    row = next(
        row
        for row in jnp.where(result.obligations.valid)[0].tolist()
        if int(result.obligations.source_transition_index[row]) == 2
    )
    assert int(result.obligations.candidate_count[row]) == 2
    assert result.obligations.candidate_card_ids[row, :2].tolist() == [6, 5]
    assert int(result.obligations.current_candidate_index[row]) == 0
    assert bool(
        result.action_classification.rule_follow_mask[Classifier.PROMPT_RESPONSE, 6]
    )


def _advanced_prompt_archive() -> tuple[
    h_group.ArchiveReplaySpine,
    h_group.HSMArchiveState,
]:
    """Build a replay whose Prompt advanced past one nonmatching candidate."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 5, 0, 6, 2, 3, 20, 21, 22, 23, 24),
            num_players=3,
        ),
    )
    for transition in (
        _rank_clue(1, 0),
        _rank_clue(2, 4),
        _rank_clue(1, 1),
        _rank_clue(2, 4),
        _play(6),
        _rank_clue(0, 4),
        _rank_clue(2, 4),
    ):
        archive = h_group.record_transition(implementation, archive, transition)
    return implementation, archive


def test_successful_nonmatching_prompt_play_advances_to_next_candidate() -> None:
    """A successful off-color candidate advances rather than breaking Prompt."""

    implementation, archive = _advanced_prompt_archive()
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(7, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(7, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    row = next(
        row
        for row in jnp.where(result.obligations.valid)[0].tolist()
        if int(result.obligations.source_transition_index[row]) == 2
    )
    assert result.obligations.candidate_card_ids[row, :2].tolist() == [6, 5]
    assert int(result.obligations.current_candidate_index[row]) == 1
    assert bool(
        result.action_classification.rule_follow_mask[Classifier.PROMPT_RESPONSE, 5]
    )


def test_resolved_prompt_candidate_keeps_its_source_identity_meaning() -> None:
    """Evidence grounds only the live candidate in a surviving Prompt."""

    _, archive = _advanced_prompt_archive()
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(7, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(7, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    projection = project_observer_replay(archive, request)
    result = empty_hsm_result(
        generation_id=archive.generation_id,
        request=request,
    )
    obligations = result.obligations.replace(
        valid=result.obligations.valid.at[0].set(True),
        focus_card_id=result.obligations.focus_card_id.at[0].set(7),
        focus_identity_mask=result.obligations.focus_identity_mask.at[0].set(64),
        candidate_count=result.obligations.candidate_count.at[0].set(2),
        current_candidate_index=result.obligations.current_candidate_index.at[0].set(
            1
        ),
        candidate_card_ids=result.obligations.candidate_card_ids.at[0, :2].set(
            jnp.asarray((6, 5), dtype=jnp.int8)
        ),
        candidate_identity_masks=(
            result.obligations.candidate_identity_masks.at[0, :2].set(
                jnp.asarray((32, 32), dtype=jnp.uint32)
            )
        ),
    )

    grounded = hsm_compiler._apply_evidence_grounding(
        projection,
        request,
        result.replace(obligations=obligations),
    )

    assert int(projection.card_identity_mask[6] & jnp.uint32(32)) == 0
    assert int(grounded.obligations.candidate_identity_masks[0, 0]) == 32
    assert int(grounded.obligations.candidate_identity_masks[0, 1]) == 32


def test_advanced_prompt_candidate_drives_later_focus_and_replay() -> None:
    """The current Prompt candidate acts as an invisible clue in later geometry."""

    implementation, archive = _advanced_prompt_archive()
    archive = h_group.record_transition(
        implementation,
        archive,
        _rank_clue(2, 0),
    )
    yellow_to_bob = 16
    current = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(8, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(8, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=(
            jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[yellow_to_bob].set(True)
        ),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    # Bob's Y1 is the advanced Prompt candidate and his Y2 is the source focus;
    # both are already gotten, so the newly drawn Y3 in slot 4 receives focus.
    assert int(current.action_classification.clue_focus_slot[yellow_to_bob]) == 4
    source_two = next(
        row
        for row in jnp.where(current.obligations.valid)[0].tolist()
        if int(current.obligations.source_transition_index[row]) == 2
    )
    current_candidate = int(
        current.obligations.candidate_card_ids[
            source_two,
            current.obligations.current_candidate_index[source_two],
        ]
    )
    assert current_candidate == 5

    archive = h_group.record_transition(
        implementation,
        archive,
        _color_clue(1, 1),
    )
    replayed = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(9, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(9, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    source_eight_rows = [
        row
        for row in jnp.where(replayed.play_connections.valid)[0].tolist()
        if int(replayed.play_connections.source_transition_index[row]) == 8
    ]
    source_eight_focuses = {
        int(replayed.play_connections.focus_card_id[row])
        for row in source_eight_rows
    }

    assert source_eight_focuses == {15}
    for row in source_eight_rows:
        prerequisite_count = int(
            replayed.play_connections.prerequisite_count[row]
        )
        assert bool(
            jnp.all(
                replayed.play_connections.prerequisite_card_ids[
                    row, prerequisite_count:
                ]
                == -1
            )
        )
        assert not bool(
            jnp.any(
                replayed.play_connections.prerequisite_identity_masks[
                    row, prerequisite_count:
                ]
            )
        )


def test_later_literal_evidence_retracts_a_dependent_prompt_path() -> None:
    """Disproving the current candidate removes current source-dependent meaning."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 5, 0, 6, 2, 3, 20, 21, 22, 23, 24),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 0))
    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 4))
    archive = h_group.record_transition(implementation, archive, _rank_clue(1, 1))
    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 4))

    action_time = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(4, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[6].set(True),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    assert 2 in [
        int(action_time.obligations.source_transition_index[row])
        for row in jnp.where(action_time.obligations.valid)[0].tolist()
    ]

    archive = h_group.record_transition(implementation, archive, _rank_clue(2, 4))
    archive = h_group.record_transition(implementation, archive, _color_clue(1, 0))
    current = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(6, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(6, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert 2 not in [
        int(current.play_connections.source_transition_index[row])
        for row in jnp.where(current.play_connections.valid)[0].tolist()
    ]
    assert 2 not in [
        int(current.obligations.source_transition_index[row])
        for row in jnp.where(current.obligations.valid)[0].tolist()
    ]


def test_other_physical_copy_cannot_revive_a_removed_prerequisite() -> None:
    """Stack progress cannot replace the source's discarded connector."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (0, 11, 12, 13, 14, 15, 16, 17, 18, 0, 5, 1, 6, 7, 8),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _discard(9))
    archive = h_group.record_transition(implementation, archive, _rank_clue(0, 0))
    archive = h_group.record_transition(implementation, archive, _play(0))

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(4, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_),
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    source_zero = result.play_connections.valid & (
        result.play_connections.source_transition_index == 0
    )
    assert not bool(jnp.any(source_zero))
    assert not bool(
        jnp.any(
            result.obligations.valid
            & (result.obligations.source_transition_index == 0)
        )
    )


def test_later_outcome_does_not_rewrite_historical_response_classification() -> None:
    """A hindsight evaluation preserves the response licensed at action time."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(131, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 15, 16, 17, 18, 0, 5, 1, 6, 7, 8),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[9].set(True)

    def evaluate(evidence_boundary: int) -> h_group.HSMResult:
        return _evaluate_hsm(
            implementation,
            archive,
            target_boundary=jnp.asarray(1, dtype=jnp.int16),
            evidence_boundary=jnp.asarray(evidence_boundary, dtype=jnp.int16),
            perspective_player=jnp.asarray(1, dtype=jnp.int8),
            action_count=jnp.asarray(31, dtype=jnp.int8),
            noop_action_id=jnp.asarray(30, dtype=jnp.int8),
            legal_action_mask=legal,
            semantic_profile=h_group.semantic_profile_from_config({}),
        )

    action_time = evaluate(1)
    archive = h_group.record_transition(implementation, archive, _play(9))
    hindsight = evaluate(2)

    assert bool(
        action_time.action_classification.rule_follow_mask[
            Classifier.FINESSE_RESPONSE, 9
        ]
    )
    assert (
        action_time.action_classification.rule_follow_mask.tolist()
        == hindsight.action_classification.rule_follow_mask.tolist()
    )
    assert (
        action_time.action_classification.final_follow_mask.tolist()
        == hindsight.action_classification.final_follow_mask.tolist()
    )
