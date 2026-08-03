"""End-to-end focused-clue scenarios through the public HSM operation."""

from __future__ import annotations

from itertools import product

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.outcomes import (
    require_full_diagnostic_success,
)
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_DIAGNOSES,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
    GroundedRepair,
    HSMApplicationRule,
    HSMApplicationSubjectKind,
    HSMEvaluationRequest,
    ObligationKind,
    BoundaryZeroGame,
    CanonicalTransition,
    ActionKind,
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
    """Evaluate one candidate action at Replay Boundary zero."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[action_id].set(True)
    num_players = int(game.num_players)
    hand_size = int(game.hand_size)
    action_count = 2 * hand_size + 10 * (num_players - 1) + 1
    return _evaluate_hsm(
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


def _bounded_color_clue_hindsight_oracle() -> dict[tuple[bool, bool, bool], int]:
    """Enumerate the red focus's worlds and historical actor views.

    The later color clue leaves five joint physical ranks. In every world the
    historical actor sees that exact rank: rank one supports the Play
    application and Follow, while ranks two through five support Violation.
    The returned masks retain which physical worlds form each minimum semantic
    partition without entering runtime code.
    """

    partitions: dict[tuple[bool, bool, bool], int] = {}
    for physical_rank, side_identity in product(range(5), (5, 6)):
        historical_actor_view = (physical_rank, side_identity)
        play_applicable = historical_actor_view[0] == 0
        signature = (
            play_applicable,
            play_applicable,
            not play_applicable,
        )
        partitions[signature] = partitions.get(signature, 0) | (1 << physical_rank)
    return partitions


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


def test_clean_clue_without_focused_meaning_passes_good_touch_independently() -> None:
    """Good Touch describes touched cards, not whether focus has a meaning."""

    # Seed 4, five players: action 9 is Alice's yellow clue to Bob. The touched
    # card remains useful, but the focus has no Play or Save interpretation.
    game = _game(
        (
            12,
            12,
            11,
            5,
            8,
            18,
            23,
            20,
            7,
            9,
            3,
            0,
            0,
            13,
            15,
            1,
            0,
            10,
            17,
            20,
        ),
        num_players=5,
    )

    classification = _evaluate(game, 9).action_classification

    assert not bool(jnp.any(classification.focused_meaning_mask[9]))
    assert bool(classification.rule_violation_mask[Classifier.FOCUSED_CLUE, 9])
    assert bool(classification.rule_follow_mask[Classifier.GOOD_TOUCH, 9])
    assert not bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 9])
    assert bool(classification.final_violation_mask[9])
    assert not bool(classification.final_follow_mask[9])


def test_save_principle_protects_direct_play_on_chop() -> None:
    """A newly clued ready Play gets the recipient's urgent chop."""

    result = _evaluate(_game((10, 11, 12, 13, 14, 0, 6, 7, 8, 9)), 10)
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[10, FocusedMeaning.PLAY])
    assert bool(classification.semantic_evidence_mask[10, EvidenceFlag.PLAY_READY])
    assert bool(classification.rule_follow_mask[Classifier.GOOD_TOUCH, 10])
    assert bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 10])


def test_candidate_clue_rejects_two_touched_copies_of_one_identity() -> None:
    """Counterfactual Good Touch preserves duplicate-card correlations."""

    result = _evaluate(_game((10, 11, 12, 13, 14, 5, 5, 6, 7, 8)), 15)
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[15, FocusedMeaning.PLAY])
    assert bool(classification.rule_follow_mask[Classifier.FOCUSED_CLUE, 15])
    assert not bool(classification.rule_follow_mask[Classifier.GOOD_TOUCH, 15])
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 15])
    assert not bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 15])
    assert bool(classification.final_violation_mask[15])
    assert not bool(classification.final_follow_mask[15])


def test_historical_clue_rejects_two_touched_copies_of_one_identity() -> None:
    """Replay applies the same correlated duplicate rule as a candidate clue."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(140, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 5, 5, 6, 7, 8)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

    result = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    assert int(result.mistaken_actions.count) == 1
    assert bool(result.mistaken_actions.valid[0])
    assert bool(
        result.mistaken_actions.rule_violation_mask[0, Classifier.GOOD_TOUCH]
    )
    assert not bool(
        jnp.any(
            result.play_connections.valid
            & (result.play_connections.source_transition_index == 0)
        )
    )


def test_historical_duplicate_does_not_use_recipients_hidden_physical_truth() -> None:
    """Replay keeps a hidden duplicate symbolic outside the giver's perspective."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(144, dtype=jnp.uint32),
        boundary_zero_game=_game((10, 11, 12, 13, 14, 5, 5, 6, 7, 8)),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))

    outcome = _public_evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )
    assert bool(outcome.success_valid)
    result = outcome.success.result

    assert not bool(result.mistaken_actions.valid[0])
    source_action = 15
    hindsight = _public_evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=(
            jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[source_action]
            .set(True)
        ),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )
    assert bool(hindsight.success_valid), {
        "category": int(hindsight.failure.category),
        "phase": int(hindsight.failure.phase),
        "primary_defect": int(
            hindsight.failure.invariant_failure.primary_defect
        ),
        "defect_count": int(hindsight.failure.invariant_failure.count),
    }
    diagnoses = hindsight.success.diagnoses
    source_good_touch_follow = diagnoses.action_classification.rule_follow_mask[
        :, Classifier.GOOD_TOUCH, source_action
    ]
    source_good_touch_violation = (
        diagnoses.action_classification.rule_violation_mask[
            :, Classifier.GOOD_TOUCH, source_action
        ]
    )
    assert bool(jnp.any(diagnoses.valid & source_good_touch_follow))
    assert bool(jnp.any(diagnoses.valid & source_good_touch_violation))


def test_historical_duplicate_in_outer_observers_gotten_hand_stays_correlated(
) -> None:
    """A hidden gotten card partitions historical Good Touch diagnoses."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(145, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                0,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                0,
                16,
                17,
                18,
                19,
            ),
            num_players=3,
        ),
    )
    # Player 0 first gets player 2's Stable Card 10 with a rank-1 clue. At the
    # next boundary player 1 sees that card's identity while clueing player 0's
    # visible red 1. Player 2 must retain both observer-legal identity worlds
    # for their own card even though its hidden physical identity is red 1.
    archive = h_group.record_transition(implementation, archive, _clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 0))
    source_action = 25

    outcome = _public_evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=(
            jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
            .at[source_action]
            .set(True)
        ),
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )
    result = require_full_diagnostic_success(
        outcome,
        consumer="cross-hand historical Good Touch test",
    )
    diagnoses = outcome.success.diagnoses
    valid = diagnoses.valid
    good_touch_follow = diagnoses.action_classification.rule_follow_mask[
        :, Classifier.GOOD_TOUCH, source_action
    ]
    good_touch_violation = diagnoses.action_classification.rule_violation_mask[
        :, Classifier.GOOD_TOUCH, source_action
    ]
    final_follow = diagnoses.action_classification.final_follow_mask[
        :, source_action
    ]
    final_violation = diagnoses.action_classification.final_violation_mask[
        :, source_action
    ]

    assert int(result.card_notes.candidate_identity_mask[0]) & (1 << 0)
    assert int(result.card_notes.candidate_identity_mask[0]) & (1 << 5)
    assert bool(jnp.any(valid & good_touch_follow & final_follow))
    assert bool(jnp.any(valid & good_touch_violation & final_violation))
    assert not bool(jnp.any(valid & good_touch_follow & good_touch_violation))

    guards = diagnoses.physical_guard
    outer_hidden_domains = guards.identity_domain_mask[:, :, 10]
    valid_clauses = valid[:, None] & guards.valid
    duplicate_red_one = (outer_hidden_domains & jnp.uint32(1 << 0)) != 0
    nonduplicate_rank_one_mask = (1 << 5) | (1 << 10) | (1 << 15) | (1 << 20)
    nonduplicate_rank_one = (
        outer_hidden_domains & jnp.uint32(nonduplicate_rank_one_mask)
    ) != 0
    assert bool(
        jnp.all(
            ~(valid & good_touch_follow)[:, None]
            | ~valid_clauses
            | (~duplicate_red_one & nonduplicate_rank_one)
        )
    )
    assert bool(
        jnp.all(
            ~(valid & good_touch_violation)[:, None]
            | ~valid_clauses
            | (duplicate_red_one & ~nonduplicate_rank_one)
        )
    )


def test_candidate_clue_rejects_identity_already_clued_in_another_hand() -> None:
    """Post-clue Good Touch includes cards previously clued elsewhere."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(141, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 0, 6, 7, 8, 9, 0, 16, 17, 18, 19),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 4))
    archive = h_group.record_transition(implementation, archive, _clue(1, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[20].set(True)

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
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[20, FocusedMeaning.PLAY])
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 20])
    assert not bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 20])
    assert bool(classification.final_violation_mask[20])


def test_candidate_clue_rejects_possible_duplicate_in_givers_hidden_hand() -> None:
    """The giver's observer-legal hidden domain participates in Good Touch."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(142, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (0, 6, 7, 8, 9, 5, 11, 12, 13, 14, 5, 16, 17, 18, 19),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _clue(2, 4))
    archive = h_group.record_transition(implementation, archive, _clue(0, 0))
    archive = h_group.record_transition(implementation, archive, _clue(1, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[20].set(True)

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
    classification = result.action_classification

    assert int(result.card_notes.candidate_identity_mask[0]) & (1 << 5)
    assert bool(classification.focused_meaning_mask[20, FocusedMeaning.PLAY])
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 20])
    assert not bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 20])
    assert bool(classification.final_violation_mask[20])


def test_save_principle_does_not_override_played_side_bad_touch() -> None:
    """An urgent direct-Play focus does not erase a played side-card violation."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(143, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (0, 6, 7, 8, 9, 5, 0, 11, 12, 14, 5, 16, 17, 18, 19),
            num_players=3,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _play(0))
    archive = h_group.record_transition(implementation, archive, _clue(2, 4))
    archive = h_group.record_transition(implementation, archive, _clue(1, 4))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[20].set(True)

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
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[20, FocusedMeaning.PLAY])
    assert not bool(classification.rule_follow_mask[Classifier.GOOD_TOUCH, 20])
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 20])
    assert bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 20])
    assert not bool(classification.final_follow_mask[20])
    assert bool(classification.final_violation_mask[20])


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
    assert bool(
        result.action_classification.semantic_evidence_mask[
            26, EvidenceFlag.PLAY_PROMPT
        ]
    )
    assert not bool(
        result.action_classification.semantic_evidence_mask[
            26, EvidenceFlag.PLAY_FINESSE
        ]
    )
    assert bool(
        result.action_classification.rule_follow_mask[
            Classifier.SAVE_PRINCIPLE, 26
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


def test_save_principle_protects_prompt_connected_play_on_chop() -> None:
    """A Prompt-connected Play can newly get the recipient's chop."""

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
    action_id = 15
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[action_id].set(True)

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
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[action_id, FocusedMeaning.PLAY])
    assert bool(
        classification.semantic_evidence_mask[action_id, EvidenceFlag.PLAY_PROMPT]
    )
    assert not bool(
        classification.focused_meaning_mask[action_id, FocusedMeaning.TWO_SAVE]
    )
    assert bool(
        classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, action_id]
    )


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
    connection_counts = jnp.sum(diagnoses.play_connections.valid[:2], axis=1)
    connected = int(jnp.argmax(connection_counts))
    alternative = 1 - connected

    assert int(jnp.sum(diagnoses.play_connections.valid[connected])) == 2
    assert int(jnp.sum(diagnoses.play_connections.valid[alternative])) == 1
    assert int(jnp.sum(diagnoses.obligations.valid[connected])) == 1
    assert int(jnp.sum(diagnoses.obligations.valid[alternative])) == 1
    assert bool(diagnoses.action_classification.final_follow_mask[connected, 26])
    assert bool(diagnoses.action_classification.final_follow_mask[alternative, 26])
    applications = diagnoses.convention_applications
    differing_application = (
        applications.valid[connected]
        & applications.valid[alternative]
        & (applications.applicable[connected] != applications.applicable[alternative])
    )
    assert bool(jnp.any(differing_application))
    source_row = int(jnp.argmax(differing_application))
    assert int(applications.source_transition_index[connected, source_row]) >= 0
    assert int(applications.historical_actor[connected, source_row]) >= 0
    assert int(applications.outer_observer[connected, source_row]) == 2
    assert int(applications.rule_id[connected, source_row]) > 0
    assert int(applications.meaning_id[connected, source_row]) > 0
    assert int(applications.rule_id[connected, source_row]) in {
        int(HSMApplicationRule.PLAY_CONNECTION),
        int(HSMApplicationRule.CONNECTION_OBLIGATION),
    }
    assert int(applications.subject_kind[connected, source_row]) == int(
        HSMApplicationSubjectKind.STABLE_CARD
    )
    assert int(applications.subject_id[connected, source_row]) >= 0
    assert int(applications.provenance_id[connected, source_row]) >= 0

    physical_guard = diagnoses.physical_guard
    assert bool(physical_guard.valid[connected, 0])
    assert bool(physical_guard.physical_feasibility_proven[connected, 0])
    assert bool(physical_guard.application_valid[connected, 0, source_row])
    assert bool(
        physical_guard.application_applicable[connected, 0, source_row]
    ) == bool(applications.applicable[connected, source_row])
    assert int(physical_guard.evidence_boundary[connected, 0]) == 2
    assert int(physical_guard.semantic_profile_id[connected, 0]) != 0

    # Physical feasibility is an opaque proof tied to the canonical program.
    # No public independent per-card masks can falsely imply a Cartesian world.
    assert not hasattr(diagnoses, "guard_decision_domain")
    assert not hasattr(diagnoses, "guard_identity_domain")
    assert not hasattr(diagnoses, "semantic_output_active")
    assert not hasattr(diagnoses, "semantic_output_identity_mask")

    host_projection = h_group.materialize_full_diagnostic(outcome.success)
    assert host_projection.generation_id == 130
    assert host_projection.target_boundary == 2
    assert host_projection.evidence_boundary == 2
    assert host_projection.perspective_player == 2
    assert host_projection.semantic_profile_id != 0
    assert any(
        classification.action_id == 26 and classification.follow
        for classification in host_projection.aggregate_action_classifications
    )
    assert len(host_projection.diagnoses) == 2
    assert all(diagnosis.applications for diagnosis in host_projection.diagnoses)
    rich_diagnosis = max(
        host_projection.diagnoses,
        key=lambda diagnosis: len(diagnosis.play_connections),
    )
    assert rich_diagnosis.card_beliefs
    assert all(
        belief.candidate_identity_mask != 0 for belief in rich_diagnosis.card_beliefs
    )
    assert all(
        reason.identity_mask != 0
        for belief in rich_diagnosis.card_beliefs
        for reason in belief.reason_identity_masks
    )
    assert rich_diagnosis.play_connections
    connection = next(
        connection
        for connection in rich_diagnosis.play_connections
        if connection.prerequisites
    )
    assert connection.source_transition >= 0
    assert connection.available_from_boundary > connection.source_transition
    assert connection.provenance_id >= 0
    assert connection.focus_card_id >= 0
    assert connection.focus_identity_mask != 0
    assert all(
        prerequisite.stable_card_id >= 0 and prerequisite.identity_mask != 0
        for prerequisite in connection.prerequisites
    )
    assert rich_diagnosis.connection_obligations
    obligation = rich_diagnosis.connection_obligations[0]
    assert obligation.owner_player >= 0
    assert obligation.source_transition >= 0
    assert obligation.available_from_boundary > obligation.source_transition
    assert obligation.provenance_id >= 0
    assert obligation.focus_identity_mask != 0
    assert obligation.candidates
    assert 0 <= obligation.current_candidate_index < len(obligation.candidates)

    reverse_order = jnp.arange(MAX_DIAGNOSES).at[0].set(1).at[1].set(0)
    permuted_diagnoses = jax.tree_util.tree_map(
        lambda value: (
            value[reverse_order]
            if hasattr(value, "ndim")
            and value.ndim > 0
            and value.shape[0] == MAX_DIAGNOSES
            else value
        ),
        outcome.success.diagnoses,
    )
    permuted_payload = outcome.success.replace(diagnoses=permuted_diagnoses)
    branch_reordered = h_group.materialize_full_diagnostic(permuted_payload)
    assert branch_reordered == host_projection
    assert branch_reordered.to_json_bytes() == host_projection.to_json_bytes()
    rendered = host_projection.to_json_bytes()
    assert b"numeric-" not in rendered
    assert b"formula_id" not in rendered
    assert all(
        application.applicable for application in host_projection.consensus.applications
    )
    assert all(
        classification.follow or classification.violation
        for classification in host_projection.consensus.classifications
    )
    numeric_consensus = outcome.success.consensus.action_classification
    assert bool(
        jnp.any(
            numeric_consensus.action_valid[:, None]
            & ~numeric_consensus.rule_follow_mask.T
            & ~numeric_consensus.rule_violation_mask.T
        )
    )
    assert (
        diagnoses.card_notes.valid[connected].tolist()
        == diagnoses.card_notes.valid[alternative].tolist()
    )

    consensus = outcome.success.consensus
    assert int(jnp.sum(consensus.play_connections.valid)) == 1
    assert int(jnp.sum(consensus.obligations.valid)) == 1
    assert bool(consensus.action_classification.final_follow_mask[26])
    assert not bool(consensus.action_classification.final_violation_mask[26])
    assert jnp.all(
        jnp.where(
            consensus.play_connections.valid,
            diagnoses.play_connections.valid[connected]
            & diagnoses.play_connections.valid[alternative],
            True,
        )
    )

    selected = _public_evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(2, dtype=jnp.int16),
        perspective_player=jnp.asarray(2, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=jnp.asarray(26, dtype=jnp.int8),
    )
    assert bool(selected.success_valid)
    assert selected.success.rule_follow_mask.shape == (9,)
    assert bool(selected.success.final_follow) == bool(
        outcome.success.result.action_classification.final_follow_mask[26]
    )
    assert bool(selected.success.final_violation) == bool(
        outcome.success.result.action_classification.final_violation_mask[26]
    )
    # A malformed sparse selected license table would be rejected before this
    # public success; the compact selected executable preserves prefix validity.
    assert int(selected.success.selected_action_id) == 26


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
    assert not bool(
        result.action_classification.semantic_evidence_mask[
            action_id, EvidenceFlag.PLAY_PROMPT
        ]
    )
    assert bool(
        result.action_classification.semantic_evidence_mask[
            action_id, EvidenceFlag.PLAY_FINESSE
        ]
    )
    assert bool(result.obligations.valid[0])
    assert int(result.obligations.kind[0]) == int(ObligationKind.FINESSE)
    assert int(result.obligations.owner_player[0]) == 1
    assert int(result.obligations.focus_card_id[0]) == 2 * hand_size + 1
    assert int(result.obligations.candidate_card_ids[0, 0]) == 2 * hand_size - 1

    # Two-player Hanabi has no third seat to own this concrete Finesse; its
    # distinctive connector limit is therefore not applicable to this scenario.


def test_waiting_play_searches_all_intervening_finesse_owners() -> None:
    """Current and replayed finesse ownership can skip the giver's successor."""

    game = _game(
        (
            12,
            12,
            11,
            5,
            8,
            18,
            23,
            20,
            7,
            9,
            3,
            0,
            0,
            13,
            15,
            1,
            0,
            10,
            17,
            20,
        ),
        num_players=5,
    )
    action_id = 39
    current = _evaluate(game, action_id)
    classification = current.action_classification

    assert bool(classification.focused_meaning_mask[action_id, FocusedMeaning.PLAY])
    assert bool(
        classification.semantic_evidence_mask[action_id, EvidenceFlag.PLAY_WAITING]
    )
    assert bool(
        classification.semantic_evidence_mask[action_id, EvidenceFlag.PLAY_FINESSE]
    )
    assert bool(classification.final_follow_mask[action_id])
    current_obligation = int(
        jnp.argmax(
            current.obligations.valid
            & (current.obligations.kind == int(ObligationKind.FINESSE))
        )
    )
    assert bool(current.obligations.valid[current_obligation])
    assert int(current.obligations.owner_player[current_obligation]) == 2
    assert int(current.obligations.focus_card_id[current_obligation]) == 15
    assert int(current.obligations.candidate_card_ids[current_obligation, 0]) == 11

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(142, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    archive = h_group.record_transition(implementation, archive, _clue(3, 1))
    source_legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[action_id].set(True)
    hindsight = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(49, dtype=jnp.int8),
        noop_action_id=jnp.asarray(48, dtype=jnp.int8),
        legal_action_mask=source_legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    assert bool(hindsight.action_classification.final_follow_mask[action_id]), {
        "rule_follow": hindsight.action_classification.rule_follow_mask[
            :, action_id
        ].tolist(),
        "rule_violation": hindsight.action_classification.rule_violation_mask[
            :, action_id
        ].tolist(),
    }
    assert not bool(hindsight.action_classification.final_violation_mask[action_id])

    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[4].set(True)
    replayed = _evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(49, dtype=jnp.int8),
        noop_action_id=jnp.asarray(48, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )
    replayed_obligation = int(
        jnp.argmax(
            replayed.obligations.valid
            & (replayed.obligations.source_transition_index == 0)
            & (replayed.obligations.kind == int(ObligationKind.FINESSE))
        )
    )
    assert bool(replayed.obligations.valid[replayed_obligation]), {
        "obligation_valid": replayed.obligations.valid.tolist(),
        "obligation_source": replayed.obligations.source_transition_index.tolist(),
        "connection_valid": replayed.play_connections.valid.tolist(),
        "connection_source": replayed.play_connections.source_transition_index.tolist(),
        "mistaken": replayed.mistaken_actions.valid.tolist(),
    }
    assert int(replayed.obligations.owner_player[replayed_obligation]) == 2
    assert int(replayed.obligations.focus_card_id[replayed_obligation]) == 15
    assert int(replayed.obligations.candidate_card_ids[replayed_obligation, 0]) == 11


def test_waiting_play_rejects_ambiguous_intervening_finesse_owners() -> None:
    """Two qualifying intervening finesse positions do not choose a witness."""

    result = _evaluate(
        _game(
            (
                12,
                12,
                11,
                5,
                8,
                18,
                23,
                0,
                7,
                9,
                3,
                0,
                0,
                13,
                15,
                1,
                20,
                10,
                17,
                20,
            ),
            num_players=5,
        ),
        39,
    )

    assert not bool(
        result.action_classification.focused_meaning_mask[39, FocusedMeaning.PLAY]
    )
    assert not bool(
        result.action_classification.semantic_evidence_mask[
            39, EvidenceFlag.PLAY_FINESSE
        ]
    )
    assert not bool(jnp.any(result.obligations.valid))
    assert bool(result.action_classification.final_violation_mask[39])


def test_two_player_clue_has_no_finesse_owner_between_giver_and_recipient() -> None:
    """The giver and recipient cannot own a Finesse in a two-player game."""

    result = _evaluate(
        _game((10, 11, 12, 13, 14, 15, 1, 17, 18, 0)),
        16,
    )

    assert not bool(
        result.action_classification.focused_meaning_mask[16, FocusedMeaning.PLAY]
    )
    assert not bool(
        result.action_classification.semantic_evidence_mask[
            16, EvidenceFlag.PLAY_FINESSE
        ]
    )
    assert not bool(jnp.any(result.obligations.valid))
    assert bool(result.action_classification.final_violation_mask[16])


def test_save_principle_protects_finesse_connected_play_on_chop() -> None:
    """A new Finesse-connected Play gets an otherwise urgent chop card."""

    game = _game(
        (
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            0,
            1,
            5,
            6,
            7,
            8,
        ),
        num_players=3,
    )
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    action_id = 15
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[action_id].set(True)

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

    assert bool(classification.focused_meaning_mask[action_id, FocusedMeaning.PLAY])
    assert bool(
        classification.semantic_evidence_mask[action_id, EvidenceFlag.PLAY_FINESSE]
    )
    assert bool(classification.rule_follow_mask[Classifier.GOOD_TOUCH, action_id])
    assert bool(
        classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, action_id]
    )
    assert bool(
        classification.semantic_evidence_mask[
            action_id, EvidenceFlag.SAVE_PRINCIPLE_APPLIED
        ]
    )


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


@pytest.mark.parametrize(
    ("focus_identity", "side_identity", "action_id"),
    (
        pytest.param(20, 23, 14, id="blue-one-to-blue-four"),
        pytest.param(0, 3, 10, id="red-one-to-red-four"),
        pytest.param(0, 1, 10, id="red-one-to-red-two"),
    ),
)
def test_good_touch_accepts_useful_side_card_without_prior_prerequisite_clues(
    focus_identity: int,
    side_identity: int,
    action_id: int,
) -> None:
    """A useful side card need not have its prerequisite chain already gotten."""

    result = _evaluate(
        _game(
            (
                10,
                11,
                12,
                13,
                14,
                focus_identity,
                side_identity,
                5,
                6,
                7,
            )
        ),
        action_id,
    )
    classification = result.action_classification

    assert int(classification.clue_focus_slot[action_id]) == 0
    assert bool(classification.focused_meaning_mask[action_id, FocusedMeaning.PLAY])
    assert bool(classification.rule_follow_mask[Classifier.FOCUSED_CLUE, action_id])
    assert bool(classification.rule_follow_mask[Classifier.GOOD_TOUCH, action_id])
    assert not bool(
        classification.rule_violation_mask[Classifier.GOOD_TOUCH, action_id]
    )
    assert bool(classification.final_follow_mask[action_id])
    assert not bool(classification.final_violation_mask[action_id])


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


def test_save_principle_does_not_neutralize_independent_bad_touch() -> None:
    """An urgent 5 Save and a side-card Bad Touch remain independent facts."""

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
    assert bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 19])
    assert bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 19])
    assert bool(
        classification.semantic_evidence_mask[19, EvidenceFlag.SAVE_PRINCIPLE_APPLIED]
    )
    assert not bool(classification.final_follow_mask[19])
    assert bool(classification.final_violation_mask[19])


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


def test_save_principle_protects_nonunique_direct_play_on_chop() -> None:
    """A future-use side card and urgent focus independently pass their rules."""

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
    # future-use red 3. Player 2 visibly holds an unclued copy of the red 1;
    # this removes neither the Play meaning nor the chop's urgency.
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
    assert bool(classification.rule_follow_mask[Classifier.GOOD_TOUCH, 10])
    assert not bool(classification.rule_violation_mask[Classifier.GOOD_TOUCH, 10])
    assert bool(classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, 10])
    assert bool(classification.final_follow_mask[10])


def test_save_principle_cannot_override_bad_touch_on_focus() -> None:
    """An already-clued duplicate makes the newly touched focus invalid."""

    game = _game(
        (0, 2, 5, 6, 7, 10, 11, 12, 13, 14, 0, 15, 16, 17, 18),
        num_players=3,
    )
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    archive = h_group.record_transition(implementation, archive, _clue(2, 0))
    action_id = 15
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[action_id].set(True)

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
    classification = result.action_classification

    assert bool(classification.focused_meaning_mask[action_id, FocusedMeaning.PLAY])
    assert bool(
        classification.rule_violation_mask[Classifier.GOOD_TOUCH, action_id]
    )
    assert not bool(
        classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, action_id]
    )
    assert bool(classification.final_violation_mask[action_id])


def test_save_principle_treats_surviving_finesse_as_an_invisible_clue() -> None:
    """A later literal clue does not newly protect an obligated card."""

    game = _game(
        (10, 11, 12, 13, 14, 20, 21, 22, 23, 0, 1, 5, 6, 7, 8),
        num_players=3,
    )
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(130, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    archive = h_group.record_transition(implementation, archive, _color_clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _clue(0, 4))
    archive = h_group.record_transition(implementation, archive, _color_clue(1, 4))
    action_id = 10
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[action_id].set(True)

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
    classification = result.action_classification
    current_candidates = jnp.take_along_axis(
        result.obligations.candidate_card_ids,
        jnp.clip(
            result.obligations.current_candidate_index,
            0,
            MAX_HAND_SIZE - 1,
        )[:, None],
        axis=1,
    )[:, 0]

    assert bool(
        jnp.any(
            result.obligations.valid
            & (result.obligations.kind == int(ObligationKind.FINESSE))
            & (current_candidates == 9)
        )
    )
    assert int(classification.clue_focus_slot[action_id]) == 4
    assert bool(classification.focused_meaning_mask[action_id, FocusedMeaning.PLAY])
    assert not bool(
        classification.rule_follow_mask[Classifier.SAVE_PRINCIPLE, action_id]
    )


def test_useful_future_side_card_preserves_historical_source_semantics() -> None:
    """A reachable side card keeps its historical direct-Play source valid."""

    game = _game(
        (10, 11, 12, 13, 14, 0, 2, 5, 6, 7, 0, 15, 16, 17, 18),
        num_players=3,
    )
    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(134, dtype=jnp.uint32),
        boundary_zero_game=game,
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        _color_clue(1, 0),
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)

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

    assert int(result.mistaken_actions.count) == 0
    assert not bool(result.mistaken_actions.valid[0])
    assert bool(
        jnp.any(
            result.play_connections.valid
            & (result.play_connections.source_transition_index == 0)
        )
    )
    assert not bool(
        jnp.any(
            result.obligations.valid & (result.obligations.source_transition_index == 0)
        )
    )


def test_ambiguous_hindsight_violation_is_not_a_universal_mistake() -> None:
    """Observer-compatible Follow and Violation worlds remain distinct diagnoses."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(137, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,
                14,
                0,
                5,
                6,
                7,
                8,
            ),
            num_players=2,
        ),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        _color_clue(1, 0),
    )

    # At Boundary 0 the actor is player 0, while the selected outer observer is
    # player 1. Evidence after the clue proves that Stable Card 5 is red without
    # revealing its rank. The historical actor sees that card in each surviving
    # world: playable-red and unsupported-red worlds therefore give different
    # convention classifications for the same accepted action.
    clue_legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[10].set(True)
    hindsight = _public_evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=clue_legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )

    failure_report = hindsight.failure.invariant_failure
    failure_rows = tuple(
        (
            int(failure_report.defect[index]),
            int(failure_report.rule_index[index]),
            int(failure_report.subject_index[index]),
        )
        for index in range(int(failure_report.count))
    )
    assert bool(hindsight.success_valid), (
        int(hindsight.failure.category),
        int(hindsight.failure.phase),
        failure_rows,
        int(hindsight.failure.unsatisfiable_core.count),
    )
    diagnoses = hindsight.success.diagnoses
    valid = diagnoses.valid
    follow = diagnoses.action_classification.final_follow_mask[:, 10]
    violation = diagnoses.action_classification.final_violation_mask[:, 10]
    focused_play = diagnoses.action_classification.focused_meaning_mask[
        :, 10, FocusedMeaning.PLAY
    ]
    good_touch_follow = diagnoses.action_classification.rule_follow_mask[
        :, Classifier.GOOD_TOUCH, 10
    ]
    save_principle_follow = diagnoses.action_classification.rule_follow_mask[
        :, Classifier.SAVE_PRINCIPLE, 10
    ]
    save_principle_evidence = diagnoses.action_classification.semantic_evidence_mask[
        :, 10, EvidenceFlag.SAVE_PRINCIPLE_APPLIED
    ]
    assert int(diagnoses.count) >= 2
    assert bool(jnp.any(valid & follow & ~violation))
    assert bool(jnp.any(valid & violation & ~follow))
    assert not bool(jnp.any(valid & follow & violation))
    assert not bool(jnp.any(valid & violation & focused_play))
    assert bool(jnp.all(~valid | ~follow | focused_play))
    assert bool(jnp.all(~valid | good_touch_follow))
    assert bool(jnp.all(~valid | (save_principle_follow == focused_play)))
    assert bool(
        jnp.all(~valid | (save_principle_evidence == save_principle_follow))
    )
    assert bool(jnp.any(valid & good_touch_follow & save_principle_follow))
    assert bool(jnp.any(valid & good_touch_follow & ~save_principle_follow))

    oracle_partition = _bounded_color_clue_hindsight_oracle()
    host = h_group.materialize_full_diagnostic(hindsight.success)
    canonical_partition: set[tuple[bool, bool, bool]] = set()
    for diagnosis in host.diagnoses:
        play_application = any(
            application.meaning == "focused-play"
            and application.subject_kind == "canonical-action"
            and application.subject_id == 10
            and application.historical_actor == 0
            and application.outer_observer == 1
            and application.applicable
            for application in diagnosis.applications
        )
        classification = next(
            row
            for row in diagnosis.classifications
            if row.action_id == 10 and row.classifier == "hierarchy-resolved"
        )
        good_touch = next(
            row
            for row in diagnosis.classifications
            if row.action_id == 10 and row.classifier == "good-touch"
        )
        save_principle = next(
            row
            for row in diagnosis.classifications
            if row.action_id == 10 and row.classifier == "save-principle"
        )
        assert good_touch.follow
        assert not good_touch.violation
        assert save_principle.follow == play_application
        assert not save_principle.violation
        canonical_partition.add(
            (
                play_application,
                classification.follow,
                classification.violation,
            )
        )
        focus_beliefs = tuple(
            belief for belief in diagnosis.card_beliefs if belief.stable_card_id == 5
        )
        assert len(focus_beliefs) == 1
        has_play_note = any(
            reason.reason == "play"
            for reason in focus_beliefs[0].reason_identity_masks
        )
        assert has_play_note == play_application

    assert canonical_partition == set(oracle_partition)
    assert len(host.diagnoses) == len(oracle_partition)
    assert not any(
        row.action_id == 10 and row.classifier == "hierarchy-resolved"
        for row in host.consensus.classifications
    )
    assert not any(
        application.meaning == "focused-play"
        and application.subject_kind == "canonical-action"
        and application.subject_id == 10
        for application in host.consensus.applications
    )

    # The exact selected-action projection keeps the existential safety warning,
    # while the later historical proof correctly refuses to promote it to a
    # universal Mistaken Action.
    selected = _public_evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=clue_legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=jnp.asarray(10, dtype=jnp.int8),
    )
    selected_failure = selected.failure.invariant_failure
    assert bool(selected.success_valid), (
        int(selected.failure.category),
        int(selected.failure.phase),
        tuple(
            (
                int(selected_failure.defect[index]),
                int(selected_failure.rule_index[index]),
                int(selected_failure.subject_index[index]),
            )
            for index in range(int(selected_failure.count))
        ),
        int(selected.failure.unsatisfiable_core.count),
    )
    assert not bool(selected.success.final_follow)
    assert bool(selected.success.final_violation)

    next_action_legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)
    after_clue = _public_evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(1, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(1, dtype=jnp.int16),
        perspective_player=jnp.asarray(1, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=next_action_legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )
    assert bool(after_clue.success_valid)
    assert not bool(after_clue.success.result.mistaken_actions.valid[0])


def test_bounded_hindsight_oracle_preserves_the_minimum_semantic_partition() -> None:
    """Five physical ranks collapse only into Follow and Violation meanings."""

    assert _bounded_color_clue_hindsight_oracle() == {
        (True, True, False): 0b00001,
        (False, False, True): 0b11110,
    }


def test_following_historical_source_survives_beside_a_mistaken_clue() -> None:
    """A genuine earlier source is not disabled with a later mistaken clue."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(135, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 20, 21, 22, 23, 24),
            num_players=3,
        ),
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

    assert int(result.mistaken_actions.count) == 1
    assert not bool(result.mistaken_actions.valid[0])
    assert bool(result.mistaken_actions.valid[1])
    assert bool(
        jnp.any(
            result.play_connections.valid
            & (result.play_connections.source_transition_index == 0)
        )
    )
    assert not bool(
        jnp.any(
            result.play_connections.valid
            & (result.play_connections.source_transition_index == 1)
        )
    )
    assert not bool(
        jnp.any(
            result.obligations.valid & (result.obligations.source_transition_index == 1)
        )
    )


def test_mistaken_actions_cascade_without_ranking_genuine_alternatives() -> None:
    """A disabled source exposes a second mistake while an unrelated clue survives."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(136, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,
                14,
                0,
                2,
                2,
                5,
                6,
                0,
                1,
                17,
                18,
                19,
            ),
            num_players=3,
        ),
    )
    # The first clue focuses a ready red 1 but violates Good Touch because it
    # also touches two duplicate red 3s. Before that source is disabled, its
    # Play note can appear to supply the red-1 Prompt for the second clue.
    archive = h_group.record_transition(
        implementation,
        archive,
        _color_clue(1, 0),
    )
    archive = h_group.record_transition(implementation, archive, _clue(2, 1))
    # This independent rank-1 Play clue is genuinely following and must survive
    # the fixed-point removal of the first two actions' derived semantics.
    archive = h_group.record_transition(implementation, archive, _clue(0, 0))
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[5].set(True)
    arguments = dict(
        target_boundary=jnp.asarray(3, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(3, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(31, dtype=jnp.int8),
        noop_action_id=jnp.asarray(30, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
    )

    full = _public_evaluate_hsm(
        implementation,
        archive,
        **arguments,
        output_mode=h_group.FullDiagnosticMode(),
    )
    selected = _public_evaluate_hsm(
        implementation,
        archive,
        **arguments,
        output_mode=h_group.SelectedActionMode(),
        selected_action_id=jnp.asarray(5, dtype=jnp.int8),
    )

    assert bool(full.success_valid)
    assert bool(selected.success_valid)
    full_mistakes = full.success.result.mistaken_actions
    selected_mistakes = selected.success.mistaken_actions
    assert int(full_mistakes.count) == 2
    assert tuple(bool(value) for value in full_mistakes.valid[:3]) == (
        True,
        True,
        False,
    )
    assert bool(full_mistakes.rule_violation_mask[0, Classifier.GOOD_TOUCH])
    assert not bool(
        full_mistakes.rule_violation_mask[0, Classifier.FOCUSED_CLUE]
    )
    assert bool(full_mistakes.rule_violation_mask[1, Classifier.FOCUSED_CLUE])
    assert not bool(full_mistakes.rule_violation_mask[1, Classifier.GOOD_TOUCH])
    assert all(
        bool(jnp.array_equal(full_value, selected_value))
        for full_value, selected_value in zip(
            jax.tree_util.tree_leaves(full_mistakes),
            jax.tree_util.tree_leaves(selected_mistakes),
            strict=True,
        )
    )

    result = full.success.result
    disabled_source = (result.play_connections.source_transition_index == 0) | (
        result.play_connections.source_transition_index == 1
    )
    assert not bool(jnp.any(result.play_connections.valid & disabled_source))
    assert not bool(
        jnp.any(
            result.obligations.valid
            & (
                (result.obligations.source_transition_index == 0)
                | (result.obligations.source_transition_index == 1)
            )
        )
    )
    assert bool(
        jnp.any(
            result.play_connections.valid
            & (result.play_connections.source_transition_index == 2)
        )
    )
    applications = full.success.diagnoses.convention_applications
    assert not bool(
        jnp.any(
            applications.valid
            & (
                (applications.source_transition_index == 0)
                | (applications.source_transition_index == 1)
            )
        )
    )

    # Mistaken Actions are one shared result table, never part of a diagnosis
    # signature or a preferred/ranked explanation axis.
    assert not hasattr(full.success.diagnoses, "mistaken_actions")
    host = h_group.materialize_full_diagnostic(full.success)
    cleared_mistakes = empty_hsm_result(
        generation_id=full.success.result.generation_id,
        request=HSMEvaluationRequest(**arguments),
    ).mistaken_actions
    without_shared_table = h_group.materialize_full_diagnostic(
        full.success.replace(
            result=full.success.result.replace(mistaken_actions=cleared_mistakes)
        )
    )
    assert without_shared_table.mistaken_actions == ()
    assert tuple(diagnosis.label for diagnosis in host.diagnoses) == tuple(
        diagnosis.label for diagnosis in without_shared_table.diagnoses
    )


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
