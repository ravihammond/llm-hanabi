"""Historical focused-clue meanings through the public HSM operation."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from obl.obl_train.conventions import h_group
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    ActionKind,
    CanonicalTransition,
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
    HSMApplicationMeaning,
    HSMApplicationRule,
    HSMApplicationSubjectKind,
    ObligationKind,
)


def _game(
    dealt_identities: tuple[int, ...],
    *,
    num_players: int = 3,
) -> h_group.BoundaryZeroGame:
    """Build a standard deck whose initial deal starts with the given cards."""

    deck = [
        color * 5 + rank
        for color in range(5)
        for rank, copies in enumerate((3, 2, 2, 2, 1))
        for _ in range(copies)
    ]
    for destination, identity in enumerate(dealt_identities):
        source = deck.index(identity, destination)
        deck[destination], deck[source] = deck[source], deck[destination]
    deck_order = tuple(divmod(identity, 5) for identity in deck)
    return h_group.boundary_zero_from_deck_order(
        deck_order,
        num_players=num_players,
    )


def _clue(target: int, rank: int) -> CanonicalTransition:
    """Build a zero-indexed rank clue transition."""

    return CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.REVEAL_RANK, dtype=jnp.uint8),
        card_id=jnp.asarray(-1, dtype=jnp.int8),
        target_player=jnp.asarray(target, dtype=jnp.int8),
        clue_value=jnp.asarray(rank, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )


def _color_clue(target: int, color: int) -> CanonicalTransition:
    """Build a zero-indexed color clue transition."""

    return CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.REVEAL_COLOR, dtype=jnp.uint8),
        card_id=jnp.asarray(-1, dtype=jnp.int8),
        target_player=jnp.asarray(target, dtype=jnp.int8),
        clue_value=jnp.asarray(color, dtype=jnp.int8),
        clue_is_color=jnp.asarray(True, dtype=jnp.bool_),
    )


def _evaluate(
    implementation: h_group.ArchiveReplaySpine,
    archive: h_group.HSMArchiveState,
    *,
    target_boundary: int,
    evidence_boundary: int,
    perspective_player: int,
    legal_action_id: int | None = None,
) -> h_group.HSMFullDiagnosticPayload:
    """Evaluate one coordinate through the public full-diagnostic seam."""

    action_count = h_group.canonical_action_count(
        int(archive.num_players),
        int(archive.hand_size),
    )
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
    if legal_action_id is not None:
        legal = legal.at[legal_action_id].set(True)
    outcome = h_group.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(target_boundary, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(evidence_boundary, dtype=jnp.int16),
        perspective_player=jnp.asarray(perspective_player, dtype=jnp.int8),
        action_count=jnp.asarray(action_count, dtype=jnp.int8),
        noop_action_id=jnp.asarray(action_count - 1, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=h_group.semantic_profile_from_config({}),
        output_mode=h_group.FullDiagnosticMode(),
    )
    failure = outcome.failure.invariant_failure
    assert bool(outcome.success_valid), {
        "category": int(outcome.failure.category),
        "phase": int(outcome.failure.phase),
        "primary_defect": int(failure.primary_defect),
        "defects": [
            (
                int(failure.defect[index]),
                int(failure.rule_index[index]),
                int(failure.subject_index[index]),
            )
            for index in range(int(failure.count))
        ],
    }
    return outcome.success


def _applicable_source_good_touch_rows(
    payload: h_group.HSMFullDiagnosticPayload,
    *,
    source_transition: int,
    stable_card_id: int,
) -> jnp.ndarray:
    """Select source-linked Good Touch note applications for one Stable Card."""

    diagnoses = payload.diagnoses
    applications = diagnoses.convention_applications
    return (
        diagnoses.valid[:, None]
        & applications.valid
        & applications.applicable
        & (applications.source_transition_index == source_transition)
        & (applications.rule_id == int(HSMApplicationRule.CARD_NOTE))
        & (applications.meaning_id == int(HSMApplicationMeaning.GOOD_TOUCH_NOTE))
        & (
            applications.subject_kind
            == int(HSMApplicationSubjectKind.STABLE_CARD)
        )
        & (applications.subject_id == stable_card_id)
    )


@pytest.mark.parametrize(
    ("third_hand", "expected_two_save"),
    (
        pytest.param((15, 16, 17, 18, 19), True, id="one-visible-copy"),
        pytest.param((1, 15, 16, 17, 18), True, id="two-visible-chops"),
        pytest.param((15, 1, 16, 17, 18), False, id="peer-off-chop"),
    ),
)
def test_historical_two_save_uses_source_visible_copy_eligibility(
    third_hand: tuple[int, ...],
    expected_two_save: bool,
) -> None:
    """Historical 2-Save uses the same visible-copy rule as action time."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(150, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,
                14,
                1,
                5,
                7,
                8,
                9,
                *third_hand,
            )
        ),
    )

    # In a three-player game, action 21 is Alice's rank-2 clue to Bob.
    action_time = _evaluate(
        implementation,
        archive,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_id=21,
    )
    assert (
        bool(
            action_time.result.action_classification.focused_meaning_mask[
                21, FocusedMeaning.TWO_SAVE
            ]
        )
        is expected_two_save
    )

    archive = h_group.record_transition(implementation, archive, _clue(1, 1))
    historical = _evaluate(
        implementation,
        archive,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
    )
    red_two = 1 << 1
    assert (
        bool(historical.result.card_notes.two_save_identity_mask[0] & red_two)
        is expected_two_save
    )


def test_ambiguous_intervening_finesse_remains_a_historical_two_save() -> None:
    """Two qualifying owners prevent a waiting Play but not the source 2-Save."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(155, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,  # Alice: G1-G4.
                20,
                21,
                22,
                0,  # Bob: B1-B3, finesse-position R1.
                15,
                16,
                17,
                0,  # Cathy: W1-W3, finesse-position R1.
                1,
                5,
                7,
                23,  # Donald: chop R2 plus non-rank-2 cards.
                14,
                8,
                18,
                24,  # Emily: unrelated cards.
            ),
            num_players=5,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _clue(3, 1))

    historical = _evaluate(
        implementation,
        archive,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=3,
    )
    notes = historical.result.card_notes
    red_two = 1 << 1
    source_connection = (
        historical.result.play_connections.valid
        & (historical.result.play_connections.source_transition_index == 0)
    )
    source_obligation = (
        historical.result.obligations.valid
        & (historical.result.obligations.source_transition_index == 0)
    )

    assert not bool(historical.result.mistaken_actions.valid[0])
    assert int(notes.stable_card_id[0]) == 12
    assert bool(notes.two_save_identity_mask[0] & red_two)
    assert int(notes.play_identity_mask[0]) == 0
    assert int(notes.waiting_play_identity_mask[0]) == 0
    assert not bool(jnp.any(source_connection))
    assert not bool(jnp.any(source_obligation))


def test_hindsight_finesse_owner_partitions_outer_hidden_intervener() -> None:
    """Exact replay retains Cathy's finesse only when Bob cannot match it."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(157, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,  # Alice: G1-G4.
                21,
                22,
                23,
                20,  # Bob: hidden finesse-position B1.
                16,
                17,
                18,
                0,  # Cathy: visible finesse-position R1.
                10,
                1,
                12,
                24,  # Donald: focused R2 is not on chop.
                5,
                7,
                19,
                3,  # Emily: unrelated cards.
            ),
            num_players=5,
        ),
    )
    action_id = 39

    action_time = _evaluate(
        implementation,
        archive,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_id=action_id,
    )
    assert bool(
        action_time.result.action_classification.semantic_evidence_mask[
            action_id, EvidenceFlag.PLAY_FINESSE
        ]
    )
    current_finesse = (
        action_time.result.obligations.valid
        & (action_time.result.obligations.source_transition_index == 0)
        & (action_time.result.obligations.kind == int(ObligationKind.FINESSE))
    )
    assert bool(jnp.any(current_finesse))
    assert bool(
        jnp.all(
            ~current_finesse
            | (action_time.result.obligations.owner_player == 2)
        )
    )

    archive = h_group.record_transition(implementation, archive, _clue(3, 1))
    hindsight = _evaluate(
        implementation,
        archive,
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=1,
        legal_action_id=action_id,
    )
    diagnoses = hindsight.diagnoses
    valid = diagnoses.valid
    finesse = diagnoses.action_classification.semantic_evidence_mask[
        :, action_id, EvidenceFlag.PLAY_FINESSE
    ]
    play = diagnoses.action_classification.focused_meaning_mask[
        :, action_id, FocusedMeaning.PLAY
    ]
    follow = diagnoses.action_classification.final_follow_mask[:, action_id]
    violation = diagnoses.action_classification.final_violation_mask[:, action_id]
    source_connection = diagnoses.play_connections.valid & (
        diagnoses.play_connections.source_transition_index == 0
    )
    source_finesse = (
        diagnoses.obligations.valid
        & (diagnoses.obligations.source_transition_index == 0)
        & (diagnoses.obligations.kind == int(ObligationKind.FINESSE))
    )
    cathy_finesse = jnp.any(
        source_finesse & (diagnoses.obligations.owner_player == 2),
        axis=1,
    )
    has_source_connection = jnp.any(source_connection, axis=1)

    assert bool(jnp.any(valid & finesse & play & follow & ~violation))
    assert bool(jnp.any(valid & ~finesse & ~play & violation & ~follow))
    assert bool(jnp.all(~valid | (finesse == cathy_finesse)))
    assert bool(jnp.all(~valid | (finesse == has_source_connection)))
    assert not bool(
        jnp.any(
            source_finesse
            & (
                (diagnoses.obligations.owner_player == 0)
                | (diagnoses.obligations.owner_player == 3)
            )
        )
    )


def _conditional_finesse_geometry_archive() -> tuple[
    h_group.ArchiveReplaySpine,
    h_group.HSMArchiveState,
]:
    """Build a history where Cathy's rightmost card is conditionally gotten."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(159, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,  # Alice: G1-G4.
                21,
                22,
                23,
                20,  # Bob: hidden finesse-position B1.
                16,
                17,
                5,
                0,  # Cathy: rank-1 side card, then finesse-position R1.
                10,
                1,
                12,
                24,  # Donald: focused R2 is not on chop.
                6,
                7,
                19,
                3,  # Emily: unrelated cards.
            ),
            num_players=5,
        ),
    )
    archive = h_group.record_transition(implementation, archive, _clue(3, 1))
    archive = h_group.record_transition(implementation, archive, _clue(2, 0))
    return implementation, archive


def test_lane_dependent_finesse_changes_later_historical_focus() -> None:
    """A guarded invisible clue participates in the next clue's focus."""

    implementation, archive = _conditional_finesse_geometry_archive()

    # Bob's rank-1 clue to Cathy is action 28. When Alice's earlier clue has a
    # unique Cathy Finesse, Cathy's R1 is already gotten and her Y1 is focus.
    # When Bob's hidden finesse-position card can also be R1, no Finesse was
    # established and Cathy's rightmost newly touched R1 remains focus.
    hindsight = _evaluate(
        implementation,
        archive,
        target_boundary=1,
        evidence_boundary=2,
        perspective_player=1,
        legal_action_id=28,
    )
    diagnoses = hindsight.diagnoses
    valid = diagnoses.valid
    source_zero_finesse = jnp.any(
        diagnoses.obligations.valid
        & (diagnoses.obligations.source_transition_index == 0)
        & (diagnoses.obligations.kind == int(ObligationKind.FINESSE))
        & (diagnoses.obligations.owner_player == 2),
        axis=1,
    )
    source_one_connections = diagnoses.play_connections.valid & (
        diagnoses.play_connections.source_transition_index == 1
    )
    focuses_yellow_one = jnp.any(
        source_one_connections
        & (diagnoses.play_connections.focus_card_id == 10),
        axis=1,
    )
    focuses_red_one = jnp.any(
        source_one_connections
        & (diagnoses.play_connections.focus_card_id == 11),
        axis=1,
    )
    target_hand = archive.hand_card_ids[1, 2]
    projected_focus_slot = diagnoses.action_classification.clue_focus_slot[:, 28]
    projected_focus_card = target_hand[
        jnp.clip(projected_focus_slot, 0, target_hand.size - 1)
    ]

    assert bool(jnp.any(valid & source_zero_finesse))
    assert bool(jnp.any(valid & ~source_zero_finesse))
    assert bool(
        jnp.all(
            ~valid
            | ~source_zero_finesse
            | (focuses_yellow_one & ~focuses_red_one)
        )
    )
    assert bool(
        jnp.all(
            ~valid
            | source_zero_finesse
            | (focuses_red_one & ~focuses_yellow_one)
        )
    )
    assert bool(
        jnp.all(
            ~valid
            | ~source_zero_finesse
            | (projected_focus_card == 10)
        )
    )
    assert bool(
        jnp.all(
            ~valid
            | source_zero_finesse
            | (projected_focus_card == 11)
        )
    )


def test_lane_dependent_finesse_changes_later_chop_save_principle() -> None:
    """A guarded invisible clue changes later chop-protection truth."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(160, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,  # Alice: G1-G4.
                21,
                17,
                18,
                20,  # Bob: hidden finesse-position B1.
                0,
                20,
                21,
                22,  # Cathy: R1 chop; three Blue cards will be gotten first.
                14,
                1,
                17,
                8,  # Donald: focused R2 is not on chop.
            ),
            num_players=4,
        ),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        _color_clue(2, 4),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        _color_clue(0, 2),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        _color_clue(0, 2),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        _color_clue(0, 2),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        _clue(3, 1),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        _clue(2, 0),
    )
    rank_one_clue = 23
    hindsight = _evaluate(
        implementation,
        archive,
        target_boundary=5,
        evidence_boundary=6,
        perspective_player=1,
        legal_action_id=rank_one_clue,
    )
    diagnoses = hindsight.diagnoses
    valid = diagnoses.valid
    source_zero_finesse = jnp.any(
        diagnoses.obligations.valid
        & (diagnoses.obligations.source_transition_index == 4)
        & (diagnoses.obligations.kind == int(ObligationKind.FINESSE))
        & (diagnoses.obligations.owner_player == 2),
        axis=1,
    )
    save_principle = diagnoses.action_classification.rule_follow_mask[
        :, Classifier.SAVE_PRINCIPLE, rank_one_clue
    ]

    assert bool(jnp.any(valid & source_zero_finesse))
    assert bool(jnp.any(valid & ~source_zero_finesse))
    assert bool(
        jnp.all(
            ~valid
            | ~source_zero_finesse
            | ~save_principle
        )
    )
    assert bool(
        jnp.all(
            ~valid
            | source_zero_finesse
            | save_principle
        )
    )


def test_hindsight_two_save_partitions_outer_hidden_visible_copy() -> None:
    """An outer-hidden off-chop peer cannot be ignored by exact 2-Save."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(158, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,
                14,  # Alice: source-hidden cards do not count as visible.
                1,
                5,
                7,
                18,
                24,  # Bob: focused R2 is his chop.
                5,
                20,
                17,
                3,
                19,  # Cathy: hidden slot 1 may be an off-chop second R2.
            )
        ),
    )
    action_id = 21

    action_time = _evaluate(
        implementation,
        archive,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        legal_action_id=action_id,
    )
    assert bool(
        action_time.result.action_classification.focused_meaning_mask[
            action_id, FocusedMeaning.TWO_SAVE
        ]
    )

    archive = h_group.record_transition(implementation, archive, _clue(1, 1))
    hindsight = _evaluate(
        implementation,
        archive,
        target_boundary=0,
        evidence_boundary=1,
        perspective_player=2,
        legal_action_id=action_id,
    )
    diagnoses = hindsight.diagnoses
    valid = diagnoses.valid
    two_save = diagnoses.action_classification.focused_meaning_mask[
        :, action_id, FocusedMeaning.TWO_SAVE
    ]
    focused_follow = diagnoses.action_classification.rule_follow_mask[
        :, Classifier.FOCUSED_CLUE, action_id
    ]
    focused_violation = diagnoses.action_classification.rule_violation_mask[
        :, Classifier.FOCUSED_CLUE, action_id
    ]
    save_principle = diagnoses.action_classification.rule_follow_mask[
        :, Classifier.SAVE_PRINCIPLE, action_id
    ]
    save_evidence = diagnoses.action_classification.semantic_evidence_mask[
        :, action_id, EvidenceFlag.SAVE_PRINCIPLE_APPLIED
    ]
    final_follow = diagnoses.action_classification.final_follow_mask[:, action_id]
    final_violation = diagnoses.action_classification.final_violation_mask[
        :, action_id
    ]

    assert bool(jnp.any(valid & two_save & focused_follow & final_follow))
    assert bool(
        jnp.any(valid & ~two_save & focused_violation & final_violation)
    )
    assert bool(jnp.all(~valid | (save_principle == two_save)))
    assert bool(jnp.all(~valid | (save_evidence == save_principle)))
    assert bool(jnp.all(~valid | ~two_save | ~final_violation))
    assert bool(jnp.all(~valid | two_save | ~final_follow))


def test_historical_two_player_clue_excludes_both_seats_from_finesse() -> None:
    """A recorded two-player clue cannot assign its recipient a Finesse."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(156, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,
                14,  # Alice: unrelated cards.
                15,
                1,
                17,
                18,
                0,  # Bob: focused R2 and finesse-position R1.
            ),
            num_players=2,
        ),
    )

    # Canonical action 16 is Alice's rank-2 clue to Bob. Bob's R1 is the only
    # apparent connector, but the clue recipient is not an eligible owner.
    archive = h_group.record_transition(implementation, archive, _clue(1, 1))
    historical = _evaluate(
        implementation,
        archive,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
    )
    result = historical.result
    source_connection = (
        result.play_connections.valid
        & (result.play_connections.source_transition_index == 0)
    )
    source_finesse = (
        result.obligations.valid
        & (result.obligations.source_transition_index == 0)
        & (result.obligations.kind == int(ObligationKind.FINESSE))
    )

    assert not bool(jnp.any(source_connection))
    assert not bool(jnp.any(source_finesse))
    assert int(result.card_notes.stable_card_id[1]) == 6
    assert int(result.card_notes.play_identity_mask[1]) == 0
    assert int(result.card_notes.waiting_play_identity_mask[1]) == 0


def test_historical_side_card_receives_source_linked_good_touch_domain() -> None:
    """A source clue gives each newly touched side card its own Good Touch note."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(151, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,
                14,
                0,
                5,
                2,
                6,
                7,
                15,
                16,
                17,
                18,
                19,
            )
        ),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        _color_clue(1, 0),
    )

    historical = _evaluate(
        implementation,
        archive,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
    )
    notes = historical.result.card_notes

    # Stable Card 5 is the ready red-1 focus and Stable Card 7 is the side card.
    # Their distinctness remains a correlated fact, so the side card's marginal
    # Good Touch mask still retains every useful red identity, including red 1.
    assert int(notes.stable_card_id[2]) == 7
    assert int(notes.good_touch_identity_mask[2]) == sum(
        1 << identity for identity in (0, 1, 2, 3, 4)
    )
    assert int(notes.play_identity_mask[2]) == 0
    assert int(notes.five_save_identity_mask[2]) == 0
    assert int(notes.two_save_identity_mask[2]) == 0
    assert int(notes.critical_save_identity_mask[2]) == 0
    assert bool(
        jnp.any(
            _applicable_source_good_touch_rows(
                historical,
                source_transition=0,
                stable_card_id=7,
            )
        )
    )


def test_side_good_touch_note_disappears_when_source_is_proven_mistaken() -> None:
    """Later focus proof retracts every side note owned by its source clue."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(152, dtype=jnp.uint32),
        boundary_zero_game=_game(
            (
                10,
                11,
                12,
                13,
                14,
                1,
                5,
                2,
                6,
                7,
                15,
                16,
                17,
                18,
                19,
            )
        ),
    )
    archive = h_group.record_transition(
        implementation,
        archive,
        _color_clue(1, 0),
    )

    before_proof = _evaluate(
        implementation,
        archive,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
    )
    assert not bool(before_proof.result.mistaken_actions.valid[0])
    assert bool(
        jnp.any(
            _applicable_source_good_touch_rows(
                before_proof,
                source_transition=0,
                stable_card_id=7,
            )
        )
    )

    # Rotate back to Cathy, who proves that the red focus is an invalid R2.
    archive = h_group.record_transition(implementation, archive, _clue(2, 0))
    archive = h_group.record_transition(implementation, archive, _clue(1, 1))
    after_proof = _evaluate(
        implementation,
        archive,
        target_boundary=1,
        evidence_boundary=3,
        perspective_player=1,
    )

    assert bool(after_proof.result.mistaken_actions.valid[0])
    assert int(after_proof.result.card_notes.good_touch_identity_mask[2]) == 0
    assert not bool(
        jnp.any(
            _applicable_source_good_touch_rows(
                after_proof,
                source_transition=0,
                stable_card_id=7,
            )
        )
    )


def test_side_good_touch_keeps_marginal_overlap_with_focused_play() -> None:
    """A side domain is not subtracted merely because the focus can Play it."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(154, dtype=jnp.uint32),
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
                15,
                16,
                17,
                18,
                19,
            )
        ),
    )
    archive = h_group.record_transition(implementation, archive, _clue(1, 0))

    historical = _evaluate(
        implementation,
        archive,
        target_boundary=1,
        evidence_boundary=1,
        perspective_player=1,
    )
    notes = historical.result.card_notes
    rank_one_domain = sum(1 << identity for identity in (0, 5, 10, 15, 20))

    assert int(notes.stable_card_id[0]) == 5
    assert int(notes.stable_card_id[1]) == 6
    assert int(notes.play_identity_mask[0]) == rank_one_domain
    assert int(notes.good_touch_identity_mask[1]) == rank_one_domain
    assert (
        int(notes.good_touch_identity_mask[1] & notes.play_identity_mask[0])
        == rank_one_domain
    )
    assert bool(
        jnp.any(
            _applicable_source_good_touch_rows(
                historical,
                source_transition=0,
                stable_card_id=6,
            )
        )
    )
