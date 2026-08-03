"""Public regressions for H-Group effectively-gotten hand geometry."""

from __future__ import annotations

import jax.numpy as jnp

from obl.obl_train.conventions import h_group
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
    FocusedMeaning,
    ObligationKind,
)
_ACTION_COUNT = 31
_NOOP_ACTION_ID = 30
_BLUE = 4
_GREEN = 2
_RED = 0
_YELLOW = 1
_RANK_ONE = 0
_RANK_TWO = 1
_RANK_FIVE = 4


def _game(dealt_identities: tuple[int, ...]) -> BoundaryZeroGame:
    """Build one three-player standard game from an explicit initial deal."""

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
    hand_valid = jnp.zeros((MAX_PLAYERS, MAX_HAND_SIZE), dtype=jnp.bool_)
    for player in range(3):
        start = player * MAX_HAND_SIZE
        hands = hands.at[player].set(
            jnp.asarray(deck[start : start + MAX_HAND_SIZE], dtype=jnp.uint8)
        )
        hand_valid = hand_valid.at[player].set(True)

    dealt = 3 * MAX_HAND_SIZE
    draw = jnp.zeros((MAX_CARDS,), dtype=jnp.uint8)
    draw_valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
    draw = draw.at[: 50 - dealt].set(
        jnp.asarray(deck[dealt:], dtype=jnp.uint8)
    )
    draw_valid = draw_valid.at[: 50 - dealt].set(True)
    return BoundaryZeroGame(
        num_players=jnp.asarray(3, dtype=jnp.int8),
        hand_size=jnp.asarray(MAX_HAND_SIZE, dtype=jnp.int8),
        first_player=jnp.asarray(0, dtype=jnp.int8),
        initial_hand_valid=hand_valid,
        initial_hand_identity=hands,
        draw_pile_valid=draw_valid,
        draw_pile_identity=draw,
    )


def _clue(target: int, value: int, *, color: bool) -> CanonicalTransition:
    """Build one canonical color or rank clue."""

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
    """Build one canonical play of a Stable Card ID."""

    return CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.PLAY, dtype=jnp.uint8),
        card_id=jnp.asarray(card_id, dtype=jnp.int8),
        target_player=jnp.asarray(-1, dtype=jnp.int8),
        clue_value=jnp.asarray(-1, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )


def _initialize(
    dealt_identities: tuple[int, ...],
) -> tuple[h_group.ArchiveReplaySpine, h_group.HSMArchiveState]:
    """Initialize a public archive for an explicit three-player deal."""

    implementation = h_group.ArchiveReplaySpine()
    archive = h_group.initialize_archive(
        implementation,
        generation_id=jnp.asarray(151, dtype=jnp.uint32),
        boundary_zero_game=_game(dealt_identities),
    )
    return implementation, archive


def _record(
    implementation: h_group.ArchiveReplaySpine,
    archive: h_group.HSMArchiveState,
    *transitions: CanonicalTransition,
) -> h_group.HSMArchiveState:
    """Record a short public chronological transition sequence."""

    for transition in transitions:
        archive = h_group.record_transition(implementation, archive, transition)
    return archive


def _evaluate(
    implementation: h_group.ArchiveReplaySpine,
    archive: h_group.HSMArchiveState,
    *,
    boundary: int,
    perspective: int,
    legal_action_ids: tuple[int, ...],
) -> h_group.HSMResult:
    """Evaluate one public full-diagnostic coordinate."""

    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_)
    if legal_action_ids:
        legal = legal.at[jnp.asarray(legal_action_ids, dtype=jnp.int32)].set(True)
    outcome = h_group.evaluate_hsm(
        implementation,
        archive,
        target_boundary=jnp.asarray(boundary, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(boundary, dtype=jnp.int16),
        perspective_player=jnp.asarray(perspective, dtype=jnp.int8),
        action_count=jnp.asarray(_ACTION_COUNT, dtype=jnp.int8),
        noop_action_id=jnp.asarray(_NOOP_ACTION_ID, dtype=jnp.int8),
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
    return outcome.success.result


def _current_obligation_candidate(result: h_group.HSMResult, row: int) -> int:
    """Return the current Stable Card ID for one materialized obligation."""

    index = int(result.obligations.current_candidate_index[row])
    return int(result.obligations.candidate_card_ids[row, index])


def _finessed_side_card_archive() -> tuple[
    h_group.ArchiveReplaySpine,
    h_group.HSMArchiveState,
]:
    """Build a boundary where Bob's slot-4 R1 has a surviving Finesse."""

    implementation, archive = _initialize(
        (
            10,
            11,
            12,
            13,
            14,  # Alice: G1-G5.
            21,
            22,
            5,
            23,
            0,  # Bob: B2, B3, Y1, B4, R1.
            1,
            6,
            7,
            8,
            9,  # Cathy: R2, Y2-Y5.
        )
    )
    archive = _record(
        implementation,
        archive,
        _clue(2, _RED, color=True),
        _clue(0, _GREEN, color=True),
        _clue(0, _RANK_ONE, color=False),
    )
    return implementation, archive


def test_surviving_finesse_is_effectively_gotten_for_current_focus() -> None:
    """A later clue focuses its new Y1 instead of its finessed side-card R1."""

    implementation, archive = _finessed_side_card_archive()

    # Alice's rank-1 clue to Bob touches Y1 in slot 2 and the surviving
    # finessed R1 in slot 4. Only Y1 is newly gotten.
    result = _evaluate(
        implementation,
        archive,
        boundary=3,
        perspective=0,
        legal_action_ids=(20,),
    )
    finesse_rows = [
        row
        for row in jnp.where(result.obligations.valid)[0].tolist()
        if int(result.obligations.kind[row]) == int(ObligationKind.FINESSE)
        and int(result.obligations.source_transition_index[row]) == 0
    ]

    assert len(finesse_rows) == 1
    assert _current_obligation_candidate(result, finesse_rows[0]) == 9
    assert int(result.action_classification.clue_focus_slot[20]) == 2
    assert bool(
        result.action_classification.focused_meaning_mask[20, FocusedMeaning.PLAY]
    )
    assert bool(
        result.action_classification.semantic_evidence_mask[
            20, EvidenceFlag.PLAY_READY
        ]
    )
    assert bool(result.action_classification.final_follow_mask[20])


def test_historical_focus_uses_the_same_effectively_gotten_state() -> None:
    """Replay retains the Y1 focus selected while the earlier Finesse survived."""

    implementation, archive = _finessed_side_card_archive()
    archive = h_group.record_transition(
        implementation,
        archive,
        _clue(1, _RANK_ONE, color=False),
    )

    result = _evaluate(
        implementation,
        archive,
        boundary=4,
        perspective=1,
        legal_action_ids=(7,),
    )
    source_focus_ids = {
        int(result.play_connections.focus_card_id[row])
        for row in jnp.where(result.play_connections.valid)[0].tolist()
        if int(result.play_connections.source_transition_index[row]) == 3
    }

    assert source_focus_ids == {7}
    assert int(result.card_notes.stable_card_id[2]) == 7
    assert int(result.card_notes.ready_play_identity_mask[2]) & (1 << 5)
    assert bool(
        result.action_classification.rule_follow_mask[Classifier.PLAY_RESPONSE, 7]
    )
    assert bool(result.action_classification.final_follow_mask[7])


def test_surviving_finesse_is_effectively_gotten_for_chop() -> None:
    """A finessed final unclued card is not the owner's discardable chop."""

    implementation, archive = _initialize(
        (
            10,
            11,
            12,
            13,
            14,  # Alice: G1-G5.
            0,
            20,
            21,
            22,
            23,  # Bob: R1, B1-B4.
            1,
            5,
            6,
            7,
            8,  # Cathy: R2, Y1-Y4.
        )
    )
    archive = _record(
        implementation,
        archive,
        _clue(1, _BLUE, color=True),
        _clue(0, _GREEN, color=True),
        _clue(0, _RANK_ONE, color=False),
        _clue(2, _RED, color=True),
    )

    result = _evaluate(
        implementation,
        archive,
        boundary=4,
        perspective=1,
        legal_action_ids=(0,),
    )
    finesse_rows = [
        row
        for row in jnp.where(result.obligations.valid)[0].tolist()
        if int(result.obligations.kind[row]) == int(ObligationKind.FINESSE)
        and int(result.obligations.source_transition_index[row]) == 3
    ]

    assert len(finesse_rows) == 1
    assert _current_obligation_candidate(result, finesse_rows[0]) == 5
    assert not bool(
        result.action_classification.rule_follow_mask[
            Classifier.TRASH_BEFORE_CHOP, 0
        ]
    )
    assert bool(
        result.action_classification.rule_violation_mask[
            Classifier.TRASH_BEFORE_CHOP, 0
        ]
    )
    assert bool(result.action_classification.final_violation_mask[0])


def test_current_and_replay_both_reject_a_second_unresolved_finesse() -> None:
    """An invisible clue reveals the next slot but does not permit stacking.

    Alice's first clue gives Bob an unresolved R1 Finesse. Because that R1 is
    effectively gotten, Bob's Y1 becomes his geometric finesse position for
    Alice's later Y2 clue. The old obligation still survives, however, so the
    later clue must not establish a second Finesse for Bob. Candidate
    classification and chronological replay must make that same decision.
    """

    implementation, archive = _initialize(
        (
            10,
            11,
            12,
            13,
            14,  # Alice: G1-G5.
            20,
            15,
            16,
            5,
            0,  # Bob: B1, W1, W2, Y1, R1.
            1,
            6,
            17,
            22,
            12,  # Cathy: R2, Y2, W3, B3, G3.
        )
    )
    archive = _record(
        implementation,
        archive,
        _clue(2, _RED, color=True),
        _clue(0, _GREEN, color=True),
        _clue(0, _RANK_FIVE, color=False),
    )

    # Action 16 is Alice's Yellow clue to Cathy. It would use Bob's Y1 if
    # merely selecting the next finesse-position card were sufficient.
    current = _evaluate(
        implementation,
        archive,
        boundary=3,
        perspective=0,
        legal_action_ids=(16,),
    )
    assert not bool(
        current.action_classification.semantic_evidence_mask[
            16, EvidenceFlag.PLAY_FINESSE
        ]
    )
    assert not bool(
        current.action_classification.focused_meaning_mask[
            16, FocusedMeaning.PLAY
        ]
    )
    assert not bool(
        jnp.any(
            current.obligations.valid
            & (current.obligations.source_transition_index == 3)
            & (current.obligations.kind == int(ObligationKind.FINESSE))
        )
    )
    assert bool(current.action_classification.final_violation_mask[16])

    archive = h_group.record_transition(
        implementation,
        archive,
        _clue(2, _YELLOW, color=True),
    )
    replayed = _evaluate(
        implementation,
        archive,
        boundary=4,
        perspective=1,
        legal_action_ids=(),
    )
    assert not bool(
        jnp.any(
            replayed.play_connections.valid
            & (replayed.play_connections.source_transition_index == 3)
        )
    )
    assert not bool(
        jnp.any(
            replayed.obligations.valid
            & (replayed.obligations.source_transition_index == 3)
        )
    )


def test_historical_effective_gotten_state_feeds_forward_across_finesses() -> None:
    """A replay-created Finesse changes the focus of every later clue.

    Source 1 finesses Cathy's R2. That invisible clue makes source 3 focus
    Cathy's Y2 instead of R2, establishing a Y1 Finesse on Bob. Source 5 must
    then treat Bob's Y1 as gotten and focus his newly touched G1. This requires
    one chronological semantic state: a projection that discovers source 3
    only after source 1 and never feeds it forward will incorrectly focus Y1.
    """

    implementation, archive = _initialize(
        (
            0,
            11,
            16,
            23,
            2,  # Alice: R1, G2, W2, B4, R3.
            21,
            19,
            22,
            10,
            5,  # Bob: B2, W5, B3, G1, Y1.
            20,
            12,
            17,
            6,
            1,  # Cathy: B1, G3, W3, Y2, R2.
        )
    )
    archive = _record(
        implementation,
        archive,
        _play(0),
        _clue(0, _RED, color=True),
        _clue(1, _RANK_FIVE, color=False),
        _clue(2, _RANK_TWO, color=False),
        _clue(0, _GREEN, color=True),
        _clue(1, _RANK_ONE, color=False),
    )

    result = _evaluate(
        implementation,
        archive,
        boundary=6,
        perspective=1,
        legal_action_ids=(),
    )
    source_three_finesses = [
        row
        for row in jnp.where(result.obligations.valid)[0].tolist()
        if int(result.obligations.source_transition_index[row]) == 3
        and int(result.obligations.kind[row]) == int(ObligationKind.FINESSE)
    ]
    source_five_focus_ids = {
        int(result.play_connections.focus_card_id[row])
        for row in jnp.where(result.play_connections.valid)[0].tolist()
        if int(result.play_connections.source_transition_index[row]) == 5
    }

    assert len(source_three_finesses) == 1
    assert _current_obligation_candidate(result, source_three_finesses[0]) == 9
    assert source_five_focus_ids == {8}
    assert int(result.card_notes.stable_card_id[3]) == 8
    assert int(result.card_notes.ready_play_identity_mask[3]) & (1 << 10)


def test_current_and_replay_apply_prompt_precedence_to_a_prior_finesse() -> None:
    """An invisible clue makes the old Finesse a Prompt, not Finesse Position."""

    implementation, archive = _initialize(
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
            5,
            1,
            6,
            7,
            8,
        )
    )
    archive = _record(
        implementation,
        archive,
        _clue(2, _RED, color=True),
        _clue(2, 1, color=True),
        _clue(0, _GREEN, color=True),
    )

    current = _evaluate(
        implementation,
        archive,
        boundary=3,
        perspective=0,
        legal_action_ids=(15,),
    )
    current_source_rows = [
        row
        for row in jnp.where(current.obligations.valid)[0].tolist()
        if int(current.obligations.source_transition_index[row]) == 3
    ]
    assert len(current_source_rows) == 1
    current_source_row = current_source_rows[0]
    assert int(current.obligations.kind[current_source_row]) == int(
        ObligationKind.PROMPT
    )
    assert _current_obligation_candidate(current, current_source_row) == 9
    assert not bool(
        current.action_classification.semantic_evidence_mask[
            15, EvidenceFlag.PLAY_FINESSE
        ]
    )
    assert bool(
        current.action_classification.semantic_evidence_mask[
            15, EvidenceFlag.PLAY_PROMPT
        ]
    )

    archive = h_group.record_transition(
        implementation,
        archive,
        _clue(2, _RED, color=True),
    )
    replayed = _evaluate(
        implementation,
        archive,
        boundary=4,
        perspective=1,
        legal_action_ids=(),
    )
    replayed_source_rows = jnp.where(
        replayed.obligations.valid
        & (replayed.obligations.source_transition_index == 3)
    )[0].tolist()
    assert len(replayed_source_rows) == 1
    replayed_source_row = replayed_source_rows[0]
    assert int(replayed.obligations.kind[replayed_source_row]) == int(
        ObligationKind.PROMPT
    )
    assert _current_obligation_candidate(replayed, replayed_source_row) == 9
    assert bool(
        jnp.any(
            replayed.play_connections.valid
            & (replayed.play_connections.source_transition_index == 3)
        )
    )


def test_surviving_prompt_uses_the_same_effectively_gotten_focus_contract() -> None:
    """A Prompt candidate remains gotten when a later clue adds new cards."""

    implementation, archive = _initialize(
        (
            10,
            11,
            12,
            13,
            14,
            0,
            1,
            2,
            3,
            4,
            20,
            21,
            22,
            23,
            24,
        )
    )
    archive = _record(
        implementation,
        archive,
        _clue(1, _RANK_ONE, color=False),
        _clue(2, _RANK_FIVE, color=False),
        _clue(1, _RANK_TWO, color=False),
    )

    result = _evaluate(
        implementation,
        archive,
        boundary=3,
        perspective=0,
        legal_action_ids=(10,),
    )
    prompt_rows = [
        row
        for row in jnp.where(result.obligations.valid)[0].tolist()
        if int(result.obligations.kind[row]) == int(ObligationKind.PROMPT)
        and int(result.obligations.source_transition_index[row]) == 2
    ]

    assert len(prompt_rows) == 1
    assert _current_obligation_candidate(result, prompt_rows[0]) == 5
    assert int(result.action_classification.clue_focus_slot[10]) == 2
