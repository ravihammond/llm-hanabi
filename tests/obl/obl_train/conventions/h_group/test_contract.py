"""Fixed-shape public schema tests for the canonical HSM contract."""

from __future__ import annotations

from dataclasses import fields

import jax
import jax.numpy as jnp
import pytest

from obl.obl_train.conventions.h_group.config import semantic_profile_from_config
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    MAX_CARDS,
    MAX_CONNECTIONS,
    MAX_HAND_SIZE,
    MAX_OBLIGATIONS,
    MAX_PLAYERS,
    MAX_TRANSITIONS,
    NUM_CLASSIFIERS,
    NUM_EVIDENCE_FLAGS,
    NUM_FOCUSED_MEANINGS,
    NUM_IDENTITIES,
    ActionKind,
    CanonicalTransition,
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
    GroundedRepair,
    HSMEvaluationRequest,
    HSMResult,
    empty_hsm_result,
)
from obl.obl_train.conventions.h_group.outcomes import validate_hsm_result


def _request() -> HSMEvaluationRequest:
    legal = jnp.zeros((MAX_ACTIONS,), dtype=jnp.bool_).at[:21].set(True)
    return HSMEvaluationRequest(
        target_boundary=jnp.asarray(0, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(0, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=legal,
        semantic_profile=semantic_profile_from_config({}),
    )


def test_standard_hanabi_axes_are_frozen() -> None:
    """The public shapes must cover every accepted standard-Hanabi topology."""

    assert (MAX_PLAYERS, MAX_HAND_SIZE, NUM_IDENTITIES, MAX_ACTIONS) == (5, 5, 25, 49)
    assert MAX_CARDS == MAX_CONNECTIONS == MAX_OBLIGATIONS == 50
    assert MAX_TRANSITIONS == 89
    assert NUM_CLASSIFIERS == len(Classifier) == 9
    assert NUM_FOCUSED_MEANINGS == len(FocusedMeaning) == 4
    assert NUM_EVIDENCE_FLAGS == len(EvidenceFlag) == 8
    assert "DELAYED" not in " ".join(member.name for member in FocusedMeaning)


def test_play_connections_are_action_evidence_not_focused_meanings() -> None:
    """Direct, Prompt, and Finesse explain one focused Play meaning."""

    assert tuple(FocusedMeaning) == (
        FocusedMeaning.PLAY,
        FocusedMeaning.FIVE_SAVE,
        FocusedMeaning.TWO_SAVE,
        FocusedMeaning.CRITICAL_SAVE,
    )
    assert EvidenceFlag.PLAY_READY in EvidenceFlag
    assert EvidenceFlag.PLAY_PROMPT in EvidenceFlag
    assert EvidenceFlag.PLAY_FINESSE in EvidenceFlag
    assert NUM_EVIDENCE_FLAGS == len(EvidenceFlag) == 8


def test_public_inputs_are_numeric_fixed_shape_pytrees() -> None:
    """Transitions, repairs, and requests carry no workflow-specific objects."""

    transition = CanonicalTransition(
        action_kind=jnp.asarray(ActionKind.PLAY, dtype=jnp.uint8),
        card_id=jnp.asarray(3, dtype=jnp.int8),
        target_player=jnp.asarray(-1, dtype=jnp.int8),
        clue_value=jnp.asarray(-1, dtype=jnp.int8),
        clue_is_color=jnp.asarray(False, dtype=jnp.bool_),
    )
    repair = GroundedRepair(
        generation_id=jnp.asarray(7, dtype=jnp.uint32),
        available_from_boundary=jnp.asarray(0, dtype=jnp.int16),
        card_id=jnp.asarray(3, dtype=jnp.int8),
        allowed_identity_mask=jnp.asarray((1 << NUM_IDENTITIES) - 1, dtype=jnp.uint32),
        excluded_identity_mask=jnp.asarray(0, dtype=jnp.uint32),
    )

    leaves = jax.tree_util.tree_leaves((transition, repair, _request()))

    assert leaves
    assert all(hasattr(leaf, "dtype") and leaf.dtype.kind in "biu" for leaf in leaves)


def test_empty_result_exposes_the_complete_fixed_shape_contract() -> None:
    """Every workflow receives the same complete, canonically padded result."""

    result = empty_hsm_result(
        generation_id=jnp.asarray(7, dtype=jnp.uint32),
        request=_request(),
    )

    assert isinstance(result, HSMResult)
    assert result.card_notes.valid.shape == (MAX_HAND_SIZE,)
    assert result.card_notes.candidate_identity_mask.shape == (MAX_HAND_SIZE,)
    assert result.card_notes.play_identity_mask.shape == (MAX_HAND_SIZE,)
    assert result.card_notes.ready_play_identity_mask.shape == (MAX_HAND_SIZE,)
    assert result.card_notes.waiting_play_identity_mask.shape == (MAX_HAND_SIZE,)
    assert result.card_notes.five_save_identity_mask.shape == (MAX_HAND_SIZE,)
    assert result.card_notes.two_save_identity_mask.shape == (MAX_HAND_SIZE,)
    assert result.card_notes.critical_save_identity_mask.shape == (MAX_HAND_SIZE,)
    assert result.card_notes.prompt_identity_mask.shape == (MAX_HAND_SIZE,)
    assert result.card_notes.finesse_identity_mask.shape == (MAX_HAND_SIZE,)
    assert result.card_notes.good_touch_identity_mask.shape == (MAX_HAND_SIZE,)
    assert result.card_notes.trash_identity_mask.shape == (MAX_HAND_SIZE,)
    assert result.play_connections.prerequisite_card_ids.shape == (
        MAX_CONNECTIONS,
        MAX_CARDS,
    )
    assert result.play_connections.source_transition_index.shape == (MAX_CONNECTIONS,)
    assert result.play_connections.available_from_boundary.shape == (MAX_CONNECTIONS,)
    assert result.play_connections.provenance_id.shape == (MAX_CONNECTIONS,)
    assert result.obligations.candidate_card_ids.shape == (
        MAX_OBLIGATIONS,
        MAX_HAND_SIZE,
    )
    assert result.obligations.source_transition_index.shape == (MAX_OBLIGATIONS,)
    assert result.obligations.available_from_boundary.shape == (MAX_OBLIGATIONS,)
    assert result.obligations.provenance_id.shape == (MAX_OBLIGATIONS,)
    assert result.action_classification.rule_follow_mask.shape == (
        NUM_CLASSIFIERS,
        MAX_ACTIONS,
    )
    assert result.action_classification.available.shape == ()
    assert not bool(result.action_classification.available)
    assert result.action_classification.focused_meaning_mask.shape == (
        MAX_ACTIONS,
        NUM_FOCUSED_MEANINGS,
    )
    assert result.action_classification.semantic_evidence_mask.shape == (
        MAX_ACTIONS,
        NUM_EVIDENCE_FLAGS,
    )
    assert len(jax.tree_util.tree_leaves(result)) > 0
    assert all(
        "workflow" not in field.name and "delayed" not in field.name
        for field in fields(HSMResult)
    )


def test_final_masks_are_disjoint_non_complementary_and_noop_neutral() -> None:
    """Neutral legal actions are valid and acting-player NOOP is unclassified."""

    result = empty_hsm_result(
        generation_id=jnp.asarray(7, dtype=jnp.uint32),
        request=_request(),
    )
    classification = result.action_classification.replace(
        available=jnp.asarray(True, dtype=jnp.bool_),
        final_follow_mask=result.action_classification.final_follow_mask.at[0].set(
            True
        ),
        final_violation_mask=result.action_classification.final_violation_mask.at[
            1
        ].set(True),
    )
    result = result.replace(action_classification=classification)

    validate_hsm_result(result, _request())

    assert not bool(classification.final_follow_mask[2])
    assert not bool(classification.final_violation_mask[2])
    assert not bool(classification.final_follow_mask[20])
    assert not bool(classification.final_violation_mask[20])


def test_result_validation_rejects_overlapping_final_masks() -> None:
    """An action cannot be both final follow and final violation."""

    result = empty_hsm_result(
        generation_id=jnp.asarray(7, dtype=jnp.uint32),
        request=_request(),
    )
    classification = result.action_classification.replace(
        final_follow_mask=result.action_classification.final_follow_mask.at[0].set(
            True
        ),
        final_violation_mask=result.action_classification.final_violation_mask.at[
            0
        ].set(True),
    )

    with pytest.raises(ValueError, match="disjoint"):
        validate_hsm_result(
            result.replace(action_classification=classification),
            _request(),
        )


def test_result_validation_rejects_capacity_overflow() -> None:
    """A truncated fixed-shape semantic projection cannot be published."""

    request = _request()
    result = empty_hsm_result(
        generation_id=jnp.asarray(7, dtype=jnp.uint32),
        request=request,
    )
    capacity = result.capacity_diagnostics.replace(
        within_proven_capacity=jnp.asarray(False, dtype=jnp.bool_),
        connection_count=jnp.asarray(MAX_CONNECTIONS + 1, dtype=jnp.int8),
    )

    with pytest.raises(ValueError, match="capacity"):
        validate_hsm_result(result.replace(capacity_diagnostics=capacity), request)


def test_result_validation_rejects_per_rule_noop_classification() -> None:
    """NOOP cannot be classified by an individual HSM Classification Row."""

    request = _request()
    result = empty_hsm_result(
        generation_id=jnp.asarray(7, dtype=jnp.uint32),
        request=request,
    )
    classification = result.action_classification.replace(
        available=jnp.asarray(True, dtype=jnp.bool_),
        rule_follow_mask=result.action_classification.rule_follow_mask.at[0, 20].set(
            True
        ),
    )

    with pytest.raises(ValueError, match="NOOP"):
        validate_hsm_result(
            result.replace(action_classification=classification),
            request,
        )


def test_result_validation_rejects_rows_when_classification_is_unavailable() -> None:
    """A non-acting perspective cannot publish hypothetical action semantics."""

    request = _request()
    result = empty_hsm_result(
        generation_id=jnp.asarray(7, dtype=jnp.uint32),
        request=request,
    )
    classification = result.action_classification.replace(
        rule_violation_mask=result.action_classification.rule_violation_mask.at[
            0, 0
        ].set(True),
    )

    with pytest.raises(ValueError, match="unavailable"):
        validate_hsm_result(
            result.replace(action_classification=classification),
            request,
        )


@pytest.mark.parametrize(
    ("action_id", "legal_action_mask", "match"),
    [
        (2, jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_).at[2].set(False), "legal"),
        (21, jnp.ones((MAX_ACTIONS,), dtype=jnp.bool_), "padded"),
    ],
)
def test_result_validation_rejects_per_rule_rows_outside_the_action_projection(
    action_id: int,
    legal_action_mask: jnp.ndarray,
    match: str,
) -> None:
    """Per-rule classification stays within legal, topology-valid actions."""

    request = _request().replace(legal_action_mask=legal_action_mask)
    result = empty_hsm_result(
        generation_id=jnp.asarray(7, dtype=jnp.uint32),
        request=request,
    )
    classification = result.action_classification.replace(
        available=jnp.asarray(True, dtype=jnp.bool_),
        rule_follow_mask=result.action_classification.rule_follow_mask.at[
            0, action_id
        ].set(True),
    )

    with pytest.raises(ValueError, match=match):
        validate_hsm_result(
            result.replace(action_classification=classification),
            request,
        )
