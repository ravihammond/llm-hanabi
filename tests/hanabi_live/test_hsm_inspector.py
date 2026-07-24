from __future__ import annotations

import jax.numpy as jnp

from hanabi_live.hsm_diagnostics import PhysicalTruthSnapshot
from hanabi_live.hsm_inspector import serialize_hsm_snapshot
from obl.obl_train.conventions.h_group.config import semantic_profile_from_config
from obl.obl_train.conventions.h_group.contract import (
    MAX_ACTIONS,
    EvidenceFlag,
    ExactStatus,
    FocusedMeaning,
    HSMEvaluationRequest,
    empty_hsm_result,
)


def test_hsm_snapshot_serializer_exposes_complete_browser_contract() -> None:
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(2, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(4, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.arange(MAX_ACTIONS) < 20,
        semantic_profile=semantic_profile_from_config({}),
    )
    result = empty_hsm_result(
        generation_id=jnp.asarray(7, dtype=jnp.uint32),
        request=request,
        exact_status=ExactStatus.EXACT_RELAXED,
    )
    result = result.replace(
        card_notes=result.card_notes.replace(
            valid=result.card_notes.valid.at[0].set(True),
            stable_card_id=result.card_notes.stable_card_id.at[0].set(12),
            ready_play_identity_mask=result.card_notes.ready_play_identity_mask.at[
                0
            ].set(1),
            prompt_identity_mask=result.card_notes.prompt_identity_mask.at[0].set(2),
        ),
        action_classification=result.action_classification.replace(
            available=jnp.asarray(True),
            final_follow_mask=result.action_classification.final_follow_mask.at[3].set(
                True
            ),
            final_violation_mask=result.action_classification.final_violation_mask.at[
                4
            ].set(True),
            focused_meaning_mask=result.action_classification.focused_meaning_mask.at[
                3, int(FocusedMeaning.PLAY)
            ].set(True),
            semantic_evidence_mask=result.action_classification.semantic_evidence_mask.at[
                3, int(EvidenceFlag.PLAY_READY)
            ].set(
                True
            ),
        ),
    )

    snapshot = serialize_hsm_snapshot(
        result,
        actor_player=0,
        player_names=["Alice", "Bob"],
        action_time_record=None,
        physical_truth=PhysicalTruthSnapshot(
            generation_id=7,
            target_boundary=2,
            hand_card_ids=((12,), (13,)),
            hand_identities=((0,), (24,)),
        ),
    )

    assert snapshot["targetBoundary"] == 2
    assert snapshot["evidenceBoundary"] == 4
    assert snapshot["cards"][0] == {
        "stableCardID": 12,
        "player": 0,
        "slot": 0,
        "summary": "Ready Play · Prompt",
        "notes": ["Play Ready", "Prompt"],
        "play": "ready",
        "saves": [],
        "trash": False,
        "connections": [],
        "obligations": [],
    }
    assert snapshot["legalActions"][3]["classification"] == "follow"
    assert snapshot["legalActions"][3]["kind"] == "discard"
    assert snapshot["legalActions"][3]["slot"] == 3
    assert snapshot["legalActions"][3]["focusedMeanings"] == ["Play"]
    assert snapshot["legalActions"][3]["semanticEvidence"] == ["Play Ready"]
    assert snapshot["legalActions"][4]["classification"] == "violation"
    assert snapshot["solver"]["exactStatus"] == "exact_relaxed"
    assert snapshot["physicalTruth"]["cards"] == [
        {"stableCardID": 12, "identity": 0},
        {"stableCardID": 13, "identity": 24},
    ]
    assert "target=2 evidence=4" in snapshot["plainText"]


def test_hsm_snapshot_serializer_does_not_classify_a_terminal_boundary() -> None:
    request = HSMEvaluationRequest(
        target_boundary=jnp.asarray(3, dtype=jnp.int16),
        evidence_boundary=jnp.asarray(3, dtype=jnp.int16),
        perspective_player=jnp.asarray(0, dtype=jnp.int8),
        action_count=jnp.asarray(21, dtype=jnp.int8),
        noop_action_id=jnp.asarray(20, dtype=jnp.int8),
        legal_action_mask=jnp.arange(MAX_ACTIONS) < 20,
        semantic_profile=semantic_profile_from_config({}),
    )
    result = empty_hsm_result(
        generation_id=jnp.asarray(7, dtype=jnp.uint32),
        request=request,
        exact_status=ExactStatus.EXACT_TRUSTED,
    )

    snapshot = serialize_hsm_snapshot(
        result,
        actor_player=0,
        player_names=["Alice", "Bob"],
        action_time_record=None,
        physical_truth=None,
    )

    assert snapshot["legalActions"] == []
    assert snapshot["ruleRows"] == []
    assert snapshot["diagnosticInterpretation"] == (
        "action classification unavailable outside an actual actor decision boundary"
    )
