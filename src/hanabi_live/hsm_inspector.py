"""Browser presentation adapter for complete observer-relative HSM results."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Sequence
from typing import Any

import numpy as np

from hanabi_live.hsm_diagnostics import LiveHSMFatalError
from obl.obl_train.conventions.h_group.contract import (
    ActionTimeClassificationRecord,
    Classifier,
    EvidenceFlag,
    ExactStatus,
    FocusedMeaning,
    HSMEvaluationFailure,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMFullDiagnosticPayload,
    HSMResult,
    ObligationKind,
)

_RULE_NAMES = {
    Classifier.FOCUSED_CLUE: "Focused Clue",
    Classifier.PLAY_RESPONSE: "Play Response",
    Classifier.PROMPT_RESPONSE: "Prompt Response",
    Classifier.FINESSE_RESPONSE: "Finesse Response",
    Classifier.GOOD_TOUCH: "Good Touch",
    Classifier.SAVE_PRINCIPLE: "Save Principle",
    Classifier.MCVP: "MCVP",
    Classifier.EARLY_GAME: "Early Game",
    Classifier.TRASH_BEFORE_CHOP: "Trash Before Chop",
}
_FOCUSED_MEANING_NAMES = {
    FocusedMeaning.PLAY: "Play",
    FocusedMeaning.FIVE_SAVE: "5 Save",
    FocusedMeaning.TWO_SAVE: "2 Save",
    FocusedMeaning.CRITICAL_SAVE: "Critical Save",
}
_EVIDENCE_NAMES = {
    EvidenceFlag.TEMPO: "Tempo",
    EvidenceFlag.PLAY_READY: "Play Ready",
    EvidenceFlag.PLAY_WAITING: "Play Waiting",
    EvidenceFlag.SAVE_PRINCIPLE_APPLIED: "Save Principle Applied",
    EvidenceFlag.KNOWN_TRASH_DISCARD: "Known Trash Discard",
    EvidenceFlag.CHOP_DISCARD: "Chop Discard",
}


def serialize_hsm_snapshot(
    payload: HSMFullDiagnosticPayload,
    *,
    actor_player: int,
    player_names: Sequence[str],
    action_time_record: ActionTimeClassificationRecord | None,
    physical_truth: Any | None,
    legal_action_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Translate the numeric HSM contract without recomputing semantics."""

    result = payload.result
    perspective = int(result.perspective_player)
    cards = _serialize_cards(result, perspective, player_names)
    classification = result.action_classification
    valid = np.asarray(classification.action_valid, dtype=bool)
    legal = (
        valid.copy()
        if legal_action_mask is None
        else np.asarray(legal_action_mask, dtype=bool)
    )
    # Canonical NOOP is structurally valid but is never a player decision.
    legal &= np.arange(legal.shape[0]) < int(np.count_nonzero(valid)) - 1
    follow = np.asarray(classification.final_follow_mask, dtype=bool)
    violation = np.asarray(classification.final_violation_mask, dtype=bool)
    legal_actions = _serialize_legal_actions(
        classification,
        legal,
        actor_player=actor_player,
        player_names=player_names,
    )

    rule_follow = np.asarray(classification.rule_follow_mask, dtype=bool)
    rule_violation = np.asarray(classification.rule_violation_mask, dtype=bool)
    rule_rows = [
        {
            "rule": _RULE_NAMES[Classifier(index)],
            "follow": [int(value) for value in np.flatnonzero(rule_follow[index])],
            "violation": [
                int(value) for value in np.flatnonzero(rule_violation[index])
            ],
        }
        for index in range(rule_follow.shape[0])
    ]
    relaxed = result.relaxed_sources
    relaxed_indexes = np.asarray(relaxed.source_transition_index)
    relaxed_valid = np.asarray(relaxed.valid, dtype=bool)
    relaxed_sources = [
        f"transition {int(index)}" for index in relaxed_indexes[relaxed_valid]
    ]
    solver = result.solver_diagnostics
    capacity = result.capacity_diagnostics
    exact_name = (
        "exact_trusted"
        if int(result.exact_status) == int(ExactStatus.EXACT_TRUSTED)
        else "exact_relaxed"
    )
    target = int(result.target_boundary)
    evidence = int(result.evidence_boundary)
    perspective_name = player_names[perspective]
    classification_visible = (
        bool(classification.available) and perspective == actor_player
    )
    diagnostic = (
        "action classification unavailable outside an actual actor decision boundary"
        if not classification_visible
        else _classification_summary(follow, violation)
    )
    diagnosis_result = result.replace(
        card_notes=payload.diagnoses.card_notes,
        play_connections=payload.diagnoses.play_connections,
        obligations=payload.diagnoses.obligations,
        action_classification=payload.diagnoses.action_classification,
    )
    diagnosis_cards = _serialize_cards(
        diagnosis_result, perspective, player_names
    )
    diagnosis_actions = _serialize_legal_actions(
        diagnosis_result.action_classification,
        legal,
        actor_player=actor_player,
        player_names=player_names,
    )
    diagnosis_connections = _serialize_play_connections(diagnosis_result)
    diagnosis_obligations = _serialize_connection_obligations(
        diagnosis_result, player_names
    )
    signature = json.dumps(
        _jsonable(
            {
                "card_notes": payload.diagnoses.card_notes,
                "play_connections": payload.diagnoses.play_connections,
                "obligations": payload.diagnoses.obligations,
                "action_classification": (
                    payload.diagnoses.action_classification
                ),
            }
        ),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    diagnosis_label = f"diagnosis-{hashlib.sha256(signature).hexdigest()}"
    diagnoses = (
        [
            {
                "label": diagnosis_label,
                "cards": diagnosis_cards,
                "legalActions": diagnosis_actions,
                "playConnections": diagnosis_connections,
                "connectionObligations": diagnosis_obligations,
            }
        ]
        if int(payload.diagnoses.count) == 1
        and bool(np.asarray(payload.diagnoses.valid, dtype=bool)[0])
        else []
    )
    consensus_result = result.replace(
        card_notes=payload.consensus.card_notes,
        play_connections=payload.consensus.play_connections,
        obligations=payload.consensus.obligations,
        action_classification=payload.consensus.action_classification,
    )
    consensus = {
        "cards": _serialize_cards(consensus_result, perspective, player_names),
        "legalActions": _serialize_legal_actions(
            consensus_result.action_classification,
            legal,
            actor_player=actor_player,
            player_names=player_names,
        ),
        "playConnections": _serialize_play_connections(consensus_result),
        "connectionObligations": _serialize_connection_obligations(
            consensus_result, player_names
        ),
    }
    violation_warnings = [
        {
            "actionID": int(action_id),
            "diagnosisCount": sum(
                action["classification"] == "violation"
                for diagnosis in diagnoses
                for action in diagnosis["legalActions"]
                if action["actionID"] == int(action_id)
            ),
            "totalDiagnoses": len(diagnoses),
        }
        for action_id in np.flatnonzero(legal)
        if any(
            action["classification"] == "violation"
            for diagnosis in diagnoses
            for action in diagnosis["legalActions"]
            if action["actionID"] == int(action_id)
        )
    ]
    snapshot = {
        "generationID": int(result.generation_id),
        "targetBoundary": target,
        "evidenceBoundary": evidence,
        "perspectivePlayer": perspective,
        "actorPlayer": actor_player,
        "cards": cards,
        "legalActions": legal_actions if classification_visible else [],
        "ruleRows": rule_rows if classification_visible else [],
        "diagnoses": diagnoses,
        "consensus": consensus,
        "violationWarnings": violation_warnings,
        "relaxedSources": relaxed_sources,
        "solver": {
            "exactStatus": exact_name,
            "interpretations": int(solver.retained_interpretation_count),
            "decisions": int(solver.decision_count),
            "propagations": int(solver.propagation_count),
            "knowledgeQueries": int(solver.exact_knowledge_query_count),
        },
        "capacity": {
            "transitions": f"{int(capacity.transition_count)} / {int(capacity.transition_capacity)}",
            "cards": f"{int(capacity.card_count)} / {int(capacity.card_capacity)}",
            "connections": f"{int(capacity.connection_count)} / {int(capacity.connection_capacity)}",
            "obligations": f"{int(capacity.obligation_count)} / {int(capacity.obligation_capacity)}",
        },
        "actionTimeClassification": _record_summary(action_time_record),
        "diagnosticInterpretation": diagnostic,
        "plainText": (
            f"[hsm] perspective={perspective_name} target={target} evidence={evidence} "
            f"actor={actor_player} exact={exact_name} interpretations="
            f"{int(solver.retained_interpretation_count)} relaxed_sources="
            f"{int(relaxed.count)}"
        ),
    }
    if physical_truth is not None:
        snapshot["physicalTruth"] = {
            "generationID": int(physical_truth.generation_id),
            "targetBoundary": int(physical_truth.target_boundary),
            "cards": [
                {"stableCardID": int(card_id), "identity": int(identity)}
                for card_ids, identities in zip(
                    physical_truth.hand_card_ids,
                    physical_truth.hand_identities,
                    strict=True,
                )
                for card_id, identity in zip(card_ids, identities, strict=True)
                if int(card_id) >= 0
            ],
        }
    return snapshot


def serialize_hsm_failure(failure: HSMEvaluationFailure) -> dict[str, Any]:
    """Publish one complete privacy-safe typed HSM failure."""

    return {
        "category": HSMEvaluationFailureCategory(
            int(failure.category)
        ).name.lower(),
        "phase": HSMEvaluationPhase(int(failure.phase)).name.lower(),
        "generationID": int(failure.generation_id),
        "targetBoundary": int(failure.target_boundary),
        "evidenceBoundary": int(failure.evidence_boundary),
        "perspectivePlayer": int(failure.perspective_player),
        "topologyID": int(failure.topology_id),
        "capacityManifestID": bytes(
            np.asarray(failure.capacity_manifest_id, dtype=np.uint8).tolist()
        ).hex(),
        "semanticProgramID": _jsonable(failure.semantic_program_id),
        "semanticProfileID": int(failure.semantic_profile_id),
        "legalActionProjection": [
            bool(value)
            for value in np.asarray(failure.legal_action_mask, dtype=bool)
        ],
        "unsatisfiableCore": _jsonable(failure.unsatisfiable_core),
        "invariantFailure": _jsonable(failure.invariant_failure),
    }


def service_hsm_snapshot_requests(
    requests: Sequence[dict[str, Any]],
    *,
    diagnostics: Any,
    bearer_tokens: dict[str, str],
    control_client: Any,
    session_id: str,
    player_names: Sequence[str],
) -> None:
    """Resolve server-authorized browser requests and publish completed views."""

    fatal_error: LiveHSMFatalError | None = None
    for request in requests:
        identity = str(request["identity"])
        token = bearer_tokens.get(identity)
        if token is None:
            continue
        try:
            response = diagnostics.request_snapshot(
                bearer_token=token,
                target_boundary=int(request["target_boundary"]),
                evidence_boundary=int(request["evidence_boundary"]),
                perspective_player=int(request["perspective_player"]),
            )
            if response.status == "pending":
                diagnostics.schedule_pending_snapshots()
                response = diagnostics.request_snapshot(
                    bearer_token=token,
                    target_boundary=int(request["target_boundary"]),
                    evidence_boundary=int(request["evidence_boundary"]),
                    perspective_player=int(request["perspective_player"]),
                )
        except LiveHSMFatalError as exc:
            control_client.publish_hsm_snapshot_failure(
                session_id,
                request_id=int(request["request_id"]),
                error="Exact HSM evaluation failed.",
            )
            fatal_error = exc
            continue
        if response.status == "failed" and response.failure is not None:
            control_client.publish_hsm_snapshot_failure(
                session_id,
                request_id=int(request["request_id"]),
                error="HSM diagnostics unavailable.",
                failure=serialize_hsm_failure(response.failure),
            )
            continue
        if response.status != "ready" or response.result is None:
            continue
        physical_truth = None
        if bool(request.get("physical_truth")):
            physical_truth = diagnostics.request_physical_truth(
                bearer_token=token,
                target_boundary=int(request["target_boundary"]),
                perspective_player=int(request["perspective_player"]),
            )
        snapshot = serialize_hsm_snapshot(
            response.result,
            actor_player=int(request["actor_player"]),
            player_names=player_names,
            action_time_record=response.action_time_record,
            physical_truth=physical_truth,
            legal_action_mask=response.legal_action_mask,
        )
        control_client.publish_hsm_snapshot(
            session_id,
            request_id=int(request["request_id"]),
            snapshot=snapshot,
        )
    if fatal_error is not None:
        raise fatal_error


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _serialize_cards(
    result: HSMResult, perspective: int, player_names: Sequence[str]
) -> list[dict[str, Any]]:
    notes = result.card_notes
    cards = []
    for slot in np.flatnonzero(np.asarray(notes.valid, dtype=bool)):
        stable_card_id = int(notes.stable_card_id[slot])
        labels = []
        ready = int(notes.ready_play_identity_mask[slot]) != 0
        waiting = int(notes.waiting_play_identity_mask[slot]) != 0
        prompt = int(notes.prompt_identity_mask[slot]) != 0
        finesse = int(notes.finesse_identity_mask[slot]) != 0
        good_touch = int(notes.good_touch_identity_mask[slot]) != 0
        trash = int(notes.trash_identity_mask[slot]) != 0
        if ready:
            labels.append("Play Ready")
        elif waiting:
            labels.append("Play Waiting")
        elif int(notes.play_identity_mask[slot]) != 0:
            labels.append("Play")
        saves = []
        for mask_name, label in (
            ("five_save_identity_mask", "5 Save"),
            ("two_save_identity_mask", "2 Save"),
            ("critical_save_identity_mask", "Critical Save"),
        ):
            if int(getattr(notes, mask_name)[slot]) != 0:
                saves.append(label)
                labels.append(label)
        if prompt:
            labels.append("Prompt")
        if finesse:
            labels.append("Finesse")
        if good_touch:
            labels.append("Good Touch")
        if trash:
            labels.append("Trash")
        beliefs = []
        for mask_name, reason in (
            ("candidate_identity_mask", "candidate"),
            ("play_identity_mask", "play"),
            ("ready_play_identity_mask", "play_ready"),
            ("waiting_play_identity_mask", "play_waiting"),
            ("five_save_identity_mask", "five_save"),
            ("two_save_identity_mask", "two_save"),
            ("critical_save_identity_mask", "critical_save"),
            ("prompt_identity_mask", "prompt"),
            ("finesse_identity_mask", "finesse"),
            ("good_touch_identity_mask", "good_touch"),
            ("trash_identity_mask", "trash"),
        ):
            identity_mask = int(getattr(notes, mask_name)[slot])
            if identity_mask:
                beliefs.append(
                    {"reason": reason, "identityMask": identity_mask}
                )
        play = "ready" if ready else "waiting" if waiting else "none"
        connections = _connections_for_card(result, stable_card_id)
        obligations = _obligations_for_card(result, stable_card_id, player_names)
        summary_labels = []
        if ready:
            summary_labels.append("Ready Play")
        elif waiting:
            summary_labels.append("Waiting Play")
        summary_labels.extend(saves)
        if prompt:
            summary_labels.append("Prompt")
        if finesse:
            summary_labels.append("Finesse")
        if trash:
            summary_labels.append("Trash")
        cards.append(
            {
                "stableCardID": stable_card_id,
                "player": perspective,
                "slot": int(slot),
                "summary": " · ".join(summary_labels) or "No HSM note",
                "notes": labels,
                "beliefs": beliefs,
                "play": play,
                "saves": saves,
                "trash": trash,
                "connections": connections,
                "obligations": obligations,
            }
        )
    return cards


def _serialize_legal_actions(
    classification: Any,
    legal: np.ndarray,
    *,
    actor_player: int,
    player_names: Sequence[str],
) -> list[dict[str, Any]]:
    """Serialize one correlated classification projection."""

    valid = np.asarray(classification.action_valid, dtype=bool)
    follow = np.asarray(classification.final_follow_mask, dtype=bool)
    violation = np.asarray(classification.final_violation_mask, dtype=bool)
    focused_meanings = np.asarray(classification.focused_meaning_mask, dtype=bool)
    semantic_evidence = np.asarray(
        classification.semantic_evidence_mask, dtype=bool
    )
    actions = []
    for action_id in np.flatnonzero(legal):
        action = int(action_id)
        state = (
            "follow"
            if follow[action]
            else "violation" if violation[action] else "neutral"
        )
        actions.append(
            {
                "actionID": action,
                **_action_presentation(
                    action,
                    action_count=int(np.count_nonzero(valid)),
                    actor_player=actor_player,
                    player_names=player_names,
                ),
                "classification": state,
                "focusedMeanings": [
                    _FOCUSED_MEANING_NAMES[FocusedMeaning(index)]
                    for index in np.flatnonzero(focused_meanings[action])
                ],
                "semanticEvidence": [
                    _EVIDENCE_NAMES[EvidenceFlag(index)]
                    for index in np.flatnonzero(semantic_evidence[action])
                ],
            }
        )
    return actions


def _serialize_play_connections(result: HSMResult) -> list[dict[str, Any]]:
    """Serialize every valid Play Connection without flattening its path."""

    connections = result.play_connections
    rows = []
    for row in np.flatnonzero(np.asarray(connections.valid, dtype=bool)):
        count = int(connections.prerequisite_count[row])
        rows.append(
            {
                "sourceTransition": int(connections.source_transition_index[row]),
                "availableFromBoundary": int(
                    connections.available_from_boundary[row]
                ),
                "provenanceID": int(connections.provenance_id[row]),
                "focusCardID": int(connections.focus_card_id[row]),
                "focusIdentityMask": int(connections.focus_identity_mask[row]),
                "prerequisites": [
                    {
                        "stableCardID": int(card_id),
                        "identityMask": int(identity_mask),
                    }
                    for card_id, identity_mask in zip(
                        np.asarray(connections.prerequisite_card_ids[row])[:count],
                        np.asarray(connections.prerequisite_identity_masks[row])[
                            :count
                        ],
                        strict=True,
                    )
                ],
            }
        )
    return rows


def _serialize_connection_obligations(
    result: HSMResult, player_names: Sequence[str]
) -> list[dict[str, Any]]:
    """Serialize every valid Connection Obligation and all candidates."""

    obligations = result.obligations
    rows = []
    for row in np.flatnonzero(np.asarray(obligations.valid, dtype=bool)):
        count = int(obligations.candidate_count[row])
        owner = int(obligations.owner_player[row])
        rows.append(
            {
                "sourceTransition": int(obligations.source_transition_index[row]),
                "availableFromBoundary": int(
                    obligations.available_from_boundary[row]
                ),
                "provenanceID": int(obligations.provenance_id[row]),
                "kind": ObligationKind(int(obligations.kind[row])).name.lower(),
                "ownerPlayer": owner,
                "ownerName": player_names[owner],
                "focusCardID": int(obligations.focus_card_id[row]),
                "focusIdentityMask": int(obligations.focus_identity_mask[row]),
                "currentCandidateIndex": int(
                    obligations.current_candidate_index[row]
                ),
                "candidates": [
                    {
                        "stableCardID": int(card_id),
                        "identityMask": int(identity_mask),
                    }
                    for card_id, identity_mask in zip(
                        np.asarray(obligations.candidate_card_ids[row])[:count],
                        np.asarray(obligations.candidate_identity_masks[row])[:count],
                        strict=True,
                    )
                ],
            }
        )
    return rows


def _connections_for_card(result: HSMResult, stable_card_id: int) -> list[str]:
    values = []
    connections = result.play_connections
    for row in np.flatnonzero(np.asarray(connections.valid, dtype=bool)):
        if int(connections.focus_card_id[row]) != stable_card_id:
            continue
        count = int(connections.prerequisite_count[row])
        path = [
            str(int(value))
            for value in np.asarray(connections.prerequisite_card_ids[row])[:count]
        ]
        values.append(" → ".join([*path, str(stable_card_id)]))
    return values


def _obligations_for_card(
    result: HSMResult, stable_card_id: int, player_names: Sequence[str]
) -> list[str]:
    values = []
    obligations = result.obligations
    for row in np.flatnonzero(np.asarray(obligations.valid, dtype=bool)):
        if int(obligations.focus_card_id[row]) != stable_card_id:
            continue
        owner = int(obligations.owner_player[row])
        kind = ObligationKind(int(obligations.kind[row])).name.title()
        count = int(obligations.candidate_count[row])
        candidates = [
            str(int(value))
            for value in np.asarray(obligations.candidate_card_ids[row])[:count]
        ]
        values.append(
            f"{kind} {player_names[owner]} candidates {', '.join(candidates)}"
        )
    return values


def _classification_summary(follow: np.ndarray, violation: np.ndarray) -> str:
    return (
        f"{int(np.count_nonzero(follow))} follow, "
        f"{int(np.count_nonzero(violation))} violation; remaining legal actions neutral"
    )


def _action_presentation(
    action_id: int,
    *,
    action_count: int,
    actor_player: int,
    player_names: Sequence[str],
) -> dict[str, Any]:
    num_players = len(player_names)
    # The canonical standard-Hanabi action axis is discard slots, play slots,
    # ten clue values per other player, then the acting-player NOOP.
    hand_size = (action_count - 1 - 10 * (num_players - 1)) // 2
    if action_id < hand_size:
        return {
            "label": f"Discard slot {action_id}",
            "kind": "discard",
            "slot": action_id,
        }
    if action_id < 2 * hand_size:
        slot = action_id - hand_size
        return {"label": f"Play slot {slot}", "kind": "play", "slot": slot}
    clue_index = action_id - 2 * hand_size
    color_axis = 5 * (num_players - 1)
    clue_kind = "color" if clue_index < color_axis else "rank"
    if clue_kind == "rank":
        clue_index -= color_axis
    relative_player, value = divmod(clue_index, 5)
    target = (actor_player + relative_player + 1) % num_players
    clue_value = ("red", "yellow", "green", "white", "blue")[value]
    if clue_kind == "rank":
        clue_value = str(value + 1)
    return {
        "label": f"Clue {player_names[target]} {clue_value}",
        "kind": f"clue_{clue_kind}",
        "targetPlayer": target,
        "clueValue": value,
    }


def _record_summary(record: ActionTimeClassificationRecord | None) -> str | None:
    if record is None:
        return None
    state = (
        "follow"
        if bool(record.final_follow)
        else "violation" if bool(record.final_violation) else "neutral"
    )
    return f"{state} (recorded action {int(record.selected_action_id)})"
