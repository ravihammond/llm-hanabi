"""Browser presentation adapter for complete observer-relative HSM results."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from hanabi_live.hsm_diagnostics import LiveHSMFatalError
from obl.obl_train.conventions.h_group.contract import (
    ActionTimeClassificationRecord,
    Classifier,
    EvidenceFlag,
    FocusedMeaning,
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
    result: HSMResult,
    *,
    actor_player: int,
    player_names: Sequence[str],
    action_time_record: ActionTimeClassificationRecord | None,
    physical_truth: Any | None,
    legal_action_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Translate the numeric HSM contract without recomputing semantics."""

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
    focused_meanings = np.asarray(classification.focused_meaning_mask, dtype=bool)
    semantic_evidence = np.asarray(classification.semantic_evidence_mask, dtype=bool)
    legal_actions = []
    for action_id in np.flatnonzero(legal):
        action = int(action_id)
        state = (
            "follow"
            if follow[action]
            else "violation" if violation[action] else "neutral"
        )
        legal_actions.append(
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
    mistaken = result.mistaken_actions
    mistaken_actions = [
        {
            "transitionIndex": int(mistaken.transition_index[row]),
            "historicalActor": int(mistaken.historical_actor[row]),
            "actionID": int(mistaken.action_id[row]),
            "violatingRules": [
                _RULE_NAMES[Classifier(classifier_id)]
                for classifier_id in np.flatnonzero(
                    np.asarray(mistaken.rule_violation_mask[row], dtype=bool)
                )
            ],
        }
        for row in np.flatnonzero(np.asarray(mistaken.valid, dtype=bool))
    ]
    solver = result.solver_diagnostics
    capacity = result.capacity_diagnostics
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
    snapshot = {
        "generationID": int(result.generation_id),
        "targetBoundary": target,
        "evidenceBoundary": evidence,
        "perspectivePlayer": perspective,
        "actorPlayer": actor_player,
        "cards": cards,
        "legalActions": legal_actions if classification_visible else [],
        "ruleRows": rule_rows if classification_visible else [],
        "mistakenActions": mistaken_actions,
        "solver": {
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
            f"actor={actor_player} interpretations="
            f"{int(solver.retained_interpretation_count)} mistaken_actions="
            f"{int(mistaken.count)}"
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
                "play": play,
                "saves": saves,
                "trash": trash,
                "connections": connections,
                "obligations": obligations,
            }
        )
    return cards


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
