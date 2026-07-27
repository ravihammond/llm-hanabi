"""Publish canonical, privacy-safe HSM diagnostics to Hanabi.live."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from hanabi_live.control_api import ControlApiError
from hanabi_live.hsm_diagnostics import (
    HSM_PROTOCOL_VERSION,
    AuthorityLegalActionProjection,
    DiagnosticCorrelationError,
    DiagnosticNotFoundError,
    DiagnosticSnapshotKey,
    DiagnosticUnavailableError,
    StaleDiagnosticRequestError,
)
from obl.obl_train.conventions.h_group.contract import (
    ActionTimeClassificationRecord,
    HSMEvaluationFailure,
    HSMEvaluationFailureCategory,
    HSMEvaluationPhase,
    HSMInvariantDefect,
    HSMSemanticCoordinateKind,
)
from obl.obl_train.conventions.h_group.semantics import (
    MaterializedHSMFullDiagnostic,
)


@dataclasses.dataclass(frozen=True)
class HSMSnapshotResponseIdentity:
    """Server-derived identity of one semantic response."""

    protocol_version: int
    server_request_id: int
    client_request_id: int
    archive_generation_id: int
    target_boundary: int
    evidence_boundary: int
    perspective_player: int
    actor_player: int
    semantic_profile_id: int
    authority_legal_projection_digest: str

    @classmethod
    def from_request(
        cls,
        request: Mapping[str, Any],
        projection: AuthorityLegalActionProjection,
    ) -> "HSMSnapshotResponseIdentity":
        """Parse the complete server-owned identity from a polled request."""

        return cls(
            protocol_version=HSM_PROTOCOL_VERSION,
            server_request_id=_strict_int(request, "server_request_id", minimum=1),
            client_request_id=_strict_int(request, "client_request_id", minimum=1),
            archive_generation_id=_strict_int(
                request, "archive_generation_id", minimum=1
            ),
            target_boundary=_strict_int(request, "target_boundary", minimum=0),
            evidence_boundary=_strict_int(request, "evidence_boundary", minimum=0),
            perspective_player=_strict_int(request, "perspective_player", minimum=0),
            actor_player=_strict_int(request, "actor_player", minimum=-1),
            semantic_profile_id=_strict_int(request, "semantic_profile_id", minimum=1),
            authority_legal_projection_digest=projection.digest,
        )


@dataclasses.dataclass(frozen=True)
class HSMSnapshotTransportRequest:
    """One strictly parsed, server-authorized semantic request."""

    identity: str
    response_identity: HSMSnapshotResponseIdentity
    legal_projection: AuthorityLegalActionProjection

    @classmethod
    def from_request(
        cls,
        request: Mapping[str, Any],
    ) -> "HSMSnapshotTransportRequest":
        """Parse all correlation fields before starting HSM work."""

        identity = request.get("identity")
        if not isinstance(identity, str) or not identity:
            raise DiagnosticCorrelationError(
                "HSM request identity must be a non-empty string"
            )
        projection = AuthorityLegalActionProjection.from_transport(
            request.get("authority_legal_projection")
        )
        return cls(
            identity=identity,
            response_identity=HSMSnapshotResponseIdentity.from_request(
                request, projection
            ),
            legal_projection=projection,
        )


@dataclasses.dataclass(frozen=True)
class HSMPhysicalTruthResponseIdentity:
    """Exact correlation for the separately authorized truth response."""

    protocol_version: int
    server_request_id: int
    client_request_id: int
    archive_generation_id: int
    target_boundary: int
    perspective_player: int

    @classmethod
    def from_request(
        cls,
        request: Mapping[str, Any],
    ) -> "HSMPhysicalTruthResponseIdentity":
        """Strictly parse a Physical Truth request identity."""

        return cls(
            protocol_version=HSM_PROTOCOL_VERSION,
            server_request_id=_strict_int(request, "server_request_id", minimum=1),
            client_request_id=_strict_int(request, "client_request_id", minimum=1),
            archive_generation_id=_strict_int(
                request, "archive_generation_id", minimum=1
            ),
            target_boundary=_strict_int(request, "target_boundary", minimum=0),
            perspective_player=_strict_int(request, "perspective_player", minimum=0),
        )


def serialize_hsm_snapshot(
    result: MaterializedHSMFullDiagnostic,
    action_time_record: ActionTimeClassificationRecord | None = None,
) -> dict[str, object]:
    """Return the canonical snake_case semantic DTO without reinterpretation."""

    payload = result.to_payload()
    payload["action_time_classification"] = (
        None
        if action_time_record is None
        else {
            "generation_id": int(action_time_record.generation_id),
            "target_boundary": int(action_time_record.target_boundary),
            "evidence_boundary": int(action_time_record.evidence_boundary),
            "perspective_player": int(action_time_record.perspective_player),
            "semantic_profile_id": int(action_time_record.semantic_profile_id),
            "selected_action_id": int(action_time_record.selected_action_id),
            "final_follow": bool(action_time_record.final_follow),
            "final_violation": bool(action_time_record.final_violation),
            "rule_follow": [
                bool(value)
                for value in np.asarray(
                    action_time_record.rule_follow_mask, dtype=bool
                )
            ],
            "rule_violation": [
                bool(value)
                for value in np.asarray(
                    action_time_record.rule_violation_mask, dtype=bool
                )
            ],
        }
    )
    return payload


def serialize_hsm_failure(failure: HSMEvaluationFailure) -> dict[str, Any]:
    """Return one canonical typed failure with fixed-shape padding removed."""

    category = HSMEvaluationFailureCategory(int(failure.category))
    payload: dict[str, Any] = {
        "category": category.name.lower(),
        "phase": HSMEvaluationPhase(int(failure.phase)).name.lower(),
        "topology_id": int(failure.topology_id),
        "capacity_manifest_id": _digest_id(failure.capacity_manifest_id),
        "semantic_program_id": _digest_id(failure.semantic_program_id),
        "semantic_profile_id": int(failure.semantic_profile_id),
        "legal_action_projection": [
            bool(value) for value in np.asarray(failure.legal_action_mask, dtype=bool)
        ],
    }
    if category in {
        HSMEvaluationFailureCategory.OBSERVER_EVIDENCE_UNSATISFIABLE,
        HSMEvaluationFailureCategory.SEMANTIC_PROGRAM_UNSATISFIABLE,
    }:
        core = failure.unsatisfiable_core
        rows = _active_rows(core.valid, int(core.count), "unsatisfiable core")
        payload["unsatisfiable_core"] = {
            "subset_minimal": bool(core.subset_minimal),
            "coordinate_kind": [
                HSMSemanticCoordinateKind(int(core.coordinate_kind[row])).name.lower()
                for row in rows
            ],
            "transition_index": [int(core.transition_index[row]) for row in rows],
            "rule_index": [int(core.rule_index[row]) for row in rows],
            "subject_index": [int(core.subject_index[row]) for row in rows],
            "evidence_boundary": [int(core.evidence_boundary[row]) for row in rows],
            "provenance_id": [int(core.provenance_id[row]) for row in rows],
        }
    else:
        report = failure.invariant_failure
        rows = _active_rows(report.valid, int(report.count), "invariant failure")
        payload["invariant_failure"] = {
            "primary_defect": HSMInvariantDefect(
                int(report.primary_defect)
            ).name.lower(),
            "defect": [
                HSMInvariantDefect(int(report.defect[row])).name.lower() for row in rows
            ],
            "transition_index": [int(report.transition_index[row]) for row in rows],
            "rule_index": [int(report.rule_index[row]) for row in rows],
            "subject_index": [int(report.subject_index[row]) for row in rows],
            "evidence_boundary": [int(report.evidence_boundary[row]) for row in rows],
            "provenance_id": [int(report.provenance_id[row]) for row in rows],
        }
    return payload


def service_hsm_snapshot_requests(
    requests: Sequence[dict[str, Any]],
    *,
    diagnostics: Any,
    control_client: Any,
    session_id: str,
    player_names: Sequence[str],
) -> None:
    """Resolve authorized requests and publish canonical semantic DTOs."""

    del player_names
    for request in requests:
        transport = HSMSnapshotTransportRequest.from_request(request)
        identity = transport.response_identity
        response = diagnostics.request_snapshot(
            identity=transport.identity,
            archive_generation_id=identity.archive_generation_id,
            target_boundary=identity.target_boundary,
            evidence_boundary=identity.evidence_boundary,
            perspective_player=identity.perspective_player,
            semantic_profile_id=identity.semantic_profile_id,
            authority_legal_projection=transport.legal_projection,
        )
        if response.status == "pending":
            diagnostics.schedule_pending_snapshots()
            response = diagnostics.request_snapshot(
                identity=transport.identity,
                archive_generation_id=identity.archive_generation_id,
                target_boundary=identity.target_boundary,
                evidence_boundary=identity.evidence_boundary,
                perspective_player=identity.perspective_player,
                semantic_profile_id=identity.semantic_profile_id,
                authority_legal_projection=transport.legal_projection,
            )
        if response.status == "unavailable":
            _publish_with_retry_policy(
                control_client.publish_hsm_snapshot_unavailable,
                session_id,
                **dataclasses.asdict(identity),
                reason_code="diagnostics_unavailable",
                error="HSM diagnostics are unavailable.",
            )
            continue
        _require_response_identity(response.key, identity)
        derived_actor = -1 if response.actor_player is None else response.actor_player
        if identity.actor_player != derived_actor:
            raise DiagnosticCorrelationError(
                "Hanabi.live actor does not match the active HSM Archive Generation"
            )
        if response.status == "failed" and response.failure is not None:
            _publish_with_retry_policy(
                control_client.publish_hsm_snapshot_failure,
                session_id,
                **dataclasses.asdict(identity),
                error="HSM diagnostics unavailable.",
                failure=serialize_hsm_failure(response.failure),
            )
            continue
        if response.status != "ready" or response.result is None:
            continue
        _publish_with_retry_policy(
            control_client.publish_hsm_snapshot,
            session_id,
            **dataclasses.asdict(identity),
            snapshot=serialize_hsm_snapshot(
                response.result,
                response.action_time_record,
            ),
        )


def service_hsm_physical_truth_requests(
    requests: Sequence[dict[str, Any]],
    *,
    diagnostics: Any,
    control_client: Any,
    session_id: str,
) -> None:
    """Resolve the separately authorized Physical Truth publication path."""

    for request in requests:
        response_identity = HSMPhysicalTruthResponseIdentity.from_request(request)
        identity = request.get("identity")
        if not isinstance(identity, str) or not identity:
            raise DiagnosticCorrelationError(
                "Physical Truth identity must be a non-empty string"
            )
        try:
            truth = diagnostics.request_physical_truth(
                identity=identity,
                archive_generation_id=response_identity.archive_generation_id,
                target_boundary=response_identity.target_boundary,
                perspective_player=response_identity.perspective_player,
            )
        except (
            DiagnosticNotFoundError,
            DiagnosticUnavailableError,
            PermissionError,
            ValueError,
            DiagnosticCorrelationError,
            StaleDiagnosticRequestError,
        ):
            _publish_with_retry_policy(
                control_client.publish_hsm_physical_truth_failure,
                session_id,
                **dataclasses.asdict(response_identity),
                error="Physical Truth is unavailable for this request.",
            )
            continue
        if (
            truth.generation_id != response_identity.archive_generation_id
            or truth.target_boundary != response_identity.target_boundary
        ):
            raise DiagnosticCorrelationError(
                "Physical Truth response coordinate does not match its request"
            )
        overlay = {
            "cards": [
                {"stableCardID": int(card_id), "identity": int(card_identity)}
                for card_ids, identities in zip(
                    truth.hand_card_ids, truth.hand_identities, strict=True
                )
                for card_id, card_identity in zip(card_ids, identities, strict=True)
                if int(card_id) >= 0
            ]
        }
        _publish_with_retry_policy(
            control_client.publish_hsm_physical_truth,
            session_id,
            **dataclasses.asdict(response_identity),
            overlay=overlay,
        )


def _strict_int(value: Mapping[str, Any], field: str, *, minimum: int) -> int:
    raw = value.get(field)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < minimum:
        raise DiagnosticCorrelationError(
            f"HSM transport field {field!r} is not a valid integer"
        )
    return raw


def _require_response_identity(
    key: DiagnosticSnapshotKey,
    identity: HSMSnapshotResponseIdentity,
) -> None:
    if (
        key.generation_id != identity.archive_generation_id
        or key.target_boundary != identity.target_boundary
        or key.evidence_boundary != identity.evidence_boundary
        or key.perspective_player != identity.perspective_player
        or key.semantic_profile_id != identity.semantic_profile_id
        or key.legal_action_projection_digest
        != identity.authority_legal_projection_digest
    ):
        raise DiagnosticCorrelationError(
            "HSM cached response identity does not match its transport request"
        )


def _publish_with_retry_policy(publisher: Any, session_id: str, **payload: Any) -> None:
    try:
        publisher(session_id, **payload)
    except ControlApiError as exc:
        if exc.retryable:
            return
        if exc.status_code == 409 and "superseded" in str(exc).lower():
            return
        raise


def _digest_id(value: Any) -> str:
    raw = bytes(np.asarray(value, dtype=np.uint8).tolist())
    if len(raw) != 32:
        raise DiagnosticCorrelationError("HSM digest must contain exactly 32 bytes")
    return f"sha256:{raw.hex()}"


def _active_rows(valid: Any, count: int, label: str) -> list[int]:
    rows = [int(row) for row in np.flatnonzero(np.asarray(valid, dtype=bool))]
    if count != len(rows):
        raise DiagnosticCorrelationError(f"{label} count does not match valid rows")
    return rows
