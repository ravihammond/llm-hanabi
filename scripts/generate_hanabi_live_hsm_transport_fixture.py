"""Generate the shared Hanabi.live HSM transport-v1 golden fixture."""

from __future__ import annotations

import json
from pathlib import Path

from hanabi_live.hsm_diagnostics import AuthorityLegalActionProjection
from obl.obl_train.conventions.h_group import (
    CANONICAL_SEMANTIC_PROGRAM_ID,
    MaterializedClassification,
    MaterializedHSMConsensus,
    MaterializedHSMFullDiagnostic,
    MaterializedHSMDiagnosis,
    MaterializedPhysicalGuard,
)


def _response_identity() -> dict[str, object]:
    legality = [False] * 49
    legality[3] = True
    projection = AuthorityLegalActionProjection.from_mask(legality)
    return {
        "protocolVersion": 1,
        "serverRequestID": 111,
        "clientRequestID": 1,
        "archiveGenerationID": 7,
        "targetBoundary": 0,
        "evidenceBoundary": 0,
        "perspectivePlayer": 0,
        "actorPlayer": 0,
        "semanticProfileID": 3,
        "authorityLegalProjectionDigest": projection.digest,
    }


def _snapshot() -> dict[str, object]:
    classification = MaterializedClassification(
        action_id=3,
        classifier="hierarchy-resolved",
        follow=True,
        violation=False,
    )
    diagnostic = MaterializedHSMFullDiagnostic(
        generation_id=7,
        target_boundary=0,
        evidence_boundary=0,
        perspective_player=0,
        semantic_program_id=CANONICAL_SEMANTIC_PROGRAM_ID,
        semantic_profile_id=3,
        mistaken_actions=(),
        aggregate_action_classifications=(classification,),
        diagnoses=(
            MaterializedHSMDiagnosis(
                label="hsm-diagnosis:" + "1" * 64,
                physical_guard=MaterializedPhysicalGuard(
                    clause_ids=("sha256:" + "2" * 64,),
                    evidence_boundary=0,
                    semantic_profile_id=3,
                ),
                applications=(),
                card_beliefs=(),
                play_connections=(),
                connection_obligations=(),
                classifications=(classification,),
                semantic_values=(),
            ),
        ),
        consensus=MaterializedHSMConsensus(
            applications=(),
            card_beliefs=(),
            play_connections=(),
            connection_obligations=(),
            classifications=(classification,),
            semantic_values=(),
        ),
    )
    return {
        **diagnostic.to_payload(),
        "action_time_classification": {
            "generation_id": 7,
            "target_boundary": 0,
            "evidence_boundary": 0,
            "perspective_player": 0,
            "semantic_profile_id": 3,
            "selected_action_id": 3,
            "final_follow": True,
            "final_violation": False,
            "rule_follow": [True],
            "rule_violation": [False],
        },
    }


def render_fixture() -> str:
    """Return the complete cross-language transport fixture."""

    identity = _response_identity()
    rejection = {
        "protocolVersion": 1,
        "clientRequestID": 1,
        "archiveGenerationID": 7,
        "targetBoundary": 0,
        "evidenceBoundary": 0,
        "perspectivePlayer": 0,
        "reasonCode": "superseded",
    }
    physical_identity = {
        "protocolVersion": 1,
        "serverRequestID": 211,
        "clientRequestID": 1,
        "archiveGenerationID": 7,
        "targetBoundary": 0,
        "perspectivePlayer": 0,
    }
    physical_rejection = {
        key: value
        for key, value in physical_identity.items()
        if key != "serverRequestID"
    }
    physical_rejection["reasonCode"] = "superseded"
    fixture = {
        "protocolVersion": 1,
        "snapshotPending": identity,
        "snapshotMessage": {**identity, "snapshot": _snapshot()},
        "snapshotFailure": {
            **identity,
            "error": "HSM diagnostics unavailable.",
            "failure": {
                "category": "semantic_program_unsatisfiable",
                "phase": "exact_solving",
                "topology_id": 2,
                "capacity_manifest_id": "sha256:" + "3" * 64,
                "semantic_program_id": CANONICAL_SEMANTIC_PROGRAM_ID,
                "semantic_profile_id": 3,
                "legal_action_projection": [index == 3 for index in range(49)],
                "unsatisfiable_core": {
                    "subset_minimal": True,
                    "coordinate_kind": ["stable_card"],
                    "transition_index": [0],
                    "rule_index": [1],
                    "subject_index": [12],
                    "evidence_boundary": [0],
                    "provenance_id": [71],
                },
            },
        },
        "snapshotRejected": rejection,
        "physicalTruthPending": physical_identity,
        "physicalTruthMessage": {
            **physical_identity,
            "overlay": {
                "cards": [{"stableCardID": 12, "identity": 4}],
            },
        },
        "physicalTruthFailure": {
            **physical_identity,
            "error": "Physical Truth is unavailable for this request.",
        },
        "physicalTruthRejected": physical_rejection,
    }
    return json.dumps(fixture, indent=2, sort_keys=False) + "\n"


def main() -> None:
    """Write the one source of truth used by Python, Go, TypeScript, and DOM."""

    Path("third_party/hanabi-live/testdata/research-hsm/transport-v1.json").write_text(
        render_fixture(),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
