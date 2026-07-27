"""Cross-language contract tests for the Hanabi.live HSM transport."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.generate_hanabi_live_hsm_transport_fixture import render_fixture

FIXTURE_PATH = Path("third_party/hanabi-live/testdata/research-hsm/transport-v1.json")


def test_python_is_the_source_of_truth_for_the_transport_fixture() -> None:
    """The checked-in cross-language fixture must match the canonical DTO."""

    assert FIXTURE_PATH.read_text(encoding="utf-8") == render_fixture()


def test_transport_fixture_contains_only_privacy_safe_semantic_fields() -> None:
    """The browser payload must not expose numeric worlds or hidden identities."""

    fixture = json.loads(render_fixture())
    message = fixture["snapshotMessage"]
    snapshot = message["snapshot"]
    encoded_snapshot = json.dumps(snapshot)

    assert message["actorPlayer"] == 0
    assert snapshot["semantic_program_id"].startswith("sha256:")
    assert snapshot["diagnoses"][0]["physical_guard"]["clause_ids"] == [
        "sha256:" + "2" * 64
    ]
    assert snapshot["action_time_classification"] == {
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
    }
    assert "world_ids" not in encoded_snapshot
    assert "identity_domain_mask" not in encoded_snapshot
    assert "card_domains" not in encoded_snapshot
    assert "exact_status" not in encoded_snapshot
