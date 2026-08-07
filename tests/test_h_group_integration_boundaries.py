"""Characterize the H-Group workflow integration-boundary contract."""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE = (
    REPO_ROOT / "docs" / "reference" / "h-group-integration-boundaries.json"
)


def test_integration_inventory_assigns_every_boundary_and_disconnection() -> None:
    """Every current HSM consumer has one explicit retained or removal outcome."""

    inventory = json.loads(REFERENCE.read_text(encoding="utf-8"))
    boundaries = {entry["id"]: entry for entry in inventory["boundaries"]}

    assert inventory["schema_version"] == 1
    assert inventory["prd_issue"] == 185
    assert inventory["characterization_issue"] == 191
    assert set(boundaries) == {
        "selected_action_training",
        "evaluation",
        "normal_live",
        "live_debug",
        "real_willflame_bot",
        "synthetic_willflame_comparison",
    }

    assert boundaries["selected_action_training"]["outcome"] == "retain"
    assert boundaries["real_willflame_bot"]["outcome"] == "retain"
    assert boundaries["normal_live"]["outcome"] == "retain_without_hsm"
    assert boundaries["evaluation"]["outcome"] == "disconnect_hsm"
    assert boundaries["evaluation"]["owner_issue"] == 193
    assert boundaries["live_debug"]["outcome"] == "disconnect"
    assert boundaries["live_debug"]["owner_issue"] == 194
    assert boundaries["synthetic_willflame_comparison"]["outcome"] == "delete"
    assert boundaries["synthetic_willflame_comparison"]["owner_issue"] == 193

    evaluation = boundaries["evaluation"]
    assert set(evaluation["routes"]) == {
        "folder_rendering",
        "self_play",
        "cross_play",
        "proxy",
        "belief_model",
        "training_triggered",
    }
    assert [
        "proxy evaluation entry",
        "LogWrapper",
        "HGroupWrapper",
        "JAXMARL Hanabi authority",
    ] in evaluation["current_wrapper_stacks"]
    assert evaluation["target_hsm_evaluations_per_decision"] == 0

    assert boundaries["selected_action_training"]["retained_result"] == [
        "follow",
        "violation",
    ]
    assert inventory["deliberately_failing_tests"] == []
    assert inventory["skipped_future_behavior_tests"] == []


def test_integration_inventory_names_public_characterization_evidence() -> None:
    """The inventory points to behavior tests at real workflow seams."""

    inventory = json.loads(REFERENCE.read_text(encoding="utf-8"))
    evidence = inventory["characterization_evidence"]

    assert set(evidence) == {
        "selected_action_training",
        "adaptive_constraint_training",
        "nested_evaluation",
        "normal_live",
        "real_willflame_bot",
        "synthetic_willflame_comparison",
    }
    for nodes in evidence.values():
        assert nodes
        assert all(node.startswith("tests/") and "::test_" in node for node in nodes)
