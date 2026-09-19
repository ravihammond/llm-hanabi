"""Characterize the checked-in two-seam H-Group semantic anchor corpus."""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
REFERENCE_ROOT = REPO_ROOT / "docs" / "reference"


def _load_reference(name: str) -> dict[str, object]:
    """Load one machine-readable H-Group semantic reference.

    Args:
        name: Filename of the checked-in semantic reference.

    Returns:
        Parsed semantic corpus or scenario ownership inventory.
    """

    # Read the existing reference without generating or updating any ground truth.
    return json.loads((REFERENCE_ROOT / name).read_text(encoding="utf-8"))


def _assert_performance_boundary(boundary, performance_cases) -> None:
    """Check one semantic boundary against its original performance case.

    Args:
        boundary: Semantic parity boundary containing the shared coordinates.
        performance_cases: Existing performance cases indexed by their case IDs.
    """

    # Match the case first, then compare coordinates in their established order.
    performance_case = performance_cases[boundary["performance_corpus_case"]]
    profiler = performance_case["profiler"]
    assert boundary["num_players"] == performance_case["num_players"]
    for coordinate in (
        "run_seed",
        "game_index",
        "game_seed",
        "replay_boundary",
        "preset_action_ids",
        "observer_player",
    ):
        assert boundary[coordinate] == profiler[coordinate]


def test_semantic_anchor_corpus_fixes_two_seam_observations() -> None:
    """The compact corpus records literal results at only durable seams."""

    # Check the original seams, parity cases, privacy pair, and chronology pair.
    corpus = _load_reference("h-group-semantic-anchor-corpus.json")

    assert corpus["schema_version"] == 1
    assert corpus["parent_prd"] == 185
    assert corpus["performance_corpus"] == "h-group-performance-corpus.json"
    assert corpus["seams"] == [
        "selected-action-training",
        "installed-hsm-profiler-command",
    ]
    assert {
        (anchor["expected"]["follow"], anchor["expected"]["violation"])
        for anchor in corpus["literal_anchors"]
    } == {(True, False), (False, True), (False, False)}
    assert all(
        not (anchor["expected"]["follow"] and anchor["expected"]["violation"])
        for anchor in corpus["literal_anchors"]
    )

    boundaries = corpus["parity_boundaries"]
    assert {boundary["num_players"] for boundary in boundaries} == {2, 3, 4, 5}
    assert any(boundary["replay_boundary"] == 0 for boundary in boundaries)
    assert all(boundary["compare_every_authority_legal_action"] for boundary in boundaries)
    assert all(
        boundary["replay_boundary"] == len(boundary["preset_action_ids"])
        for boundary in boundaries
    )
    performance_cases = {
        case["id"]: case
        for case in _load_reference("h-group-performance-corpus.json")["cases"]
    }
    for boundary in boundaries:
        _assert_performance_boundary(boundary, performance_cases)

    privacy = corpus["observer_privacy_pair"]
    assert privacy["differing_fact"] == "still-hidden-physical-card-identity"
    assert privacy["expected"]["classification_equal"] is True
    assert privacy["expected"]["candidate_identity_masks_equal"] is True
    assert privacy["expected"]["candidate_identity_masks"]

    chronology = corpus["chronology_pair"]
    assert chronology["earlier"]["evidence_boundary"] < chronology["later"][
        "evidence_boundary"
    ]
    assert chronology["earlier"]["candidate_identity_mask"] != chronology[
        "later"
    ]["candidate_identity_mask"]
    assert chronology["earlier"]["later_evidence_used"] is False


def test_remaining_scenarios_have_one_vertical_owner() -> None:
    """Every non-anchor behavior migrates once in issues 201 through 206."""

    # Preserve scenario identities and their original single-owner assignments.
    inventory = _load_reference("h-group-semantic-migration-inventory.json")
    scenarios = inventory["scenarios"]

    assert inventory["schema_version"] == 1
    assert inventory["parent_prd"] == 185
    assert scenarios
    assert len({scenario["id"] for scenario in scenarios}) == len(scenarios)
    assert {scenario["owner_issue"] for scenario in scenarios} == set(
        range(201, 207)
    )
    assert all(
        set(scenario) == {"id", "behavior", "owner_issue"}
        for scenario in scenarios
    )
    assert all(isinstance(scenario["owner_issue"], int) for scenario in scenarios)
    assert all(scenario["behavior"] for scenario in scenarios)
