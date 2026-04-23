"""Validate Phase 6 selection resolution for the milestone-audit skill."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]
RESOLVE_PATH = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "milestone-audit"
    / "scripts"
    / "resolve_selection.py"
)


def _load_module():
    """Load the resolution script by file path."""
    spec = importlib.util.spec_from_file_location(
        "milestone_audit_resolve_selection",
        RESOLVE_PATH,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


RESOLVE = _load_module()


def _init_repo_root(tmp_path: Path) -> Path:
    """Create the minimum repo markers required by the skill helpers."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    (repo_root / "pyproject.toml").write_text("[project]\nname='repo'\n", encoding="utf-8")
    (repo_root / "agent-docs" / "audits").mkdir(parents=True)
    return repo_root


def _discovery(repo_root: Path) -> dict[str, object]:
    """Build a baseline discovery payload for resolution tests."""
    selected_plan = repo_root / "agent-docs" / "target-implementation-plan.md"
    other_plan = repo_root / "agent-docs" / "other-implementation-plan.md"
    selected_plan.write_text("# Target Plan\n", encoding="utf-8")
    other_plan.write_text("# Other Plan\n", encoding="utf-8")
    return {
        "selected_plan": str(selected_plan.resolve()),
        "plan_confidence": 0.91,
        "plan_requires_confirmation": False,
        "plan_selection_reason": "Auto-selected exact hint match.",
        "plan_confirmation_reason": None,
        "plan_candidates": [
            {"path": str(selected_plan.resolve()), "title": "Target Plan", "score": 9, "signals": [], "exact_hint_match": False},
            {"path": str(other_plan.resolve()), "title": "Other Plan", "score": 8, "signals": [], "exact_hint_match": False},
        ],
        "selected_milestone": "Phase 6: End-to-End Orchestration",
        "milestone_confidence": 0.88,
        "milestone_requires_confirmation": False,
        "milestone_selection_reason": "Auto-selected unique top candidate with score margin 2 and confidence 0.880.",
        "milestone_confirmation_reason": None,
        "milestone_candidates": [
            {
                "title": "Phase 6: End-to-End Orchestration",
                "line_number": 12,
                "heading_level": 3,
                "slug": "phase-6-end-to-end-orchestration",
                "source_plan": str(selected_plan.resolve()),
                "score": 8,
                "signals": [],
                "exact_hint_match": False,
            },
            {
                "title": "Phase 7: Hardening",
                "line_number": 18,
                "heading_level": 3,
                "slug": "phase-7-hardening",
                "source_plan": str(selected_plan.resolve()),
                "score": 7,
                "signals": [],
                "exact_hint_match": False,
            },
        ],
        "signals": {"branch_name": "phase6"},
    }


def test_build_clarification_payload_returns_resolved_selection_when_not_needed(
    tmp_path: Path,
) -> None:
    """Return a finalized selection directly when no clarification is needed."""
    discovery = _discovery(_init_repo_root(tmp_path))

    payload = RESOLVE.build_clarification_payload(discovery)

    assert payload["needs_clarification"] is False
    assert payload["questions"] == []
    assert payload["resolved_selection"]["selected_plan"] == discovery["selected_plan"]
    assert payload["resolved_selection"]["selected_milestone"] == discovery["selected_milestone"]


def test_build_clarification_payload_includes_ranked_plan_question(
    tmp_path: Path,
) -> None:
    """Emit a plan question with recommended-first options and fallback text."""
    discovery = _discovery(_init_repo_root(tmp_path))
    discovery["plan_requires_confirmation"] = True

    payload = RESOLVE.build_clarification_payload(discovery)

    assert payload["needs_clarification"] is True
    assert len(payload["questions"]) == 1
    question = payload["questions"][0]
    assert question["id"] == "plan_selection"
    assert len(question["options"]) == 2
    assert question["recommended_value"] == question["options"][0]["value"]
    assert question["reason"] == "The current plan selection needs confirmation."
    assert "1. Target Plan (recommended)" in question["fallback_text"]
    assert "2. Other Plan" in question["fallback_text"]
    assert "3. Other" in question["fallback_text"]


def test_build_clarification_payload_includes_ranked_milestone_question(
    tmp_path: Path,
) -> None:
    """Emit a milestone question with stable fallback rendering."""
    discovery = _discovery(_init_repo_root(tmp_path))
    discovery["milestone_requires_confirmation"] = True

    payload = RESOLVE.build_clarification_payload(discovery)

    assert payload["needs_clarification"] is True
    assert len(payload["questions"]) == 1
    question = payload["questions"][0]
    assert question["id"] == "milestone_selection"
    assert len(question["options"]) == 2
    assert question["recommended_value"] == "Phase 6: End-to-End Orchestration"
    assert question["reason"] == "The current milestone selection needs confirmation."
    assert "Which milestone should milestone-audit use?" in question["fallback_text"]
    assert "Phase 6: End-to-End Orchestration (recommended)" in question["fallback_text"]


def test_build_clarification_payload_preserves_reason_text(tmp_path: Path) -> None:
    """Expose the discovery explanation in the structured clarification payload."""
    discovery = _discovery(_init_repo_root(tmp_path))
    discovery["plan_requires_confirmation"] = True
    discovery["plan_confirmation_reason"] = "The top two candidates are tied on score, so confirmation is required."

    payload = RESOLVE.build_clarification_payload(discovery)

    assert payload["questions"][0]["reason"] == discovery["plan_confirmation_reason"]


def test_format_numbered_choices_prepends_reason_text(tmp_path: Path) -> None:
    """Include the human-readable clarification reason ahead of the options."""
    discovery = _discovery(_init_repo_root(tmp_path))
    discovery["milestone_requires_confirmation"] = True
    discovery["milestone_confirmation_reason"] = "No milestone headings matched, so a manual milestone label is required."
    discovery["milestone_candidates"] = []
    question = RESOLVE.build_clarification_payload(discovery)["questions"][0]

    rendered = RESOLVE.format_numbered_choices(question)

    assert rendered.startswith("No milestone headings matched")
    assert "Enter a custom milestone (recommended)" in rendered


def test_resolve_selection_accepts_exact_candidate_values(tmp_path: Path) -> None:
    """Resolve exact candidate values into the final selection payload."""
    discovery = _discovery(_init_repo_root(tmp_path))
    discovery["milestone_requires_confirmation"] = True

    resolved = RESOLVE.resolve_selection(
        discovery,
        milestone_selection="Phase 7: Hardening",
    )

    assert resolved["selected_plan"] == discovery["selected_plan"]
    assert resolved["selected_milestone"] == "Phase 7: Hardening"
    assert resolved["plan_requires_confirmation"] is False
    assert resolved["milestone_requires_confirmation"] is False
    assert resolved["clarification_answers"]["plan_selection"] == discovery["selected_plan"]
    assert resolved["clarification_answers"]["milestone_selection"] == "Phase 7: Hardening"


def test_resolve_selection_accepts_repo_relative_plan_path(tmp_path: Path) -> None:
    """Resolve repo-relative plan paths and re-discover milestones for that plan."""
    repo_root = _init_repo_root(tmp_path)
    discovery = _discovery(repo_root)
    discovery["plan_requires_confirmation"] = True
    custom_plan = repo_root / "agent-docs" / "custom-plan.md"
    custom_plan.write_text("# Custom Plan\n\n### Phase 8: Custom Delivery\n", encoding="utf-8")

    resolved = RESOLVE.resolve_selection(
        discovery,
        plan_selection="agent-docs/custom-plan.md",
    )

    assert resolved["selected_plan"] == str(custom_plan.resolve())
    assert resolved["selected_milestone"] == "Phase 8: Custom Delivery"
    assert resolved["clarification_answers"]["plan_selection"] == str(custom_plan.resolve())


def test_resolve_selection_returns_second_stage_clarification_after_plan_choice(
    tmp_path: Path,
) -> None:
    """Ask only for the milestone after a user chooses an ambiguous plan."""
    repo_root = _init_repo_root(tmp_path)
    alpha_plan = repo_root / "agent-docs" / "alpha-implementation-plan.md"
    beta_plan = repo_root / "agent-docs" / "beta-implementation-plan.md"
    alpha_plan.write_text(
        "# Alpha Plan\n\n### Phase 1: Setup\n### Phase 2: Delivery\n",
        encoding="utf-8",
    )
    beta_plan.write_text("# Beta Plan\n\n### Phase 9: Final Validation\n", encoding="utf-8")
    discovery = {
        **_discovery(repo_root),
        "selected_plan": None,
        "plan_requires_confirmation": True,
        "plan_confirmation_reason": "The top two candidates are tied on score, so confirmation is required.",
        "plan_candidates": [
            {
                "path": str(alpha_plan.resolve()),
                "title": "Alpha Plan",
                "score": 9,
                "signals": [],
                "exact_hint_match": False,
            },
            {
                "path": str(beta_plan.resolve()),
                "title": "Beta Plan",
                "score": 9,
                "signals": [],
                "exact_hint_match": False,
            },
        ],
        "milestone_candidates": [],
        "milestone_requires_confirmation": True,
        "milestone_confirmation_reason": "Milestones require a selected plan first.",
    }

    result = RESOLVE.resolve_selection(
        discovery,
        plan_selection=str(alpha_plan.resolve()),
    )

    assert result["needs_clarification"] is True
    assert len(result["questions"]) == 1
    assert result["questions"][0]["id"] == "milestone_selection"
    assert result["questions"][0]["recommended_value"] == "Phase 1: Setup"


def test_resolve_selection_auto_selects_milestone_after_plan_choice(
    tmp_path: Path,
) -> None:
    """Auto-select the milestone when the chosen plan has a clear top candidate."""
    repo_root = _init_repo_root(tmp_path)
    chosen_plan = repo_root / "agent-docs" / "beta-implementation-plan.md"
    chosen_plan.write_text("# Beta Plan\n\n### Phase 9: Final Validation\n", encoding="utf-8")
    discovery = {
        **_discovery(repo_root),
        "selected_plan": None,
        "plan_requires_confirmation": True,
        "plan_candidates": [
            {
                "path": str(chosen_plan.resolve()),
                "title": "Beta Plan",
                "score": 9,
                "signals": [],
                "exact_hint_match": False,
            },
        ],
        "milestone_candidates": [],
        "milestone_requires_confirmation": True,
        "milestone_confirmation_reason": "Milestones require a selected plan first.",
    }

    resolved = RESOLVE.resolve_selection(
        discovery,
        plan_selection=str(chosen_plan.resolve()),
    )

    assert resolved["selected_plan"] == str(chosen_plan.resolve())
    assert resolved["selected_milestone"] == "Phase 9: Final Validation"


def test_resolve_selection_rejects_invalid_plan_selection(tmp_path: Path) -> None:
    """Reject missing or invalid markdown plan selections."""
    discovery = _discovery(_init_repo_root(tmp_path))
    discovery["plan_requires_confirmation"] = True

    with pytest.raises(ValueError, match="Invalid plan selection"):
        RESOLVE.resolve_selection(
            discovery,
            plan_selection="agent-docs/missing-plan.md",
        )


def test_resolve_selection_rejects_invalid_milestone_selection(tmp_path: Path) -> None:
    """Reject empty milestone selections."""
    discovery = _discovery(_init_repo_root(tmp_path))
    discovery["milestone_requires_confirmation"] = True

    with pytest.raises(ValueError, match="Invalid milestone selection"):
        RESOLVE.resolve_selection(
            discovery,
            plan_selection=discovery["selected_plan"],
            milestone_selection="   ",
        )


def test_resolve_selection_preserves_discovery_metadata(tmp_path: Path) -> None:
    """Keep the discovery metadata fields required by prepare_run."""
    discovery = _discovery(_init_repo_root(tmp_path))

    resolved = RESOLVE.resolve_selection(discovery)

    assert resolved["plan_confidence"] == discovery["plan_confidence"]
    assert resolved["milestone_confidence"] == discovery["milestone_confidence"]
    assert resolved["plan_candidates"] == discovery["plan_candidates"]
    assert resolved["milestone_candidates"] == discovery["milestone_candidates"]
    assert resolved["signals"] == discovery["signals"]


def test_build_clarification_payload_asks_for_plan_before_milestone(
    tmp_path: Path,
) -> None:
    """Suppress milestone questioning until the plan has been resolved."""
    discovery = _discovery(_init_repo_root(tmp_path))
    discovery["plan_requires_confirmation"] = True
    discovery["milestone_requires_confirmation"] = True

    payload = RESOLVE.build_clarification_payload(discovery)

    assert payload["needs_clarification"] is True
    assert [question["id"] for question in payload["questions"]] == ["plan_selection"]


def test_format_numbered_choices_uses_question_options_verbatim(tmp_path: Path) -> None:
    """Render numbered fallback text directly from the structured options."""
    discovery = _discovery(_init_repo_root(tmp_path))
    discovery["plan_requires_confirmation"] = True
    question = RESOLVE.build_clarification_payload(discovery)["questions"][0]

    rendered = RESOLVE.format_numbered_choices(question)

    assert "1. Target Plan (recommended)" in rendered
    assert discovery["plan_candidates"][0]["path"] in rendered
    assert "Reply with a number or a custom value." in rendered
