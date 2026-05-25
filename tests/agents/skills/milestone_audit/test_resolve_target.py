"""Validate the single-command target-resolution wrapper for milestone-audit."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]
RESOLVE_TARGET_PATH = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "milestone-audit"
    / "scripts"
    / "resolve_target.py"
)


def _load_module():
    """Load the wrapper script by file path."""
    spec = importlib.util.spec_from_file_location(
        "milestone_audit_resolve_target",
        RESOLVE_TARGET_PATH,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


RESOLVE_TARGET = _load_module()


def _init_repo_root(tmp_path: Path) -> Path:
    """Create the minimum repo markers required by the skill helpers."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    (repo_root / "pyproject.toml").write_text("[project]\nname='repo'\n", encoding="utf-8")
    (repo_root / "agent-docs" / "audits").mkdir(parents=True)
    return repo_root


def test_resolve_target_returns_resolved_selection_for_single_plan(tmp_path: Path) -> None:
    """Resolve the target in one helper command when discovery is unambiguous."""
    repo_root = _init_repo_root(tmp_path)
    chosen_plan = repo_root / "agent-docs" / "chosen-plan.md"
    chosen_plan.write_text(
        "# Chosen Plan\n\n### Phase 8: Final Delivery\n",
        encoding="utf-8",
    )

    result = RESOLVE_TARGET.resolve_target(repo_root=repo_root)

    assert result["needs_clarification"] is False
    assert result["resolved_selection"]["selected_plan"] == str(chosen_plan.resolve())
    assert result["resolved_selection"]["selected_milestone"] == "Phase 8: Final Delivery"


def test_resolve_target_returns_single_picker_question_for_ambiguous_plan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Emit one structured clarification question from one standalone helper entrypoint."""
    repo_root = _init_repo_root(tmp_path)
    (repo_root / "agent-docs" / "alpha-plan.md").write_text(
        "# Alpha Plan\n\n### Phase 1: Setup\n",
        encoding="utf-8",
    )
    (repo_root / "agent-docs" / "beta-plan.md").write_text(
        "# Beta Plan\n\n### Phase 2: Delivery\n",
        encoding="utf-8",
    )

    original_compute_confidence = RESOLVE_TARGET._DISCOVER_MODULE._compute_confidence
    monkeypatch.setattr(
        RESOLVE_TARGET._DISCOVER_MODULE,
        "_compute_confidence",
        lambda candidates: 0.6 if len(candidates) > 1 else original_compute_confidence(candidates),
    )

    result = RESOLVE_TARGET.resolve_target(repo_root=repo_root)

    assert result["needs_clarification"] is True
    assert len(result["questions"]) == 1
    assert result["questions"][0]["request_user_input"]["id"] == "plan_selection"


def test_resolve_target_resolves_after_explicit_picker_selection(tmp_path: Path) -> None:
    """Complete target resolution after a plan choice without shell-chained discovery."""
    repo_root = _init_repo_root(tmp_path)
    alpha_plan = repo_root / "agent-docs" / "alpha-plan.md"
    alpha_plan.write_text(
        "# Alpha Plan\n\n### Phase 1: Setup\n",
        encoding="utf-8",
    )

    result = RESOLVE_TARGET.resolve_target(
        repo_root=repo_root,
        plan_selection=str(alpha_plan.resolve()),
    )

    assert result["selected_plan"] == str(alpha_plan.resolve())
    assert result["selected_milestone"] == "Phase 1: Setup"
