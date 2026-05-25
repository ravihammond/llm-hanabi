"""Validate Phase 3 target discovery for the milestone-audit skill."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]
DISCOVER_PATH = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "milestone-audit"
    / "scripts"
    / "discover_targets.py"
)


def _load_discover_module():
    """Load the discovery script by file path."""
    spec = importlib.util.spec_from_file_location(
        "milestone_audit_discover_targets",
        DISCOVER_PATH,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


DISCOVER = _load_discover_module()


def _write_markdown(path: Path, content: str) -> None:
    """Write a markdown fixture file under a temp repo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _init_repo_root(tmp_path: Path) -> Path:
    """Create the minimum repo markers required by the skill helpers."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    (repo_root / "pyproject.toml").write_text("[project]\nname='repo'\n", encoding="utf-8")
    (repo_root / "agent-docs" / "audits").mkdir(parents=True)
    return repo_root


def test_discover_targets_auto_selects_single_obvious_plan(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Select the only obvious plan and its milestone without confirmation."""
    repo_root = _init_repo_root(tmp_path)
    plan_path = repo_root / "agent-docs" / "milestone-audit-skill-implementation-plan.md"
    _write_markdown(
        plan_path,
        "# Milestone Audit Skill Implementation Plan\n\n### Phase 3: Discovery and Run Preparation\n",
    )

    monkeypatch.setattr(DISCOVER, "_collect_git_signals", lambda _repo_root: DISCOVER.GitSignals("", (), ()))

    result = DISCOVER.discover_targets(repo_root)

    assert result["selected_plan"] == str(plan_path.resolve())
    assert result["selected_milestone"] == "Phase 3: Discovery and Run Preparation"
    assert result["plan_requires_confirmation"] is False
    assert result["milestone_requires_confirmation"] is False
    assert "high confidence" in result["plan_selection_reason"]
    assert "high confidence" in result["milestone_selection_reason"]


def test_find_plan_candidates_prefers_plan_hint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Let a plan hint select the correct plan among multiple candidates."""
    repo_root = _init_repo_root(tmp_path)
    _write_markdown(
        repo_root / "agent-docs" / "alpha-implementation-plan.md",
        "# Alpha Implementation Plan\n\n### Phase 1: Setup\n",
    )
    target_plan = repo_root / "agent-docs" / "beta-implementation-plan.md"
    _write_markdown(
        target_plan,
        "# Beta Implementation Plan\n\n### Phase 2: Delivery\n",
    )

    monkeypatch.setattr(DISCOVER, "_collect_git_signals", lambda _repo_root: DISCOVER.GitSignals("", (), ()))

    candidates = DISCOVER.find_plan_candidates(repo_root, plan_hint="beta")

    assert candidates[0]["path"] == str(target_plan.resolve())


def test_extract_milestone_candidates_supports_real_heading_variants() -> None:
    """Extract milestone headings across numeric, lettered, and phase styles."""
    plan_path = REPO_ROOT / "agent-docs" / "tmp-test-plan.md"
    content = "\n".join(
        [
            "# Example Plan",
            "## Milestone 3: Numbers",
            "### Milestone A - Letters",
            "#### Phase 3: Discovery and Run Preparation",
        ]
    )
    plan_path.write_text(content, encoding="utf-8")
    try:
        candidates = DISCOVER.extract_milestone_candidates(plan_path)
    finally:
        plan_path.unlink(missing_ok=True)

    titles = [candidate["title"] for candidate in candidates]
    assert "Milestone 3: Numbers" in titles
    assert "Milestone A - Letters" in titles
    assert "Phase 3: Discovery and Run Preparation" in titles


def test_extract_milestone_candidates_parses_summary_reason_and_evidence(
    tmp_path: Path,
) -> None:
    """Parse milestone metadata from sections and rank by repo evidence."""
    repo_root = _init_repo_root(tmp_path)
    plan_path = repo_root / "agent-docs" / "target-implementation-plan.md"
    _write_markdown(
        plan_path,
        (
            "# Target Implementation Plan\n\n"
            "## Milestone 1: Setup\n"
            "### What Gets Implemented\n"
            "- bootstrap loaders\n"
            "- wire config plumbing\n"
            "### Why This Happens At This Stage\n"
            "This establishes the base path first. Later stages build on it.\n\n"
            "## Milestone 2: Delivery\n"
            "### What Gets Implemented\n"
            "- focus action family\n"
            "- chop action family\n"
            "- save/play convention tests\n"
            "### Why This Happens At This Stage\n"
            "This is the latest implemented slice. It has code and tests.\n"
        ),
    )
    (repo_root / "src").mkdir()
    (repo_root / "tests" / "unit").mkdir(parents=True)
    (repo_root / "src" / "feature.py").write_text(
        "# Implements Milestone 2\n",
        encoding="utf-8",
    )
    (repo_root / "tests" / "unit" / "test_feature.py").write_text(
        "# Covers Milestone 2\n",
        encoding="utf-8",
    )

    candidates = DISCOVER.extract_milestone_candidates(plan_path, repo_root=repo_root)

    assert candidates[0]["title"] == "Milestone 2: Delivery"
    assert candidates[0]["milestone_number"] == 2
    assert candidates[0]["picker_label"] == "Milestone 2"
    assert candidates[0]["summary_items"] == [
        "focus action family",
        "chop action family",
        "save/play convention tests",
    ]
    assert candidates[0]["stage_reason"] == "This is the latest implemented slice."
    assert candidates[0]["implementation_evidence"]["src_matches"] == ["src/feature.py"]
    assert candidates[0]["implementation_evidence"]["test_matches"] == [
        "tests/unit/test_feature.py"
    ]
    assert candidates[0]["audit_reason"] == "Latest milestone with code+test evidence."
    assert candidates[1]["audit_reason"] == (
        "Previous milestone before the latest implemented slice."
    )


def test_extract_milestone_candidates_falls_back_to_title_summary_without_sections(
    tmp_path: Path,
) -> None:
    """Use a compact title-derived summary when milestone sections are missing."""
    repo_root = _init_repo_root(tmp_path)
    plan_path = repo_root / "agent-docs" / "fallback-implementation-plan.md"
    _write_markdown(
        plan_path,
        "# Fallback Plan\n\n## Milestone 4: Hardening and rollout\n",
    )

    candidates = DISCOVER.extract_milestone_candidates(plan_path, repo_root=repo_root)

    assert candidates[0]["summary_items"] == ["Hardening and rollout"]
    assert candidates[0]["picker_label"] == "Milestone 4"


def test_find_plan_candidates_ignores_docs_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Exclude docs/ markdown files from implementation-plan discovery."""
    repo_root = _init_repo_root(tmp_path)
    (repo_root / "docs").mkdir()
    agent_docs_plan = repo_root / "agent-docs" / "shared-implementation-plan.md"
    docs_plan = repo_root / "docs" / "shared-implementation-plan.md"
    _write_markdown(agent_docs_plan, "# Shared Implementation Plan\n\n### Phase 1: Setup\n")
    _write_markdown(docs_plan, "# Shared Implementation Plan\n\n### Phase 1: Setup\n")

    monkeypatch.setattr(DISCOVER, "_collect_git_signals", lambda _repo_root: DISCOVER.GitSignals("", (), ()))

    candidates = DISCOVER.find_plan_candidates(repo_root)

    assert candidates[0]["path"] == str(agent_docs_plan.resolve())
    assert all(candidate["path"] != str(docs_plan.resolve()) for candidate in candidates)


def test_find_plan_candidates_uses_prior_audit_as_weak_signal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Boost a plan weakly when a prior durable audit references its slug."""
    repo_root = _init_repo_root(tmp_path)
    target_plan = repo_root / "agent-docs" / "h-group-convention-injector-implementation-plan.md"
    _write_markdown(target_plan, "# H-Group Convention Injector Implementation Plan\n\n### Phase 1: Setup\n")
    _write_markdown(
        repo_root / "agent-docs" / "generic-implementation-plan.md",
        "# Generic Implementation Plan\n\n### Phase 1: Setup\n",
    )
    _write_markdown(
        repo_root / "agent-docs" / "audits" / "h-group-convention-injector-phase-1-setup-audit.md",
        "# Prior Audit\n",
    )

    monkeypatch.setattr(DISCOVER, "_collect_git_signals", lambda _repo_root: DISCOVER.GitSignals("", (), ()))

    candidates = DISCOVER.find_plan_candidates(repo_root)

    assert candidates[0]["path"] == str(target_plan.resolve())
    assert any("prior audit filename contains plan slug" in signal for signal in candidates[0]["signals"])


def test_find_plan_candidates_prefers_plan_with_highest_evidenced_milestone(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Rank plans by the highest milestone with code and test evidence."""
    repo_root = _init_repo_root(tmp_path)
    early_plan = repo_root / "agent-docs" / "alpha-implementation-plan.md"
    later_plan = repo_root / "agent-docs" / "beta-implementation-plan.md"
    _write_markdown(
        early_plan,
        (
            "# Alpha Implementation Plan\n\n"
            "## Milestone 1: Setup\n"
            "### What Gets Implemented\n"
            "- bootstrap repo\n"
        ),
    )
    _write_markdown(
        later_plan,
        (
            "# Beta Implementation Plan\n\n"
            "## Milestone 2: Delivery\n"
            "### What Gets Implemented\n"
            "- ship convention families\n"
        ),
    )
    (repo_root / "src").mkdir()
    (repo_root / "tests" / "unit").mkdir(parents=True)
    (repo_root / "src" / "delivery.py").write_text(
        "# Milestone 2 implementation\n",
        encoding="utf-8",
    )
    (repo_root / "tests" / "unit" / "test_delivery.py").write_text(
        "# Milestone 2 regression\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(DISCOVER, "_collect_git_signals", lambda _repo_root: DISCOVER.GitSignals("", (), ()))

    candidates = DISCOVER.find_plan_candidates(repo_root)

    assert candidates[0]["path"] == str(later_plan.resolve())
    assert candidates[0]["picker_label"] == "Beta"
    assert candidates[0]["highest_supported_milestone"] == 2
    assert candidates[0]["audit_reason"] == (
        "Contains the latest implemented milestone with evidence in code/tests."
    )


def test_discover_targets_returns_null_milestone_when_no_candidates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Return a missing milestone selection when the chosen plan has no milestones."""
    repo_root = _init_repo_root(tmp_path)
    plan_path = repo_root / "agent-docs" / "flat-implementation-plan.md"
    _write_markdown(plan_path, "# Flat Implementation Plan\n\nNo milestones yet.\n")

    monkeypatch.setattr(DISCOVER, "_collect_git_signals", lambda _repo_root: DISCOVER.GitSignals("", (), ()))

    result = DISCOVER.discover_targets(repo_root)

    assert result["selected_plan"] == str(plan_path.resolve())
    assert result["selected_milestone"] is None
    assert result["milestone_requires_confirmation"] is True


def test_discover_targets_handles_git_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Continue discovery cleanly when git commands fail."""
    repo_root = _init_repo_root(tmp_path)
    plan_path = repo_root / "agent-docs" / "gitless-implementation-plan.md"
    _write_markdown(
        plan_path,
        "# Gitless Implementation Plan\n\n### Phase 2: Delivery\n",
    )

    def _failed_git(_repo_root: Path, _command: list[str]) -> None:
        raise AssertionError("unexpected direct git invocation")

    monkeypatch.setattr(DISCOVER, "_run_git_command", _failed_git)

    result = DISCOVER.discover_targets(repo_root)

    assert result["selected_plan"] == str(plan_path.resolve())
    assert "git status unavailable" in result["signals"]["git_errors"]
    assert "git branch unavailable" in result["signals"]["git_errors"]


def test_confidence_flags_flip_above_and_below_threshold() -> None:
    """Compute confidence values around the fixed auto-select threshold."""
    high_confidence = DISCOVER._compute_confidence([{"score": 6}])
    low_confidence = DISCOVER._compute_confidence([{"score": 1}, {"score": 1}])

    assert high_confidence >= 0.85
    assert low_confidence < 0.85


def test_discover_targets_does_not_auto_select_tied_plan_scores(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Require confirmation when the top two plan candidates tie on score."""
    repo_root = _init_repo_root(tmp_path)
    _write_markdown(
        repo_root / "agent-docs" / "alpha-implementation-plan.md",
        "# Alpha Implementation Plan\n\n### Phase 1: Setup\n",
    )
    _write_markdown(
        repo_root / "agent-docs" / "beta-implementation-plan.md",
        "# Beta Implementation Plan\n\n### Phase 1: Setup\n",
    )
    monkeypatch.setattr(
        DISCOVER,
        "_collect_git_signals",
        lambda _repo_root: DISCOVER.GitSignals("", (), ()),
    )

    result = DISCOVER.discover_targets(repo_root)

    assert result["selected_plan"] is None
    assert result["plan_requires_confirmation"] is True
    assert "tied on score" in result["plan_confirmation_reason"]


def test_discover_targets_does_not_auto_select_tied_milestone_scores(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Require confirmation when two milestone headings tie on score."""
    repo_root = _init_repo_root(tmp_path)
    plan_path = repo_root / "agent-docs" / "milestone-audit-skill-implementation-plan.md"
    _write_markdown(
        plan_path,
        (
            "# Milestone Audit Skill Implementation Plan\n\n"
            "### Phase 1: Setup\n"
            "### Phase 2: Delivery\n"
        ),
    )
    monkeypatch.setattr(
        DISCOVER,
        "_collect_git_signals",
        lambda _repo_root: DISCOVER.GitSignals("", (), ()),
    )

    result = DISCOVER.discover_targets(repo_root)

    assert result["selected_plan"] == str(plan_path.resolve())
    assert result["selected_milestone"] is None
    assert result["milestone_requires_confirmation"] is True
    assert "tied on score" in result["milestone_confirmation_reason"]


def test_discover_targets_can_extract_milestones_for_explicit_plan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Re-run milestone discovery after a concrete plan has been chosen."""
    repo_root = _init_repo_root(tmp_path)
    target_plan = repo_root / "agent-docs" / "beta-implementation-plan.md"
    _write_markdown(
        repo_root / "agent-docs" / "alpha-implementation-plan.md",
        "# Alpha Implementation Plan\n\n### Phase 1: Setup\n### Phase 2: Delivery\n",
    )
    _write_markdown(
        target_plan,
        "# Beta Implementation Plan\n\n### Phase 9: Final Validation\n",
    )
    monkeypatch.setattr(
        DISCOVER,
        "_collect_git_signals",
        lambda _repo_root: DISCOVER.GitSignals("", (), ()),
    )

    result = DISCOVER.discover_targets(
        repo_root,
        selected_plan=str(target_plan.resolve()),
    )

    assert result["selected_plan"] == str(target_plan.resolve())
    assert result["plan_requires_confirmation"] is False
    assert result["selected_milestone"] == "Phase 9: Final Validation"


def test_discover_targets_exact_hint_match_bypasses_margin_rule(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Allow exact hint matches to auto-select even when scores are tied."""
    repo_root = _init_repo_root(tmp_path)
    target_plan = repo_root / "agent-docs" / "milestone-audit-skill-implementation-plan.md"
    _write_markdown(
        target_plan,
        "# Milestone Audit Skill Implementation Plan\n\n### Phase 7: Hardening\n",
    )
    _write_markdown(
        repo_root / "agent-docs" / "h-group-convention-injector-implementation-plan.md",
        "# H Group Convention Injector Implementation Plan\n\n### Phase 7: Hardening\n",
    )
    monkeypatch.setattr(
        DISCOVER,
        "_collect_git_signals",
        lambda _repo_root: DISCOVER.GitSignals("", (), ()),
    )

    result = DISCOVER.discover_targets(
        repo_root,
        plan_hint="milestone-audit-skill-implementation-plan",
        milestone_hint="Phase 7: Hardening",
    )

    assert result["selected_plan"] == str(target_plan.resolve())
    assert result["selected_milestone"] == "Phase 7: Hardening"
    assert result["plan_requires_confirmation"] is False
    assert result["milestone_requires_confirmation"] is False
    assert result["plan_selection_reason"] == "Auto-selected exact hint match."
    assert result["milestone_selection_reason"] == "Auto-selected exact hint match."
