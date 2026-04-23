"""Validate Phase 3 runtime-directory and manifest preparation."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]
PREPARE_PATH = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "milestone-audit"
    / "scripts"
    / "prepare_run.py"
)


def _load_prepare_module():
    """Load the prepare-run script by file path."""
    spec = importlib.util.spec_from_file_location(
        "milestone_audit_prepare_run",
        PREPARE_PATH,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PREPARE = _load_prepare_module()


def _init_repo_root(tmp_path: Path) -> Path:
    """Create the minimum repo structure required by prepare_run."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    (repo_root / "pyproject.toml").write_text("[project]\nname='repo'\n", encoding="utf-8")
    (repo_root / "agent-docs" / "audits").mkdir(parents=True)
    return repo_root


def _selection(repo_root: Path, plan_name: str = "milestone-audit-skill-implementation-plan.md") -> dict[str, object]:
    """Build a normalized selection payload for prepare_run."""
    plan_path = repo_root / "agent-docs" / plan_name
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text("# Plan\n\n### Phase 3: Discovery and Run Preparation\n", encoding="utf-8")
    return {
        "selected_plan": str(plan_path),
        "selected_milestone": "Phase 3: Discovery and Run Preparation",
        "plan_confidence": 0.91,
        "milestone_confidence": 0.88,
        "plan_requires_confirmation": False,
        "milestone_requires_confirmation": False,
        "plan_candidates": [{"path": str(plan_path), "score": 9, "signals": []}],
        "milestone_candidates": [{"title": "Phase 3: Discovery and Run Preparation", "score": 8, "signals": []}],
        "plan_selection_reason": "Auto-selected exact hint match.",
        "milestone_selection_reason": "Auto-selected exact hint match.",
        "plan_confirmation_reason": None,
        "milestone_confirmation_reason": None,
        "signals": {"branch_name": "phase3"},
    }


def test_prepare_run_creates_local_run_layout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Create the canonical local run directory layout and manifest."""
    repo_root = _init_repo_root(tmp_path)
    selection = _selection(repo_root)
    moment = datetime(2026, 4, 23, 16, 0, 1, 234567, tzinfo=timezone.utc)
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_ROOT", raising=False)

    manifest = PREPARE.prepare_run(selection=selection, repo_root=repo_root, now=moment)

    run_dir = Path(manifest["run_dir"])
    assert run_dir.parent.name == "2026-04-23"
    assert run_dir.name.endswith("20260423T160001234567Z")
    assert run_dir.exists()
    assert (run_dir / "manifest.json").is_file()
    assert (run_dir / "resolved-targets.json").is_file()


def test_prepare_run_uses_hosted_runtime_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Honor the hosted runtime-root policy from the shared helper layer."""
    repo_root = _init_repo_root(tmp_path)
    selection = _selection(repo_root)
    moment = datetime(2026, 4, 23, 16, 0, 1, 234567, tzinfo=timezone.utc)
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_ROOT", raising=False)
    monkeypatch.setenv("MILESTONE_AUDIT_RUNTIME_MODE", "hosted")
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp-root"))

    manifest = PREPARE.prepare_run(selection=selection, repo_root=repo_root, now=moment)

    assert str(tmp_path / "tmp-root" / "milestone-audit" / repo_root.name / "runs") in manifest["runtime_root"]


def test_prepare_run_manifest_paths_are_absolute(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Store absolute paths throughout the manifest."""
    repo_root = _init_repo_root(tmp_path)
    selection = _selection(repo_root)
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_ROOT", raising=False)

    manifest = PREPARE.prepare_run(selection=selection, repo_root=repo_root)

    for key, value in manifest.items():
        if key.endswith("_path") or key.endswith("_root") or key == "run_dir" or key == "selected_plan":
            assert Path(value).is_absolute()


def test_prepare_run_writes_resolved_targets_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Persist the normalized selected plan and candidate metadata."""
    repo_root = _init_repo_root(tmp_path)
    selection = _selection(repo_root)
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_ROOT", raising=False)

    manifest = PREPARE.prepare_run(selection=selection, repo_root=repo_root)
    resolved_targets = json.loads(Path(manifest["resolved_targets_path"]).read_text(encoding="utf-8"))

    assert resolved_targets["selected_plan"] == str((repo_root / "agent-docs" / "milestone-audit-skill-implementation-plan.md").resolve())
    assert resolved_targets["selected_milestone"] == "Phase 3: Discovery and Run Preparation"
    assert resolved_targets["plan_candidates"]


def test_prepare_run_sets_canonical_durable_output_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Precompute the durable audit output path during manifest initialization."""
    repo_root = _init_repo_root(tmp_path)
    selection = _selection(repo_root)
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_ROOT", raising=False)

    manifest = PREPARE.prepare_run(selection=selection, repo_root=repo_root)

    assert manifest["durable_output_path"].endswith(
        "agent-docs/audits/milestone-audit-phase-3-discovery-and-run-preparation-audit.md"
    )


def test_prepare_run_manifest_initializes_phase7_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Initialize the full Phase 7 observability record in the manifest."""
    repo_root = _init_repo_root(tmp_path)
    selection = _selection(repo_root)
    selection["plan_candidates"][0]["signals"] = ["filename contains implementation-plan (+4)"]
    selection["milestone_candidates"][0]["signals"] = ["recognized milestone heading pattern (+2)"]
    selection["clarification_questions"] = [{"id": "plan_selection", "reason": "Tie on score."}]
    selection["clarification_answers"] = {"plan_selection": selection["selected_plan"]}
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_ROOT", raising=False)

    manifest = PREPARE.prepare_run(selection=selection, repo_root=repo_root)

    assert manifest["implementation_version"] == "v1-phase-7"
    assert manifest["runtime_mode"] == "local"
    assert manifest["selected_plan_signals"] == ["filename contains implementation-plan (+4)"]
    assert manifest["selected_milestone_signals"] == ["recognized milestone heading pattern (+2)"]
    assert manifest["clarification_questions"] == [{"id": "plan_selection", "reason": "Tie on score."}]
    assert manifest["clarification_answers"] == {"plan_selection": selection["selected_plan"]}
    assert manifest["failure_stage"] is None
    assert manifest["failure_logs"] == {}
    assert manifest["durable_output_written"] is False
    assert manifest["prompt_generation_started_at"] is None
    assert manifest["prompt_generation_finished_at"] is None
    assert manifest["final_audit_started_at"] is None
    assert manifest["final_audit_finished_at"] is None


def test_update_manifest_rewrites_top_level_keys(tmp_path: Path) -> None:
    """Replace top-level keys and refresh updated_at."""
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "created_at": "2026-04-23T16:00:00+00:00",
                "updated_at": "2026-04-23T16:00:00+00:00",
                "overall_status": "initialized",
            }
        ),
        encoding="utf-8",
    )

    updated = PREPARE.update_manifest(manifest_path, {"overall_status": "ready"})

    assert updated["overall_status"] == "ready"
    assert updated["updated_at"] != "2026-04-23T16:00:00+00:00"


def test_prepare_run_rejects_missing_selected_plan(tmp_path: Path) -> None:
    """Reject selections that omit the selected plan."""
    repo_root = _init_repo_root(tmp_path)

    with pytest.raises(ValueError):
        PREPARE.prepare_run(
            selection={"selected_milestone": "Phase 3: Discovery and Run Preparation"},
            repo_root=repo_root,
        )


def test_prepare_run_rejects_missing_selected_milestone(tmp_path: Path) -> None:
    """Reject selections that omit the selected milestone."""
    repo_root = _init_repo_root(tmp_path)
    selection = _selection(repo_root)
    selection.pop("selected_milestone")

    with pytest.raises(ValueError):
        PREPARE.prepare_run(selection=selection, repo_root=repo_root)
