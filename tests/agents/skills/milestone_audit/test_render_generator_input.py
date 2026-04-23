"""Validate Phase 4 prompt-wrapper rendering for the milestone-audit skill."""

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
RENDER_PATH = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "milestone-audit"
    / "scripts"
    / "render_generator_input.py"
)
GENERIC_ASSET = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "milestone-audit"
    / "assets"
    / "generic-audit-prompt-template.md"
)
GENERATOR_ASSET = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "milestone-audit"
    / "assets"
    / "original-codex-facing-prompt.md"
)


def _load_module(module_name: str, module_path: Path):
    """Load a skill script by file path."""
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PREPARE = _load_module("milestone_audit_prepare_run_phase4", PREPARE_PATH)
RENDER = _load_module("milestone_audit_render_generator_input", RENDER_PATH)


def _init_repo_root(tmp_path: Path) -> Path:
    """Create the minimum temp repo structure needed by the renderer."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    (repo_root / "pyproject.toml").write_text("[project]\nname='repo'\n", encoding="utf-8")
    (repo_root / "agent-docs" / "audits").mkdir(parents=True)
    (repo_root / "docs" / "h-group").mkdir(parents=True)
    return repo_root


def _selection(repo_root: Path, plan_path: Path) -> dict[str, object]:
    """Build the prepared selection payload used by Phase 3."""
    return {
        "selected_plan": str(plan_path),
        "selected_milestone": "Phase 4: Wrapper Rendering",
        "plan_confidence": 0.91,
        "milestone_confidence": 0.88,
        "plan_requires_confirmation": False,
        "milestone_requires_confirmation": False,
        "plan_candidates": [{"path": str(plan_path), "score": 9, "signals": []}],
        "milestone_candidates": [{"title": "Phase 4: Wrapper Rendering", "score": 8, "signals": []}],
        "signals": {"branch_name": "phase4"},
    }


def _prepare_manifest(
    repo_root: Path,
    plan_content: str,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Create a temp run manifest through the Phase 3 prepare-run flow."""
    plan_path = repo_root / "agent-docs" / "milestone-audit-skill-implementation-plan.md"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(plan_content, encoding="utf-8")
    moment = datetime(2026, 4, 23, 17, 0, 1, 234567, tzinfo=timezone.utc)
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_ROOT", raising=False)
    manifest = PREPARE.prepare_run(
        selection=_selection(repo_root, plan_path),
        repo_root=repo_root,
        now=moment,
    )
    return Path(manifest["manifest_path"])


def test_render_generator_input_resolves_instruction_and_explicit_docs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Resolve root instructions first and explicit repo-relative markdown paths."""
    repo_root = _init_repo_root(tmp_path)
    referenced_doc = repo_root / "agent-docs" / "h-group-audit.md"
    referenced_doc.write_text("# Audit\n", encoding="utf-8")
    docs_ref = repo_root / "docs" / "h-group" / "prompt.md"
    docs_ref.write_text("# Prompt\n", encoding="utf-8")
    manifest_path = _prepare_manifest(
        repo_root,
        (
            "# Milestone Audit Skill Implementation Plan\n\n"
            "See `agent-docs/h-group-audit.md` and [prompt](docs/h-group/prompt.md).\n"
            "### Phase 4: Wrapper Rendering\n"
        ),
        monkeypatch,
    )

    updated_manifest = RENDER.render_generator_input(manifest_path)
    supporting_docs_payload = json.loads(
        Path(updated_manifest["supporting_docs_json_path"]).read_text(encoding="utf-8")
    )

    assert supporting_docs_payload["repo_instruction_paths"] == [str((repo_root / "AGENTS.md").resolve())]
    assert supporting_docs_payload["supporting_docs"][:2] == [
        str(referenced_doc.resolve()),
        str(docs_ref.resolve()),
    ]
    assert updated_manifest["supporting_docs"] == supporting_docs_payload["supporting_docs"]


def test_render_generator_input_adds_scored_sibling_docs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Add the top scored same-directory sibling docs from agent-docs."""
    repo_root = _init_repo_root(tmp_path)
    (repo_root / "agent-docs" / "milestone-audit-architecture.md").write_text("# Architecture\n", encoding="utf-8")
    (repo_root / "agent-docs" / "wrapper-rendering-design.md").write_text("# Design\n", encoding="utf-8")
    manifest_path = _prepare_manifest(
        repo_root,
        "# Milestone Audit Skill Implementation Plan\n\n### Phase 4: Wrapper Rendering\n",
        monkeypatch,
    )

    updated_manifest = RENDER.render_generator_input(manifest_path)

    assert str((repo_root / "agent-docs" / "milestone-audit-architecture.md").resolve()) in updated_manifest["supporting_docs"]
    assert str((repo_root / "agent-docs" / "wrapper-rendering-design.md").resolve()) in updated_manifest["supporting_docs"]


def test_render_generator_input_falls_back_to_relevant_docs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Add scored docs/ fallback entries when the plan lacks explicit references."""
    repo_root = _init_repo_root(tmp_path)
    prompt_doc = repo_root / "docs" / "h-group" / "prompt.md"
    finesse_doc = repo_root / "docs" / "h-group" / "finesse.md"
    unrelated_doc = repo_root / "docs" / "h-group" / "overview.md"
    prompt_doc.write_text("# Prompt\n", encoding="utf-8")
    finesse_doc.write_text("# Finesse\n", encoding="utf-8")
    unrelated_doc.write_text("# Overview\n", encoding="utf-8")
    manifest_path = _prepare_manifest(
        repo_root,
        "# Milestone Audit Skill Implementation Plan\n\n### Phase 4: Prompt Finesse Wrapper Rendering\n",
        monkeypatch,
    )

    updated_manifest = RENDER.render_generator_input(manifest_path)

    assert str(prompt_doc.resolve()) in updated_manifest["supporting_docs"]
    assert str(finesse_doc.resolve()) in updated_manifest["supporting_docs"]


def test_render_generator_input_excludes_audits_and_missing_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Ignore audit outputs, missing docs, and non-markdown references."""
    repo_root = _init_repo_root(tmp_path)
    (repo_root / "agent-docs" / "audits" / "existing-audit.md").write_text("# Audit\n", encoding="utf-8")
    (repo_root / "docs" / "h-group" / "focus.txt").write_text("not markdown", encoding="utf-8")
    manifest_path = _prepare_manifest(
        repo_root,
        (
            "# Milestone Audit Skill Implementation Plan\n\n"
            "See `agent-docs/audits/existing-audit.md`, `docs/h-group/missing.md`, and `docs/h-group/focus.txt`.\n"
            "### Phase 4: Wrapper Rendering\n"
        ),
        monkeypatch,
    )

    updated_manifest = RENDER.render_generator_input(manifest_path)

    assert all("agent-docs/audits" not in path for path in updated_manifest["supporting_docs"])
    assert all(not path.endswith("missing.md") for path in updated_manifest["supporting_docs"])
    assert all(not path.endswith("focus.txt") for path in updated_manifest["supporting_docs"])


def test_render_generator_input_caps_non_instruction_docs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Keep fallback additions capped even when more relevant docs exist."""
    repo_root = _init_repo_root(tmp_path)
    for index in range(10):
        doc_path = repo_root / "docs" / "h-group" / f"prompt-{index}.md"
        doc_path.write_text("# Prompt\n", encoding="utf-8")
    manifest_path = _prepare_manifest(
        repo_root,
        "# Milestone Audit Skill Implementation Plan\n\n### Phase 4: Prompt Wrapper Rendering\n",
        monkeypatch,
    )

    updated_manifest = RENDER.render_generator_input(manifest_path)

    assert len(updated_manifest["supporting_docs"]) == 5
    assert len(updated_manifest["supporting_docs"]) <= 8


def test_render_generator_input_writes_wrapper_sections_and_assets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Render the wrapper sections and preserve both prompt assets verbatim."""
    repo_root = _init_repo_root(tmp_path)
    manifest_path = _prepare_manifest(
        repo_root,
        "# Milestone Audit Skill Implementation Plan\n\n### Phase 4: Wrapper Rendering\n",
        monkeypatch,
    )

    updated_manifest = RENDER.render_generator_input(manifest_path)
    generator_input = Path(updated_manifest["generator_input_path"]).read_text(encoding="utf-8")

    assert "# Runtime Context" in generator_input
    assert "# Supporting Docs" in generator_input
    assert "# Canonical Generic Audit Prompt Template (Verbatim)" in generator_input
    assert "# Resolved Prompt Variables" in generator_input
    assert (
        "- `{{IMPLEMENTATION_PLAN_PATH}}` => "
        f"`{updated_manifest['selected_plan']}`" in generator_input
    )
    assert (
        "- `{{MILESTONE_SELECTION}}` => "
        f"`{updated_manifest['selected_milestone']}`" in generator_input
    )
    assert "# Canonical Codex-Facing Prompt (Verbatim)" in generator_input
    assert "# Execution Instruction" in generator_input
    assert read_text(GENERIC_ASSET) in generator_input
    assert read_text(GENERATOR_ASSET) in generator_input


def test_render_generator_input_uses_none_focus_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Write `Optional focus: None` when the caller omits focus."""
    repo_root = _init_repo_root(tmp_path)
    manifest_path = _prepare_manifest(
        repo_root,
        "# Milestone Audit Skill Implementation Plan\n\n### Phase 4: Wrapper Rendering\n",
        monkeypatch,
    )

    updated_manifest = RENDER.render_generator_input(manifest_path)
    generator_input = Path(updated_manifest["generator_input_path"]).read_text(encoding="utf-8")

    assert "- Optional focus: None" in generator_input


def test_render_generator_input_includes_explicit_focus(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Include the caller-provided focus string in the runtime context."""
    repo_root = _init_repo_root(tmp_path)
    manifest_path = _prepare_manifest(
        repo_root,
        "# Milestone Audit Skill Implementation Plan\n\n### Phase 4: Wrapper Rendering\n",
        monkeypatch,
    )

    updated_manifest = RENDER.render_generator_input(
        manifest_path=manifest_path,
        focus="Verify prompt-generation wrapper fidelity.",
    )
    generator_input = Path(updated_manifest["generator_input_path"]).read_text(encoding="utf-8")
    supporting_docs_payload = json.loads(
        Path(updated_manifest["supporting_docs_json_path"]).read_text(encoding="utf-8")
    )

    assert "- Optional focus: Verify prompt-generation wrapper fidelity." in generator_input
    assert (
        supporting_docs_payload["selection"]["optional_focus"]
        == "Verify prompt-generation wrapper fidelity."
    )


def test_render_generator_input_keeps_manifest_path_placeholders_stable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Update only the supporting-doc list while keeping path placeholders stable."""
    repo_root = _init_repo_root(tmp_path)
    manifest_path = _prepare_manifest(
        repo_root,
        "# Milestone Audit Skill Implementation Plan\n\n### Phase 4: Wrapper Rendering\n",
        monkeypatch,
    )
    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    updated_manifest = RENDER.render_generator_input(manifest_path)

    assert updated_manifest["generator_input_path"] == original_manifest["generator_input_path"]
    assert (
        updated_manifest["supporting_docs_json_path"]
        == original_manifest["supporting_docs_json_path"]
    )
    assert updated_manifest["supporting_docs"] == json.loads(
        Path(updated_manifest["supporting_docs_json_path"]).read_text(encoding="utf-8")
    )["supporting_docs"]


def read_text(path: Path) -> str:
    """Read UTF-8 text for asset comparison in tests."""
    return path.read_text(encoding="utf-8")
