"""Validate the Phase 2 shared utility layer for the milestone-audit skill."""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]
COMMON_PATH = (
    REPO_ROOT / ".agents" / "skills" / "milestone-audit" / "scripts" / "common.py"
)


def _load_common_module():
    """Load the milestone-audit common module by file path."""
    spec = importlib.util.spec_from_file_location("milestone_audit_common", COMMON_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COMMON = _load_common_module()


def test_detect_repo_root_defaults_to_real_repo() -> None:
    """Find the actual repository root when no start path is provided."""
    assert COMMON.detect_repo_root() == REPO_ROOT.resolve()


def test_detect_repo_root_from_nested_path(tmp_path: Path) -> None:
    """Find the repo root from a nested child path."""
    repo_root = tmp_path / "repo"
    nested = repo_root / "a" / "b" / "c"
    nested.mkdir(parents=True)
    (repo_root / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    (repo_root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")

    assert COMMON.detect_repo_root(nested) == repo_root.resolve()


def test_detect_repo_root_raises_without_required_markers(tmp_path: Path) -> None:
    """Raise when the upward search cannot find the repo markers."""
    start = tmp_path / "missing" / "tree"
    start.mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        COMMON.detect_repo_root(start)


def test_detect_runtime_mode_defaults_to_local(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default to local mode when no hosted signals or overrides exist."""
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_MODE", raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("CODESPACES", raising=False)

    assert COMMON.detect_runtime_mode() == "local"


def test_detect_runtime_mode_uses_hosted_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Switch to hosted mode when CI-style signals are present."""
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_MODE", raising=False)
    monkeypatch.setenv("CI", "1")

    assert COMMON.detect_runtime_mode() == "hosted"


def test_detect_runtime_mode_honors_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prefer the explicit runtime mode override."""
    monkeypatch.setenv("MILESTONE_AUDIT_RUNTIME_MODE", "hosted")
    monkeypatch.delenv("CI", raising=False)

    assert COMMON.detect_runtime_mode() == "hosted"


def test_detect_runtime_mode_rejects_invalid_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject unsupported runtime mode override values."""
    monkeypatch.setenv("MILESTONE_AUDIT_RUNTIME_MODE", "desktop")

    with pytest.raises(ValueError):
        COMMON.detect_runtime_mode()


def test_resolve_runtime_root_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the repo-local .codex-runs directory in local mode."""
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_ROOT", raising=False)

    runtime_root = COMMON.resolve_runtime_root(REPO_ROOT, "local")

    assert runtime_root == (REPO_ROOT / ".codex-runs").resolve()


def test_resolve_runtime_root_hosted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Use the temp-backed hosted runtime layout when requested."""
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_ROOT", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    runtime_root = COMMON.resolve_runtime_root(REPO_ROOT, "hosted")

    assert runtime_root == (
        tmp_path / "milestone-audit" / REPO_ROOT.name / "runs"
    ).resolve()


def test_resolve_runtime_root_honors_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Use the explicit runtime root override in any mode."""
    override_root = tmp_path / "custom-runs"
    monkeypatch.setenv("MILESTONE_AUDIT_RUNTIME_ROOT", str(override_root))

    assert COMMON.resolve_runtime_root(REPO_ROOT, "local") == override_root.resolve()


def test_resolve_durable_root_uses_agent_docs_audits() -> None:
    """Return the repo-local durable audit output directory."""
    assert COMMON.resolve_durable_root(REPO_ROOT) == (
        REPO_ROOT / "agent-docs" / "audits"
    ).resolve()


def test_slugify_plan_name_normalizes_simple_name() -> None:
    """Normalize a standard implementation-plan stem into a slug."""
    assert (
        COMMON.slugify_plan_name("milestone-audit-skill-implementation-plan")
        == "milestone-audit"
    )


def test_slugify_plan_name_shortens_long_slugs() -> None:
    """Drop generic words and keep the first two meaningful words when needed."""
    assert (
        COMMON.slugify_plan_name("the-complete-implementation-plan-for-agent-runtime")
        == "the-complete"
    )


def test_slugify_plan_name_uses_safe_fallback_for_generic_only_names() -> None:
    """Fall back safely when only generic words remain after shortening."""
    assert COMMON.slugify_plan_name("implementation-plan-skill-audit-docs") == "implementation-plan"


def test_slugify_milestone_name_preserves_numbers() -> None:
    """Keep milestone numbers already present in the label."""
    assert COMMON.slugify_milestone_name("Phase 0: Repo Preparation") == "phase-0-repo-preparation"


def test_slugify_milestone_name_normalizes_descriptive_label() -> None:
    """Normalize punctuation and repeated whitespace in milestone labels."""
    assert (
        COMMON.slugify_milestone_name("  Wrapper Rendering   & Validation!  ")
        == "wrapper-rendering-validation"
    )


def test_make_run_id_formats_fixed_utc_timestamp() -> None:
    """Format a stable UTC run identifier from a fixed datetime."""
    moment = datetime(2026, 4, 23, 15, 4, 5, 678901, tzinfo=timezone.utc)

    assert COMMON.make_run_id(moment) == "20260423T150405678901Z"


def test_canonical_audit_output_path_uses_durable_convention() -> None:
    """Format the durable audit markdown path from the canonical slugs."""
    output_path = COMMON.canonical_audit_output_path(
        "milestone-audit-skill-implementation-plan",
        "phase-0-repo-preparation",
        repo_root=REPO_ROOT,
    )

    assert output_path == (
        REPO_ROOT
        / "agent-docs"
        / "audits"
        / "milestone-audit-phase-0-repo-preparation-audit.md"
    ).resolve()


def test_canonical_audit_output_path_does_not_double_prefix_number() -> None:
    """Avoid injecting another number when the milestone slug already has one."""
    output_path = COMMON.canonical_audit_output_path(
        "plan",
        "phase-2-shared-utilities",
        milestone_number=2,
        repo_root=REPO_ROOT,
    )

    assert output_path.name == "plan-phase-2-shared-utilities-audit.md"


def test_canonical_audit_output_path_prefixes_number_when_missing() -> None:
    """Prefix the milestone number when the slug has no digits."""
    output_path = COMMON.canonical_audit_output_path(
        "plan",
        "shared-utilities",
        milestone_number=2,
        repo_root=REPO_ROOT,
    )

    assert output_path.name == "plan-milestone-2-shared-utilities-audit.md"


def test_write_text_and_read_text_round_trip(tmp_path: Path) -> None:
    """Round-trip UTF-8 text through a nested path that does not exist yet."""
    target = tmp_path / "nested" / "notes.md"
    content = "Milestone audit\nLine two\n"

    written_path = COMMON.write_text(target, content)

    assert written_path == target.resolve()
    assert COMMON.read_text(target) == content


def test_write_json_creates_parent_and_preserves_order(tmp_path: Path) -> None:
    """Write indented JSON with a trailing newline and stable key order."""
    target = tmp_path / "nested" / "manifest.json"
    payload = OrderedDict([("run_id", "123"), ("status", "ready")])

    written_path = COMMON.write_json(target, payload)

    assert written_path == target.resolve()
    raw = target.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert raw == '{\n  "run_id": "123",\n  "status": "ready"\n}\n'
    assert json.loads(raw) == {"run_id": "123", "status": "ready"}
