"""Validate the Phase 5 prompt-generation launcher."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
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
RUN_PATH = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "milestone-audit"
    / "scripts"
    / "run_prompt_generation.py"
)


def _load_module(module_name: str, module_path: Path):
    """Load a milestone-audit script by file path."""
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PREPARE = _load_module("milestone_audit_prepare_run_phase5_prompt", PREPARE_PATH)
RUN_PROMPT = _load_module("milestone_audit_run_prompt_generation", RUN_PATH)


def _init_repo_root(tmp_path: Path) -> Path:
    """Create the minimum temp repo structure needed by the launcher."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    (repo_root / "pyproject.toml").write_text("[project]\nname='repo'\n", encoding="utf-8")
    (repo_root / "agent-docs" / "audits").mkdir(parents=True)
    return repo_root


def _selection(repo_root: Path) -> dict[str, object]:
    """Build the normalized selection payload used by prepare_run."""
    plan_path = repo_root / "agent-docs" / "milestone-audit-skill-implementation-plan.md"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text("# Plan\n\n### Phase 5: Launchers\n", encoding="utf-8")
    return {
        "selected_plan": str(plan_path),
        "selected_milestone": "Phase 5: Launchers",
        "plan_confidence": 0.91,
        "milestone_confidence": 0.88,
        "plan_requires_confirmation": False,
        "milestone_requires_confirmation": False,
        "plan_candidates": [{"path": str(plan_path), "score": 9, "signals": []}],
        "milestone_candidates": [{"title": "Phase 5: Launchers", "score": 8, "signals": []}],
        "signals": {"branch_name": "phase5"},
    }


def _prepare_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a temp run manifest through the Phase 3 prepare-run flow."""
    repo_root = _init_repo_root(tmp_path)
    moment = datetime(2026, 4, 23, 18, 0, 1, 234567, tzinfo=timezone.utc)
    monkeypatch.delenv("MILESTONE_AUDIT_RUNTIME_ROOT", raising=False)
    manifest = PREPARE.prepare_run(
        selection=_selection(repo_root),
        repo_root=repo_root,
        now=moment,
    )
    manifest_path = Path(manifest["manifest_path"])
    Path(manifest["generator_input_path"]).write_text(
        "# Runtime Context\n\nPrompt body.\n",
        encoding="utf-8",
    )
    return manifest_path


def test_build_prompt_generation_command_matches_supported_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Build the exact supported `codex exec` argv for prompt generation."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    command = RUN_PROMPT.build_prompt_generation_command(manifest)

    assert command[:7] == [
        "codex",
        "--ask-for-approval",
        "never",
        "exec",
        "--ephemeral",
        "--sandbox",
        "read-only",
    ]
    assert "--full-auto" not in command
    assert command[-1] == "-"
    assert command[command.index("-m") + 1] == "gpt-5.4"
    assert command[command.index("-c") + 1] == 'model_reasoning_effort="medium"'
    assert command[command.index("-C") + 1] == str(Path(manifest["repo_root"]).resolve())
    assert command[command.index("-o") + 1] == str(Path(manifest["generated_prompt_path"]).resolve())


def test_build_prompt_generation_command_applies_test_only_overrides(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Honor env-driven live-test overrides without changing real defaults."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    monkeypatch.setenv("MILESTONE_AUDIT_CODEX_MODEL", "gpt-5.4")
    monkeypatch.setenv("MILESTONE_AUDIT_CODEX_REASONING_EFFORT", "low")
    monkeypatch.setenv("MILESTONE_AUDIT_CODEX_FAST", "1")
    monkeypatch.setenv("MILESTONE_AUDIT_CODEX_SKIP_GIT_REPO_CHECK", "1")

    command = RUN_PROMPT.build_prompt_generation_command(manifest)

    assert "--skip-git-repo-check" in command
    assert command[command.index("-p") + 1] == "fast"
    assert command[command.index("-m") + 1] == "gpt-5.4"
    assert command[command.index("-c") + 1] == 'model_reasoning_effort="low"'


def test_run_prompt_generation_reads_stdin_from_generator_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Pipe the wrapper markdown into `codex exec` through stdin."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    generator_text = "generator wrapper text\n"
    Path(manifest["generator_input_path"]).write_text(generator_text, encoding="utf-8")
    seen: dict[str, object] = {}

    def fake_run(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        seen["command"] = args[0]
        seen["input"] = kwargs["input"]
        Path(manifest["generated_prompt_path"]).write_text("# Audit prompt\n", encoding="utf-8")
        return subprocess.CompletedProcess(args[0], 0, stdout="stdout", stderr="stderr")

    monkeypatch.setattr(RUN_PROMPT.subprocess, "run", fake_run)

    RUN_PROMPT.run_prompt_generation(manifest_path)

    assert seen["command"][-1] == "-"
    assert seen["input"] == generator_text


def test_run_prompt_generation_success_writes_logs_and_updates_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Persist logs and mark the manifest successful when output exists."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    timestamps = iter(
        (
            "2026-04-23T18:01:00+00:00",
            "2026-04-23T18:01:05+00:00",
        )
    )

    def fake_run(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        Path(manifest["generated_prompt_path"]).write_text("# Generated audit prompt\n", encoding="utf-8")
        return subprocess.CompletedProcess(args[0], 0, stdout="prompt stdout", stderr="prompt stderr")

    monkeypatch.setattr(RUN_PROMPT.subprocess, "run", fake_run)
    monkeypatch.setattr(RUN_PROMPT, "now_utc_isoformat", lambda: next(timestamps))

    updated = RUN_PROMPT.run_prompt_generation(manifest_path)

    assert updated["prompt_generation_status"] == "succeeded"
    assert updated["prompt_generation_started_at"] == "2026-04-23T18:01:00+00:00"
    assert updated["prompt_generation_finished_at"] == "2026-04-23T18:01:05+00:00"
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["prompt_generation_status"] == "succeeded"
    assert Path(manifest["prompt_generation_stdout_log"]).read_text(encoding="utf-8") == "prompt stdout"
    assert Path(manifest["prompt_generation_stderr_log"]).read_text(encoding="utf-8") == "prompt stderr"


def test_run_prompt_generation_failure_on_nonzero_return_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Mark the manifest failed and preserve logs for subprocess failures."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    timestamps = iter(
        (
            "2026-04-23T18:02:00+00:00",
            "2026-04-23T18:02:05+00:00",
        )
    )

    def fake_run(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args[0], 7, stdout="bad stdout", stderr="bad stderr")

    monkeypatch.setattr(RUN_PROMPT.subprocess, "run", fake_run)
    monkeypatch.setattr(RUN_PROMPT, "now_utc_isoformat", lambda: next(timestamps))

    with pytest.raises(RuntimeError, match="Stage 'prompt_generation' failed"):
        RUN_PROMPT.run_prompt_generation(manifest_path)

    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated["prompt_generation_status"] == "failed"
    assert updated["prompt_generation_started_at"] == "2026-04-23T18:02:00+00:00"
    assert updated["prompt_generation_finished_at"] == "2026-04-23T18:02:05+00:00"
    assert updated["overall_status"] == "failed"
    assert updated["failure_stage"] == "prompt_generation"
    assert updated["failure_logs"] == {
        "stdout": manifest["prompt_generation_stdout_log"],
        "stderr": manifest["prompt_generation_stderr_log"],
    }
    assert "returned 7" in updated["failure_reason"]
    assert str(manifest_path.resolve()) in updated["failure_reason"]
    assert Path(manifest["prompt_generation_stdout_log"]).read_text(encoding="utf-8") == "bad stdout"
    assert Path(manifest["prompt_generation_stderr_log"]).read_text(encoding="utf-8") == "bad stderr"


def test_run_prompt_generation_failure_when_output_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fail when `codex exec` exits cleanly without creating output."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    timestamps = iter(
        (
            "2026-04-23T18:03:00+00:00",
            "2026-04-23T18:03:05+00:00",
        )
    )

    def fake_run(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args[0], 0, stdout="", stderr="")

    monkeypatch.setattr(RUN_PROMPT.subprocess, "run", fake_run)
    monkeypatch.setattr(RUN_PROMPT, "now_utc_isoformat", lambda: next(timestamps))

    with pytest.raises(RuntimeError, match="Expected output path"):
        RUN_PROMPT.run_prompt_generation(manifest_path)

    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated["prompt_generation_status"] == "failed"
    assert updated["prompt_generation_started_at"] == "2026-04-23T18:03:00+00:00"
    assert updated["prompt_generation_finished_at"] == "2026-04-23T18:03:05+00:00"
    assert updated["overall_status"] == "failed"


def test_run_prompt_generation_failure_when_output_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fail when the generated prompt file contains only whitespace."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    timestamps = iter(
        (
            "2026-04-23T18:04:00+00:00",
            "2026-04-23T18:04:05+00:00",
        )
    )

    def fake_run(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        Path(manifest["generated_prompt_path"]).write_text(" \n\t", encoding="utf-8")
        return subprocess.CompletedProcess(args[0], 0, stdout="", stderr="")

    monkeypatch.setattr(RUN_PROMPT.subprocess, "run", fake_run)
    monkeypatch.setattr(RUN_PROMPT, "now_utc_isoformat", lambda: next(timestamps))

    with pytest.raises(RuntimeError, match="Expected output path"):
        RUN_PROMPT.run_prompt_generation(manifest_path)

    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated["prompt_generation_status"] == "failed"
    assert updated["prompt_generation_started_at"] == "2026-04-23T18:04:00+00:00"
    assert updated["prompt_generation_finished_at"] == "2026-04-23T18:04:05+00:00"
    assert updated["overall_status"] == "failed"
