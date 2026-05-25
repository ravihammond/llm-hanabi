"""Validate the Phase 5 final-audit launcher."""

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
    / "run_final_audit.py"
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


PREPARE = _load_module("milestone_audit_prepare_run_phase5_final", PREPARE_PATH)
RUN_FINAL = _load_module("milestone_audit_run_final_audit", RUN_PATH)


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


def _prepare_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prompt_generation_status: str | None = "succeeded",
) -> Path:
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
    Path(manifest["generated_prompt_path"]).write_text(
        "# Final audit prompt\n",
        encoding="utf-8",
    )
    PREPARE.update_manifest(
        manifest_path,
        {"prompt_generation_status": prompt_generation_status},
    )
    return manifest_path


def test_build_final_audit_command_matches_supported_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Build the exact supported `codex exec` argv for the final audit."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    command = RUN_FINAL.build_final_audit_command(manifest)

    assert command[:7] == [
        "codex",
        "--ask-for-approval",
        "never",
        "exec",
        "--ephemeral",
        "--sandbox",
        "workspace-write",
    ]
    assert "--full-auto" not in command
    assert command[-1] == "-"
    assert command[command.index("-m") + 1] == "gpt-5.4"
    assert command[command.index("-c") + 1] == 'model_reasoning_effort="xhigh"'
    assert command[command.index("-C") + 1] == str(Path(manifest["repo_root"]).resolve())
    assert command[command.index("-o") + 1] == str(Path(manifest["final_audit_runtime_path"]).resolve())


def test_build_final_audit_command_applies_test_only_overrides(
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

    command = RUN_FINAL.build_final_audit_command(manifest)

    assert "--skip-git-repo-check" in command
    assert command[command.index("-p") + 1] == "fast"
    assert command[command.index("-m") + 1] == "gpt-5.4"
    assert command[command.index("-c") + 1] == 'model_reasoning_effort="low"'


def test_run_final_audit_refuses_without_prompt_generation_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Require prompt generation to succeed before launching the final worker."""
    manifest_path = _prepare_manifest(
        tmp_path,
        monkeypatch,
        prompt_generation_status="failed",
    )

    with pytest.raises(ValueError, match="prompt_generation_status='succeeded'"):
        RUN_FINAL.run_final_audit(manifest_path)


def test_run_final_audit_success_when_worker_writes_durable_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Mark success when the audit worker writes directly to the durable path."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    timestamps = iter(
        (
            "2026-04-23T18:05:00+00:00",
            "2026-04-23T18:05:05+00:00",
        )
    )

    def fake_run(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        durable = Path(manifest["durable_output_path"])
        durable.parent.mkdir(parents=True, exist_ok=True)
        durable.write_text("# Audit\n\nComplete.\n", encoding="utf-8")
        return subprocess.CompletedProcess(args[0], 0, stdout="audit stdout", stderr="audit stderr")

    monkeypatch.setattr(RUN_FINAL.subprocess, "run", fake_run)
    monkeypatch.setattr(RUN_FINAL, "now_utc_isoformat", lambda: next(timestamps))

    updated = RUN_FINAL.run_final_audit(manifest_path)

    assert updated["final_audit_status"] == "succeeded"
    assert updated["final_audit_started_at"] == "2026-04-23T18:05:00+00:00"
    assert updated["final_audit_finished_at"] == "2026-04-23T18:05:05+00:00"
    assert updated["overall_status"] == "succeeded"
    assert updated["failure_reason"] is None
    assert updated["durable_output_written"] is True
    assert Path(manifest["final_audit_stdout_log"]).read_text(encoding="utf-8") == "audit stdout"
    assert Path(manifest["final_audit_stderr_log"]).read_text(encoding="utf-8") == "audit stderr"
    assert Path(manifest["durable_output_path"]).read_text(encoding="utf-8") == "# Audit\n\nComplete.\n"


def test_run_final_audit_failure_on_nonzero_return_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Mark the manifest failed and avoid creating durable output."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    timestamps = iter(
        (
            "2026-04-23T18:06:00+00:00",
            "2026-04-23T18:06:05+00:00",
        )
    )

    def fake_run(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args[0], 9, stdout="bad stdout", stderr="bad stderr")

    monkeypatch.setattr(RUN_FINAL.subprocess, "run", fake_run)
    monkeypatch.setattr(RUN_FINAL, "now_utc_isoformat", lambda: next(timestamps))

    with pytest.raises(RuntimeError, match="Stage 'final_audit' failed"):
        RUN_FINAL.run_final_audit(manifest_path)

    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated["final_audit_status"] == "failed"
    assert updated["final_audit_started_at"] == "2026-04-23T18:06:00+00:00"
    assert updated["final_audit_finished_at"] == "2026-04-23T18:06:05+00:00"
    assert updated["overall_status"] == "failed"
    assert updated["failure_stage"] == "final_audit"
    assert updated["failure_logs"] == {
        "stdout": manifest["final_audit_stdout_log"],
        "stderr": manifest["final_audit_stderr_log"],
    }
    assert "returned 9" in updated["failure_reason"]
    assert not Path(manifest["durable_output_path"]).exists()


def test_run_final_audit_failure_when_durable_output_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fail when the audit worker exits cleanly but did not write the durable file."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    timestamps = iter(
        (
            "2026-04-23T18:07:00+00:00",
            "2026-04-23T18:07:05+00:00",
        )
    )

    def fake_run(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args[0], 0, stdout="", stderr="")

    monkeypatch.setattr(RUN_FINAL.subprocess, "run", fake_run)
    monkeypatch.setattr(RUN_FINAL, "now_utc_isoformat", lambda: next(timestamps))

    with pytest.raises(RuntimeError, match="Expected output path"):
        RUN_FINAL.run_final_audit(manifest_path)

    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated["final_audit_status"] == "failed"
    assert updated["final_audit_started_at"] == "2026-04-23T18:07:00+00:00"
    assert updated["final_audit_finished_at"] == "2026-04-23T18:07:05+00:00"
    assert updated["overall_status"] == "failed"
    assert not Path(manifest["durable_output_path"]).exists()


def test_run_final_audit_failure_when_durable_output_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fail when the audit worker writes only whitespace to the durable path."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    timestamps = iter(
        (
            "2026-04-23T18:08:00+00:00",
            "2026-04-23T18:08:05+00:00",
        )
    )

    def fake_run(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        durable = Path(manifest["durable_output_path"])
        durable.parent.mkdir(parents=True, exist_ok=True)
        durable.write_text(" \n\t", encoding="utf-8")
        return subprocess.CompletedProcess(args[0], 0, stdout="", stderr="")

    monkeypatch.setattr(RUN_FINAL.subprocess, "run", fake_run)
    monkeypatch.setattr(RUN_FINAL, "now_utc_isoformat", lambda: next(timestamps))

    with pytest.raises(RuntimeError, match="Expected output path"):
        RUN_FINAL.run_final_audit(manifest_path)

    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated["final_audit_status"] == "failed"
    assert updated["final_audit_started_at"] == "2026-04-23T18:08:00+00:00"
    assert updated["final_audit_finished_at"] == "2026-04-23T18:08:05+00:00"
    assert updated["overall_status"] == "failed"


def test_run_final_audit_manifest_command_is_stored_as_argv_list(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Store the command in the manifest as an argv list, not a shell string."""
    manifest_path = _prepare_manifest(tmp_path, monkeypatch)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def fake_run(*args, **kwargs) -> subprocess.CompletedProcess[str]:
        durable = Path(manifest["durable_output_path"])
        durable.parent.mkdir(parents=True, exist_ok=True)
        durable.write_text("# Audit\n", encoding="utf-8")
        return subprocess.CompletedProcess(args[0], 0, stdout="", stderr="")

    monkeypatch.setattr(RUN_FINAL.subprocess, "run", fake_run)

    RUN_FINAL.run_final_audit(manifest_path)

    updated = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert isinstance(updated["final_audit_command"], list)
    assert updated["final_audit_command"][0] == "codex"
