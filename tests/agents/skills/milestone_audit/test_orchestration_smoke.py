"""Validate Phase 6 orchestration smoke flows in temp repos."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]
DISCOVER_PATH = REPO_ROOT / ".agents" / "skills" / "milestone-audit" / "scripts" / "discover_targets.py"
RESOLVE_PATH = REPO_ROOT / ".agents" / "skills" / "milestone-audit" / "scripts" / "resolve_selection.py"
PREPARE_PATH = REPO_ROOT / ".agents" / "skills" / "milestone-audit" / "scripts" / "prepare_run.py"
RENDER_PATH = REPO_ROOT / ".agents" / "skills" / "milestone-audit" / "scripts" / "render_generator_input.py"
PROMPT_PATH = REPO_ROOT / ".agents" / "skills" / "milestone-audit" / "scripts" / "run_prompt_generation.py"
FINAL_PATH = REPO_ROOT / ".agents" / "skills" / "milestone-audit" / "scripts" / "run_final_audit.py"


def _load_module(module_name: str, module_path: Path):
    """Load a milestone-audit script by file path."""
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


DISCOVER = _load_module("milestone_audit_discover_targets_phase6", DISCOVER_PATH)
RESOLVE = _load_module("milestone_audit_resolve_selection_phase6", RESOLVE_PATH)
PREPARE = _load_module("milestone_audit_prepare_run_phase6", PREPARE_PATH)
RENDER = _load_module("milestone_audit_render_generator_input_phase6", RENDER_PATH)
RUN_PROMPT = _load_module("milestone_audit_run_prompt_generation_phase6", PROMPT_PATH)
RUN_FINAL = _load_module("milestone_audit_run_final_audit_phase6", FINAL_PATH)


def _init_repo_root(tmp_path: Path) -> Path:
    """Create the minimum repo markers required by the skill helpers."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    (repo_root / "pyproject.toml").write_text("[project]\nname='repo'\n", encoding="utf-8")
    (repo_root / "agent-docs" / "audits").mkdir(parents=True)
    (repo_root / "docs" / "architecture").mkdir(parents=True)
    return repo_root


def _write_markdown(path: Path, content: str) -> Path:
    """Write a markdown fixture file under a temp repo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _run_phase6_flow(
    repo_root: Path,
    *,
    now: datetime,
    plan_selection: str | None = None,
    milestone_selection: str | None = None,
) -> dict[str, object]:
    """Run the deterministic orchestration steps through the launcher scripts."""
    discovery = DISCOVER.discover_targets(repo_root)
    clarification = RESOLVE.build_clarification_payload(discovery)
    if clarification["needs_clarification"]:
        selection_or_question = RESOLVE.resolve_selection(
            discovery,
            plan_selection=plan_selection,
            milestone_selection=milestone_selection,
        )
        if selection_or_question.get("needs_clarification"):
            selection = RESOLVE.resolve_selection(
                DISCOVER.discover_targets(
                    repo_root,
                    selected_plan=plan_selection,
                ),
                plan_selection=plan_selection,
                milestone_selection=milestone_selection,
            )
        else:
            selection = selection_or_question
    else:
        selection = clarification["resolved_selection"]

    manifest = PREPARE.prepare_run(selection=selection, repo_root=repo_root, now=now)
    manifest_path = Path(manifest["manifest_path"])
    RENDER.render_generator_input(manifest_path)
    RUN_PROMPT.run_prompt_generation(manifest_path)
    updated_manifest = RUN_FINAL.run_final_audit(manifest_path)
    return updated_manifest


def test_orchestration_smoke_happy_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Run the full temp-repo flow when discovery is already confident."""
    repo_root = _init_repo_root(tmp_path)
    _write_markdown(
        repo_root / "agent-docs" / "milestone-audit-skill-implementation-plan.md",
        (
            "# Milestone Audit Skill Implementation Plan\n\n"
            "[Architecture](docs/architecture/runtime.md)\n\n"
            "### Phase 6: End-to-End Orchestration\n"
        ),
    )
    _write_markdown(repo_root / "docs" / "architecture" / "runtime.md", "# Runtime\n")
    monkeypatch.setattr(
        DISCOVER,
        "_collect_git_signals",
        lambda _repo_root: DISCOVER.GitSignals("", (), ()),
    )

    prompt_calls: list[list[str]] = []
    final_calls: list[list[str]] = []

    def fake_prompt_execute(
        command: list[str],
        stdin_text: str,
        stdout_log: Path,
        stderr_log: Path,
    ) -> subprocess.CompletedProcess[str]:
        prompt_calls.append(command)
        output_index = command.index("-o") + 1
        Path(command[output_index]).write_text("# Generated audit prompt\n", encoding="utf-8")
        stdout_log.write_text("prompt ok", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="prompt ok", stderr="")

    def fake_final_execute(
        command: list[str],
        stdin_text: str,
        stdout_log: Path,
        stderr_log: Path,
    ) -> subprocess.CompletedProcess[str]:
        final_calls.append(command)
        run_dir = Path(command[command.index("-o") + 1]).parent
        manifest_data = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        durable = Path(manifest_data["durable_output_path"])
        durable.parent.mkdir(parents=True, exist_ok=True)
        durable.write_text("# Final audit\n\nDone.\n", encoding="utf-8")
        stdout_log.write_text("final ok", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="final ok", stderr="")

    monkeypatch.setattr(RUN_PROMPT, "execute_codex_command", fake_prompt_execute)
    monkeypatch.setattr(RUN_FINAL, "execute_codex_command", fake_final_execute)

    updated_manifest = _run_phase6_flow(
        repo_root,
        now=datetime(2026, 4, 23, 19, 0, 1, 234567, tzinfo=timezone.utc),
    )

    assert updated_manifest["overall_status"] == "succeeded"
    assert prompt_calls and final_calls
    assert Path(updated_manifest["durable_output_path"]).read_text(encoding="utf-8") == "# Final audit\n\nDone.\n"
    assert Path(updated_manifest["generator_input_path"]).is_file()
    assert Path(updated_manifest["generated_prompt_path"]).is_file()


def test_orchestration_smoke_handles_clarification_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Resolve a non-default plan choice before continuing the full flow."""
    repo_root = _init_repo_root(tmp_path)
    default_plan = _write_markdown(
        repo_root / "agent-docs" / "alpha-implementation-plan.md",
        "# Alpha Implementation Plan\n\n### Phase 6: End-to-End Orchestration\n",
    )
    chosen_plan = _write_markdown(
        repo_root / "agent-docs" / "beta-implementation-plan.md",
        "# Beta Implementation Plan\n\n### Phase 9: Final Validation\n",
    )
    monkeypatch.setattr(
        DISCOVER,
        "_collect_git_signals",
        lambda _repo_root: DISCOVER.GitSignals("", (), ()),
    )
    original_compute_confidence = DISCOVER._compute_confidence
    monkeypatch.setattr(
        DISCOVER,
        "_compute_confidence",
        lambda candidates: 0.6 if len(candidates) > 1 else original_compute_confidence(candidates),
    )

    def fake_prompt_execute(
        command: list[str],
        stdin_text: str,
        stdout_log: Path,
        stderr_log: Path,
    ) -> subprocess.CompletedProcess[str]:
        output_index = command.index("-o") + 1
        Path(command[output_index]).write_text("# Generated audit prompt\n", encoding="utf-8")
        stdout_log.write_text("", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    def fake_final_execute(
        command: list[str],
        stdin_text: str,
        stdout_log: Path,
        stderr_log: Path,
    ) -> subprocess.CompletedProcess[str]:
        run_dir = Path(command[command.index("-o") + 1]).parent
        manifest_data = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        durable = Path(manifest_data["durable_output_path"])
        durable.parent.mkdir(parents=True, exist_ok=True)
        durable.write_text("# Final audit\n", encoding="utf-8")
        stdout_log.write_text("", encoding="utf-8")
        stderr_log.write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(RUN_PROMPT, "execute_codex_command", fake_prompt_execute)
    monkeypatch.setattr(RUN_FINAL, "execute_codex_command", fake_final_execute)

    discovery = DISCOVER.discover_targets(repo_root)
    assert discovery["plan_requires_confirmation"] is True

    clarification = RESOLVE.build_clarification_payload(discovery)
    assert clarification["needs_clarification"] is True
    assert clarification["questions"][0]["id"] == "plan_selection"

    selection = RESOLVE.resolve_selection(
        discovery,
        plan_selection=str(chosen_plan.resolve()),
    )
    assert selection["selected_plan"] == str(chosen_plan.resolve())
    assert selection["selected_milestone"] == "Phase 9: Final Validation"
    manifest = PREPARE.prepare_run(
        selection=selection,
        repo_root=repo_root,
        now=datetime(2026, 4, 23, 19, 1, 1, 234567, tzinfo=timezone.utc),
    )
    manifest_path = Path(manifest["manifest_path"])
    RENDER.render_generator_input(manifest_path)
    RUN_PROMPT.run_prompt_generation(manifest_path)
    updated_manifest = RUN_FINAL.run_final_audit(manifest_path)

    assert updated_manifest["selected_plan"] == str(chosen_plan.resolve())
    assert updated_manifest["selected_milestone"] == "Phase 9: Final Validation"
    assert updated_manifest["selected_plan"] != str(default_plan.resolve())


def test_orchestration_smoke_short_circuits_after_prompt_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Stop the flow cleanly when prompt generation fails."""
    repo_root = _init_repo_root(tmp_path)
    _write_markdown(
        repo_root / "agent-docs" / "single-implementation-plan.md",
        "# Single Implementation Plan\n\n### Phase 6: End-to-End Orchestration\n",
    )
    monkeypatch.setattr(
        DISCOVER,
        "_collect_git_signals",
        lambda _repo_root: DISCOVER.GitSignals("", (), ()),
    )
    final_calls = 0

    def fake_prompt_execute(
        command: list[str],
        stdin_text: str,
        stdout_log: Path,
        stderr_log: Path,
    ) -> subprocess.CompletedProcess[str]:
        stdout_log.write_text("bad", encoding="utf-8")
        stderr_log.write_text("worse", encoding="utf-8")
        return subprocess.CompletedProcess(command, 3, stdout="bad", stderr="worse")

    def fake_final_execute(
        command: list[str],
        stdin_text: str,
        stdout_log: Path,
        stderr_log: Path,
    ) -> subprocess.CompletedProcess[str]:
        nonlocal final_calls
        final_calls += 1
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(RUN_PROMPT, "execute_codex_command", fake_prompt_execute)
    monkeypatch.setattr(RUN_FINAL, "execute_codex_command", fake_final_execute)

    discovery = DISCOVER.discover_targets(repo_root)
    selection = RESOLVE.build_clarification_payload(discovery)["resolved_selection"]
    manifest = PREPARE.prepare_run(
        selection=selection,
        repo_root=repo_root,
        now=datetime(2026, 4, 23, 19, 2, 1, 234567, tzinfo=timezone.utc),
    )
    manifest_path = Path(manifest["manifest_path"])
    RENDER.render_generator_input(manifest_path)

    with pytest.raises(RuntimeError, match="Stage 'prompt_generation' failed"):
        RUN_PROMPT.run_prompt_generation(manifest_path)

    updated_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert updated_manifest["overall_status"] == "failed"
    assert updated_manifest["prompt_generation_status"] == "failed"
    assert final_calls == 0
    assert not Path(updated_manifest["durable_output_path"]).exists()


def test_orchestration_smoke_competing_plans_force_clarification(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Force clarification when competing implementation plans tie in a noisy repo."""
    repo_root = _init_repo_root(tmp_path)
    target_plan = _write_markdown(
        repo_root / "agent-docs" / "milestone-audit-skill-implementation-plan.md",
        "# Milestone Audit Skill Implementation Plan\n\n### Phase 7: Hardening\n",
    )
    _write_markdown(
        repo_root / "agent-docs" / "h-group-convention-injector-implementation-plan.md",
        "# H Group Convention Injector Implementation Plan\n\n### Phase 7: Hardening\n",
    )
    (repo_root / "env" / "foo").mkdir(parents=True)
    (repo_root / "env" / "foo" / "bar.py").write_text("print('noise')\n", encoding="utf-8")
    monkeypatch.setattr(
        DISCOVER,
        "_collect_git_signals",
        lambda _repo_root: DISCOVER.GitSignals(
            "phase-7-hardening",
            (
                "env/foo/bar.py",
                "tests/agents/skills/milestone_audit/test_orchestration_smoke.py",
            ),
            (),
        ),
    )

    discovery = DISCOVER.discover_targets(repo_root)
    clarification = RESOLVE.build_clarification_payload(discovery)

    assert discovery["selected_plan"] is None
    assert discovery["plan_requires_confirmation"] is True
    assert discovery["plan_confirmation_reason"] is not None
    assert clarification["needs_clarification"] is True
    assert clarification["questions"][0]["kind"] == "plan"
    assert clarification["questions"][0]["reason"] == discovery["plan_confirmation_reason"]
    assert clarification["questions"][0]["recommended_value"] == str(target_plan.resolve())
