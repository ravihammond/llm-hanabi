"""Opt-in live smoke coverage for the milestone-audit Codex workers.

These tests are skipped by default. They exist to prove the workflow can run
against the real `codex exec` CLI with a self-contained live-test bootstrap:
- a test-local `CODEX_HOME`
- a test-local `fast` profile
- a live-test-only git-repo check bypass for temp fixture repos
- explicit low-reasoning live settings for both worker stages
- and a tiny test-only final-audit prompt so stage 2 stays bounded and cheap.
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import textwrap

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


DISCOVER = _load_module("milestone_audit_discover_targets_live", DISCOVER_PATH)
RESOLVE = _load_module("milestone_audit_resolve_selection_live", RESOLVE_PATH)
PREPARE = _load_module("milestone_audit_prepare_run_live", PREPARE_PATH)
RENDER = _load_module("milestone_audit_render_generator_input_live", RENDER_PATH)
RUN_PROMPT = _load_module("milestone_audit_run_prompt_generation_live", PROMPT_PATH)
RUN_FINAL = _load_module("milestone_audit_run_final_audit_live", FINAL_PATH)


def _live_enabled() -> bool:
    """Return whether live Codex smoke coverage is explicitly enabled."""
    return os.environ.get("MILESTONE_AUDIT_ENABLE_LIVE") == "1"


def _resolve_source_codex_home() -> Path:
    """Return the existing Codex home that provides auth for live smoke."""
    codex_home = os.environ.get("CODEX_HOME")
    if codex_home:
        candidate = Path(codex_home).expanduser().resolve()
        if (candidate / "auth.json").is_file():
            return candidate

    for candidate in (
        Path.home() / ".codex-shared",
        Path.home() / ".codex",
    ):
        if (candidate / "auth.json").is_file():
            return candidate.resolve()

    raise FileNotFoundError("Live smoke requires an existing Codex auth.json.")


def _bootstrap_live_codex_home(tmp_path: Path, repo_root: Path) -> Path:
    """Create a test-local Codex home with auth, trust, and a `fast` profile.

    Args:
        tmp_path: The pytest temp root for this live run.
        repo_root: The temporary fixture repository used by the smoke test.

    Returns:
        The test-local `CODEX_HOME` path.
    """
    source_home = _resolve_source_codex_home()
    live_home = (tmp_path / "codex-home").resolve()
    live_home.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_home / "auth.json", live_home / "auth.json")

    installation_id = source_home / "installation_id"
    if installation_id.is_file():
        shutil.copyfile(installation_id, live_home / "installation_id")

    for directory_name in ("skills", "plugins"):
        source_dir = source_home / directory_name
        target_dir = live_home / directory_name
        if source_dir.is_dir() and not target_dir.exists():
            target_dir.symlink_to(source_dir, target_is_directory=True)

    config_text = textwrap.dedent(
        f"""
        model = "gpt-5.4"
        model_reasoning_effort = "medium"

        [profiles.fast]
        model = "gpt-5.4"
        model_reasoning_effort = "low"

        [features]
        default_mode_request_user_input = true

        [projects."{repo_root.resolve()}"]
        trust_level = "trusted"
        """
    ).lstrip()
    (live_home / "config.toml").write_text(config_text, encoding="utf-8")
    return live_home


def _configure_live_launcher_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    codex_home: Path,
) -> None:
    """Force the canonical live-test launcher settings for both stages."""
    for env_key in (
        "MILESTONE_AUDIT_CODEX_PROFILE",
        "MILESTONE_AUDIT_PROMPT_GENERATION_PROFILE",
        "MILESTONE_AUDIT_FINAL_AUDIT_PROFILE",
        "MILESTONE_AUDIT_PROMPT_GENERATION_MODEL",
        "MILESTONE_AUDIT_FINAL_AUDIT_MODEL",
        "MILESTONE_AUDIT_PROMPT_GENERATION_REASONING_EFFORT",
        "MILESTONE_AUDIT_FINAL_AUDIT_REASONING_EFFORT",
        "MILESTONE_AUDIT_PROMPT_GENERATION_FAST",
        "MILESTONE_AUDIT_FINAL_AUDIT_FAST",
        "MILESTONE_AUDIT_PROMPT_GENERATION_SKIP_GIT_REPO_CHECK",
        "MILESTONE_AUDIT_FINAL_AUDIT_SKIP_GIT_REPO_CHECK",
    ):
        monkeypatch.delenv(env_key, raising=False)

    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setenv("MILESTONE_AUDIT_CODEX_MODEL", "gpt-5.4")
    monkeypatch.setenv("MILESTONE_AUDIT_CODEX_REASONING_EFFORT", "low")
    monkeypatch.setenv("MILESTONE_AUDIT_CODEX_FAST", "1")
    monkeypatch.setenv("MILESTONE_AUDIT_CODEX_SKIP_GIT_REPO_CHECK", "1")


def test_bootstrap_live_codex_home_enables_default_mode_request_user_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Enable native picker questions in the test-local live Codex home."""
    source_home = tmp_path / "source-home"
    source_home.mkdir()
    (source_home / "auth.json").write_text("{}", encoding="utf-8")
    repo_root = _init_repo_root(tmp_path)

    monkeypatch.setattr(
        sys.modules[__name__],
        "_resolve_source_codex_home",
        lambda: source_home,
    )

    live_home = _bootstrap_live_codex_home(tmp_path, repo_root)
    config_text = (live_home / "config.toml").read_text(encoding="utf-8")

    assert "[features]" in config_text
    assert "default_mode_request_user_input = true" in config_text


def _assert_live_command_settings(command: list[str]) -> None:
    """Require the canonical live-test model, reasoning, and `/fast` flags."""
    assert "--ask-for-approval" in command
    assert command[command.index("--ask-for-approval") + 1] == "never"
    assert "--full-auto" not in command
    assert "--skip-git-repo-check" in command
    assert command[command.index("-p") + 1] == "fast"
    assert command[command.index("-m") + 1] == "gpt-5.4"
    assert command[command.index("-c") + 1] == 'model_reasoning_effort="low"'


def _write_bounded_final_audit_prompt(prompt_path: Path) -> None:
    """Replace the final-audit input with a tiny bounded live-smoke prompt."""
    prompt_path.write_text(
        textwrap.dedent(
            """
            # Live Smoke Final Audit

            Take your time.

            Audit this tiny fixture repo in a bounded way. Do not change code.
            Confirm whether the repository appears to implement `Phase 1: Verify Prompt Generation`
            and keep the response concise.

            Output markdown with:
            1. Verdict
            2. One short checklist
            3. Exact commands run
            """
        ).lstrip(),
        encoding="utf-8",
    )


def _init_repo_root(tmp_path: Path) -> Path:
    """Create a tiny fixture repo for bounded live smoke coverage."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    (repo_root / "pyproject.toml").write_text("[project]\nname='live-repo'\n", encoding="utf-8")
    (repo_root / "agent-docs" / "audits").mkdir(parents=True)
    (repo_root / "docs" / "architecture").mkdir(parents=True)
    (repo_root / "agent-docs" / "tiny-implementation-plan.md").write_text(
        (
            "# Tiny Implementation Plan\n\n"
            "[Runtime Architecture](docs/architecture/runtime.md)\n\n"
            "### Phase 1: Verify Prompt Generation\n"
        ),
        encoding="utf-8",
    )
    (repo_root / "docs" / "architecture" / "runtime.md").write_text(
        "# Runtime\n\nKeep the smoke test bounded and read-only.\n",
        encoding="utf-8",
    )
    return repo_root


@pytest.mark.codex_live
@pytest.mark.skipif(
    not _live_enabled() or shutil.which("codex") is None,
    reason="set MILESTONE_AUDIT_ENABLE_LIVE=1 and install codex to run live smoke",
)
def test_live_full_audit_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run the real end-to-end flow with canonical live-test settings."""
    repo_root = _init_repo_root(tmp_path)
    codex_home = _bootstrap_live_codex_home(tmp_path, repo_root)
    _configure_live_launcher_env(monkeypatch, codex_home=codex_home)

    discovery = DISCOVER.discover_targets(repo_root)
    selection = RESOLVE.build_clarification_payload(discovery)["resolved_selection"]
    manifest = PREPARE.prepare_run(
        selection=selection,
        repo_root=repo_root,
        now=datetime(2026, 4, 23, 20, 5, 1, 234567, tzinfo=timezone.utc),
    )
    manifest_path = Path(manifest["manifest_path"])
    RENDER.render_generator_input(manifest_path)
    prompt_manifest = RUN_PROMPT.run_prompt_generation(manifest_path)
    prompt_stderr = Path(prompt_manifest["prompt_generation_stderr_log"]).read_text(encoding="utf-8")

    generated_prompt = Path(prompt_manifest["generated_prompt_path"]).read_text(encoding="utf-8")
    assert generated_prompt.strip()
    assert "Phase 1: Verify Prompt Generation" in generated_prompt
    assert prompt_manifest["prompt_generation_command"] is not None
    _assert_live_command_settings(prompt_manifest["prompt_generation_command"])
    assert "approval: never" in prompt_stderr
    assert "sandbox: read-only" in prompt_stderr
    assert prompt_manifest["prompt_generation_started_at"] is not None
    assert prompt_manifest["prompt_generation_finished_at"] is not None
    assert prompt_manifest["final_audit_started_at"] is None
    assert prompt_manifest["final_audit_finished_at"] is None

    # Keep the second live worker cheap after proving the real prompt generator ran.
    _write_bounded_final_audit_prompt(Path(prompt_manifest["generated_prompt_path"]))

    updated_manifest = RUN_FINAL.run_final_audit(manifest_path)
    final_stderr = Path(updated_manifest["final_audit_stderr_log"]).read_text(encoding="utf-8")
    persisted_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert updated_manifest["prompt_generation_status"] == "succeeded"
    assert updated_manifest["final_audit_status"] == "succeeded"
    assert updated_manifest["overall_status"] == "succeeded"
    assert updated_manifest["durable_output_written"] is True
    assert updated_manifest["prompt_generation_command"] is not None
    assert updated_manifest["final_audit_command"] is not None
    _assert_live_command_settings(updated_manifest["prompt_generation_command"])
    _assert_live_command_settings(updated_manifest["final_audit_command"])
    assert Path(updated_manifest["generated_prompt_path"]).is_file()
    assert Path(updated_manifest["final_audit_runtime_path"]).is_file()
    assert Path(updated_manifest["durable_output_path"]).is_file()
    assert Path(updated_manifest["prompt_generation_stdout_log"]).is_file()
    assert Path(updated_manifest["prompt_generation_stderr_log"]).is_file()
    assert Path(updated_manifest["final_audit_stdout_log"]).is_file()
    assert Path(updated_manifest["final_audit_stderr_log"]).is_file()
    assert Path(updated_manifest["final_audit_runtime_path"]).read_text(encoding="utf-8").strip()
    assert Path(updated_manifest["durable_output_path"]).read_text(encoding="utf-8").strip()
    assert "approval: never" in final_stderr
    assert "sandbox: workspace-write" in final_stderr
    for field_name in (
        "prompt_generation_started_at",
        "prompt_generation_finished_at",
        "final_audit_started_at",
        "final_audit_finished_at",
    ):
        assert updated_manifest[field_name] is not None
        assert persisted_manifest[field_name] == updated_manifest[field_name]

    prompt_started = datetime.fromisoformat(updated_manifest["prompt_generation_started_at"])
    prompt_finished = datetime.fromisoformat(updated_manifest["prompt_generation_finished_at"])
    final_started = datetime.fromisoformat(updated_manifest["final_audit_started_at"])
    final_finished = datetime.fromisoformat(updated_manifest["final_audit_finished_at"])
    assert prompt_started <= prompt_finished
    assert prompt_finished <= final_started
    assert final_started <= final_finished
