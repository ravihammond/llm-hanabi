"""Validate picker-runtime diagnostics for milestone-audit."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[4]
DIAGNOSE_PATH = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "milestone-audit"
    / "scripts"
    / "diagnose_picker_runtime.py"
)


def _load_module():
    """Load the diagnostics helper by file path."""
    spec = importlib.util.spec_from_file_location(
        "milestone_audit_diagnose_picker_runtime",
        DIAGNOSE_PATH,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


DIAGNOSE = _load_module()


def _init_repo_root(tmp_path: Path) -> Path:
    """Create the minimum repo markers required by the skill helpers."""
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    (repo_root / "AGENTS.md").write_text("root instructions", encoding="utf-8")
    (repo_root / "pyproject.toml").write_text("[project]\nname='repo'\n", encoding="utf-8")
    return repo_root


def _write_session_log(codex_home: Path, cwd: Path) -> Path:
    """Write a minimal session log that records Default-mode unavailability."""
    session_path = codex_home / "sessions" / "2026" / "04" / "24" / "rollout.jsonl"
    session_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": "2026-04-24T00:36:57.019Z",
        "type": "turn_context",
        "payload": {
            "turn_id": "turn_123",
            "cwd": str(cwd),
            "collaboration_mode": {
                "mode": "default",
                "settings": {
                    "developer_instructions": (
                        "# Collaboration Mode: Default\n\n"
                        "## request_user_input availability\n\n"
                        "The `request_user_input` tool is unavailable in Default mode.\n"
                    )
                },
            },
        },
    }
    session_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return session_path


def test_collect_picker_runtime_diagnostics_reports_disabled_default_mode_feature(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Report the feature gate and stale-session blocker when picker UI is disabled."""
    repo_root = _init_repo_root(tmp_path)
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text('model = "gpt-5.4"\n', encoding="utf-8")
    session_path = _write_session_log(codex_home, repo_root)

    def fake_run_codex_command(command: list[str], *, env_overrides=None):
        """Return deterministic version and feature probes."""
        if command == ["codex", "--version"]:
            return {
                "command": command,
                "returncode": 0,
                "stdout": "codex-cli 0.124.0\n",
                "stderr": "",
            }

        assert command == ["codex", "features", "list"]
        assert env_overrides is not None
        assert "CODEX_HOME" in env_overrides
        return {
            "command": command,
            "returncode": 0,
            "stdout": (
                "collaboration_modes                 removed            true\n"
                "default_mode_request_user_input     under development  false\n"
            ),
            "stderr": "",
        }

    monkeypatch.setattr(DIAGNOSE, "_run_codex_command", fake_run_codex_command)
    diagnostics = DIAGNOSE.collect_picker_runtime_diagnostics(
        repo_root=repo_root,
        codex_home=codex_home,
    )

    assert diagnostics["request_user_input_available_in_default_mode"] is False
    assert diagnostics["codex_version"] == "codex-cli 0.124.0"
    assert diagnostics["active_codex_home"] == str(codex_home.resolve())
    assert diagnostics["active_feature_probe"]["parsed_features"][
        "default_mode_request_user_input"
    ] == {
        "maturity": "under development",
        "enabled": False,
    }
    assert diagnostics["latest_matching_session"]["session_path"] == str(session_path.resolve())
    assert diagnostics["latest_matching_session"][
        "request_user_input_unavailable_in_default_mode"
    ] is True
    assert any(
        "features.default_mode_request_user_input" in reason
        for reason in diagnostics["blocking_reasons"]
    )
    assert any(
        action["kind"] == "enable_feature"
        and 'codex features enable default_mode_request_user_input' in action["command"]
        for action in diagnostics["recommended_actions"]
    )


def test_main_writes_default_picker_runtime_artifacts(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Write both JSON and markdown artifacts under `.codex-runs/` by default."""
    repo_root = _init_repo_root(tmp_path)
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text(
        "[features]\ndefault_mode_request_user_input = true\n",
        encoding="utf-8",
    )

    diagnostics = {
        "repo_root": str(repo_root.resolve()),
        "cwd": str(repo_root.resolve()),
        "active_codex_home": str(codex_home.resolve()),
        "codex_version": "codex-cli 0.124.0",
        "version_probe": {},
        "active_feature_probe": {
            "parsed_features": {
                "default_mode_request_user_input": {
                    "enabled": True,
                    "maturity": "under development",
                }
            }
        },
        "candidate_codex_homes": [],
        "latest_matching_session": None,
        "request_user_input_available_in_default_mode": True,
        "diagnosis_summary": "No runtime blocker was detected for native picker UX.",
        "blocking_reasons": [],
        "recommended_actions": [],
    }

    monkeypatch.setattr(
        DIAGNOSE,
        "collect_picker_runtime_diagnostics",
        lambda repo_root, cwd=None, codex_home=None: diagnostics,
    )
    monkeypatch.setattr(DIAGNOSE, "make_run_id", lambda: "20260424T003657019000Z")

    exit_code = DIAGNOSE.main(
        [
            "--repo-root",
            str(repo_root),
            "--codex-home",
            str(codex_home),
        ]
    )

    assert exit_code == 0
    json_path = (
        repo_root
        / ".codex-runs"
        / "milestone-audit"
        / "diagnostics"
        / "20260424T003657019000Z-picker-runtime.json"
    )
    markdown_path = json_path.with_suffix(".md")
    assert json_path.is_file()
    assert markdown_path.is_file()
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["request_user_input_available_in_default_mode"] is True
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Milestone-Audit Picker Runtime Diagnosis" in markdown
    assert "`default_mode_request_user_input`: `True`" in markdown
