"""Validate the milestone-audit skill package metadata and required assets."""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
SKILL_ROOT = REPO_ROOT / ".agents" / "skills" / "milestone-audit"


def test_skill_package_contains_required_phase_one_files() -> None:
    """Require the Phase 1 skill package files and directories to exist."""
    assert (SKILL_ROOT / "SKILL.md").is_file()
    assert (SKILL_ROOT / "agents" / "openai.yaml").is_file()
    assert (SKILL_ROOT / "assets" / "generic-audit-prompt-template.md").is_file()
    assert (SKILL_ROOT / "assets" / "original-codex-facing-prompt.md").is_file()
    assert (SKILL_ROOT / "scripts").is_dir()
    assert (SKILL_ROOT / "scripts" / "resolve_selection.py").is_file()
    assert (SKILL_ROOT / "scripts" / "resolve_target.py").is_file()
    assert (SKILL_ROOT / "scripts" / "diagnose_picker_runtime.py").is_file()


def test_skill_metadata_enforces_explicit_invocation() -> None:
    """Require explicit invocation policy and the expected UI metadata."""
    openai_yaml = (SKILL_ROOT / "agents" / "openai.yaml").read_text()

    assert 'display_name: "Milestone Audit"' in openai_yaml
    assert (
        'short_description: "Run a milestone implementation audit"'
        in openai_yaml
    )
    assert (
        'default_prompt: "Use $milestone-audit to run a milestone completion '
        'audit for this repo."'
        in openai_yaml
    )
    assert "allow_implicit_invocation: false" in openai_yaml


def test_skill_instructions_protect_prompt_assets() -> None:
    """Require the skill instructions to describe the canonical asset contract."""
    skill_md = (SKILL_ROOT / "SKILL.md").read_text()

    assert "name: milestone-audit" in skill_md
    assert "Use this skill only on explicit invocation via `$milestone-audit`." in skill_md
    assert "Treat the files in `assets/` as canonical source materials." in skill_md
    assert "two-input asset" in skill_md
    assert "Runtime context belongs" in skill_md
    assert "generated wrapper artifacts only." in skill_md


def test_skill_instructions_require_picker_only_clarification_flow() -> None:
    """Lock in the picker-only clarification contract for the root skill."""
    skill_md = (SKILL_ROOT / "SKILL.md").read_text()

    assert "Use the root-thread native `request_user_input` tool path" in skill_md
    assert "Ask at most two clarification questions total" in skill_md
    assert "Do not render numbered plain-text fallback prompts." in skill_md
    assert "Do not ask the user to type a custom plan path or milestone label" in skill_md
    assert "If the current Codex runtime cannot use `request_user_input`, run" in skill_md
    assert "diagnose_picker_runtime.py" in skill_md
    assert ".codex-runs/milestone-audit/diagnostics/" in skill_md


def test_skill_instructions_forbid_shell_composed_helper_commands() -> None:
    """Require standalone helper commands so approved `uv run` prefixes apply."""
    skill_md = (SKILL_ROOT / "SKILL.md").read_text()

    assert "single standalone" in skill_md
    assert "Do not use `zsh -lc`" in skill_md
    assert "do not chain helper commands with `&&`, `||`, or `;`" in skill_md
