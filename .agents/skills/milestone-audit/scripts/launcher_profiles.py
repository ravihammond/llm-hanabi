"""Build shared `codex exec` launch profiles for milestone-audit workers.

This module centralizes the supported launcher contract so the prompt-generation
and final-audit workers use one command builder with consistent override
semantics. Test-only overrides are driven by environment variables so live smoke
coverage can exercise faster or cheaper profiles without changing production
defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Final


_TRUE_VALUES: Final[set[str]] = {"1", "true", "yes", "on"}
_FALSE_VALUES: Final[set[str]] = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class LauncherProfile:
    """Concrete execution settings for one `codex exec` launch."""

    sandbox: str
    model: str
    reasoning_effort: str
    approval_policy: str = "never"
    config_profile: str | None = None
    skip_git_repo_check: bool = False


def build_codex_exec_command(
    *,
    repo_root: Path,
    output_path: Path,
    profile: LauncherProfile,
) -> list[str]:
    """Return the normalized `codex exec` argv for one worker stage."""
    command = [
        "codex",
        "--ask-for-approval",
        profile.approval_policy,
        "exec",
        "--ephemeral",
        "--sandbox",
        profile.sandbox,
    ]
    if profile.skip_git_repo_check:
        command.append("--skip-git-repo-check")
    if profile.config_profile:
        command.extend(["-p", profile.config_profile])
    command.extend(
        [
            "-m",
            profile.model,
            "-c",
            f'model_reasoning_effort="{profile.reasoning_effort}"',
            "-C",
            str(repo_root.resolve()),
            "-o",
            str(output_path.resolve()),
            "-",
        ]
    )
    return command


def resolve_launcher_profile(
    *,
    stage_name: str,
    sandbox: str,
    default_model: str,
    default_reasoning_effort: str,
) -> LauncherProfile:
    """Return the launcher profile after applying optional env overrides.

    Supported overrides, with stage-specific values taking precedence over
    generic values:

    - `MILESTONE_AUDIT_<STAGE>_MODEL`
    - `MILESTONE_AUDIT_<STAGE>_REASONING_EFFORT`
    - `MILESTONE_AUDIT_<STAGE>_PROFILE`
    - `MILESTONE_AUDIT_<STAGE>_FAST`
    - `MILESTONE_AUDIT_CODEX_MODEL`
    - `MILESTONE_AUDIT_CODEX_REASONING_EFFORT`
    - `MILESTONE_AUDIT_CODEX_PROFILE`
    - `MILESTONE_AUDIT_CODEX_FAST`
    - `MILESTONE_AUDIT_<STAGE>_SKIP_GIT_REPO_CHECK`
    - `MILESTONE_AUDIT_CODEX_SKIP_GIT_REPO_CHECK`

    `*_FAST=1` is translated to `-p fast` unless an explicit profile override is
    already present. `*_SKIP_GIT_REPO_CHECK=1` is intended only for tightly
    scoped test harnesses that need to run against temporary fixture
    directories.
    """
    env_prefix = f"MILESTONE_AUDIT_{stage_name.upper()}"
    model = _resolve_env_override(
        stage_key=f"{env_prefix}_MODEL",
        generic_key="MILESTONE_AUDIT_CODEX_MODEL",
        default=default_model,
    )
    reasoning_effort = _resolve_env_override(
        stage_key=f"{env_prefix}_REASONING_EFFORT",
        generic_key="MILESTONE_AUDIT_CODEX_REASONING_EFFORT",
        default=default_reasoning_effort,
    )
    config_profile = _resolve_profile_override(
        stage_profile_key=f"{env_prefix}_PROFILE",
        generic_profile_key="MILESTONE_AUDIT_CODEX_PROFILE",
        stage_fast_key=f"{env_prefix}_FAST",
        generic_fast_key="MILESTONE_AUDIT_CODEX_FAST",
    )
    skip_git_repo_check = _resolve_bool_override(
        stage_key=f"{env_prefix}_SKIP_GIT_REPO_CHECK",
        generic_key="MILESTONE_AUDIT_CODEX_SKIP_GIT_REPO_CHECK",
        default=False,
    )
    return LauncherProfile(
        sandbox=sandbox,
        model=model,
        reasoning_effort=reasoning_effort,
        config_profile=config_profile,
        skip_git_repo_check=skip_git_repo_check,
    )


def _resolve_env_override(*, stage_key: str, generic_key: str, default: str) -> str:
    """Return the first non-empty stage or generic env override."""
    for env_key in (stage_key, generic_key):
        value = os.environ.get(env_key)
        if value and value.strip():
            return value.strip()
    return default


def _resolve_profile_override(
    *,
    stage_profile_key: str,
    generic_profile_key: str,
    stage_fast_key: str,
    generic_fast_key: str,
) -> str | None:
    """Return the requested config profile, including fast-mode shortcuts."""
    explicit_profile = _resolve_env_override(
        stage_key=stage_profile_key,
        generic_key=generic_profile_key,
        default="",
    )
    if explicit_profile:
        return explicit_profile

    for env_key in (stage_fast_key, generic_fast_key):
        fast_value = os.environ.get(env_key)
        if fast_value is None:
            continue
        normalized = fast_value.strip().lower()
        if normalized in _TRUE_VALUES:
            return "fast"
        if normalized in _FALSE_VALUES:
            return None
        raise ValueError(
            f"{env_key} must be one of {_TRUE_VALUES | _FALSE_VALUES}, got {fast_value!r}."
        )
    return None


def _resolve_bool_override(*, stage_key: str, generic_key: str, default: bool) -> bool:
    """Return a boolean stage/generic env override."""
    for env_key in (stage_key, generic_key):
        value = os.environ.get(env_key)
        if value is None:
            continue
        normalized = value.strip().lower()
        if normalized in _TRUE_VALUES:
            return True
        if normalized in _FALSE_VALUES:
            return False
        raise ValueError(
            f"{env_key} must be one of {_TRUE_VALUES | _FALSE_VALUES}, got {value!r}."
        )
    return default
