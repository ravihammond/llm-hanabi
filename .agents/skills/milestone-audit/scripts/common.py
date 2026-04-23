"""Shared deterministic utilities for the milestone-audit skill.

This module provides the path, slug, and serialization helpers used across the
skill's later orchestration scripts. The functions intentionally avoid
subprocesses and side effects beyond explicit file writes so that the behavior
is easy to test in isolation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Literal
import unicodedata


_GENERIC_PLAN_WORDS = {
    "docs",
    "doc",
    "implementation",
    "plan",
    "skill",
    "milestone",
    "audit",
}

_HOSTED_ENV_VARS = ("CI", "GITHUB_ACTIONS", "CODESPACES")
_VALID_RUNTIME_MODES = {"local", "hosted"}


def detect_repo_root(start: Path | None = None) -> Path:
    """Return the repository root for the milestone-audit workflow.

    Args:
        start: Optional path to begin the upward search from. When omitted, the
            search starts from this module's location.

    Returns:
        The resolved repository root path.

    Raises:
        FileNotFoundError: The search reached the filesystem root without
            finding a directory containing both `AGENTS.md` and `pyproject.toml`.
    """
    search_start = (start or Path(__file__)).resolve()
    current = search_start if search_start.is_dir() else search_start.parent

    for candidate in (current, *current.parents):
        if (candidate / "AGENTS.md").is_file() and (candidate / "pyproject.toml").is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not detect the repo root from "
        f"{search_start}: missing AGENTS.md and pyproject.toml."
    )


def detect_runtime_mode() -> Literal["local", "hosted"]:
    """Return whether the skill should use local or hosted runtime paths.

    Returns:
        The runtime mode string, either `local` or `hosted`.

    Raises:
        ValueError: `MILESTONE_AUDIT_RUNTIME_MODE` is set to an unsupported
            value.
    """
    override = os.environ.get("MILESTONE_AUDIT_RUNTIME_MODE")
    if override is not None:
        normalized_override = override.strip().lower()
        if normalized_override not in _VALID_RUNTIME_MODES:
            raise ValueError(
                "MILESTONE_AUDIT_RUNTIME_MODE must be 'local' or 'hosted', "
                f"got {override!r}."
            )
        return normalized_override  # type: ignore[return-value]

    if any(os.environ.get(name) for name in _HOSTED_ENV_VARS):
        return "hosted"

    return "local"


def resolve_runtime_root(
    repo_root: Path | None = None,
    runtime_mode: str | None = None,
) -> Path:
    """Return the base directory used for per-run runtime artifacts.

    Args:
        repo_root: Optional repository root override.
        runtime_mode: Optional runtime mode override.

    Returns:
        The resolved runtime root path.
    """
    runtime_override = os.environ.get("MILESTONE_AUDIT_RUNTIME_ROOT")
    if runtime_override:
        return Path(runtime_override).expanduser().resolve()

    resolved_repo_root = (repo_root or detect_repo_root()).resolve()
    resolved_mode = runtime_mode or detect_runtime_mode()
    if resolved_mode not in _VALID_RUNTIME_MODES:
        raise ValueError(f"Unsupported runtime mode: {resolved_mode!r}.")

    if resolved_mode == "local":
        return (resolved_repo_root / ".codex-runs").resolve()

    tmp_root = Path(os.environ.get("TMPDIR", "/tmp")).expanduser().resolve()
    return (tmp_root / "milestone-audit" / resolved_repo_root.name / "runs").resolve()


def resolve_durable_root(repo_root: Path | None = None) -> Path:
    """Return the durable audit output directory for the skill."""
    resolved_repo_root = (repo_root or detect_repo_root()).resolve()
    return (resolved_repo_root / "agent-docs" / "audits").resolve()


def slugify_plan_name(name: str) -> str:
    """Return the canonical slug for an implementation plan identifier."""
    slug = _slugify(name)
    if len(slug) <= 30:
        return slug

    words = [word for word in slug.split("-") if word and word not in _GENERIC_PLAN_WORDS]
    shortened = "-".join(words[:2])
    if shortened:
        return shortened

    fallback_words = [word for word in slug.split("-") if word][:2]
    if fallback_words:
        return "-".join(fallback_words)

    return "plan"


def slugify_milestone_name(name: str) -> str:
    """Return the canonical slug for a milestone label."""
    slug = _slugify(name)
    return slug or "milestone"


def make_run_id(now: datetime | None = None) -> str:
    """Return a sortable UTC run identifier for runtime artifacts."""
    timestamp = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
    return timestamp.strftime("%Y%m%dT%H%M%S%fZ")


def now_utc_isoformat(now: datetime | None = None) -> str:
    """Return a UTC ISO-8601 timestamp for manifest lifecycle fields."""
    timestamp = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
    return timestamp.isoformat()


def canonical_audit_output_path(
    plan_slug: str,
    milestone_slug: str,
    milestone_number: str | int | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Return the canonical durable audit markdown path.

    Args:
        plan_slug: The selected plan slug or descriptive plan label.
        milestone_slug: The selected milestone slug or descriptive milestone
            label.
        milestone_number: Optional milestone number used only when the
            milestone slug has no digits.
        repo_root: Optional repository root override.

    Returns:
        The resolved durable output path.
    """
    normalized_plan_slug = slugify_plan_name(plan_slug)
    normalized_milestone_slug = slugify_milestone_name(milestone_slug)

    if milestone_number is not None and not any(char.isdigit() for char in normalized_milestone_slug):
        normalized_milestone_slug = f"milestone-{slugify_milestone_name(str(milestone_number))}-{normalized_milestone_slug}"

    return (
        resolve_durable_root(repo_root)
        / f"{normalized_plan_slug}-{normalized_milestone_slug}-audit.md"
    ).resolve()


def read_text(path: Path) -> str:
    """Return UTF-8 text from a file path."""
    return path.read_text(encoding="utf-8")


def write_text(path: Path, content: str) -> Path:
    """Write UTF-8 text to disk and return the resolved path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path.resolve()


def write_json(path: Path, data: Mapping[str, Any] | Sequence[Any]) -> Path:
    """Write indented UTF-8 JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2) + "\n"
    path.write_text(serialized, encoding="utf-8")
    return path.resolve()


def _slugify(value: str) -> str:
    """Normalize text into a lowercase ASCII hyphen slug."""
    normalized = unicodedata.normalize("NFKD", value)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    collapsed = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_text.lower()).strip("-")
    return re.sub(r"-{2,}", "-", collapsed)
