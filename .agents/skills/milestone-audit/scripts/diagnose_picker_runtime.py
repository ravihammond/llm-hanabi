"""Diagnose native picker availability for milestone-audit.

This helper captures the active Codex runtime state when the root skill needs
`request_user_input` but the current session cannot use it. The goal is to
leave behind a concrete `.codex-runs/` artifact that explains whether the
problem is a disabled feature flag, a stale session, or some other runtime
configuration mismatch outside the repository.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from typing import Any

try:
    from common import make_run_id, resolve_runtime_root, write_json, write_text
except ModuleNotFoundError:
    _COMMON_SPEC = importlib.util.spec_from_file_location(
        "milestone_audit_common",
        Path(__file__).with_name("common.py"),
    )
    assert _COMMON_SPEC is not None
    assert _COMMON_SPEC.loader is not None
    _COMMON_MODULE = importlib.util.module_from_spec(_COMMON_SPEC)
    _COMMON_SPEC.loader.exec_module(_COMMON_MODULE)
    make_run_id = _COMMON_MODULE.make_run_id
    resolve_runtime_root = _COMMON_MODULE.resolve_runtime_root
    write_json = _COMMON_MODULE.write_json
    write_text = _COMMON_MODULE.write_text


_FEATURE_LINE_RE = re.compile(
    r"^(?P<name>[a-z0-9_]+)\s{2,}(?P<maturity>.+?)\s{2,}(?P<enabled>true|false)$"
)
def collect_picker_runtime_diagnostics(
    repo_root: Path,
    *,
    cwd: Path | None = None,
    codex_home: Path | None = None,
) -> dict[str, Any]:
    """Collect the current Codex runtime state relevant to picker availability.

    Args:
        repo_root: The repository root where milestone-audit is running.
        cwd: Optional working-directory override used when matching recent
            session logs. Defaults to `repo_root`.
        codex_home: Optional Codex-home override. Defaults to `$CODEX_HOME`
            when present, otherwise falls back to the usual local homes.

    Returns:
        A structured diagnostics dictionary suitable for JSON or markdown
        serialization.
    """
    resolved_repo_root = repo_root.resolve()
    resolved_cwd = (cwd or resolved_repo_root).resolve()
    resolved_codex_home = _resolve_active_codex_home(codex_home)

    version_probe = _run_codex_command(["codex", "--version"])
    active_feature_probe = _probe_features_for_home(resolved_codex_home)
    candidate_homes = [
        _describe_codex_home(home)
        for home in _iter_candidate_codex_homes(resolved_codex_home)
    ]
    latest_session = _find_latest_matching_session(
        codex_home=resolved_codex_home,
        cwd=resolved_cwd,
    )

    active_features = active_feature_probe["parsed_features"]
    default_mode_feature = active_features.get("default_mode_request_user_input")
    request_user_input_available = bool(
        default_mode_feature and default_mode_feature["enabled"]
    )

    blocking_reasons: list[str] = []
    recommended_actions: list[dict[str, str]] = []
    if not request_user_input_available:
        blocking_reasons.append(
            "The active Codex home does not enable "
            "`features.default_mode_request_user_input`, so Default-mode "
            "threads cannot call `request_user_input`."
        )
        recommended_actions.append(
            {
                "kind": "enable_feature",
                "command": (
                    f'CODEX_HOME="{resolved_codex_home}" codex features enable '
                    "default_mode_request_user_input"
                ),
                "reason": (
                    "Enable native picker questions for future Default-mode "
                    "sessions that run milestone-audit."
                ),
            }
        )

    if latest_session.get("request_user_input_unavailable_in_default_mode"):
        blocking_reasons.append(
            "The most recent matching session already injected Default-mode "
            "instructions that mark `request_user_input` unavailable. Even "
            "after enabling the feature, that specific session must be "
            "restarted."
        )
        recommended_actions.append(
            {
                "kind": "restart_session",
                "command": "Start a new Codex session after enabling the feature.",
                "reason": (
                    "Developer instructions are fixed at session start, so an "
                    "already-running thread will keep the old restriction."
                ),
            }
        )

    diagnosis_summary = (
        "Native picker UX is currently blocked."
        if blocking_reasons
        else "No runtime blocker was detected for native picker UX."
    )

    return {
        "repo_root": str(resolved_repo_root),
        "cwd": str(resolved_cwd),
        "active_codex_home": str(resolved_codex_home),
        "codex_version": version_probe["stdout"].strip() or None,
        "version_probe": version_probe,
        "active_feature_probe": active_feature_probe,
        "candidate_codex_homes": candidate_homes,
        "latest_matching_session": latest_session or None,
        "request_user_input_available_in_default_mode": request_user_input_available,
        "diagnosis_summary": diagnosis_summary,
        "blocking_reasons": blocking_reasons,
        "recommended_actions": recommended_actions,
    }


def default_output_paths(repo_root: Path) -> tuple[Path, Path]:
    """Return the default JSON and markdown diagnostic artifact paths."""
    runtime_root = resolve_runtime_root(repo_root)
    stem = f"{make_run_id()}-picker-runtime"
    diagnostics_root = runtime_root / "milestone-audit" / "diagnostics"
    return (
        (diagnostics_root / f"{stem}.json").resolve(),
        (diagnostics_root / f"{stem}.md").resolve(),
    )


def write_picker_runtime_artifacts(
    diagnostics: dict[str, Any],
    *,
    json_output_path: Path,
    markdown_output_path: Path,
) -> dict[str, Any]:
    """Persist JSON and markdown artifacts for picker-runtime diagnostics.

    Args:
        diagnostics: The structured diagnostics payload.
        json_output_path: Where the JSON payload should be written.
        markdown_output_path: Where the readable markdown summary should be
            written.

    Returns:
        The diagnostics payload augmented with the resolved output paths.
    """
    enriched = dict(diagnostics)
    enriched["json_output_path"] = str(write_json(json_output_path, diagnostics))
    enriched["markdown_output_path"] = str(
        write_text(markdown_output_path, _render_markdown_summary(diagnostics))
    )
    return enriched


def _render_markdown_summary(diagnostics: dict[str, Any]) -> str:
    """Render a concise markdown summary for the diagnostic artifact."""
    lines = [
        "# Milestone-Audit Picker Runtime Diagnosis",
        "",
        f"- Repo root: `{diagnostics['repo_root']}`",
        f"- Working directory: `{diagnostics['cwd']}`",
        f"- Active `CODEX_HOME`: `{diagnostics['active_codex_home']}`",
        f"- Codex version: `{diagnostics.get('codex_version') or 'unknown'}`",
        "",
        "## Summary",
        "",
        diagnostics["diagnosis_summary"],
        "",
    ]

    blocking_reasons = diagnostics.get("blocking_reasons", [])
    if blocking_reasons:
        lines.extend(["## Blocking Reasons", ""])
        lines.extend(f"- {reason}" for reason in blocking_reasons)
        lines.append("")

    default_mode_feature = (
        diagnostics.get("active_feature_probe", {})
        .get("parsed_features", {})
        .get("default_mode_request_user_input")
    )
    lines.extend(["## Active Feature State", ""])
    if default_mode_feature:
        lines.append(
            "- `default_mode_request_user_input`: "
            f"`{default_mode_feature['enabled']}` "
            f"({default_mode_feature['maturity']})"
        )
    else:
        lines.append("- `default_mode_request_user_input`: not reported by `codex features list`")
    lines.append("")

    latest_session = diagnostics.get("latest_matching_session")
    if latest_session:
        lines.extend(["## Latest Matching Session", ""])
        lines.append(f"- Session log: `{latest_session['session_path']}`")
        lines.append(f"- Timestamp: `{latest_session['timestamp']}`")
        lines.append(f"- Collaboration mode: `{latest_session['collaboration_mode']}`")
        lines.append(
            "- `request_user_input` unavailable in instructions: "
            f"`{latest_session['request_user_input_unavailable_in_default_mode']}`"
        )
        excerpt = latest_session.get("developer_instructions_excerpt")
        if excerpt:
            lines.extend(["", "```text", excerpt, "```", ""])
        else:
            lines.append("")

    recommended_actions = diagnostics.get("recommended_actions", [])
    if recommended_actions:
        lines.extend(["## Recommended Actions", ""])
        for action in recommended_actions:
            lines.append(f"- {action['reason']}")
            lines.append(f"  Command: `{action['command']}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _resolve_active_codex_home(explicit_codex_home: Path | None) -> Path:
    """Return the active Codex home that milestone-audit should inspect."""
    if explicit_codex_home is not None:
        return explicit_codex_home.expanduser().resolve()

    env_codex_home = os.environ.get("CODEX_HOME")
    if env_codex_home:
        return Path(env_codex_home).expanduser().resolve()

    for candidate in _iter_default_codex_homes():
        if candidate.exists():
            return candidate

    return (Path.home() / ".codex-shared").resolve()


def _iter_candidate_codex_homes(active_codex_home: Path) -> list[Path]:
    """Return the ordered distinct Codex homes worth describing."""
    homes = [
        active_codex_home,
        *_iter_default_codex_homes(),
        *_iter_local_codex_homes(),
    ]
    ordered_unique: list[Path] = []
    seen: set[Path] = set()
    for home in homes:
        resolved = home.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        ordered_unique.append(resolved)
    return ordered_unique


def _iter_default_codex_homes() -> tuple[Path, Path]:
    """Return the standard local Codex home candidates."""
    return (
        (Path.home() / ".codex-shared").resolve(),
        (Path.home() / ".codex").resolve(),
    )


def _iter_local_codex_homes() -> list[Path]:
    """Return additional home-directory Codex homes that look active."""
    homes: list[Path] = []
    for candidate in Path.home().glob(".codex*"):
        if candidate.name == ".codex-backups" or not candidate.is_dir():
            continue
        if (candidate / "config.toml").is_file():
            homes.append(candidate.resolve())
    return homes


def _describe_codex_home(codex_home: Path) -> dict[str, Any]:
    """Return config and feature details for one Codex home."""
    config_path = codex_home / "config.toml"
    config_features = _read_config_features(config_path)
    feature_probe = _probe_features_for_home(codex_home) if codex_home.exists() else {}
    return {
        "path": str(codex_home),
        "config_path": str(config_path),
        "exists": codex_home.exists(),
        "config_features": config_features,
        "effective_features": feature_probe.get("parsed_features", {}),
    }


def _read_config_features(config_path: Path) -> dict[str, Any]:
    """Return the parsed `[features]` table from a config file when present."""
    if not config_path.is_file():
        return {}

    parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    features = parsed.get("features")
    return features if isinstance(features, dict) else {}


def _probe_features_for_home(codex_home: Path) -> dict[str, Any]:
    """Run `codex features list` for one Codex home and parse the result."""
    probe = _run_codex_command(
        ["codex", "features", "list"],
        env_overrides={"CODEX_HOME": str(codex_home)},
    )
    probe["parsed_features"] = _parse_features_output(probe["stdout"])
    return probe


def _run_codex_command(
    command: list[str],
    *,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run a Codex CLI command and capture stdout/stderr without raising."""
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def _parse_features_output(stdout: str) -> dict[str, dict[str, Any]]:
    """Parse `codex features list` output into a structured dictionary."""
    features: dict[str, dict[str, Any]] = {}
    for raw_line in stdout.splitlines():
        match = _FEATURE_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        features[match.group("name")] = {
            "maturity": match.group("maturity"),
            "enabled": match.group("enabled") == "true",
        }
    return features


def _find_latest_matching_session(codex_home: Path, cwd: Path) -> dict[str, Any]:
    """Return the newest session log entry for the current working directory."""
    sessions_root = codex_home / "sessions"
    if not sessions_root.is_dir():
        return {}

    session_files = sorted(sessions_root.rglob("*.jsonl"), reverse=True)
    cwd_str = str(cwd)
    for session_path in session_files:
        latest_match = _extract_latest_matching_turn_context(session_path, cwd_str=cwd_str)
        if latest_match:
            latest_match["session_path"] = str(session_path.resolve())
            return latest_match
    return {}


def _extract_latest_matching_turn_context(
    session_path: Path,
    *,
    cwd_str: str,
) -> dict[str, Any]:
    """Return the latest matching `turn_context` payload from one session log."""
    latest: dict[str, Any] = {}
    for raw_line in session_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        record = json.loads(raw_line)
        if record.get("type") != "turn_context":
            continue

        payload = record.get("payload", {})
        if payload.get("cwd") != cwd_str:
            continue

        developer_instructions = (
            payload.get("collaboration_mode", {})
            .get("settings", {})
            .get("developer_instructions", "")
        )
        latest = {
            "timestamp": record.get("timestamp"),
            "turn_id": payload.get("turn_id"),
            "collaboration_mode": payload.get("collaboration_mode", {}).get("mode"),
            "developer_instructions_excerpt": _extract_relevant_instruction_excerpt(
                developer_instructions
            ),
            "request_user_input_unavailable_in_default_mode": (
                _developer_instructions_mark_default_mode_unavailable(
                    developer_instructions
                )
            ),
        }
    return latest


def _extract_relevant_instruction_excerpt(developer_instructions: str) -> str | None:
    """Return the `request_user_input` section from injected mode instructions."""
    if not developer_instructions.strip():
        return None

    marker = "## request_user_input availability"
    if marker not in developer_instructions:
        return "\n".join(developer_instructions.splitlines()[:12]).strip() or None

    remainder = developer_instructions.split(marker, maxsplit=1)[1]
    lines = [marker, *remainder.strip().splitlines()[:6]]
    return "\n".join(lines).strip() or None


def _developer_instructions_mark_default_mode_unavailable(
    developer_instructions: str,
) -> bool:
    """Return whether injected mode instructions forbid request_user_input."""
    normalized = developer_instructions.casefold().replace("`", "")
    return (
        "request_user_input" in normalized
        and "unavailable in default mode" in normalized
    )


def main(argv: list[str] | None = None) -> int:
    """Run the picker-runtime diagnosis CLI and emit the JSON payload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--cwd", type=Path, default=None)
    parser.add_argument("--codex-home", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--markdown-output", type=Path, default=None)
    args = parser.parse_args(argv)

    diagnostics = collect_picker_runtime_diagnostics(
        repo_root=args.repo_root,
        cwd=args.cwd,
        codex_home=args.codex_home,
    )
    if args.output is None and args.markdown_output is None:
        default_json_output, default_markdown_output = default_output_paths(args.repo_root)
    else:
        default_json_output = args.output or args.markdown_output.with_suffix(".json")
        default_markdown_output = args.markdown_output or args.output.with_suffix(".md")

    persisted = write_picker_runtime_artifacts(
        diagnostics,
        json_output_path=default_json_output,
        markdown_output_path=default_markdown_output,
    )
    json.dump(persisted, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
