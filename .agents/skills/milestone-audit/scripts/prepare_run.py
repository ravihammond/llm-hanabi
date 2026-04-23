"""Create the runtime directory and manifest for a milestone-audit run.

This script converts a resolved target selection into the canonical runtime
directory layout, initializes the manifest for later phases, and persists the
normalized selection metadata for traceability.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

try:
    from common import (
        canonical_audit_output_path,
        detect_runtime_mode,
        make_run_id,
        now_utc_isoformat,
        resolve_durable_root,
        resolve_runtime_root,
        slugify_milestone_name,
        slugify_plan_name,
        write_json,
    )
except ModuleNotFoundError:
    _COMMON_SPEC = importlib.util.spec_from_file_location(
        "milestone_audit_common",
        Path(__file__).with_name("common.py"),
    )
    assert _COMMON_SPEC is not None
    assert _COMMON_SPEC.loader is not None
    _COMMON_MODULE = importlib.util.module_from_spec(_COMMON_SPEC)
    _COMMON_SPEC.loader.exec_module(_COMMON_MODULE)
    canonical_audit_output_path = _COMMON_MODULE.canonical_audit_output_path
    detect_runtime_mode = _COMMON_MODULE.detect_runtime_mode
    make_run_id = _COMMON_MODULE.make_run_id
    now_utc_isoformat = _COMMON_MODULE.now_utc_isoformat
    resolve_durable_root = _COMMON_MODULE.resolve_durable_root
    resolve_runtime_root = _COMMON_MODULE.resolve_runtime_root
    slugify_milestone_name = _COMMON_MODULE.slugify_milestone_name
    slugify_plan_name = _COMMON_MODULE.slugify_plan_name
    write_json = _COMMON_MODULE.write_json


def prepare_run(
    selection: dict[str, Any],
    repo_root: Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Create the run directory and initialize its manifest.

    Args:
        selection: The resolved discovery output containing at least a selected
            plan and milestone.
        repo_root: Optional repository root override.
        now: Optional timestamp override used for deterministic tests.

    Returns:
        The initialized manifest content.

    Raises:
        ValueError: The selection omits `selected_plan` or `selected_milestone`.
    """
    selected_plan = selection.get("selected_plan")
    selected_milestone = selection.get("selected_milestone")
    if not selected_plan:
        raise ValueError("prepare_run requires a selected_plan.")
    if not selected_milestone:
        raise ValueError("prepare_run requires a selected_milestone.")

    resolved_repo_root = (repo_root or Path.cwd()).resolve()
    timestamp = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
    run_id = make_run_id(timestamp)
    selected_plan_path = Path(selected_plan)
    if not selected_plan_path.is_absolute():
        selected_plan_path = (resolved_repo_root / selected_plan_path).resolve()
    else:
        selected_plan_path = selected_plan_path.resolve()

    plan_slug = slugify_plan_name(selected_plan_path.stem)
    milestone_slug = slugify_milestone_name(str(selected_milestone))
    date_dir = timestamp.strftime("%Y-%m-%d")
    runtime_mode = detect_runtime_mode()
    runtime_root = resolve_runtime_root(resolved_repo_root, runtime_mode)
    run_dir = runtime_root / date_dir / f"{plan_slug}_{milestone_slug}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    normalized_selection = dict(selection)
    normalized_selection["selected_plan"] = str(selected_plan_path)

    resolved_targets_path = write_json(run_dir / "resolved-targets.json", normalized_selection)
    manifest = initialize_manifest(
        run_dir=run_dir,
        selection=normalized_selection,
        repo_root=resolved_repo_root,
        now=timestamp,
    )
    manifest["resolved_targets_path"] = str(resolved_targets_path)
    manifest_path = write_json(run_dir / "manifest.json", manifest)
    manifest["manifest_path"] = str(manifest_path)
    write_json(run_dir / "manifest.json", manifest)
    return manifest


def initialize_manifest(
    run_dir: Path,
    selection: dict[str, Any],
    repo_root: Path,
    now: datetime,
) -> dict[str, Any]:
    """Return the initial manifest for a prepared milestone-audit run."""
    selected_plan_path = Path(selection["selected_plan"]).resolve()
    selected_milestone = str(selection["selected_milestone"])
    plan_slug = slugify_plan_name(selected_plan_path.stem)
    milestone_slug = slugify_milestone_name(selected_milestone)
    created_at = now_utc_isoformat(now)
    durable_root = resolve_durable_root(repo_root)
    runtime_mode = detect_runtime_mode()
    runtime_root = resolve_runtime_root(repo_root, runtime_mode)

    manifest = {
        "run_id": run_dir.name.rsplit("_", maxsplit=1)[-1],
        "created_at": created_at,
        "updated_at": created_at,
        "implementation_version": "v1-phase-7",
        "repo_root": str(repo_root.resolve()),
        "runtime_mode": runtime_mode,
        "runtime_root": str(runtime_root),
        "run_dir": str(run_dir.resolve()),
        "durable_root": str(durable_root),
        "selected_plan": str(selected_plan_path),
        "selected_milestone": selected_milestone,
        "plan_confidence": selection.get("plan_confidence"),
        "milestone_confidence": selection.get("milestone_confidence"),
        "plan_requires_confirmation": selection.get("plan_requires_confirmation"),
        "milestone_requires_confirmation": selection.get("milestone_requires_confirmation"),
        "plan_candidates": selection.get("plan_candidates", []),
        "milestone_candidates": selection.get("milestone_candidates", []),
        "selected_plan_signals": _lookup_selected_signals(
            selection.get("plan_candidates", []),
            match_key="path",
            match_value=str(selected_plan_path),
        ),
        "selected_milestone_signals": _lookup_selected_signals(
            selection.get("milestone_candidates", []),
            match_key="title",
            match_value=selected_milestone,
        ),
        "plan_selection_reason": selection.get("plan_selection_reason"),
        "milestone_selection_reason": selection.get("milestone_selection_reason"),
        "plan_confirmation_reason": selection.get("plan_confirmation_reason"),
        "milestone_confirmation_reason": selection.get("milestone_confirmation_reason"),
        "signals": selection.get("signals", {}),
        "supporting_docs": [],
        "clarification_questions": selection.get("clarification_questions", []),
        "clarification_answers": selection.get("clarification_answers", {}),
        "resolved_targets_path": str((run_dir / "resolved-targets.json").resolve()),
        "generator_input_path": str((run_dir / "generator-input.md").resolve()),
        "supporting_docs_json_path": str((run_dir / "supporting-docs.json").resolve()),
        "generated_prompt_path": str((run_dir / "generated-audit-prompt.md").resolve()),
        "prompt_generation_stdout_log": str((run_dir / "prompt-generation.stdout.log").resolve()),
        "prompt_generation_stderr_log": str((run_dir / "prompt-generation.stderr.log").resolve()),
        "prompt_generation_command": None,
        "prompt_generation_status": None,
        "prompt_generation_started_at": None,
        "prompt_generation_finished_at": None,
        "final_audit_runtime_path": str((run_dir / "final-audit.runtime.md").resolve()),
        "final_audit_stdout_log": str((run_dir / "final-audit.stdout.log").resolve()),
        "final_audit_stderr_log": str((run_dir / "final-audit.stderr.log").resolve()),
        "final_audit_command": None,
        "final_audit_status": None,
        "final_audit_started_at": None,
        "final_audit_finished_at": None,
        "durable_output_path": str(
            canonical_audit_output_path(
                plan_slug=plan_slug,
                milestone_slug=milestone_slug,
                repo_root=repo_root,
            )
        ),
        "overall_status": "initialized",
        "failure_stage": None,
        "failure_logs": {},
        "failure_reason": None,
        "durable_output_written": False,
    }
    return manifest


def update_manifest(manifest_path: Path, updates: dict[str, Any]) -> dict[str, Any]:
    """Update a manifest with top-level keys and refresh `updated_at`."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(updates)
    manifest["updated_at"] = now_utc_isoformat()
    write_json(manifest_path, manifest)
    return manifest


def _lookup_selected_signals(
    candidates: list[dict[str, Any]],
    match_key: str,
    match_value: str,
) -> list[str]:
    """Return the ranking signals attached to the resolved selection."""
    for candidate in candidates:
        if candidate.get(match_key) == match_value:
            return list(candidate.get("signals", []))
    return []


def main(argv: list[str] | None = None) -> int:
    """Run the prepare-run CLI and emit the resulting manifest JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--selection-json", type=Path, required=True)
    args = parser.parse_args(argv)

    selection = json.loads(args.selection_json.read_text(encoding="utf-8"))
    manifest = prepare_run(selection=selection, repo_root=args.repo_root)
    json.dump(manifest, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
