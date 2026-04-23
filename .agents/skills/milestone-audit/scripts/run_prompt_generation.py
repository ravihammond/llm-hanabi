"""Launch the prompt-generation Codex worker for a milestone-audit run.

This script consumes the prepared `generator-input.md` wrapper, executes a
fresh `codex exec` run that writes `generated-audit-prompt.md`, and records the
command, logs, and outcome back into the run manifest.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

try:
    from launcher_profiles import build_codex_exec_command, resolve_launcher_profile
    from common import now_utc_isoformat, read_text, write_text
    from prepare_run import update_manifest
except ModuleNotFoundError:
    _COMMON_SPEC = importlib.util.spec_from_file_location(
        "milestone_audit_common",
        Path(__file__).with_name("common.py"),
    )
    assert _COMMON_SPEC is not None
    assert _COMMON_SPEC.loader is not None
    _COMMON_MODULE = importlib.util.module_from_spec(_COMMON_SPEC)
    _COMMON_SPEC.loader.exec_module(_COMMON_MODULE)
    now_utc_isoformat = _COMMON_MODULE.now_utc_isoformat
    read_text = _COMMON_MODULE.read_text
    write_text = _COMMON_MODULE.write_text

    _LAUNCHER_SPEC = importlib.util.spec_from_file_location(
        "milestone_audit_launcher_profiles",
        Path(__file__).with_name("launcher_profiles.py"),
    )
    assert _LAUNCHER_SPEC is not None
    assert _LAUNCHER_SPEC.loader is not None
    _LAUNCHER_MODULE = importlib.util.module_from_spec(_LAUNCHER_SPEC)
    sys.modules[_LAUNCHER_SPEC.name] = _LAUNCHER_MODULE
    _LAUNCHER_SPEC.loader.exec_module(_LAUNCHER_MODULE)
    build_codex_exec_command = _LAUNCHER_MODULE.build_codex_exec_command
    resolve_launcher_profile = _LAUNCHER_MODULE.resolve_launcher_profile

    _PREPARE_SPEC = importlib.util.spec_from_file_location(
        "milestone_audit_prepare_run",
        Path(__file__).with_name("prepare_run.py"),
    )
    assert _PREPARE_SPEC is not None
    assert _PREPARE_SPEC.loader is not None
    _PREPARE_MODULE = importlib.util.module_from_spec(_PREPARE_SPEC)
    _PREPARE_SPEC.loader.exec_module(_PREPARE_MODULE)
    update_manifest = _PREPARE_MODULE.update_manifest


def build_prompt_generation_command(manifest: dict[str, Any]) -> list[str]:
    """Return the normalized `codex exec` argv for prompt generation.

    Args:
        manifest: Run manifest containing at least `repo_root` and
            `generated_prompt_path`.

    Returns:
        The exact subprocess argv list.

    Raises:
        ValueError: The manifest is missing required command fields.
    """
    repo_root = manifest.get("repo_root")
    generated_prompt_path = manifest.get("generated_prompt_path")
    missing_fields = [
        field_name
        for field_name, value in (
            ("repo_root", repo_root),
            ("generated_prompt_path", generated_prompt_path),
        )
        if not value
    ]
    if missing_fields:
        raise ValueError(
            "build_prompt_generation_command requires manifest fields: "
            + ", ".join(missing_fields)
        )

    profile = resolve_launcher_profile(
        stage_name="prompt_generation",
        sandbox="read-only",
        default_model="gpt-5.4",
        default_reasoning_effort="medium",
    )
    return build_codex_exec_command(
        repo_root=Path(repo_root),
        output_path=Path(generated_prompt_path),
        profile=profile,
    )


def execute_codex_command(
    command: list[str],
    stdin_text: str,
    stdout_log: Path,
    stderr_log: Path,
) -> subprocess.CompletedProcess[str]:
    """Execute a Codex command and persist its stdout and stderr logs.

    Args:
        command: Exact argv list to execute.
        stdin_text: Prompt content piped to Codex via stdin.
        stdout_log: File path that receives the process stdout.
        stderr_log: File path that receives the process stderr.

    Returns:
        The completed subprocess result.
    """
    completed = subprocess.run(
        command,
        input=stdin_text,
        text=True,
        capture_output=True,
        check=False,
    )
    write_text(stdout_log.resolve(), completed.stdout)
    write_text(stderr_log.resolve(), completed.stderr)
    return completed


def run_prompt_generation(manifest_path: Path) -> dict[str, Any]:
    """Execute prompt generation for a prepared milestone-audit run.

    Args:
        manifest_path: Path to the prepared run manifest.

    Returns:
        The updated manifest content.

    Raises:
        ValueError: The manifest is missing required fields.
        RuntimeError: The Codex subprocess fails or the expected output is
            missing or empty.
    """
    resolved_manifest_path = manifest_path.resolve()
    manifest = json.loads(read_text(resolved_manifest_path))
    generator_input_path = manifest.get("generator_input_path")
    generated_prompt_path = manifest.get("generated_prompt_path")
    stdout_log = manifest.get("prompt_generation_stdout_log")
    stderr_log = manifest.get("prompt_generation_stderr_log")
    repo_root = manifest.get("repo_root")

    missing_fields = [
        field_name
        for field_name, value in (
            ("generator_input_path", generator_input_path),
            ("generated_prompt_path", generated_prompt_path),
            ("prompt_generation_stdout_log", stdout_log),
            ("prompt_generation_stderr_log", stderr_log),
            ("repo_root", repo_root),
        )
        if not value
    ]
    if missing_fields:
        raise ValueError(
            "run_prompt_generation requires manifest fields: "
            + ", ".join(missing_fields)
        )

    command = build_prompt_generation_command(manifest)
    update_manifest(
        resolved_manifest_path,
        {
            "prompt_generation_command": command,
            "prompt_generation_status": "running",
            "prompt_generation_started_at": now_utc_isoformat(),
            "prompt_generation_finished_at": None,
        },
    )

    output_path = Path(generated_prompt_path).resolve()
    stdout_log_path = Path(stdout_log).resolve()
    stderr_log_path = Path(stderr_log).resolve()
    completed = execute_codex_command(
        command=command,
        stdin_text=read_text(Path(generator_input_path).resolve()),
        stdout_log=stdout_log_path,
        stderr_log=stderr_log_path,
    )
    failure_reason: str | None = None
    if completed.returncode != 0:
        failure_reason = _build_failure_reason(
            stage="prompt_generation",
            manifest_path=resolved_manifest_path,
            stdout_log=stdout_log_path,
            stderr_log=stderr_log_path,
            detail=f"codex exec returned {completed.returncode}.",
        )
    elif not output_path.is_file():
        failure_reason = _build_failure_reason(
            stage="prompt_generation",
            manifest_path=resolved_manifest_path,
            stdout_log=stdout_log_path,
            stderr_log=stderr_log_path,
            detail="generated prompt output was not created.",
            expected_output_path=output_path,
        )
    elif not read_text(output_path).strip():
        failure_reason = _build_failure_reason(
            stage="prompt_generation",
            manifest_path=resolved_manifest_path,
            stdout_log=stdout_log_path,
            stderr_log=stderr_log_path,
            detail="generated prompt output was empty.",
            expected_output_path=output_path,
        )

    if failure_reason is not None:
        update_manifest(
            resolved_manifest_path,
            {
                "prompt_generation_status": "failed",
                "prompt_generation_finished_at": now_utc_isoformat(),
                "overall_status": "failed",
                "failure_stage": "prompt_generation",
                "failure_logs": {
                    "stdout": str(stdout_log_path),
                    "stderr": str(stderr_log_path),
                },
                "failure_reason": failure_reason,
            },
        )
        raise RuntimeError(failure_reason)

    return update_manifest(
        resolved_manifest_path,
        {
            "prompt_generation_status": "succeeded",
            "prompt_generation_finished_at": now_utc_isoformat(),
            "failure_stage": None,
            "failure_logs": {},
        },
    )


def _build_failure_reason(
    stage: str,
    manifest_path: Path,
    stdout_log: Path,
    stderr_log: Path,
    detail: str,
    expected_output_path: Path | None = None,
) -> str:
    """Return an actionable runtime failure message."""
    message = (
        f"Stage '{stage}' failed. Manifest: {manifest_path}. "
        f"stdout log: {stdout_log}. stderr log: {stderr_log}. {detail}"
    )
    if expected_output_path is not None:
        message += f" Expected output path: {expected_output_path}."
    return message


def main(argv: list[str] | None = None) -> int:
    """Run the prompt-generation launcher CLI and emit the updated manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)

    updated_manifest = run_prompt_generation(args.manifest)
    json.dump(updated_manifest, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
