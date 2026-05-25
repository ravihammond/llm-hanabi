"""Run the target-resolution stage for the milestone-audit skill.

This wrapper keeps the root skill on a single standalone `uv run python ...`
command for target resolution. It combines discovery and selection resolution
without requiring shell-composed orchestration, and it emits either a fully
resolved selection payload or one structured clarification question for the
root thread to pass to `request_user_input`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

try:
    from common import write_json
except ModuleNotFoundError:
    _COMMON_SPEC = importlib.util.spec_from_file_location(
        "milestone_audit_common",
        Path(__file__).with_name("common.py"),
    )
    assert _COMMON_SPEC is not None
    assert _COMMON_SPEC.loader is not None
    _COMMON_MODULE = importlib.util.module_from_spec(_COMMON_SPEC)
    _COMMON_SPEC.loader.exec_module(_COMMON_MODULE)
    write_json = _COMMON_MODULE.write_json

_DISCOVER_SPEC = importlib.util.spec_from_file_location(
    "milestone_audit_discover_targets_resolve_target",
    Path(__file__).with_name("discover_targets.py"),
)
assert _DISCOVER_SPEC is not None
assert _DISCOVER_SPEC.loader is not None
_DISCOVER_MODULE = importlib.util.module_from_spec(_DISCOVER_SPEC)
sys.modules[_DISCOVER_SPEC.name] = _DISCOVER_MODULE
_DISCOVER_SPEC.loader.exec_module(_DISCOVER_MODULE)
discover_targets = _DISCOVER_MODULE.discover_targets

_RESOLVE_SPEC = importlib.util.spec_from_file_location(
    "milestone_audit_resolve_selection_resolve_target",
    Path(__file__).with_name("resolve_selection.py"),
)
assert _RESOLVE_SPEC is not None
assert _RESOLVE_SPEC.loader is not None
_RESOLVE_MODULE = importlib.util.module_from_spec(_RESOLVE_SPEC)
sys.modules[_RESOLVE_SPEC.name] = _RESOLVE_MODULE
_RESOLVE_SPEC.loader.exec_module(_RESOLVE_MODULE)
build_clarification_payload = _RESOLVE_MODULE.build_clarification_payload
resolve_selection = _RESOLVE_MODULE.resolve_selection


def resolve_target(
    repo_root: Path,
    plan_hint: str | None = None,
    milestone_hint: str | None = None,
    selected_plan: str | None = None,
    plan_selection: str | None = None,
    milestone_selection: str | None = None,
    allow_explicit_plan_path: bool = False,
    allow_explicit_milestone: bool = False,
) -> dict[str, Any]:
    """Return the current target-resolution result for milestone-audit.

    Args:
        repo_root: The repository root to inspect.
        plan_hint: Optional initial plan hint from the user's request.
        milestone_hint: Optional initial milestone hint from the user's request.
        selected_plan: Optional explicit plan path from the user's request.
        plan_selection: Optional confirmed plan selection from picker UI or
            explicit initial input.
        milestone_selection: Optional confirmed milestone selection from picker
            UI or explicit initial input.
        allow_explicit_plan_path: Whether to accept a non-candidate plan path.
        allow_explicit_milestone: Whether to accept a non-candidate milestone
            label.

    Returns:
        Either a finalized selection payload or a single-question
        clarification payload.
    """
    discovery = discover_targets(
        repo_root=repo_root,
        plan_hint=plan_hint,
        milestone_hint=milestone_hint,
        selected_plan=selected_plan,
    )
    if plan_selection is None and milestone_selection is None:
        return build_clarification_payload(discovery)

    return resolve_selection(
        discovery=discovery,
        plan_selection=plan_selection,
        milestone_selection=milestone_selection,
        allow_explicit_plan_path=allow_explicit_plan_path,
        allow_explicit_milestone=allow_explicit_milestone,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the target-resolution CLI and emit JSON to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--plan-hint", type=str, default=None)
    parser.add_argument("--milestone-hint", type=str, default=None)
    parser.add_argument("--selected-plan", type=str, default=None)
    parser.add_argument("--plan-selection", type=str, default=None)
    parser.add_argument("--milestone-selection", type=str, default=None)
    parser.add_argument("--allow-explicit-plan-path", action="store_true")
    parser.add_argument("--allow-explicit-milestone", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    result = resolve_target(
        repo_root=args.repo_root,
        plan_hint=args.plan_hint,
        milestone_hint=args.milestone_hint,
        selected_plan=args.selected_plan,
        plan_selection=args.plan_selection,
        milestone_selection=args.milestone_selection,
        allow_explicit_plan_path=args.allow_explicit_plan_path,
        allow_explicit_milestone=args.allow_explicit_milestone,
    )
    if args.output is not None:
        write_json(args.output, result)
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
