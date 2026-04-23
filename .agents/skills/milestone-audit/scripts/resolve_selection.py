"""Resolve or clarify milestone-audit target selection.

This script bridges discovery and run preparation. It turns ranked discovery
results into either a finalized selection payload or a deterministic
clarification payload that the root skill can use for native picker UI or
plain-text fallback prompts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

try:
    from common import detect_repo_root, write_json
except ModuleNotFoundError:
    _COMMON_SPEC = importlib.util.spec_from_file_location(
        "milestone_audit_common",
        Path(__file__).with_name("common.py"),
    )
    assert _COMMON_SPEC is not None
    assert _COMMON_SPEC.loader is not None
    _COMMON_MODULE = importlib.util.module_from_spec(_COMMON_SPEC)
    _COMMON_SPEC.loader.exec_module(_COMMON_MODULE)
    detect_repo_root = _COMMON_MODULE.detect_repo_root
    write_json = _COMMON_MODULE.write_json

_DISCOVER_SPEC = importlib.util.spec_from_file_location(
    "milestone_audit_discover_targets",
    Path(__file__).with_name("discover_targets.py"),
)
assert _DISCOVER_SPEC is not None
assert _DISCOVER_SPEC.loader is not None
_DISCOVER_MODULE = importlib.util.module_from_spec(_DISCOVER_SPEC)
sys.modules[_DISCOVER_SPEC.name] = _DISCOVER_MODULE
_DISCOVER_SPEC.loader.exec_module(_DISCOVER_MODULE)
discover_targets = _DISCOVER_MODULE.discover_targets


def build_clarification_payload(discovery: dict[str, Any]) -> dict[str, Any]:
    """Return deterministic clarification questions for unresolved targets.

    Args:
        discovery: Ranked discovery output from `discover_targets.py`.

    Returns:
        A clarification payload containing zero or one question.
    """
    if discovery.get("plan_requires_confirmation"):
        question = _build_plan_question(discovery)
    elif discovery.get("milestone_requires_confirmation"):
        question = _build_milestone_question(discovery)
    else:
        question = None

    return {
        "needs_clarification": question is not None,
        "questions": [question] if question is not None else [],
        "resolved_selection": None if question is not None else _finalize_selection(discovery),
    }


def resolve_selection(
    discovery: dict[str, Any],
    plan_selection: str | None = None,
    milestone_selection: str | None = None,
) -> dict[str, Any]:
    """Resolve discovery output into a finalized selection when possible.

    Args:
        discovery: Ranked discovery output from `discover_targets.py`.
        plan_selection: Optional user-confirmed plan selection.
        milestone_selection: Optional user-confirmed milestone selection.

    Returns:
        Either a finalized selection payload suitable for
        `prepare_run.prepare_run()` or a second-stage clarification payload
        when a chosen plan still leaves milestone selection unresolved.

    Raises:
        ValueError: A required selection is missing or invalid.
    """
    resolved_discovery = discovery
    if discovery.get("plan_requires_confirmation"):
        if not plan_selection:
            raise ValueError("resolve_selection requires a plan selection.")
        resolved_discovery = _resolve_plan_then_rediscover(
            discovery=discovery,
            plan_selection=plan_selection,
        )
        if resolved_discovery.get("milestone_requires_confirmation") and not milestone_selection:
            return build_clarification_payload(resolved_discovery)
    elif discovery.get("milestone_requires_confirmation") and not milestone_selection:
        raise ValueError("resolve_selection requires a milestone selection.")

    selection = _finalize_selection(
        resolved_discovery,
        plan_selection=plan_selection,
        milestone_selection=milestone_selection,
    )

    if not selection.get("selected_plan"):
        raise ValueError("resolve_selection could not determine a selected_plan.")
    if not selection.get("selected_milestone"):
        raise ValueError("resolve_selection could not determine a selected_milestone.")
    return selection


def format_numbered_choices(question: dict[str, Any]) -> str:
    """Return the plain-text fallback rendering for one clarification question."""
    lines = [question["reason"], question["prompt"]]
    for index, option in enumerate(question["options"], start=1):
        suffix = " (recommended)" if option["value"] == question["recommended_value"] else ""
        lines.append(f"{index}. {option['label']}{suffix}")
        lines.append(f"   {option['description']}")
    lines.append(f"{len(question['options']) + 1}. Other")
    lines.append("   Reply with a number or a custom value.")
    return "\n".join(lines)


def _finalize_selection(
    discovery: dict[str, Any],
    plan_selection: str | None = None,
    milestone_selection: str | None = None,
) -> dict[str, Any]:
    """Return a prepare-run-compatible selection payload."""
    resolved_plan = _resolve_plan_selection(discovery, plan_selection)
    resolved_milestone = _resolve_milestone_selection(discovery, milestone_selection)
    selection = dict(discovery)
    selection["selected_plan"] = resolved_plan
    selection["selected_milestone"] = resolved_milestone
    selection["plan_requires_confirmation"] = False
    selection["milestone_requires_confirmation"] = False
    selection["selected_plan_signals"] = _selected_candidate_signals(
        discovery.get("plan_candidates", []),
        key="path",
        value=resolved_plan,
    )
    selection["selected_milestone_signals"] = _selected_candidate_signals(
        discovery.get("milestone_candidates", []),
        key="title",
        value=resolved_milestone,
    )
    selection["clarification_questions"] = list(discovery.get("clarification_questions", []))
    clarification_answers = dict(discovery.get("clarification_answers", {}))
    clarification_answers["plan_selection"] = resolved_plan
    clarification_answers["milestone_selection"] = (
        milestone_selection if milestone_selection else resolved_milestone
    )
    selection["clarification_answers"] = clarification_answers
    return selection


def _build_plan_question(discovery: dict[str, Any]) -> dict[str, Any]:
    """Return the deterministic plan-clarification question."""
    plan_candidates = discovery.get("plan_candidates", [])[:4]
    if not plan_candidates:
        raise ValueError("build_clarification_payload requires plan candidates.")

    options = [
        {
            "label": candidate.get("title") or Path(candidate["path"]).stem,
            "value": candidate["path"],
            "description": candidate["path"],
        }
        for candidate in plan_candidates
    ]
    question = {
        "id": "plan_selection",
        "kind": "plan",
        "reason": discovery.get("plan_confirmation_reason")
        or "The current plan selection needs confirmation.",
        "prompt": "Which implementation plan should milestone-audit use?",
        "options": options,
        "recommended_value": options[0]["value"],
    }
    question["fallback_text"] = format_numbered_choices(question)
    return question


def _build_milestone_question(discovery: dict[str, Any]) -> dict[str, Any]:
    """Return the deterministic milestone-clarification question."""
    milestone_candidates = discovery.get("milestone_candidates", [])[:4]
    if not milestone_candidates:
        selected_plan = discovery.get("selected_plan") or "the selected implementation plan"
        question = {
            "id": "milestone_selection",
            "kind": "milestone",
            "reason": discovery.get("milestone_confirmation_reason")
            or "No milestone headings matched, so a manual milestone label is required.",
            "prompt": "Which milestone should milestone-audit use?",
            "options": [
                {
                    "label": "Enter a custom milestone",
                    "value": "__custom__",
                    "description": f"No milestone candidates were found in {selected_plan}.",
                }
            ],
            "recommended_value": "__custom__",
        }
        question["fallback_text"] = format_numbered_choices(question)
        return question

    options = [
        {
            "label": candidate["title"],
            "value": candidate["title"],
            "description": (
                f"Line {candidate['line_number']} in {Path(candidate['source_plan']).name}"
            ),
        }
        for candidate in milestone_candidates
    ]
    question = {
        "id": "milestone_selection",
        "kind": "milestone",
        "reason": discovery.get("milestone_confirmation_reason")
        or "The current milestone selection needs confirmation.",
        "prompt": "Which milestone should milestone-audit use?",
        "options": options,
        "recommended_value": options[0]["value"],
    }
    question["fallback_text"] = format_numbered_choices(question)
    return question


def _resolve_plan_selection(discovery: dict[str, Any], plan_selection: str | None) -> str | None:
    """Resolve a plan selection into an absolute markdown path."""
    if not plan_selection:
        selected_plan = discovery.get("selected_plan")
        return str(Path(selected_plan).resolve()) if selected_plan else None

    plan_candidates = discovery.get("plan_candidates", [])
    for candidate in plan_candidates:
        if plan_selection == candidate["path"]:
            return str(Path(candidate["path"]).resolve())

    selection_path = Path(plan_selection).expanduser()
    if not selection_path.is_absolute():
        repo_root = _infer_repo_root(discovery)
        selection_path = (repo_root / selection_path).resolve()
    else:
        selection_path = selection_path.resolve()

    if selection_path.is_file() and selection_path.suffix == ".md":
        return str(selection_path)
    raise ValueError(f"Invalid plan selection: {plan_selection!r}.")


def _resolve_plan_then_rediscover(
    discovery: dict[str, Any],
    plan_selection: str,
) -> dict[str, Any]:
    """Re-run milestone discovery after the user chooses a specific plan."""
    resolved_plan = _resolve_plan_selection(discovery, plan_selection)
    if resolved_plan is None:
        raise ValueError("resolve_selection could not determine a selected_plan.")

    repo_root = _infer_repo_root(discovery)
    signals = discovery.get("signals", {})
    rediscovered = discover_targets(
        repo_root=repo_root,
        plan_hint=signals.get("plan_hint"),
        milestone_hint=signals.get("milestone_hint"),
        selected_plan=resolved_plan,
    )
    rediscovered["clarification_questions"] = [
        _build_plan_question(discovery),
    ]
    rediscovered["clarification_answers"] = {
        "plan_selection": resolved_plan,
    }
    return rediscovered


def _resolve_milestone_selection(
    discovery: dict[str, Any],
    milestone_selection: str | None,
) -> str | None:
    """Resolve a milestone selection into the final milestone string."""
    if not milestone_selection:
        return discovery.get("selected_milestone")

    milestone_candidates = discovery.get("milestone_candidates", [])
    candidate_titles = {candidate["title"] for candidate in milestone_candidates}
    if milestone_selection in candidate_titles:
        return milestone_selection

    if milestone_selection.strip():
        return milestone_selection.strip()
    raise ValueError("Invalid milestone selection: empty string.")


def _infer_repo_root(discovery: dict[str, Any]) -> Path:
    """Infer the repo root from discovered plan paths."""
    selected_plan = discovery.get("selected_plan")
    if selected_plan:
        return detect_repo_root(Path(selected_plan))

    for candidate in discovery.get("plan_candidates", []):
        candidate_path = candidate.get("path")
        if candidate_path:
            return detect_repo_root(Path(candidate_path))
    return detect_repo_root()


def _selected_candidate_signals(
    candidates: list[dict[str, Any]],
    key: str,
    value: str | None,
) -> list[str]:
    """Return signals for the resolved selection when it matches a candidate."""
    if value is None:
        return []
    for candidate in candidates:
        if candidate.get(key) == value:
            return list(candidate.get("signals", []))
    return []


def main(argv: list[str] | None = None) -> int:
    """Run the resolution CLI and emit selection or clarification JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery-json", type=Path, required=True)
    parser.add_argument("--plan-selection", type=str, default=None)
    parser.add_argument("--milestone-selection", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    discovery = json.loads(args.discovery_json.read_text(encoding="utf-8"))
    if args.plan_selection is None and args.milestone_selection is None:
        result = build_clarification_payload(discovery)
    else:
        result = resolve_selection(
            discovery=discovery,
            plan_selection=args.plan_selection,
            milestone_selection=args.milestone_selection,
        )

    if args.output is not None:
        write_json(args.output, result)
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
