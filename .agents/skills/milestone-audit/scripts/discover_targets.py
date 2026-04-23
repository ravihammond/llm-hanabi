"""Infer likely implementation-plan and milestone targets for milestone-audit.

This script scans the repository's plan documents, scores likely matches using
transparent additive heuristics, and emits ranked plan and milestone
candidates. The logic is intentionally deterministic and standard-library-only
so that later orchestration phases can rely on it without hidden state.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

try:
    from common import read_text, slugify_milestone_name, slugify_plan_name, write_json
except ModuleNotFoundError:
    _COMMON_SPEC = importlib.util.spec_from_file_location(
        "milestone_audit_common",
        Path(__file__).with_name("common.py"),
    )
    assert _COMMON_SPEC is not None
    assert _COMMON_SPEC.loader is not None
    _COMMON_MODULE = importlib.util.module_from_spec(_COMMON_SPEC)
    _COMMON_SPEC.loader.exec_module(_COMMON_MODULE)
    read_text = _COMMON_MODULE.read_text
    slugify_milestone_name = _COMMON_MODULE.slugify_milestone_name
    slugify_plan_name = _COMMON_MODULE.slugify_plan_name
    write_json = _COMMON_MODULE.write_json


_PLAN_ROOTS = ("agent-docs",)
_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "this",
    "that",
    "phase",
    "milestone",
    "implementation",
    "plan",
}
_MILESTONE_HEADING_RE = re.compile(
    r"^(?P<hashes>#{2,4})\s+(?P<title>(?:Milestone|Phase)\b.+)$",
    re.MULTILINE,
)
_AUTOSELECT_CONFIDENCE_THRESHOLD = 0.85
_AUTOSELECT_SCORE_MARGIN = 2


@dataclass(frozen=True)
class GitSignals:
    """Repository git signals used to boost plan and milestone ranking."""

    branch_name: str
    changed_files: tuple[str, ...]
    errors: tuple[str, ...]


def discover_targets(
    repo_root: Path,
    plan_hint: str | None = None,
    milestone_hint: str | None = None,
    selected_plan: str | None = None,
) -> dict[str, Any]:
    """Return ranked plan and milestone guesses for the current repository.

    Args:
        repo_root: The repository root to scan.
        plan_hint: Optional user-supplied plan hint.
        milestone_hint: Optional user-supplied milestone hint.
        selected_plan: Optional user-confirmed or explicit plan path used to
            force plan resolution before milestone discovery.

    Returns:
        A structured dictionary containing ranked candidates, selected targets,
        confidence values, and the supporting discovery signals.
    """
    resolved_repo_root = repo_root.resolve()
    git_signals = _collect_git_signals(resolved_repo_root)
    audit_paths = _list_prior_audit_paths(resolved_repo_root)
    plan_candidates = find_plan_candidates(
        resolved_repo_root,
        plan_hint=plan_hint,
        git_signals=git_signals,
        audit_paths=audit_paths,
    )
    if selected_plan is not None:
        selected_plan_path = _resolve_selected_plan_path(
            repo_root=resolved_repo_root,
            selected_plan=selected_plan,
            plan_candidates=plan_candidates,
        )
        selected_plan_candidate = _find_candidate_by_path(
            plan_candidates,
            selected_plan_path,
        )
        plan_confidence = 1.0
        plan_decision = {
            "selected": True,
            "selection_reason": "Using the explicit plan selection provided to discovery.",
            "confirmation_reason": None,
        }
    else:
        plan_confidence = _compute_confidence(plan_candidates)
        plan_decision = _evaluate_autoselection(plan_candidates, confidence=plan_confidence)
        selected_plan_candidate = plan_candidates[0] if plan_decision["selected"] else None

    milestone_candidates = []
    if selected_plan_candidate is not None:
        milestone_candidates = extract_milestone_candidates(
            Path(selected_plan_candidate["path"]),
            milestone_hint=milestone_hint,
            repo_root=resolved_repo_root,
            git_signals=git_signals,
        )

    milestone_confidence = _compute_confidence(milestone_candidates)
    milestone_decision = _evaluate_autoselection(
        milestone_candidates,
        confidence=milestone_confidence,
    )

    result = {
        "selected_plan": selected_plan_candidate["path"] if selected_plan_candidate else None,
        "plan_confidence": plan_confidence,
        "plan_requires_confirmation": not plan_decision["selected"],
        "plan_selection_reason": plan_decision["selection_reason"],
        "plan_confirmation_reason": plan_decision["confirmation_reason"],
        "plan_candidates": plan_candidates,
        "selected_milestone": (
            milestone_candidates[0]["title"] if milestone_decision["selected"] else None
        ),
        "milestone_confidence": milestone_confidence,
        "milestone_requires_confirmation": not milestone_decision["selected"],
        "milestone_selection_reason": milestone_decision["selection_reason"],
        "milestone_confirmation_reason": milestone_decision["confirmation_reason"],
        "milestone_candidates": milestone_candidates,
        "signals": {
            "plan_hint": plan_hint,
            "milestone_hint": milestone_hint,
            "selected_plan_input": selected_plan,
            "branch_name": git_signals.branch_name,
            "changed_files": list(git_signals.changed_files),
            "git_errors": list(git_signals.errors),
            "prior_audit_paths": [str(path) for path in audit_paths],
        },
    }
    return result


def find_plan_candidates(
    repo_root: Path,
    plan_hint: str | None = None,
    git_signals: GitSignals | None = None,
    audit_paths: list[Path] | None = None,
) -> list[dict[str, Any]]:
    """Return ranked implementation-plan document candidates for the repo."""
    resolved_repo_root = repo_root.resolve()
    resolved_git_signals = git_signals or _collect_git_signals(resolved_repo_root)
    resolved_audit_paths = audit_paths or _list_prior_audit_paths(resolved_repo_root)
    normalized_hint = _normalize_search_text(plan_hint or "")
    changed_tokens = _tokens_from_paths(resolved_git_signals.changed_files)
    branch_tokens = _tokens_from_text(resolved_git_signals.branch_name)

    candidates: list[dict[str, Any]] = []
    for plan_path in _iter_plan_documents(resolved_repo_root):
        relative_path = plan_path.relative_to(resolved_repo_root)
        filename = plan_path.name.lower()
        title = _extract_document_title(plan_path)
        has_milestones = bool(extract_milestone_candidates(plan_path))
        score = 0
        signals: list[str] = []

        if "implementation-plan" in filename:
            score += 4
            signals.append("filename contains implementation-plan (+4)")
        if relative_path.parts and relative_path.parts[0] == "agent-docs":
            score += 3
            signals.append("path under agent-docs (+3)")
        if has_milestones:
            score += 3
            signals.append("document contains milestone headings (+3)")

        plan_tokens = _tokens_from_text(plan_path.stem)
        exact_hint_match = normalized_hint and (
            normalized_hint == _normalize_search_text(str(relative_path))
            or normalized_hint == _normalize_search_text(plan_path.stem)
            or normalized_hint == _normalize_search_text(title)
        )
        partial_hint_match = normalized_hint and (
            normalized_hint in _normalize_search_text(str(relative_path))
            or normalized_hint in _normalize_search_text(plan_path.stem)
            or normalized_hint in _normalize_search_text(title)
        )
        if exact_hint_match:
            score += 2
            signals.append("plan hint exact match (+2)")
        elif partial_hint_match:
            score += 1
            signals.append("plan hint partial match (+1)")

        if str(relative_path) in resolved_git_signals.changed_files:
            score += 2
            signals.append("git status includes plan file (+2)")

        branch_overlap = sorted(branch_tokens & plan_tokens)
        if branch_overlap:
            score += 2
            signals.append(
                "branch tokens overlap plan stem (+2): " + ", ".join(branch_overlap)
            )

        changed_overlap = sorted(changed_tokens & plan_tokens)
        if changed_overlap:
            score += 1
            signals.append(
                "changed-file tokens overlap plan stem (+1): "
                + ", ".join(changed_overlap)
            )

        plan_slug = slugify_plan_name(plan_path.stem)
        if any(plan_slug in audit_path.name for audit_path in resolved_audit_paths):
            score += 1
            signals.append("prior audit filename contains plan slug (+1)")

        candidates.append(
            {
                "path": str(plan_path.resolve()),
                "title": title,
                "score": score,
                "signals": signals,
                "exact_hint_match": bool(exact_hint_match),
            }
        )

    candidates.sort(
        key=lambda item: (
            not item["exact_hint_match"],
            -item["score"],
            item["path"],
        )
    )
    return candidates


def extract_milestone_candidates(
    plan_path: Path,
    milestone_hint: str | None = None,
    repo_root: Path | None = None,
    git_signals: GitSignals | None = None,
) -> list[dict[str, Any]]:
    """Return ranked milestone headings for a selected implementation plan."""
    try:
        content = read_text(plan_path)
    except FileNotFoundError:
        return []

    resolved_repo_root = repo_root.resolve() if repo_root is not None else None
    resolved_git_signals = (
        git_signals
        if git_signals is not None
        else (_collect_git_signals(resolved_repo_root) if resolved_repo_root else GitSignals("", (), ()))
    )
    changed_tokens = _tokens_from_paths(resolved_git_signals.changed_files)
    branch_tokens = _tokens_from_text(resolved_git_signals.branch_name)
    normalized_hint = _normalize_search_text(milestone_hint or "")

    candidates: list[dict[str, Any]] = []
    for match in _MILESTONE_HEADING_RE.finditer(content):
        title = match.group("title").strip()
        heading_level = len(match.group("hashes"))
        score = 2
        signals: list[str] = []
        signals.append("recognized milestone heading pattern (+2)")

        normalized_title = _normalize_search_text(title)
        exact_hint_match = normalized_hint and normalized_hint == normalized_title
        partial_hint_match = normalized_hint and normalized_hint in normalized_title
        if exact_hint_match:
            score += 4
            signals.append("milestone hint exact match (+4)")
        elif partial_hint_match:
            score += 2
            signals.append("milestone hint partial match (+2)")

        milestone_tokens = _tokens_from_text(title)
        changed_overlap = sorted(changed_tokens & milestone_tokens)
        if changed_overlap:
            score += 2
            signals.append(
                "changed-file tokens overlap milestone heading (+2): "
                + ", ".join(changed_overlap)
            )

        branch_overlap = sorted(branch_tokens & milestone_tokens)
        if branch_overlap:
            score += 2
            signals.append(
                "branch tokens overlap milestone heading (+2): "
                + ", ".join(branch_overlap)
            )

        if heading_level in (2, 3):
            score += 1
            signals.append(f"heading level {heading_level} preferred (+1)")

        if re.search(r"\b(?:\d+|[A-Z])\b", title):
            score += 1
            signals.append("heading contains explicit milestone marker (+1)")

        line_number = content[: match.start()].count("\n") + 1
        candidates.append(
            {
                "title": title,
                "line_number": line_number,
                "heading_level": heading_level,
                "slug": slugify_milestone_name(title),
                "source_plan": str(plan_path.resolve()),
                "score": score,
                "signals": signals,
                "exact_hint_match": bool(exact_hint_match),
            }
        )

    candidates.sort(
        key=lambda item: (
            not item["exact_hint_match"],
            -item["score"],
            item["line_number"],
        )
    )
    return candidates


def _compute_confidence(candidates: list[dict[str, Any]]) -> float:
    """Return a bounded confidence score for ranked candidates."""
    if not candidates:
        return 0.0

    top_score = float(candidates[0]["score"])
    if len(candidates) == 1:
        return round(min(0.99, 0.65 + top_score / 20.0), 3)

    second_score = float(candidates[1]["score"])
    confidence = 0.45 + (top_score - second_score) / 10.0 + top_score / 30.0
    return round(min(0.99, confidence), 3)


def _evaluate_autoselection(
    candidates: list[dict[str, Any]],
    confidence: float | None = None,
) -> dict[str, Any]:
    """Return whether ranked candidates are safe to auto-select."""
    if not candidates:
        return {
            "selected": False,
            "selection_reason": None,
            "confirmation_reason": "No candidates were discovered.",
        }

    resolved_confidence = (
        _compute_confidence(candidates) if confidence is None else confidence
    )
    top_candidate = candidates[0]
    if top_candidate.get("exact_hint_match"):
        return {
            "selected": True,
            "selection_reason": "Auto-selected exact hint match.",
            "confirmation_reason": None,
        }

    if len(candidates) == 1:
        if resolved_confidence >= _AUTOSELECT_CONFIDENCE_THRESHOLD:
            return {
                "selected": True,
                "selection_reason": (
                    "Auto-selected sole candidate with high confidence "
                    f"({resolved_confidence:.3f})."
                ),
                "confirmation_reason": None,
            }
        return {
            "selected": False,
            "selection_reason": None,
            "confirmation_reason": (
                "Only one candidate was found, but confidence "
                f"{resolved_confidence:.3f} is below the auto-select threshold "
                f"{_AUTOSELECT_CONFIDENCE_THRESHOLD:.2f}."
            ),
        }

    second_candidate = candidates[1]
    top_score = int(top_candidate["score"])
    second_score = int(second_candidate["score"])
    score_margin = top_score - second_score
    if top_score == second_score:
        return {
            "selected": False,
            "selection_reason": None,
            "confirmation_reason": (
                "The top two candidates are tied on score, so confirmation is required."
            ),
        }
    if score_margin < _AUTOSELECT_SCORE_MARGIN:
        return {
            "selected": False,
            "selection_reason": None,
            "confirmation_reason": (
                "The top candidate leads by only "
                f"{score_margin} point(s), below the required margin of "
                f"{_AUTOSELECT_SCORE_MARGIN}."
            ),
        }
    if resolved_confidence < _AUTOSELECT_CONFIDENCE_THRESHOLD:
        return {
            "selected": False,
            "selection_reason": None,
            "confirmation_reason": (
                "Confidence "
                f"{resolved_confidence:.3f} is below the auto-select threshold "
                f"{_AUTOSELECT_CONFIDENCE_THRESHOLD:.2f}."
            ),
        }
    return {
        "selected": True,
        "selection_reason": (
            "Auto-selected unique top candidate with score margin "
            f"{score_margin} and confidence {resolved_confidence:.3f}."
        ),
        "confirmation_reason": None,
    }


def _iter_plan_documents(repo_root: Path) -> list[Path]:
    """Return candidate markdown documents from the known plan roots."""
    candidates: list[Path] = []
    for root_name in _PLAN_ROOTS:
        root = repo_root / root_name
        if not root.is_dir():
            continue
        for path in root.rglob("*.md"):
            relative_path = path.relative_to(repo_root)
            if "audits" in relative_path.parts:
                continue
            if any(part.startswith(".") for part in relative_path.parts):
                continue
            candidates.append(path.resolve())
    return sorted(candidates)


def _extract_document_title(plan_path: Path) -> str:
    """Return the first H1 title from a markdown document, if present."""
    content = read_text(plan_path)
    for line in content.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return plan_path.stem.replace("-", " ").strip()


def _collect_git_signals(repo_root: Path | None) -> GitSignals:
    """Return branch and changed-file signals from git when available."""
    if repo_root is None:
        return GitSignals(branch_name="", changed_files=(), errors=("repo root unavailable",))

    errors: list[str] = []
    branch_name = ""
    changed_files: tuple[str, ...] = ()

    try:
        status_result = _run_git_command(repo_root, ["git", "status", "--short"])
    except Exception:
        status_result = None
    if status_result is None:
        errors.append("git status unavailable")
    else:
        changed_files = tuple(_parse_changed_files(status_result))

    try:
        branch_result = _run_git_command(repo_root, ["git", "branch", "--show-current"])
    except Exception:
        branch_result = None
    if branch_result is None:
        errors.append("git branch unavailable")
    else:
        branch_name = branch_result.strip()

    return GitSignals(branch_name=branch_name, changed_files=changed_files, errors=tuple(errors))


def _run_git_command(repo_root: Path, command: list[str]) -> str | None:
    """Run a git command and return stdout, or `None` on failure."""
    try:
        result = subprocess.run(
            command,
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return result.stdout


def _parse_changed_files(status_output: str) -> list[str]:
    """Return repo-relative changed file paths from git status output."""
    changed_files: list[str] = []
    for line in status_output.splitlines():
        if not line:
            continue
        path_text = line[3:].strip()
        if " -> " in path_text:
            path_text = path_text.split(" -> ", maxsplit=1)[1].strip()
        changed_files.append(path_text)
    return changed_files


def _list_prior_audit_paths(repo_root: Path) -> list[Path]:
    """Return existing durable audit markdown paths."""
    audit_root = repo_root / "agent-docs" / "audits"
    if not audit_root.is_dir():
        return []
    return sorted(
        path.resolve()
        for path in audit_root.glob("*.md")
        if path.name != ".gitkeep"
    )


def _resolve_selected_plan_path(
    repo_root: Path,
    selected_plan: str,
    plan_candidates: list[dict[str, Any]],
) -> str:
    """Return an absolute plan path for an explicit selection value."""
    for candidate in plan_candidates:
        if selected_plan == candidate["path"]:
            return candidate["path"]

    selected_plan_path = Path(selected_plan).expanduser()
    if not selected_plan_path.is_absolute():
        selected_plan_path = (repo_root / selected_plan_path).resolve()
    else:
        selected_plan_path = selected_plan_path.resolve()

    if selected_plan_path.is_file() and selected_plan_path.suffix == ".md":
        return str(selected_plan_path)
    raise ValueError(f"Invalid selected_plan: {selected_plan!r}.")


def _find_candidate_by_path(
    plan_candidates: list[dict[str, Any]],
    selected_plan_path: str,
) -> dict[str, Any]:
    """Return the ranked candidate matching the selected plan, if present."""
    for candidate in plan_candidates:
        if candidate["path"] == selected_plan_path:
            return candidate
    return {
        "path": selected_plan_path,
        "title": Path(selected_plan_path).stem.replace("-", " ").strip(),
        "score": 0,
        "signals": ["explicit selected plan path"],
        "exact_hint_match": False,
    }


def _normalize_search_text(value: str) -> str:
    """Normalize free text for exact and substring hint matching."""
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _tokens_from_paths(paths: tuple[str, ...]) -> set[str]:
    """Return significant search tokens extracted from repo-relative paths."""
    tokens: set[str] = set()
    for path in paths:
        tokens |= _tokens_from_text(path)
    return tokens


def _tokens_from_text(value: str) -> set[str]:
    """Return significant lowercase tokens from free text."""
    return {
        token
        for token in re.findall(r"[a-z0-9]+", value.lower())
        if token not in _STOPWORDS
    }


def main(argv: list[str] | None = None) -> int:
    """Run the discovery CLI and emit the ranked candidate JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--plan-hint", type=str, default=None)
    parser.add_argument("--milestone-hint", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    result = discover_targets(
        repo_root=args.repo_root,
        plan_hint=args.plan_hint,
        milestone_hint=args.milestone_hint,
    )
    if args.output is not None:
        write_json(args.output, result)
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
