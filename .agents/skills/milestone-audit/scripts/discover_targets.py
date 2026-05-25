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
_SECTION_HEADING_RE = re.compile(r"^#{2,4}\s+(?P<title>.+?)\s*$", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*+]\s+(?P<item>.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class MilestoneHeading:
    """A parsed milestone heading and the markdown span it covers."""

    title: str
    heading_level: int
    line_number: int
    start: int
    end: int


@dataclass(frozen=True)
class ImplementationEvidence:
    """Repo evidence for a numbered milestone derived from `src/` and `tests/`."""

    milestone_number: int
    src_matches: tuple[str, ...]
    test_matches: tuple[str, ...]

    @property
    def has_full_coverage(self) -> bool:
        """Whether both production and test surfaces mention the milestone."""
        return bool(self.src_matches) and bool(self.test_matches)

    @property
    def score(self) -> int:
        """Return the ranking score contribution for this evidence."""
        if self.has_full_coverage:
            return 8
        if self.src_matches or self.test_matches:
            return 3
        return 0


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
    implementation_evidence = _collect_repo_implementation_evidence(resolved_repo_root)
    plan_candidates = find_plan_candidates(
        resolved_repo_root,
        plan_hint=plan_hint,
        git_signals=git_signals,
        audit_paths=audit_paths,
        implementation_evidence=implementation_evidence,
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
            implementation_evidence=implementation_evidence,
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
    implementation_evidence: dict[int, ImplementationEvidence] | None = None,
) -> list[dict[str, Any]]:
    """Return ranked implementation-plan document candidates for the repo."""
    resolved_repo_root = repo_root.resolve()
    resolved_git_signals = git_signals or _collect_git_signals(resolved_repo_root)
    resolved_audit_paths = audit_paths or _list_prior_audit_paths(resolved_repo_root)
    resolved_implementation_evidence = implementation_evidence or _collect_repo_implementation_evidence(
        resolved_repo_root
    )
    normalized_hint = _normalize_search_text(plan_hint or "")
    changed_tokens = _tokens_from_paths(resolved_git_signals.changed_files)
    branch_tokens = _tokens_from_text(resolved_git_signals.branch_name)

    candidates: list[dict[str, Any]] = []
    for plan_path in _iter_plan_documents(resolved_repo_root):
        relative_path = plan_path.relative_to(resolved_repo_root)
        filename = plan_path.name.lower()
        title = _extract_document_title(plan_path)
        milestone_candidates = extract_milestone_candidates(
            plan_path,
            repo_root=resolved_repo_root,
            git_signals=resolved_git_signals,
            implementation_evidence=resolved_implementation_evidence,
        )
        has_milestones = bool(milestone_candidates)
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

        highest_supported_milestone = max(
            (
                int(candidate["milestone_number"])
                for candidate in milestone_candidates
                if candidate.get("has_full_implementation_evidence")
                and candidate.get("milestone_number") is not None
            ),
            default=None,
        )
        implementation_evidence_score = max(
            (int(candidate.get("implementation_evidence_score", 0)) for candidate in milestone_candidates),
            default=0,
        )
        if highest_supported_milestone is not None:
            score += highest_supported_milestone * 5
            signals.append(
                "latest fully evidenced milestone boosts ranking (+"
                f"{highest_supported_milestone * 5}): Milestone {highest_supported_milestone}"
            )
        elif implementation_evidence_score:
            score += implementation_evidence_score
            signals.append(
                "partial implementation evidence boost (+"
                f"{implementation_evidence_score})"
            )

        summary_items = _build_plan_summary_items(
            title=title,
            plan_path=plan_path,
            milestone_candidates=milestone_candidates,
        )
        audit_reason = _build_plan_audit_reason(
            highest_supported_milestone=highest_supported_milestone,
            implementation_evidence_score=implementation_evidence_score,
            exact_hint_match=bool(exact_hint_match),
        )

        candidates.append(
            {
                "path": str(plan_path.resolve()),
                "title": title,
                "picker_label": _compact_plan_label(title, plan_path),
                "summary_items": summary_items,
                "audit_reason": audit_reason,
                "implementation_evidence_score": implementation_evidence_score,
                "highest_supported_milestone": highest_supported_milestone,
                "score": score,
                "signals": signals,
                "exact_hint_match": bool(exact_hint_match),
            }
        )

    candidates.sort(
        key=lambda item: (
            not item["exact_hint_match"],
            -(item.get("highest_supported_milestone") or -1),
            -item.get("implementation_evidence_score", 0),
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
    implementation_evidence: dict[int, ImplementationEvidence] | None = None,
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
    resolved_implementation_evidence = (
        implementation_evidence
        if implementation_evidence is not None
        else (
            _collect_repo_implementation_evidence(resolved_repo_root)
            if resolved_repo_root is not None
            else {}
        )
    )
    changed_tokens = _tokens_from_paths(resolved_git_signals.changed_files)
    branch_tokens = _tokens_from_text(resolved_git_signals.branch_name)
    normalized_hint = _normalize_search_text(milestone_hint or "")
    parsed_headings = _parse_milestone_headings(content)
    highest_fully_evidenced_milestone = max(
        (
            milestone_number
            for milestone_number, evidence in resolved_implementation_evidence.items()
            if evidence.has_full_coverage
        ),
        default=None,
    )

    candidates: list[dict[str, Any]] = []
    for heading in parsed_headings:
        title = heading.title
        heading_level = heading.heading_level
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

        milestone_number = _extract_milestone_number(title)
        evidence = (
            resolved_implementation_evidence.get(milestone_number)
            if milestone_number is not None
            else None
        )
        implementation_evidence_score = evidence.score if evidence is not None else 0
        summary_items = _extract_section_bullets(
            content[heading.start : heading.end],
            "What Gets Implemented",
        )[:3]
        if not summary_items:
            fallback_summary = _fallback_milestone_summary(title)
            if fallback_summary:
                summary_items = [fallback_summary]
        stage_reason = _extract_section_first_sentence(
            content[heading.start : heading.end],
            "Why This Happens At This Stage",
        )
        if evidence is not None and evidence.has_full_coverage:
            score += 6
            signals.append(
                "repo evidence found in src/ and tests (+6): "
                f"{len(evidence.src_matches)} src, {len(evidence.test_matches)} tests"
            )
        elif implementation_evidence_score:
            score += implementation_evidence_score
            signals.append(
                "partial repo evidence found (+"
                f"{implementation_evidence_score})"
            )

        candidates.append(
            {
                "title": title,
                "line_number": heading.line_number,
                "heading_level": heading_level,
                "slug": slugify_milestone_name(title),
                "source_plan": str(plan_path.resolve()),
                "milestone_number": milestone_number,
                "picker_label": _build_milestone_picker_label(title),
                "summary_items": summary_items,
                "stage_reason": stage_reason,
                "implementation_evidence": {
                    "src_matches": list(evidence.src_matches) if evidence is not None else [],
                    "test_matches": list(evidence.test_matches) if evidence is not None else [],
                    "has_full_coverage": bool(evidence and evidence.has_full_coverage),
                },
                "has_full_implementation_evidence": bool(evidence and evidence.has_full_coverage),
                "implementation_evidence_score": implementation_evidence_score,
                "audit_reason": "",
                "score": score,
                "signals": signals,
                "exact_hint_match": bool(exact_hint_match),
            }
        )

    _apply_milestone_audit_reasons(
        candidates,
        highest_fully_evidenced_milestone=highest_fully_evidenced_milestone,
    )
    candidates.sort(key=_milestone_sort_key(highest_fully_evidenced_milestone))
    return candidates


def _milestone_sort_key(
    highest_fully_evidenced_milestone: int | None,
) -> Any:
    """Return the stable sort key for milestone ranking."""

    def _sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        if highest_fully_evidenced_milestone is not None:
            milestone_number = item.get("milestone_number")
            if milestone_number is not None:
                distance = highest_fully_evidenced_milestone - int(milestone_number)
                if 0 <= distance <= 2:
                    return (
                        not item["exact_hint_match"],
                        0,
                        distance,
                        -item.get("implementation_evidence_score", 0),
                        -item["score"],
                        item["line_number"],
                    )
        return (
            not item["exact_hint_match"],
            1,
            -item.get("implementation_evidence_score", 0),
            -item["score"],
            item["line_number"],
        )

    return _sort_key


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


def _parse_milestone_headings(content: str) -> list[MilestoneHeading]:
    """Return milestone headings with markdown spans covering each section."""
    matches = list(_MILESTONE_HEADING_RE.finditer(content))
    headings: list[MilestoneHeading] = []
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        headings.append(
            MilestoneHeading(
                title=match.group("title").strip(),
                heading_level=len(match.group("hashes")),
                line_number=content[:start].count("\n") + 1,
                start=start,
                end=end,
            )
        )
    return headings


def _extract_milestone_number(title: str) -> int | None:
    """Return the numeric milestone identifier when the heading uses that form."""
    match = re.search(r"\bMilestone\s+(?P<number>\d+)\b", title, flags=re.IGNORECASE)
    if not match:
        return None
    return int(match.group("number"))


def _extract_section_bullets(section_text: str, heading_title: str) -> list[str]:
    """Return normalized bullets from a named markdown subsection."""
    body = _extract_named_section(section_text, heading_title)
    if not body:
        return []

    bullets: list[str] = []
    for line in body.splitlines():
        bullet_match = _BULLET_RE.match(line)
        if not bullet_match:
            continue
        item = _compact_text(bullet_match.group("item"))
        if item:
            bullets.append(item.rstrip("."))
    return bullets


def _extract_section_first_sentence(section_text: str, heading_title: str) -> str:
    """Return the first compact sentence from a named markdown subsection."""
    body = _extract_named_section(section_text, heading_title)
    if not body:
        return ""

    paragraphs = [
        _compact_text(line)
        for line in body.splitlines()
        if line.strip() and not _BULLET_RE.match(line)
    ]
    if not paragraphs:
        return ""
    sentence = _SENTENCE_SPLIT_RE.split(paragraphs[0], maxsplit=1)[0].strip()
    return sentence


def _extract_named_section(section_text: str, heading_title: str) -> str:
    """Return the body for a named markdown subsection inside a milestone span."""
    normalized_heading = _normalize_search_text(heading_title)
    matches = list(_SECTION_HEADING_RE.finditer(section_text))
    for index, match in enumerate(matches):
        if _normalize_search_text(match.group("title")) != normalized_heading:
            continue
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(section_text)
        return section_text[start:end].strip()
    return ""


def _compact_text(value: str) -> str:
    """Return a single-line compact form of markdown-derived text."""
    return re.sub(r"\s+", " ", value.strip())


def _fallback_milestone_summary(title: str) -> str:
    """Return a compact fallback summary derived from the milestone title."""
    fallback = re.sub(r"^(?:Milestone|Phase)\s+[A-Za-z0-9]+\s*[:\-]\s*", "", title).strip()
    return fallback.rstrip(".")


def _build_milestone_picker_label(title: str) -> str:
    """Return the short picker label for a milestone candidate.

    Extracts the canonical identifier (e.g. "Milestone 3", "Milestone A",
    "Phase 2") directly from the heading title so the left column reflects
    whatever terminology the plan document actually uses.
    """
    match = re.match(r"^((?:Milestone|Phase)\s+[A-Za-z0-9]+)\b", title, re.IGNORECASE)
    if match:
        return match.group(1)
    return _fallback_milestone_summary(title) or title


def _compact_plan_label(title: str, plan_path: Path) -> str:
    """Return a concise plan label suitable for the picker left column."""
    compact_title = re.sub(r"\bImplementation Plan\b", "", title, flags=re.IGNORECASE).strip()
    compact_title = re.sub(r"\s{2,}", " ", compact_title).strip(" -:")
    if compact_title:
        return compact_title
    return plan_path.stem.replace("-", " ").strip()


def _build_plan_summary_items(
    title: str,
    plan_path: Path,
    milestone_candidates: list[dict[str, Any]],
) -> list[str]:
    """Return short plan summaries derived from the title and best milestone."""
    items: list[str] = []
    title_summary = _compact_plan_label(title, plan_path)
    if title_summary:
        items.append(title_summary)

    best_milestone = next(
        (
            candidate
            for candidate in milestone_candidates
            if candidate.get("has_full_implementation_evidence")
        ),
        milestone_candidates[0] if milestone_candidates else None,
    )
    if best_milestone is not None:
        for item in best_milestone.get("summary_items", []):
            compact_item = _compact_text(str(item)).rstrip(".")
            if compact_item and compact_item not in items:
                items.append(compact_item)
            if len(items) >= 3:
                break
    return items[:3]


def _build_plan_audit_reason(
    *,
    highest_supported_milestone: int | None,
    implementation_evidence_score: int,
    exact_hint_match: bool,
) -> str:
    """Return the compact audit reason shown in the plan picker."""
    if exact_hint_match:
        return "Matches the explicit plan hint."
    if highest_supported_milestone is not None:
        return (
            "Contains the latest implemented milestone with evidence in code/tests."
        )
    if implementation_evidence_score:
        return "Shows partial implementation evidence in code/tests."
    return "Best-ranked plan from title, path, and repo signals."


def _apply_milestone_audit_reasons(
    candidates: list[dict[str, Any]],
    *,
    highest_fully_evidenced_milestone: int | None,
) -> None:
    """Populate compact audit reasons after milestone ranking context is known."""
    for candidate in candidates:
        milestone_number = candidate.get("milestone_number")
        if (
            highest_fully_evidenced_milestone is not None
            and milestone_number == highest_fully_evidenced_milestone
            and candidate.get("has_full_implementation_evidence")
        ):
            candidate["audit_reason"] = "Latest milestone with code+test evidence."
        elif (
            highest_fully_evidenced_milestone is not None
            and milestone_number is not None
            and int(milestone_number) == highest_fully_evidenced_milestone - 1
        ):
            candidate["audit_reason"] = "Previous milestone before the latest implemented slice."
        elif (
            highest_fully_evidenced_milestone is not None
            and milestone_number is not None
            and int(milestone_number) == highest_fully_evidenced_milestone - 2
        ):
            candidate["audit_reason"] = "One milestone earlier for boundary-checking the implemented slice."
        elif candidate.get("has_full_implementation_evidence"):
            candidate["audit_reason"] = "Has evidence in both code and tests."
        elif candidate.get("implementation_evidence_score"):
            candidate["audit_reason"] = "Has partial implementation evidence in code/tests."
        else:
            candidate["audit_reason"] = "Best-ranked fallback from title and repo signals."


def _collect_repo_implementation_evidence(
    repo_root: Path | None,
) -> dict[int, ImplementationEvidence]:
    """Return milestone evidence gathered from `src/` and `tests/` references."""
    if repo_root is None:
        return {}

    evidence_index: dict[int, dict[str, set[str]]] = {}
    for surface_name in ("src", "tests"):
        surface_root = repo_root / surface_name
        if not surface_root.is_dir():
            continue
        for path in surface_root.rglob("*"):
            if not path.is_file():
                continue
            if any(part.startswith(".") for part in path.relative_to(repo_root).parts):
                continue
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            for match in re.finditer(r"\bMilestone\s+(?P<number>\d+)\b", content, flags=re.IGNORECASE):
                milestone_number = int(match.group("number"))
                relative_path = str(path.relative_to(repo_root))
                milestone_entry = evidence_index.setdefault(
                    milestone_number,
                    {"src": set(), "tests": set()},
                )
                milestone_entry[surface_name].add(relative_path)

    return {
        milestone_number: ImplementationEvidence(
            milestone_number=milestone_number,
            src_matches=tuple(sorted(matches["src"])),
            test_matches=tuple(sorted(matches["tests"])),
        )
        for milestone_number, matches in evidence_index.items()
    }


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
