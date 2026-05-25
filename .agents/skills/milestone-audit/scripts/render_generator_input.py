"""Render the prompt-generation wrapper for a milestone-audit run.

This script resolves supporting documents from the selected implementation plan,
writes the supporting-doc manifest used by later phases, and renders the
runtime wrapper that preserves the canonical prompt assets verbatim while
adding run-specific context.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any

try:
    from common import read_text, write_json, write_text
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
    read_text = _COMMON_MODULE.read_text
    write_json = _COMMON_MODULE.write_json
    write_text = _COMMON_MODULE.write_text

    _PREPARE_SPEC = importlib.util.spec_from_file_location(
        "milestone_audit_prepare_run",
        Path(__file__).with_name("prepare_run.py"),
    )
    assert _PREPARE_SPEC is not None
    assert _PREPARE_SPEC.loader is not None
    _PREPARE_MODULE = importlib.util.module_from_spec(_PREPARE_SPEC)
    _PREPARE_SPEC.loader.exec_module(_PREPARE_MODULE)
    update_manifest = _PREPARE_MODULE.update_manifest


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
_FALLBACK_DOC_KEYWORDS = {
    "overview",
    "prompt",
    "finesse",
    "chop",
    "save",
    "focus",
    "interpretation",
    "principle",
}
_SIBLING_DOC_KEYWORDS = {"audit", "architecture", "design", "replacement", "spec"}
_MARKDOWN_LINK_RE = re.compile(r"\[[^]]+\]\((?P<target>[^)]+\.md)\)")
_MARKDOWN_PATH_RE = re.compile(r"(?P<target>(?:agent-docs|docs)/[A-Za-z0-9_./\-]+\.md)")


def render_generator_input(
    manifest_path: Path,
    focus: str | None = None,
) -> dict[str, Any]:
    """Render `supporting-docs.json` and `generator-input.md` for a run.

    Args:
        manifest_path: The prepared run manifest from Phase 3.
        focus: Optional extra audit focus to include in the runtime context.

    Returns:
        The updated manifest content.

    Raises:
        ValueError: The manifest is missing required selection or path fields.
    """
    manifest = json.loads(read_text(manifest_path))
    selected_plan = manifest.get("selected_plan")
    selected_milestone = manifest.get("selected_milestone")
    repo_root = manifest.get("repo_root")
    run_dir = manifest.get("run_dir")
    supporting_docs_json_path = manifest.get("supporting_docs_json_path")
    generator_input_path = manifest.get("generator_input_path")
    durable_output_path = manifest.get("durable_output_path")

    missing_fields = [
        field_name
        for field_name, value in (
            ("selected_plan", selected_plan),
            ("selected_milestone", selected_milestone),
            ("repo_root", repo_root),
            ("run_dir", run_dir),
            ("supporting_docs_json_path", supporting_docs_json_path),
            ("generator_input_path", generator_input_path),
            ("durable_output_path", durable_output_path),
        )
        if not value
    ]
    if missing_fields:
        raise ValueError(
            "render_generator_input requires manifest fields: "
            + ", ".join(missing_fields)
        )

    resolved_repo_root = Path(repo_root).resolve()
    resolved_plan_path = Path(selected_plan).resolve()
    resolved_run_dir = Path(run_dir).resolve()
    instruction_paths = _resolve_repo_instruction_paths(
        repo_root=resolved_repo_root,
        selected_plan=resolved_plan_path,
    )
    supporting_docs = resolve_supporting_docs(
        plan_path=resolved_plan_path,
        repo_root=resolved_repo_root,
        milestone=str(selected_milestone),
    )

    supporting_docs_payload = {
        "repo_instruction_paths": [str(path) for path in instruction_paths],
        "supporting_docs": supporting_docs,
        "selection": {
            "selected_plan": str(resolved_plan_path),
            "selected_milestone": str(selected_milestone),
            "optional_focus": focus,
        },
    }
    write_json(Path(supporting_docs_json_path), supporting_docs_payload)

    generic_prompt = read_text(_asset_path("generic-audit-prompt-template.md"))
    generator_prompt = read_text(_asset_path("original-codex-facing-prompt.md"))
    runtime_context = {
        "repo_root": str(resolved_repo_root),
        "repo_instruction_paths": [str(path) for path in instruction_paths],
        "selected_plan": str(resolved_plan_path),
        "selected_milestone": str(selected_milestone),
        "supporting_docs": supporting_docs,
        "optional_focus": focus,
        "audit_output_path": str(Path(durable_output_path).resolve()),
    }
    generator_input = build_generator_input(
        context=runtime_context,
        generic_prompt=generic_prompt,
        generator_prompt=generator_prompt,
    )
    write_text(Path(generator_input_path), generator_input)

    updated_manifest = update_manifest(
        manifest_path=manifest_path,
        updates={"supporting_docs": supporting_docs},
    )
    return updated_manifest


def resolve_supporting_docs(
    plan_path: Path,
    repo_root: Path,
    milestone: str,
) -> list[str]:
    """Resolve a bounded ordered list of supporting markdown docs.

    Args:
        plan_path: The selected implementation plan path.
        repo_root: Repository root used to resolve repo-relative references.
        milestone: The selected milestone label.

    Returns:
        Ordered absolute supporting-doc paths, excluding repo instruction files.
    """
    resolved_repo_root = repo_root.resolve()
    resolved_plan_path = plan_path.resolve()
    content = read_text(resolved_plan_path)
    milestone_tokens = _tokens_from_text(milestone)
    plan_tokens = _tokens_from_text(resolved_plan_path.stem)

    docs: list[Path] = []
    seen: set[Path] = set()

    def add_doc(candidate: Path) -> None:
        resolved_candidate = candidate.resolve()
        if resolved_candidate == resolved_plan_path:
            return
        if not resolved_candidate.is_file():
            return
        if resolved_candidate.suffix != ".md":
            return
        try:
            relative_path = resolved_candidate.relative_to(resolved_repo_root)
        except ValueError:
            return
        if relative_path.parts[:2] == ("agent-docs", "audits"):
            return
        if resolved_candidate in seen:
            return
        seen.add(resolved_candidate)
        docs.append(resolved_candidate)

    for referenced_path in _extract_explicit_markdown_paths(
        plan_content=content,
        repo_root=resolved_repo_root,
    ):
        add_doc(referenced_path)

    sibling_candidates: list[tuple[int, Path]] = []
    for sibling_path in sorted(resolved_plan_path.parent.glob("*.md")):
        if sibling_path.resolve() == resolved_plan_path:
            continue
        sibling_score = 0
        sibling_tokens = _tokens_from_text(sibling_path.stem)
        if sibling_tokens & plan_tokens:
            sibling_score += 3
        if sibling_tokens & milestone_tokens:
            sibling_score += 2
        if any(keyword in sibling_path.stem.lower() for keyword in _SIBLING_DOC_KEYWORDS):
            sibling_score += 1
        if sibling_score > 0:
            sibling_candidates.append((sibling_score, sibling_path.resolve()))

    for _, sibling_path in sorted(
        sibling_candidates,
        key=lambda item: (-item[0], str(item[1])),
    )[:2]:
        add_doc(sibling_path)

    fallback_candidates: list[tuple[int, Path]] = []
    docs_root = resolved_repo_root / "docs"
    if docs_root.is_dir():
        for doc_path in sorted(docs_root.rglob("*.md")):
            resolved_doc_path = doc_path.resolve()
            if resolved_doc_path in seen:
                continue
            if resolved_doc_path.name == "python-docstrings.md":
                continue
            doc_score = 0
            doc_tokens = _tokens_from_text(resolved_doc_path.stem)
            parent_tokens = _tokens_from_text("/".join(resolved_doc_path.relative_to(docs_root).parts[:-1]))
            if doc_tokens & milestone_tokens:
                doc_score += 3
            if parent_tokens & plan_tokens:
                doc_score += 2
            if any(keyword in resolved_doc_path.stem.lower() for keyword in _FALLBACK_DOC_KEYWORDS):
                doc_score += 1
            if doc_score > 0:
                fallback_candidates.append((doc_score, resolved_doc_path))

    non_instruction_cap = 8
    remaining_capacity = max(0, non_instruction_cap - len(docs))
    for _, fallback_path in sorted(
        fallback_candidates,
        key=lambda item: (-item[0], str(item[1])),
    )[: min(5, remaining_capacity)]:
        add_doc(fallback_path)

    return [str(path) for path in docs[:non_instruction_cap]]


def build_generator_input(
    context: dict[str, Any],
    generic_prompt: str,
    generator_prompt: str,
) -> str:
    """Build the runtime wrapper markdown for prompt generation."""
    optional_focus = context["optional_focus"] if context["optional_focus"] else "None"
    supporting_docs = context["supporting_docs"]
    prompt_variables = {
        "IMPLEMENTATION_PLAN_PATH": context["selected_plan"],
        "MILESTONE_SELECTION": context["selected_milestone"],
        "AUDIT_OUTPUT_PATH": context["audit_output_path"],
    }

    lines = [
        "# Runtime Context",
        f"- Repo root: `{context['repo_root']}`",
        "- Repo instruction paths:",
    ]
    lines.extend(f"  - `{path}`" for path in context["repo_instruction_paths"])
    lines.extend(
        [
            f"- Selected implementation plan: `{context['selected_plan']}`",
            f"- Selected milestone: `{context['selected_milestone']}`",
            f"- Audit output path: `{context['audit_output_path']}`",
            f"- Optional focus: {optional_focus}",
            "",
            "# Supporting Docs",
        ]
    )
    if supporting_docs:
        lines.extend(
            f"{index}. `{path}`"
            for index, path in enumerate(supporting_docs, start=1)
        )
    else:
        lines.append("1. None")

    lines.extend(
        [
            "",
            "# Canonical Generic Audit Prompt Template (Verbatim)",
            "",
            generic_prompt.rstrip("\n"),
            "",
            "# Resolved Prompt Variables",
            "",
            "Use these concrete values anywhere the stored prompt assets reference placeholders.",
            "",
        ]
    )
    lines.extend(
        f"- `{{{{{key}}}}}` => `{value}`"
        for key, value in prompt_variables.items()
    )
    lines.extend(
        [
            "",
            "# Canonical Codex-Facing Prompt (Verbatim)",
            "",
            generator_prompt.rstrip("\n"),
            "",
            "# Execution Instruction",
            "",
            "Use the runtime context values and supporting docs above to generate the milestone-specific audit prompt.",
            "Do not rewrite or modify the stored canonical prompt assets.",
            "Output only the finished prompt in Markdown.",
            "",
        ]
    )
    return "\n".join(lines)


def _resolve_repo_instruction_paths(
    repo_root: Path,
    selected_plan: Path,
) -> list[Path]:
    """Return `AGENTS.md` files on the ancestry from repo root to the plan."""
    resolved_repo_root = repo_root.resolve()
    resolved_plan_path = selected_plan.resolve()
    search_dir = resolved_plan_path.parent
    instruction_paths: list[Path] = []

    current = search_dir
    while True:
        agent_path = current / "AGENTS.md"
        if agent_path.is_file():
            instruction_paths.append(agent_path.resolve())
        if current == resolved_repo_root:
            break
        if resolved_repo_root not in current.parents:
            break
        current = current.parent

    return list(reversed(instruction_paths))


def _extract_explicit_markdown_paths(
    plan_content: str,
    repo_root: Path,
) -> list[Path]:
    """Extract existing markdown references from links or inline path mentions."""
    paths: list[Path] = []
    seen: set[Path] = set()
    matches = [
        (match.start(), match.group("target"))
        for match in _MARKDOWN_LINK_RE.finditer(plan_content)
    ]
    matches.extend(
        (match.start(), match.group("target"))
        for match in _MARKDOWN_PATH_RE.finditer(plan_content)
    )

    for _, raw_target in sorted(matches, key=lambda item: item[0]):
        candidate = _resolve_repo_markdown_path(raw_target, repo_root)
        if candidate is not None and candidate not in seen:
            seen.add(candidate)
            paths.append(candidate)

    return paths


def _resolve_repo_markdown_path(raw_path: str, repo_root: Path) -> Path | None:
    """Resolve a repo-relative markdown path if it exists within the repo."""
    clean_path = raw_path.strip().strip("`").strip()
    relative_path = Path(clean_path)
    if relative_path.is_absolute():
        return None
    resolved_path = (repo_root / relative_path).resolve()
    try:
        resolved_path.relative_to(repo_root.resolve())
    except ValueError:
        return None
    if resolved_path.suffix != ".md" or not resolved_path.is_file():
        return None
    return resolved_path


def _tokens_from_text(value: str) -> set[str]:
    """Return lowercase alphanumeric tokens minus common stopwords."""
    return {
        token
        for token in re.findall(r"[a-z0-9]+", value.lower())
        if token not in _STOPWORDS
    }


def _asset_path(filename: str) -> Path:
    """Return the absolute path to a bundled prompt asset."""
    return Path(__file__).resolve().parent.parent / "assets" / filename


def main(argv: list[str] | None = None) -> int:
    """Run the Phase 4 CLI and emit the updated manifest JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--focus", type=str, default=None)
    args = parser.parse_args(argv)

    updated_manifest = render_generator_input(
        manifest_path=args.manifest,
        focus=args.focus,
    )
    json.dump(updated_manifest, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
