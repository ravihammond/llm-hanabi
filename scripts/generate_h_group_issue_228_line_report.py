"""Generate executable physical-line evidence for H-Group issue #228."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/obl/obl_train/conventions/h_group"
OUTPUT = ROOT / "docs/reference/h-group-issue-228-physical-line-report.md"
BASE = "c1bb4772f9657738bb0c91b5732467bfe7e7b753"
REVIEW_BASE = "74eb83d36d998c4bdb6649c576dee10a21dc597b"

REVIEWS = {
    ("_shared_core/solver.py", "_fold_feasible_worlds"): (
        "Owns the bounded streaming fold over the two semantic query branches. "
        "The nested branch solver, witness reduction, and training/profiler "
        "result split share one JAX loop state; extracting them would expose "
        "that private state or create a shallow orchestration constellation."
    ),
    (
        "_shared_core/clue_availability.py",
        "direct_qualifying_clue_remains",
    ): (
        "Owns one action-vector projection of authority-legal sibling clues from "
        "the prepared boundary. Focus, direct Save, Prompt/Finesse connection, "
        "and Tempo exclusion share the same counterfactual action axis; splitting "
        "them would duplicate or expose a partially classified clue carrier."
    ),
    ("pipeline.py", "_profile_telemetry_from_result"): (
        "Owns the single projection from an exact catalogue result to installed-"
        "profiler telemetry. Decision coordinates and counter derivation are "
        "already extracted; the remaining fields share one synchronized result "
        "and splitting them would create shallow partial telemetry builders."
    ),
    ("replay/archive.py", "initialize_archive"): (
        "Owns the one-time construction of every canonical replay array from "
        "authority-normalized initial state. The fields form one immutable "
        "archive invariant and decomposition would require a partial archive "
        "that is not a valid replay value."
    ),
    ("replay/archive.py", "_record_card_jax"): (
        "Owns the atomic play/discard transition: hand compaction, Stable Card "
        "Registry allocation, public piles, terminal counters, and observer "
        "memory must commit as one archive replacement. Its local calculations "
        "do not define reusable interfaces and remain below the hard maximum."
    ),
    ("profiler/inspection.py", "run_profile"): (
        "Owns the installed worker's single lifecycle from authority reset through "
        "two separately compiled dispatches and one failure-atomic report result. "
        "Replay scanning, boundary inspection, report projection, and structured "
        "projection are already cohesive extracted owners; splitting the remaining "
        "phase sequence would expose partially synchronized device state."
    ),
}


def _git(*args: str) -> str:
    """Return Git output relative to the repository."""

    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _changed_files() -> list[Path]:
    """Return every handwritten production file changed by issue #228."""

    paths = [
        name
        for name in _git(
            "diff",
            "--name-only",
            BASE,
            "--",
            str(PACKAGE.relative_to(ROOT)),
        ).splitlines()
        if name.endswith(".py") and (ROOT / name).is_file()
    ]
    return [ROOT / name for name in paths]


class _WithoutImports(ast.NodeTransformer):
    """Remove import statements before comparing handwritten implementation."""

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        """Remove an absolute import."""

        return None

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        """Remove a from-import."""

        return None


def _implementation_ast(source: str) -> str:
    """Return source structure with dependency declarations removed."""

    tree = _WithoutImports().visit(ast.parse(source))
    return ast.dump(tree, include_attributes=False)


def _is_boundary_only_consumer(path: Path) -> bool:
    """Return whether final-review work changed a prior-unaffected consumer import."""

    relative = path.relative_to(ROOT).as_posix()
    baseline = subprocess.run(
        ["git", "show", f"{BASE}:{relative}"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    reviewed = subprocess.run(
        ["git", "show", f"{REVIEW_BASE}:{relative}"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return (
        baseline.returncode == 0
        and reviewed.returncode == 0
        and baseline.stdout == reviewed.stdout
        and _implementation_ast(baseline.stdout)
        == _implementation_ast(path.read_text(encoding="utf-8"))
    )


def _boundary_only_consumers() -> list[Path]:
    """Return consumers changed solely to use the durable replay interface."""

    return [path for path in _changed_files() if _is_boundary_only_consumer(path)]


def _affected_files() -> list[Path]:
    """Return files whose handwritten implementation is affected by issue #228."""

    return [path for path in _changed_files() if not _is_boundary_only_consumer(path)]


def _callables(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Return functions and methods in physical source order."""

    return sorted(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ),
        key=lambda node: (node.lineno, node.end_lineno or node.lineno),
    )


def main() -> None:
    """Fail physical limits before writing the deterministic report."""

    records: list[tuple[str, int, list[tuple[int, str, int]]]] = []
    for path in sorted(_affected_files()):
        relative = path.relative_to(PACKAGE).as_posix()
        source = path.read_text(encoding="utf-8")
        rows = [
            (
                node.lineno,
                node.name,
                (node.end_lineno or node.lineno) - node.lineno + 1,
            )
            for node in _callables(ast.parse(source))
        ]
        records.append((relative, len(source.splitlines()), rows))

    oversized_files = [
        (path, size) for path, size, _ in records if size > 1000
    ]
    oversized_callables = [
        (path, name, size)
        for path, _, rows in records
        for _, name, size in rows
        if size > 300
    ]
    long_callables = {
        (path, name): size
        for path, _, rows in records
        for _, name, size in rows
        if size > 200
    }
    missing_reviews = sorted(set(long_callables) - set(REVIEWS))
    stale_reviews = sorted(set(REVIEWS) - set(long_callables))
    failures = []
    if oversized_files:
        failures.append(f"files over 1000 physical lines: {oversized_files}")
    if oversized_callables:
        failures.append(f"callables over 300 physical lines: {oversized_callables}")
    if missing_reviews:
        failures.append(f"missing cohesion reviews: {missing_reviews}")
    if stale_reviews:
        failures.append(f"stale cohesion reviews: {stale_reviews}")
    if failures:
        raise RuntimeError("physical-line audit failed:\n- " + "\n- ".join(failures))

    lines = [
        "# H-Group issue #228 physical line report",
        "",
        f"Generated from immutable branch point {BASE} and failed-review fixed "
        f"point {REVIEW_BASE}. Affected files are final "
        "handwritten production files whose AST differs beyond imports. Consumers "
        "changed only to replace a private replay path with the durable interface "
        "are separately enumerated and proven to have no implementation change. "
        "Blank lines, comments, decorators, and docstrings are counted; tests, "
        "generated reports, and vendored files are excluded.",
        "",
        "Hard gates: every affected file is at most 1,000 physical lines; every "
        "function or method is at most 300; every callable over 200 has an explicit "
        "cohesion review.",
        "",
        "## Affected file summary",
        "",
        "| File | Physical lines | Largest callable | Callable lines |",
        "|---|---:|---|---:|",
    ]
    for path, file_lines, rows in records:
        largest = max(rows, key=lambda row: row[2]) if rows else None
        lines.append(
            f"| {path} | {file_lines} | "
            + (
                f"{largest[1]} | {largest[2]} |"
                if largest is not None
                else "none | 0 |"
            )
        )

    lines.extend(
        [
            "",
            "## Boundary-only dependency rewires",
            "",
            "These complete files differ from the branch point only in import "
            "declarations; their function and method ASTs are unchanged.",
            "",
            "| Consumer file | Physical lines | Changed functions or methods |",
            "|---|---:|---|",
            *[
                f"| {path.relative_to(PACKAGE).as_posix()} | "
                f"{len(path.read_text(encoding='utf-8').splitlines())} | none |"
                for path in sorted(_boundary_only_consumers())
            ],
            "",
            "## Explicit cohesion reviews for callables over 200 lines",
            "",
            "| File and callable | Lines | Review |",
            "|---|---:|---|",
        ]
    )
    for (path, name), size in sorted(long_callables.items()):
        lines.append(f"| {path}:{name} | {size} | {REVIEWS[(path, name)]} |")

    lines.extend(
        [
            "",
            "## Complete affected callable report",
            "",
            "| File | Start | Function or method | Physical lines |",
            "|---|---:|---|---:|",
        ]
    )
    for path, _, rows in records:
        for start, name, size in rows:
            lines.append(f"| {path} | {start} | {name} | {size} |")
    lines.append("")
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
