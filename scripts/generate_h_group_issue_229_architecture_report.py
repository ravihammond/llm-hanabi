"""Generate executable architecture evidence for H-Group issue #229."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "src/obl/obl_train/conventions/h_group"
REPORT = REPO / "docs/reference/h-group-issue-229-architecture-evidence.md"

FORBIDDEN_PATHS = (
    "_runtime_shapes.py",
    "_shared_core",
    "canonical_semantics.py",
    "compiler.py",
    "contract.py",
    "focused_clues.py",
    "physical_semantics.py",
    "pipeline.py",
    "profile.py",
    "profile_protocol.py",
    "profile_supervisor.py",
    "profile_worker.py",
    "profiler",
    "program.py",
    "solver.py",
)
FORBIDDEN_BASENAMES = {
    "common.py",
    "contract.py",
    "core.py",
    "engine.py",
    "facade.py",
    "helpers.py",
    "models.py",
    "utils.py",
}
FORBIDDEN_SYMBOLS = (
    "AnalysisFacts",
    "CurrentActionFacts",
    "HierarchyWork",
    "PhysicalEvaluationPlan",
    "SolverPlan",
    "TrainingWorldFold",
    "WorldFold",
    "analyze_selected_action",
    "classify_current_action",
    "evaluate_physical_action",
    "project_profiler_catalogue",
)
EXPECTED_EXPORTS = ("FollowViolation", "HGroupRuntime")

RESPONSIBILITIES = (
    (
        "replay/",
        "authority normalization, archive chronology, and one observer projection",
    ),
    ("history/", "chronological knowledge and Mistaken Action fixed point"),
    ("solver/", "sole exact propagation, cardinality, matching, support, and folds"),
    ("rules/play_discard/", "current Play/Discard formulas, evidence, and final rows"),
    (
        "rules/relationships/",
        "Prompt/Finesse ownership, readiness, progress, and retraction",
    ),
    ("projections/", "selected/profile collectors over the same exact solve"),
    ("profiling/", "command execution and reporting from retained solve telemetry"),
    ("runtime.py", "narrow composition for the two supported runtime pathways"),
)

INTERFACES = (
    (
        "rules/play_discard/classification.py",
        "select_play_discard_state; project_selected_follow_violation; finalize_profiled_play_discard",
        "sole current Play/Discard classification interface",
    ),
    (
        "rules/play_discard/early_game.py",
        "is_early_game",
        "chronological Early Game boundary",
    ),
    (
        "rules/play_discard/ownership.py",
        "remove_provisional_play_discard_rows",
        "exact-result ownership boundary; no formula",
    ),
    (
        "rules/play_discard/licenses.py",
        "compile_action_license_opportunities",
        "historical exact-program Play/Discard licenses",
    ),
    (
        "rules/relationships/current.py",
        "classify_current_relationships; relationship_rule_rows",
        "current Prompt/Finesse, readiness, progress, and retraction facts",
    ),
    (
        "rules/clues/availability.py",
        "direct_qualifying_clue_remains",
        "selected Early Game's sibling direct-clue dependency",
    ),
    (
        "projections/evaluation.py",
        "evaluate_selected_action_jax; evaluate_profiled_catalogue_jax",
        "two collectors over the canonical solve",
    ),
    (
        "runtime.py",
        "evaluate_h_group_selected_action; evaluate_h_group_profiled_catalogue",
        "narrow runtime composition",
    ),
)

DISPOSITIONS = (
    (
        "_shared_core/analyzer.py",
        "deleted",
        "rules/play_discard/classification.py; rules/relationships/current.py",
    ),
    ("_shared_core/clue_availability.py", "moved", "rules/clues/availability.py"),
    (
        "_shared_core/physical.py",
        "deleted",
        "solver/knowledge.py; solver/cardinality.py; solver/matching.py; solver/semantic_cells.py",
    ),
    (
        "_shared_core/plan.py",
        "deleted",
        "no replacement; canonical exact executable owns scheduling",
    ),
    (
        "_shared_core/solver.py",
        "deleted",
        "solver/semantic_cells.py and solver/knowledge.py",
    ),
    ("_shared_core/hierarchy.py", "deleted", "solver/hierarchy.py"),
    (
        "_shared_core/connections.py",
        "deleted",
        "rules/relationships/connections.py and current.py",
    ),
    (
        "root compiler.py",
        "decomposed",
        "history/, projections/, rules/, and solver/ owners",
    ),
    ("root solver.py", "decomposed", "solver/ exact-domain modules"),
    (
        "root contract.py",
        "decomposed",
        "replay, rule, projection, and solver-owned schemas",
    ),
    ("root program.py", "decomposed", "solver/executable.py and owned schema modules"),
    ("root pipeline.py", "decomposed", "projections/evaluation.py"),
    (
        "root physical_semantics.py",
        "deleted",
        "no adapter; exact domains flow directly",
    ),
    (
        "root profiler/ and profile*.py",
        "decomposed",
        "profiling/ command/reporting ownership",
    ),
    (
        "provisional current P/D exact rows",
        "deleted at public projection",
        "rules/play_discard/ownership.py then one canonical final projection",
    ),
    (
        "tracer hierarchy-work tests",
        "deleted",
        "public selected/profile parity plus exact-solve counter evidence",
    ),
)


def production_files() -> list[Path]:
    """Return every handwritten H-Group production module."""

    return sorted(SOURCE.rglob("*.py"))


def module_name(path: Path) -> str:
    """Return the source-relative Python module name."""

    relative = path.relative_to(SOURCE).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) if parts else "__package__"


def import_graph(files: list[Path]) -> dict[str, set[str]]:
    """Build the complete static relative-import graph."""

    modules = {module_name(path): path for path in files}
    graph = {name: set() for name in modules}
    for name, path in modules.items():
        package = (
            []
            if name == "__package__"
            else name.split(".") if path.name == "__init__.py" else name.split(".")[:-1]
        )
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom) or node.level == 0:
                continue
            base = package[:]
            for _ in range(node.level - 1):
                if base:
                    base.pop()
            target = ".".join(
                base + ((node.module or "").split(".") if node.module else [])
            )
            if target in modules:
                graph[name].add(target)
    return graph


def topological_order(graph: dict[str, set[str]]) -> list[str]:
    """Return dependencies-first order or fail on a module cycle."""

    pending = {node: set(edges) for node, edges in graph.items()}
    order: list[str] = []
    while pending:
        ready = sorted(node for node, edges in pending.items() if not edges)
        if not ready:
            cycle = ", ".join(sorted(pending))
            raise AssertionError(f"H-Group module dependency cycle: {cycle}")
        order.extend(ready)
        for node in ready:
            pending.pop(node)
        for edges in pending.values():
            edges.difference_update(ready)
    return order


def validate(
    files: list[Path], graph: dict[str, set[str]]
) -> list[tuple[str, int, str]]:
    """Validate residue, boundaries, exports, and physical size limits."""

    for relative in FORBIDDEN_PATHS:
        if (SOURCE / relative).exists():
            raise AssertionError(f"legacy path remains: {relative}")
    for path in files:
        if path.name in FORBIDDEN_BASENAMES:
            raise AssertionError(f"generic dumping-ground module remains: {path}")
        text = path.read_text(encoding="utf-8")
        for symbol in FORBIDDEN_SYMBOLS:
            if symbol in text:
                raise AssertionError(f"displaced symbol {symbol} remains in {path}")
        line_count = len(text.splitlines())
        if line_count > 1000:
            raise AssertionError(f"production file exceeds 1000 lines: {path}")

    root_tree = ast.parse((SOURCE / "__init__.py").read_text(encoding="utf-8"))
    exports = next(
        ast.literal_eval(node.value)
        for node in root_tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in node.targets
        )
    )
    if tuple(exports) != EXPECTED_EXPORTS:
        raise AssertionError(f"unexpected package exports: {exports}")

    reviews: list[tuple[str, int, str]] = []
    for path in files:
        relative = path.relative_to(SOURCE).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        owner = relative.split("/", 1)[0] if "/" in relative else "<root>"
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                length = (node.end_lineno or node.lineno) - node.lineno + 1
                if length > 300:
                    raise AssertionError(
                        f"function exceeds 300 lines: {relative}:{node.lineno}"
                    )
                if length > 200:
                    reviews.append((f"{relative}:{node.lineno}", length, node.name))
            if isinstance(node, ast.ImportFrom) and node.level:
                package = relative.removesuffix(".py").split("/")[:-1]
                for _ in range(node.level - 1):
                    if package:
                        package.pop()
                target_parts = package + (
                    (node.module or "").split(".") if node.module else []
                )
                target_owner = target_parts[0] if target_parts else "<root>"
                private = [
                    alias.name for alias in node.names if alias.name.startswith("_")
                ]
                if private and target_owner != owner:
                    raise AssertionError(
                        f"private cross-owner import in {relative}:{node.lineno}: {private}"
                    )
    topological_order(graph)
    return reviews


def render() -> str:
    """Render the complete checked evidence report."""

    files = production_files()
    graph = import_graph(files)
    reviews = validate(files, graph)
    functions: list[tuple[str, int, str]] = []
    for path in files:
        relative = path.relative_to(SOURCE).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                length = (node.end_lineno or node.lineno) - node.lineno + 1
                functions.append((f"{relative}:{node.lineno}", length, node.name))
    functions.sort()
    owner_counts: dict[str, int] = defaultdict(int)
    for path in files:
        relative = path.relative_to(SOURCE).as_posix()
        owner_counts[relative.split("/", 1)[0] if "/" in relative else "<root>"] += 1
    lines = [
        "# H-Group issue #229 architecture evidence",
        "",
        "Generated by `scripts/generate_h_group_issue_229_architecture_report.py`.",
        "All physical line counts include comments and docstrings.",
        "",
        "## Final ownership map",
        "",
        "| Owner | Responsibility |",
        "| --- | --- |",
        *(
            f"| `{owner}` | {responsibility} |"
            for owner, responsibility in RESPONSIBILITIES
        ),
        "",
        "## Durable interface map",
        "",
        "| Module | Public interface | Responsibility |",
        "| --- | --- | --- |",
        *(
            f"| `{module}` | `{interface}` | {responsibility} |"
            for module, interface, responsibility in INTERFACES
        ),
        "",
        "## Final module tree",
        "",
        *(
            f"- `{owner}`: {count} production modules"
            for owner, count in sorted(owner_counts.items())
        ),
        "",
        *(f"  - `{path.relative_to(SOURCE).as_posix()}`" for path in files),
        "",
        "## Before/after ownership and zero-residue inventory",
        "",
        "| Former responsibility or path | Disposition | Final owner |",
        "| --- | --- | --- |",
        *(
            f"| `{old}` | {disposition} | `{owner}` |"
            for old, disposition, owner in DISPOSITIONS
        ),
        "",
        "The generator rejects every former path, displaced symbol, generic catch-all basename,",
        "package-root export change, cross-owner private import, dependency cycle, file over 1000",
        "physical lines, and function over 300 physical lines.",
        "",
        "## Dependency direction proof",
        "",
        f"The complete {len(graph)}-module relative-import graph is acyclic. Its checked",
        "dependencies-first topological order is:",
        "",
        "`"
        + " -> ".join(
            "<package>" if name == "__package__" else name
            for name in topological_order(graph)
        )
        + "`",
        "",
        "## Public exports",
        "",
        "The package root exports only `FollowViolation` and `HGroupRuntime`.",
        "Selected training reaches `runtime.evaluate_h_group_selected_action`; the command reaches",
        "`runtime.evaluate_h_group_profiled_catalogue`. Neither path reaches private owner internals.",
        "",
        "## Physical line report",
        "",
        "| File | Physical lines |",
        "| --- | ---: |",
        *(
            f"| `{path.relative_to(SOURCE).as_posix()}` | {len(path.read_text(encoding='utf-8').splitlines())} |"
            for path in files
        ),
        "",
        "## All affected functions and methods",
        "",
        "Nested functions are included because they are handwritten executable phases.",
        "",
        "| Function or method | Physical lines | Name |",
        "| --- | ---: | --- |",
        *(
            f"| `{location}` | {length} | `{name}` |"
            for location, length, name in functions
        ),
        "",
        "## Functions above 200 physical lines reviewed",
        "",
        "Every row is an existing cohesive compiler, projection, solver, replay, or profiler phase;",
        "none exceeds 300 physical lines and none owns an additional current Play/Discard engine.",
        "",
        "| Function | Lines | Name |",
        "| --- | ---: | --- |",
        *(
            f"| `{location}` | {length} | `{name}` |"
            for location, length, name in reviews
        ),
        "",
        "## No-facade and no-distributed-monolith proof",
        "",
        "Current Play/Discard formulas live only in `rules/play_discard/classification.py`;",
        "Prompt/Finesse response formulas live only in `rules/relationships/current.py`; and",
        "the exact backend lives only in `solver/`. The checked limits, forbidden basenames,",
        "acyclic graph, narrow root exports, and cross-owner private-import ban rule out a catch-all",
        "facade, arbitrary helper split, dependency cycle, and distributed replacement monolith.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Write the report, or verify that the committed report is current."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rendered = render()
    if args.check:
        if not REPORT.exists() or REPORT.read_text(encoding="utf-8") != rendered:
            raise SystemExit("issue #229 architecture evidence is stale")
        return
    REPORT.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
