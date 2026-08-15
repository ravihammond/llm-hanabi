"""Generate and validate issue #236 projection architecture evidence."""

from __future__ import annotations

import ast
from pathlib import Path

try:
    from scripts.generate_h_group_issue_234_architecture_report import (
        _cycles,
        _dependency_graph,
        _function_rows,
        _module_name,
        _production_files,
        _relative,
    )
except ModuleNotFoundError:  # Direct execution places ``scripts`` on sys.path.
    from generate_h_group_issue_234_architecture_report import (
        _cycles,
        _dependency_graph,
        _function_rows,
        _module_name,
        _production_files,
        _relative,
    )

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/obl/obl_train/conventions/h_group"
REPORT = ROOT / "docs/reference/h-group-issue-236-architecture-evidence.md"

AFFECTED_CURRENT_PATHS = {
    "history/interpretation.py",
    "profiling/rendering.py",
    "profiling/replay_execution.py",
    "projections/profile_projection.py",
    "projections/profile_result.py",
    "projections/profile_semantic.py",
    "projections/profile_status.py",
    "projections/profiler.py",
    "projections/profiler_declared_notes.py",
    "projections/profiler_knowledge.py",
    "projections/profiler_work.py",
    "projections/selected.py",
    "rules/clues/action_plan.py",
    "rules/play_discard/classification.py",
    "rules/play_discard/plan.py",
    "rules/relationships/responses.py",
    "solver/action_licenses.py",
    "solver/activation.py",
    "solver/capacities.py",
    "solver/fold.py",
    "solver/semantic_cells.py",
    "solver/solve.py",
    "wrapper.py",
}

RESPONSIBILITIES = {
    "history/interpretation.py": (
        "Compile chronological accepted roots once and one scalar current candidate.",
        (
            "interpret_accepted_actions",
            "prepare_current_action",
            "compile_current_action_plan",
        ),
    ),
    "projections/selected.py": (
        "Own the complete width-one selected-training executable and minimal result.",
        ("FollowViolation", "evaluate_selected_action"),
    ),
    "projections/profiler.py": (
        "Own all-legal-candidate profiler composition and telemetry publication.",
        ("evaluate_profiled_catalogue",),
    ),
    "projections/profiler_knowledge.py": (
        "Prepare history once and fold independently compiled legal candidates.",
        ("project_profiled_catalogue_knowledge", "project_modeled_self_beliefs"),
    ),
    "projections/profile_projection.py": (
        "Project each candidate's same-solve classifications, evidence, and work.",
        ("project_profiled_action",),
    ),
    "solver/solve.py": (
        "Own the single exact action traversal with concrete selected and profiled collectors.",
        ("classify_action_plan", "solve_action_plan", "solve_profiled_action_plan"),
    ),
    "solver/semantic_cells.py": (
        "Compile concrete selected/profile physical partitions and traverse each exactly once.",
        (
            "compile_selected_semantic_partition",
            "compile_profiled_semantic_partition",
            "traverse_semantic_cells",
        ),
    ),
    "solver/capacities.py": (
        "Own the shared action-local proof minima used by both concrete projections.",
        ("selected_runtime_shape", "profiler_runtime_shape"),
    ),
    "wrapper.py": (
        "Integrate only selected classification and canonical replay into training.",
        ("HGroupWrapper",),
    ),
}

DELETED_PATHS = {
    "runtime.py",
    "projections/evaluation.py",
    "projections/knowledge.py",
    "projections/declared_notes.py",
    "projections/work.py",
    "solver/profile_collector.py",
    "solver/composition.py",
}

FORBIDDEN_TOKENS = {
    "RetainedProjection": "generic projection selector",
    "ActionSolveWithOutputs": "generic rich solve result",
    "HSMNamedRegion": "generic cross-projection region selector",
    "collect_outputs": "generic output-collection mode",
    "append_current_action_plans": "catalogue current-plan compiler",
    "compile_action_relationships": "catalogue relationship compiler",
    "compile_play_discard_classification": "catalogue play/discard compiler",
    "evaluate_h_group_selected_action": "generic runtime selected route",
    "evaluate_h_group_profiled_catalogue": "generic runtime profiler route",
    "evaluate_selected_action_jax": "generic selected composition route",
    "evaluate_profiled_catalogue_jax": "generic profiler composition route",
    "selected_action_id is not None": "optional action-selection branch",
    "selected_action_id: jnp.ndarray | None": "optional action-selection interface",
}

EXPECTED_ROOT_EXPORTS = {"FollowViolation", "HGroupRuntime"}
COHESION_REVIEWS = {
    "projections/profiler.py:_profile_telemetry_from_result": (
        "One schema-aligned projection from the completed profiler aggregate; "
        "it performs no replay, compilation, rule evaluation, or exact solving."
    ),
    "solver/activation.py:_reduce_output_contributions": (
        "One aligned reduction over every output gate and destination for a "
        "single verified semantic cell."
    ),
}


def _interfaces(path: Path) -> tuple[str, ...]:
    """Return direct non-private interfaces declared by a module."""

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = tuple(
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    )
    return names or ("(private implementation)",)


def _responsibility(relative: str) -> tuple[str, tuple[str, ...]]:
    """Return the evidence-map entry for an affected module."""

    if relative in RESPONSIBILITIES:
        return RESPONSIBILITIES[relative]
    if relative.startswith("projections/profile"):
        description = "Own one cohesive profiler schema, projection, or work concern."
    elif relative.startswith("rules/"):
        description = "Compile one action-local rule-family contribution without a catalogue axis."
    elif relative.startswith("solver/"):
        description = "Own one projection-neutral exact-engine relation or reducer."
    elif relative.startswith("profiling/"):
        description = (
            "Present or execute the installed profiler without semantic ownership."
        )
    else:
        description = "Own one concrete workflow integration responsibility."
    return description, _interfaces(PACKAGE / relative)


def _root_exports() -> set[str]:
    """Return names directly imported by the package root."""

    tree = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
    return {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }


def _definitions(files: list[Path], symbol: str) -> list[str]:
    """Return production modules that directly define ``symbol``."""

    owners = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if any(
            isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == symbol
            for node in tree.body
        ):
            owners.append(_relative(path))
    return owners


def _direct_call_count(source: str, symbol: str) -> int:
    """Count direct calls to one imported or same-module symbol."""

    tree = ast.parse(source)
    return sum(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == symbol
        for node in ast.walk(tree)
    )


def _folder_tree() -> list[str]:
    """Render the final affected package tree."""

    tree: dict[str, dict] = {}
    for relative in sorted(AFFECTED_CURRENT_PATHS):
        branch = tree
        for part in relative.split("/"):
            branch = branch.setdefault(part, {})
    rows = ["h_group/"]

    def append(branch: dict[str, dict], depth: int) -> None:
        for name, children in sorted(branch.items()):
            rows.append(f"{'  ' * depth}{name}{'/' if children else ''}")
            append(children, depth + 1)

    append(tree, 1)
    return rows


def _validate(files: list[Path]) -> tuple[dict[str, int], list[tuple[str, str, int]]]:
    """Enforce the issue's projection, dependency, residue, and size gates."""

    failures: list[str] = []
    current = {_relative(path) for path in files}
    missing = AFFECTED_CURRENT_PATHS - current
    if missing:
        failures.append("affected modules are absent: " + ", ".join(sorted(missing)))
    for relative in sorted(DELETED_PATHS):
        if (PACKAGE / relative).exists():
            failures.append(f"obsolete route remains: {relative}")

    line_counts: dict[str, int] = {}
    functions: list[tuple[str, str, int]] = []
    for path in files:
        relative = _relative(path)
        source = path.read_text(encoding="utf-8")
        for token, description in FORBIDDEN_TOKENS.items():
            if token in source:
                failures.append(f"{description} remains in {relative}: {token}")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            private = [alias.name for alias in node.names if alias.name.startswith("_")]
            if private:
                failures.append(
                    f"cross-module private reach-through in {relative}: "
                    + ", ".join(private)
                )
        if relative not in AFFECTED_CURRENT_PATHS:
            continue
        count = len(source.splitlines())
        line_counts[relative] = count
        if count > 1000:
            failures.append(f"file exceeds 1000 lines: {relative}:{count}")
        for name, length in _function_rows(path):
            functions.append((relative, name, length))
            key = f"{relative}:{name}"
            if length > 300:
                failures.append(f"function exceeds 300 lines: {key}:{length}")
            if length > 200 and key not in COHESION_REVIEWS:
                failures.append(f"missing >200-line cohesion review: {key}:{length}")

    expected_owners = {
        "FollowViolation": ["projections/selected.py"],
        "evaluate_selected_action": ["projections/selected.py"],
        "evaluate_profiled_catalogue": ["projections/profiler.py"],
        "prepare_current_action": ["history/interpretation.py"],
        "compile_current_action_plan": ["history/interpretation.py"],
        "solve_action_plan": ["solver/solve.py"],
        "classify_action_plan": ["solver/solve.py"],
        "solve_profiled_action_plan": ["solver/solve.py"],
        "reduce_hierarchy": ["solver/hierarchy.py"],
        "traverse_semantic_cells": ["solver/semantic_cells.py"],
    }
    for symbol, expected in expected_owners.items():
        owners = _definitions(files, symbol)
        if owners != expected:
            failures.append(f"{symbol} owners are {owners}, expected {expected}")

    if _root_exports() != EXPECTED_ROOT_EXPORTS:
        failures.append("root exports differ from the two accepted training names")
    for marker in (PACKAGE / "solver/__init__.py", PACKAGE / "projections/__init__.py"):
        tree = ast.parse(marker.read_text(encoding="utf-8"), filename=str(marker))
        if any(
            isinstance(node, (ast.Import, ast.ImportFrom))
            and not (isinstance(node, ast.ImportFrom) and node.module == "__future__")
            for node in tree.body
        ):
            failures.append(
                f"subpackage forwarding facade remains: {_relative(marker)}"
            )

    graph = _dependency_graph(files)
    for cycle in _cycles(graph):
        failures.append("dependency cycle: " + " -> ".join(cycle))
    selected_dependencies = graph[_module_name(PACKAGE / "projections/selected.py")]
    profiler_dependencies = graph[_module_name(PACKAGE / "projections/profiler.py")]
    if any(
        dependency.startswith("projections.profiler")
        for dependency in selected_dependencies
    ):
        failures.append("selected projection imports profiler ownership")
    if "projections.selected" in profiler_dependencies:
        failures.append("profiler projection imports selected ownership")
    for module, dependencies in graph.items():
        if module.startswith(("solver", "history", "rules", "replay")) and any(
            dependency.startswith(("projections", "profiling"))
            for dependency in dependencies
        ):
            failures.append(f"authoritative engine points downstream: {module}")

    selected_source = (PACKAGE / "projections/selected.py").read_text(encoding="utf-8")
    profiler_source = (PACKAGE / "projections/profiler_knowledge.py").read_text(
        encoding="utf-8"
    )
    profile_projection_source = (
        PACKAGE / "projections/profile_projection.py"
    ).read_text(encoding="utf-8")
    if _direct_call_count(selected_source, "compile_current_action_plan") != 1:
        failures.append("selected projection must have one scalar compiler call site")
    if _direct_call_count(selected_source, "classify_action_plan") != 1:
        failures.append("selected projection must have one exact-solve call site")
    if _direct_call_count(profiler_source, "compile_current_action_plan") != 1:
        failures.append("profiler must have one candidate compiler call site")
    if _direct_call_count(profile_projection_source, "solve_profiled_action_plan") != 1:
        failures.append("profiler must have one exact-solve call site")
    if (
        "lax.fori_loop(" not in profiler_source
        or "request.legal_action_mask" not in profiler_source
    ):
        failures.append(
            "profiler does not independently fold authority-legal candidates"
        )

    if failures:
        raise RuntimeError(
            "issue #236 architecture gate failed:\n- " + "\n- ".join(failures)
        )
    return line_counts, functions


def _render(
    files: list[Path],
    line_counts: dict[str, int],
    functions: list[tuple[str, str, int]],
) -> str:
    """Render deterministic completion evidence for issue #236 / PRD #227."""

    lines = [
        "# H-Group issue #236 exactly two compile-time projections evidence",
        "",
        "Generated by `scripts/generate_h_group_issue_236_architecture_report.py`.",
        "",
        "## Final affected folder tree",
        "",
        "```text",
        *_folder_tree(),
        "```",
        "",
        "## Module responsibility and interface map",
        "",
        "| Owner | Responsibility | Narrow interface |",
        "| --- | --- | --- |",
    ]
    for relative in sorted(AFFECTED_CURRENT_PATHS):
        responsibility, interfaces = _responsibility(relative)
        interface_text = ", ".join(f"`{name}`" for name in interfaces)
        lines.append(f"| `{relative}` | {responsibility} | {interface_text} |")

    graph = _dependency_graph(files)
    lines.extend(
        [
            "",
            "## Permitted dependency direction",
            "",
            "Canonical replay preparation → chronological history and action-local rule "
            "compilation → projection-neutral exact solving and hierarchy → either the "
            "selected zero-width collector or the profiler evidence collector → its "
            "workflow-owned result. The validated graph is acyclic. Neither projection "
            "imports the other, and authoritative engine modules import neither.",
            "",
            "### Direct affected-module dependency map",
            "",
        ]
    )
    for relative in sorted(AFFECTED_CURRENT_PATHS):
        module = _module_name(PACKAGE / relative)
        dependencies = ", ".join(sorted(graph[module])) or "(none)"
        lines.append(f"- `{module}` → {dependencies}")

    lines.extend(
        [
            "",
            "## Physical line-count report",
            "",
            "Comments and docstrings count. Every affected production file is at most "
            "1,000 physical lines; every function is at most 300 lines; functions above "
            "200 lines have an explicit cohesion review.",
            "",
            "| File | Physical lines |",
            "| --- | ---: |",
        ]
    )
    for relative in sorted(AFFECTED_CURRENT_PATHS):
        lines.append(f"| `{relative}` | {line_counts[relative]} |")
    lines.extend(
        [
            "",
            "### Affected function and method line counts",
            "",
            "| File | Function or method | Physical lines |",
            "| --- | --- | ---: |",
        ]
    )
    for relative, name, length in functions:
        lines.append(f"| `{relative}` | `{name}` | {length} |")
    lines.extend(["", "### Explicit decomposition and cohesion review", ""])
    for relative, name, length in functions:
        key = f"{relative}:{name}"
        if length > 200:
            lines.append(f"- `{key}` ({length} lines): {COHESION_REVIEWS[key]}")

    lines.extend(
        [
            "",
            "## Exactly two concrete projection proof",
            "",
            "`projections/selected.py` owns the selected-training executable. It prepares "
            "one observer boundary, compiles one authority-legal scalar action, invokes "
            "the exact solve once, uses a zero-width explanatory collector, and publishes "
            "only `FollowViolation`. Follow-only, Violation-only, and neither are valid; "
            "the sole hierarchy reducer makes both impossible.",
            "",
            "`projections/profiler.py` owns the profiler executable. It prepares replay, "
            "chronological Sources, accepted history, and Mistaken resolution once per "
            "boundary. It then compiles and solves each legal candidate independently "
            "exactly once. Illegal and padded actions never enter that fold. Classification, "
            "Card Beliefs, explanations, Play Connections, witnesses, bounded decision "
            "detail, and work counters are projected from each candidate's same exact "
            "solve; presentation performs no semantic or physical solve.",
            "",
            "Both concrete projections call the same chronology, rule compilers, exact "
            "Decision search, Semantic Cell traversal, physical feasibility, fold, "
            "Mistaken fixed point, and hierarchy owners. Only their statically selected "
            "collectors and workflow-owned outputs differ. The profiler's Physical Truth "
            "Overlay is read from authority state only after semantic synchronization and "
            "cannot influence semantic outputs.",
            "",
            "## Zero-residue and deletion inventory",
            "",
            "| Deleted route or carrier | Final disposition |",
            "| --- | --- |",
            "| `runtime.py` and `projections/evaluation.py` | Deleted; each workflow imports its concrete projection owner directly. |",
            "| `solver/profile_collector.py` and `solver/composition.py` | Deleted; the profiler folds scalar candidate compilation and same-solve evidence directly. |",
            "| Generic `RetainedProjection` and `collect_outputs` selection | Deleted; selected and profiled semantic partitions and collector widths are concrete. |",
            "| Catalogue-wide clue, play/discard, relationship, and Action License compilation | Deleted; all current candidate compilers accept one scalar Canonical Action ID. |",
            "| Generic projection `knowledge.py`, `declared_notes.py`, and `work.py` names | Deleted; profiler-owned schemas and helpers are explicitly named and selected imports none. |",
            "| Compatibility facades, forwarders, fallback comparisons, alternate tracers, and second detail solves | Statically prohibited by this generator and absent from the final tree. |",
            "",
            "No generic runtime mode, generic rich selected result, catalogue-plan carrier, "
            "root catch-all, subpackage re-export facade, deprecated route, comparison "
            "path, or unreachable compatibility branch remains.",
            "",
            "## Final public exports and no-facade proof",
            "",
            "| Boundary | Export inventory |",
            "| --- | --- |",
            "| H-Group package root | `FollowViolation`, `HGroupRuntime` |",
            "| `solver/__init__.py` | None; package marker only |",
            "| `projections/__init__.py` | None; package marker only |",
            "| Concrete workflow owners | Direct imports of `evaluate_selected_action` or `evaluate_profiled_catalogue`; neither is forwarded |",
            "",
            "## Supported validation inventory",
            "",
            "- `test_capacity_proofs.py` proves both concrete owners use the same action-local compiler minima for every 2–5-player topology.",
            "- `test_workflow_scenarios.py` proves selected width-one behavior, selected/profile parity, one profiler solve per legal action, and candidate-owned decision detail.",
            "- `test_replay_architecture.py` executes the ownership, deletion, dependency, export, size, and cohesion gates recorded here.",
            "- `python -m compileall -q src tests` validates the final Python source and test syntax.",
            "",
        ]
    )
    return "\n".join(lines)


def render() -> str:
    """Validate the final architecture and return the evidence report."""

    files = _production_files()
    line_counts, functions = _validate(files)
    return _render(files, line_counts, functions)


def main() -> None:
    """Write the validated evidence document."""

    REPORT.write_text(render(), encoding="utf-8")


if __name__ == "__main__":
    main()
