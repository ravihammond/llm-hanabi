"""Generate and validate issue #235 exact-solve architecture evidence."""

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
REPORT = ROOT / "docs/reference/h-group-issue-235-architecture-evidence.md"

_EXTERNAL_SLICE = {
    "history/fixed_point.py",
    "history/interpretation.py",
    "history/source_graph.py",
    "profiling/rendering.py",
    "profiling/reporting.py",
    "rules/clues/action_plan.py",
    "rules/clues/branch.py",
    "rules/clues/good_touch.py",
    "rules/clues/license_storage.py",
    "rules/clues/licenses.py",
    "rules/clues/mcvp.py",
    "rules/clues/output_storage.py",
    "rules/clues/outputs.py",
    "rules/clues/physical.py",
    "rules/clues/save_principle.py",
    "rules/clues/tempo.py",
    "rules/play_discard/plan.py",
    "rules/relationships/emission.py",
    "rules/relationships/responses.py",
}
AFFECTED_CURRENT_PATHS = {
    _relative(path)
    for path in _production_files()
    if _relative(path).startswith(("solver/", "projections/"))
} | _EXTERNAL_SLICE

MAJOR_RESPONSIBILITIES = {
    "solver/plan.py": (
        "The sole executable action-local relation schema.",
        ("ActionLocalPlan",),
    ),
    "solver/plan_storage.py": (
        "Proof-shaped allocation for every aligned plan relation.",
        ("empty_action_local_plan",),
    ),
    "solver/plan_compilation.py": (
        "Knowledge-frame and literal relation compilation ending at a plan.",
        ("compile_action_local_plan", "knowledge_frame_id"),
    ),
    "solver/knowledge.py": (
        "Exact knowledge queries, cardinality propagation, and matching reuse.",
        ("solve_knowledge_frame", "solve_knowledge_frame_cached"),
    ),
    "solver/matching.py": (
        "The sole physical copy-assignment feasibility algorithm.",
        ("FrameSolution", "solve_complete_matching"),
    ),
    "solver/semantic_cells.py": (
        "One maximal physical-cell partition and traversal.",
        ("SemanticPartition", "compile_semantic_partition", "traverse_semantic_cells"),
    ),
    "solver/activation.py": (
        "One license and output activation pass for a verified physical cell.",
        ("activate_action_licenses",),
    ),
    "solver/hierarchy.py": (
        "The sole Level-1 Follow/Violation hierarchy reducer.",
        ("HierarchyResult", "reduce_hierarchy"),
    ),
    "solver/fold.py": (
        "Universal/existential semantic fold and sole hierarchy application.",
        ("FeasibleWorldFold", "fold_semantic_cell", "merge_feasible_world_fold"),
    ),
    "solver/decisions.py": (
        "Canonical relevance closure and exact sequential Decision traversal.",
        ("relevant_decisions_for_action", "run_decision_search"),
    ),
    "solver/solve.py": (
        "The one-action exact solve and width-one training collector.",
        ("ExactActionSolve", "solve_action_plan"),
    ),
    "solver/profile_collector.py": (
        "Bounded full legal-action collector over independent one-action solves.",
        ("ProfileSolve", "collect_profiled_actions"),
    ),
    "solver/composition.py": (
        "Thin profiler composition that selects source and license rows then solves.",
        ("solve_profiled_plan",),
    ),
    "projections/knowledge.py": (
        "Workflow composition for fixed-point resolution, solving, and beliefs.",
        ("classify_selected_action_plan", "project_profiled_catalogue_knowledge"),
    ),
    "projections/profile_projection.py": (
        "Profiler-only mapping of an exact catalogue into explanatory rows.",
        ("project_profiled_plan",),
    ),
    "projections/profile_semantic.py": (
        "Private profiler semantic and diagnostic projection state.",
        ("ProfileSemanticResult", "SolverDiagnostics", "CapacityDiagnostics"),
    ),
    "projections/evaluation.py": (
        "The two concrete workflow compositions and profiler telemetry projection.",
        ("evaluate_selected_action_jax", "evaluate_profiled_catalogue_jax"),
    ),
    "history/fixed_point.py": (
        "One deterministic historical Mistaken Action fixed point using the same solve.",
        ("resolve_mistaken_actions",),
    ),
    "history/interpretation.py": (
        "Historical/current root compilation into the one executable plan schema.",
        ("interpret_accepted_actions", "append_current_action_plans"),
    ),
}

FORBIDDEN_PATHS = {
    "_shared_core",
    "compiler.py",
    "solver.py",
    "program.py",
    "physical_semantics.py",
    "world_fold.py",
    "solver/catalogue.py",
    "solver/diagnostics.py",
    "solver/executable.py",
    "solver/knowledge_plan.py",
    "solver/program_initialization.py",
    "solver/relations.py",
    "solver/results.py",
    "solver/selected.py",
    "solver/tracer.py",
    "projections/program_result.py",
    "projections/semantic.py",
}
FORBIDDEN_BASENAMES = {
    "common.py",
    "contract.py",
    "core.py",
    "engine.py",
    "helpers.py",
    "models.py",
    "utils.py",
}
FORBIDDEN_TOKENS = {
    "GuardedTemporalConstraintProgram": "former comprehensive executable carrier",
    "SolverPlan": "former partial plan carrier",
    "HSMResult": "generic rich semantic result",
    "ExactSemanticProgram": "derived physical remap carrier",
    "solve_selected_action_plan": "former selected solve spelling",
    "solve_exact_catalogue_program": "former catalogue solve spelling",
    "solve_compiled_action_plan": "generic projection/solve funnel",
    "compile_exact_static_plan": "derived static-plan arrays",
    "interpretation_reducers": "former activation-plus-hierarchy pass",
    "stream_exact_semantic_cells": "former traversal interface",
}
EXPECTED_ROOT_EXPORTS = {"FollowViolation", "HGroupRuntime"}

COHESION_REVIEWS = {
    "history/source_advancement.py:project_source_graph_boundary": "One atomic lifecycle transition across aligned source-owned relationship lanes.",
    "history/source_graph.py:compile_source_graph": "One chronological scan creates stable nodes and effective graph geometry.",
    "history/source_view.py:source_graph_view": "One boundary projection compacts a completed source graph without rebuilding meaning.",
    "profiling/execution.py:run_profile": "The installed command lifecycle coordinator; it owns no semantic algorithm.",
    "profiling/supervision.py:_project_supervised_outcome": "One atomic terminal worker-outcome projection.",
    "profiling/supervision.py:supervise_profile_worker": "One worker lifetime and cleanup boundary.",
    "projections/evaluation.py:_profile_telemetry_from_result": "One schema-aligned downstream projection of a completed profiler result.",
    "replay/archive.py:ArchiveReplay.initialize_archive": "One canonical archive initialization transaction.",
    "replay/archive.py:ArchiveReplay._record_card_jax": "One Stable Card mutation across aligned archive columns.",
    "rules/clues/context.py:prepare_clue_context": "The sole action-local clue geometry preparation for current and historical roots.",
    "rules/clues/outputs.py:_append_clue_output_rows": "One aligned output/provenance append transaction.",
    "rules/relationships/emission.py:_append_connection_tables": "One aligned connection, prerequisite, Decision, and provenance append.",
    "rules/relationships/emission.py:_append_obligation_tables": "One aligned obligation, witness, Decision, and provenance append.",
    "rules/relationships/emission.py:_append_relationship_outputs": "One paired output/provenance append for stable relationship subjects.",
    "rules/relationships/emission.py:append_clue_relationship_rows": "One rule-family composition over connection, obligation, and dependent outputs.",
    "solver/activation.py:_reduce_output_contributions": "One exact-cell output reduction over the aligned output relation.",
    "solver/decisions.py:_scoped_relevant_decisions": "One backward dependency closure over all relation kinds that can affect an action.",
    "solver/decisions.py:_advance_sequential_search": "One complete fixed-shape DFS state transition.",
    "solver/decisions.py:_advance_sequential_search.advance_active": "The active branch is inseparable from its owning DFS transition and exposes no state.",
    "solver/knowledge.py:solve_knowledge_frame_cached": "One collision-safe cache transaction with explicit exact fallback.",
    "solver/plan_storage.py:_empty_tables": "One allocation transaction keeps every aligned plan relation at its proof-derived bound.",
    "solver/profile_collector.py:collect_profiled_actions": "One concrete bounded fold across authority-legal action lanes.",
    "solver/propagation.py:_apply_identity_relations": "One monotone pass jointly narrows correlated identity relations.",
    "solver/solve.py:_retain_selected_leaf": "One complete residual transaction preserves exact query solving, cache identity, route reuse, and the correlated semantic contribution.",
}


def _top_level_interfaces(path: Path) -> tuple[str, ...]:
    """Return direct declared interfaces, excluding private implementation names."""

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = tuple(
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    )
    return names or ("(private implementation)",)


def _responsibility(relative: str) -> tuple[str, tuple[str, ...]]:
    """Return an explicit owner description for one affected module."""

    if relative in MAJOR_RESPONSIBILITIES:
        return MAJOR_RESPONSIBILITIES[relative]
    if relative.startswith("solver/"):
        description = "One cohesive exact-solver relation, algorithm, state, or bound owner."
    elif relative.startswith("projections/"):
        description = "One workflow-owned selected or profiler projection responsibility."
    elif relative.startswith("rules/"):
        description = "One rule-family compiler that only appends canonical plan rows."
    elif relative.startswith("history/"):
        description = "One chronological history or Source-graph responsibility."
    else:
        description = "One installed-profiler presentation responsibility."
    return description, _top_level_interfaces(PACKAGE / relative)


def _root_exports() -> set[str]:
    """Return direct root import names."""

    tree = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
    return {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }


def _folder_tree() -> list[str]:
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


def _definitions(files: list[Path], name: str) -> list[str]:
    """Return modules that directly define a named class or function."""

    owners = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if any(
            isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
            for node in tree.body
        ):
            owners.append(_relative(path))
    return owners


def _validate(files: list[Path]) -> tuple[dict[str, int], list[tuple[str, str, int]]]:
    """Enforce ownership, dependency, residue, export, and physical-size gates."""

    failures: list[str] = []
    current = {_relative(path) for path in files}
    missing = AFFECTED_CURRENT_PATHS - current
    if missing:
        failures.append("affected modules are absent: " + ", ".join(sorted(missing)))
    for relative in sorted(FORBIDDEN_PATHS):
        if (PACKAGE / relative).exists():
            failures.append(f"displaced path remains: {relative}")

    line_counts: dict[str, int] = {}
    functions: list[tuple[str, str, int]] = []
    for path in files:
        relative = _relative(path)
        source = path.read_text(encoding="utf-8")
        if path.name in FORBIDDEN_BASENAMES:
            failures.append(f"generic catch-all remains: {relative}")
        for token, description in FORBIDDEN_TOKENS.items():
            if token in source:
                failures.append(f"{description} remains in {relative}: {token}")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                private = [alias.name for alias in node.names if alias.name.startswith("_")]
                if private:
                    failures.append(
                        f"cross-module private reach-through in {relative}: "
                        + ", ".join(private)
                    )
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
        "ActionLocalPlan": ["solver/plan.py"],
        "activate_action_licenses": ["solver/activation.py"],
        "traverse_semantic_cells": ["solver/semantic_cells.py"],
        "reduce_hierarchy": ["solver/hierarchy.py"],
        "fold_semantic_cell": ["solver/fold.py"],
        "solve_action_plan": ["solver/solve.py"],
        "collect_profiled_actions": ["solver/profile_collector.py"],
        "solve_profiled_plan": ["solver/composition.py"],
    }
    for symbol, expected in expected_owners.items():
        owners = _definitions(files, symbol)
        if owners != expected:
            failures.append(f"{symbol} owners are {owners}, expected {expected}")

    source_by_path = {relative: (PACKAGE / relative).read_text(encoding="utf-8") for relative in current}
    for callee, expected_caller in {
        "activate_action_licenses(": "solver/fold.py",
        "reduce_hierarchy(": "solver/fold.py",
        "traverse_semantic_cells(": "solver/solve.py",
    }.items():
        callers = [
            relative
            for relative, source in source_by_path.items()
            if callee in source and not source.lstrip().startswith("def ")
        ]
        callers = [relative for relative in callers if relative != expected_owners.get(callee[:-1], [None])[0]]
        if callers != [expected_caller]:
            failures.append(f"{callee[:-1]} call owners are {callers}, expected {[expected_caller]}")

    if _root_exports() != EXPECTED_ROOT_EXPORTS:
        failures.append("root exports differ from the two durable training names")
    for marker in (PACKAGE / "solver/__init__.py", PACKAGE / "projections/__init__.py"):
        tree = ast.parse(marker.read_text(encoding="utf-8"), filename=str(marker))
        imports = [
            node
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            and not (isinstance(node, ast.ImportFrom) and node.module == "__future__")
        ]
        if imports:
            failures.append(f"subpackage facade exports remain: {_relative(marker)}")

    graph = _dependency_graph(files)
    for cycle in _cycles(graph):
        failures.append("dependency cycle: " + " -> ".join(cycle))
    for module, dependencies in graph.items():
        if module.startswith("solver") and any(
            dependency.startswith(("projections", "profiling"))
            for dependency in dependencies
        ):
            failures.append(f"solver dependency points downstream: {module}")

    if failures:
        raise RuntimeError("issue #235 architecture gate failed:\n- " + "\n- ".join(failures))
    return line_counts, functions


def _render(
    files: list[Path],
    line_counts: dict[str, int],
    functions: list[tuple[str, str, int]],
) -> str:
    """Render deterministic issue #235 evidence."""

    lines = [
        "# H-Group issue #235 one exact solve architecture evidence",
        "",
        "Generated by `scripts/generate_h_group_issue_235_architecture_report.py`.",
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
            "Replay preparation → history and rule-family plan compilation → "
            "plan relations → physical knowledge/matching and Decision traversal → "
            "one Semantic Cell activation/fold/hierarchy → concrete selected or "
            "profile collector → workflow-owned projection and presentation. The "
            "validated production graph is acyclic; solver modules never import "
            "projection or profiler modules.",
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
            "The gate counts comments and docstrings, checks every production file "
            "against 1,000 lines, every function against 300 lines, and requires an "
            "explicit cohesion review above 200 lines.",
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
        if relative in AFFECTED_CURRENT_PATHS:
            lines.append(f"| `{relative}` | `{name}` | {length} |")
    lines.extend(["", "### Explicit decomposition and cohesion review", ""])
    for relative, name, length in functions:
        key = f"{relative}:{name}"
        if length > 200:
            lines.append(f"- `{key}` ({length} lines): {COHESION_REVIEWS[key]}")

    lines.extend(
        [
            "",
            "## Exact algorithm and collector proof",
            "",
            "`ActionLocalPlan` is the only executable representation. Rule and "
            "history compilers finish by returning that representation. "
            "`traverse_semantic_cells` is the only physical-cell traversal; each "
            "verified cell passes once through `activate_action_licenses`, then the "
            "universal/existential `FeasibleWorldFold`, then the sole "
            "`reduce_hierarchy` call. `solve_action_plan` retains only the selected "
            "Follow/Violation pair. `collect_profiled_actions` invokes the identical "
            "one-action solve for each authority-legal action and differs only in its "
            "bounded full-action state and stopping condition. Historical roots call "
            "that same selected solve inside one deterministic fixed point.",
            "",
            "Physical feasibility remains independent of semantic activation. The "
            "cardinality and matching owners establish multiplicity, named-set "
            "minimum/maximum, and complete copy assignment before a cell can enter "
            "the fold. Cache capacities are correctness-neutral: fullness and zero "
            "capacity execute the same exact fallback.",
            "",
            "## Zero-residue and deletion inventory",
            "",
            "| Former route or carrier | Final disposition |",
            "| --- | --- |",
            "| Partial `SolverPlan` and `_shared_core` compiler/solver | Deleted; one `ActionLocalPlan` remains. |",
            "| `GuardedTemporalConstraintProgram` and translator/remap stage | Deleted; compilers write the executable relations directly. |",
            "| Duplicate Action License activation, Semantic Cell traversal, feasible-world fold, hierarchy, physical helper, and solver tracer routes | Deleted; `activation.py`, `semantic_cells.py`, `fold.py`, and `hierarchy.py` are the sole canonical owners. |",
            "| `solver/selected.py` and `solver/catalogue.py` orchestration split | Deleted; `solve.py` owns one action and `profile_collector.py` only folds action lanes. |",
            "| `HSMResult`, generic solver results, and solver presentation diagnostics | Deleted; training returns `FollowViolation`, profiler state is projection-owned. |",
            "| Result-to-plan-to-rehydrated-result round trip | Deleted; profiler composition finalizes beliefs and work once downstream of the solve. |",
            "| Derived static physical-plan arrays and physical predicate remap tables | Deleted; canonical relations are consumed directly. |",
            "| Generic catch-alls, forwarding facades, private reach-through, aliases, and compatibility shims | Statically prohibited by this generator. |",
            "| Retained compiler capacities and plan allocation | `solver/capacities.py` owns the exact offline proof minima for every relation in both 2–5-player specializations; `plan_storage.py` allocates only those rows. |",
            "| Former profiler layouts for inactive `knowledge_queries` and `evidence_availability` relations | Deleted; both retained specializations allocate only one invalid fixed-schema sentinel row for each relation in every topology. |",
            "| Obsolete caches, diagnostics, validators, layout imports, proof rows, allocators, and private compatibility/layout tests | Deleted; retained caches are correctness-neutral and the independent offline proof rejects both under-allocation and unexplained over-allocation. |",
            "",
            "No fallback, comparison, dormant compatibility path, generic evaluation "
            "mode, duplicate activation pass, duplicate traversal, or generic rich "
            "result carrier remains in the current production tree.",
            "",
            "## Determinism and hierarchy proof",
            "",
            "All ordering derives from canonical replay coordinates and "
            "`canonical_decision_keys`; the implementation reads no random, clock, "
            "UUID, unordered external, or callback input. Boolean union/intersection "
            "folds are commutative across feasible cells, and the final hierarchy is "
            "applied at the single fold site. Therefore identical prepared inputs "
            "produce identical physical domains, semantic cells, classifications, "
            "beliefs, relationships, obligations, explanations, and action order. "
            "The hierarchy makes Follow and Violation mutually exclusive and the "
            "empty-feasibility guard prevents vacuous Follow.",
            "",
            "## Final public exports and no-facade proof",
            "",
            "| Boundary | Export inventory |",
            "| --- | --- |",
            "| H-Group package root | `FollowViolation`, `HGroupRuntime` |",
            "| `solver/__init__.py` | None; package marker only |",
            "| `projections/__init__.py` | None; package marker only |",
            "| Solver and profiler internals | Direct private imports only; no forwarding export layer |",
            "",
            "## Supported validation inventory",
            "",
            "- `test_physical_csp_oracle.py`: independent bounded physical oracle for copy multiplicity, cardinality, matching, infeasibility, and profiler beliefs.",
            "- `test_workflow_scenarios.py`: selected/profile parity, current and historical action scenarios, deterministic order, hierarchy, explanations, relationships, and obligations through approved seams.",
            "- `test_capacity_proofs.py`: offline 2–5 player structural and fixed-point bounds without training or profiler execution.",
            "- `test_replay_architecture.py`: executable ownership, dependency, residue, export, no-facade, file, and function gates.",
            "",
        ]
    )
    return "\n".join(lines)


def render() -> str:
    """Validate the final architecture and return its evidence report."""

    files = _production_files()
    line_counts, functions = _validate(files)
    return _render(files, line_counts, functions)


def main() -> None:
    """Write the validated evidence document."""

    REPORT.write_text(render(), encoding="utf-8")


if __name__ == "__main__":
    main()
