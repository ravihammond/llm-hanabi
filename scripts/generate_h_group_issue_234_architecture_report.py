"""Generate and validate issue #234 Mistaken Action architecture evidence."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/obl/obl_train/conventions/h_group"
HISTORY = PACKAGE / "history"
REPORT = ROOT / "docs/reference/h-group-issue-234-architecture-evidence.md"

AFFECTED_CURRENT_PATHS = {
    "history/fixed_point.py",
    "history/interpretation.py",
    "history/source_graph.py",
    "projections/declared_notes.py",
    "projections/evaluation.py",
    "projections/knowledge.py",
    "projections/profile_result.py",
    "projections/program_result.py",
    "projections/semantic.py",
    "rules/clues/output_storage.py",
    "rules/relationships/emission.py",
    "solver/output_schema.py",
    "solver/program_initialization.py",
    "solver/selected.py",
}

AFFECTED_MODULE_RESPONSIBILITIES = {
    "history/fixed_point.py": (
        "One deterministic Mistaken Action fixed point, disabled-Source growth, "
        "graph-dependent retraction, and final proof projection.",
        (
            "MistakenActions",
            "MistakenActionResolution",
            "empty_mistaken_actions",
            "resolve_mistaken_actions",
        ),
    ),
    "history/interpretation.py": (
        "Canonical accepted-action roots, action-local plan preparation, and the "
        "completed historical state shared by current candidates.",
        (
            "HistoricalActionRoots",
            "PreparedHistory",
            "interpret_accepted_actions",
            "append_current_action_plans",
        ),
    ),
    "history/source_graph.py": (
        "Chronological Source construction and disabled-Source-aware lifecycle "
        "projection.",
        ("compile_source_graph", "install_clue_sources"),
    ),
    "projections/declared_notes.py": (
        "Surviving historical Derived Belief projection by canonical Source ID.",
        ("project_declared_card_notes",),
    ),
    "projections/evaluation.py": (
        "Two workflow compositions over one completed historical fixed point per "
        "Replay Boundary.",
        ("evaluate_selected_action_jax", "evaluate_profiled_catalogue_jax"),
    ),
    "projections/knowledge.py": (
        "Once-per-boundary fixed-point composition with selected and profiler "
        "result projection.",
        (
            "project_compiled_knowledge",
            "project_profiled_catalogue_knowledge",
            "project_modeled_self_beliefs",
        ),
    ),
    "projections/profile_result.py": (
        "Profiler-owned publication of canonical Mistaken Action proofs.",
        ("HSMProfileTelemetry", "empty_hsm_profile_telemetry"),
    ),
    "projections/program_result.py": (
        "Current action-local exact solve over the completed disabled-Source set.",
        ("solve_compiled_action_plan",),
    ),
    "projections/semantic.py": (
        "Private semantic projection carrying the canonical Mistaken Action result.",
        ("HSMResult", "empty_hsm_result"),
    ),
    "rules/clues/output_storage.py": (
        "Clue-owned Derived Belief output rows keyed only by canonical Source ID.",
        ("append_rule_outputs",),
    ),
    "rules/relationships/emission.py": (
        "Relationship-owned dependent rows keyed by the same canonical Source ID.",
        ("append_clue_relationship_rows",),
    ),
    "solver/output_schema.py": (
        "Canonical semantic output relation without a duplicate Source-transition "
        "coordinate.",
        ("OutputContributionTable",),
    ),
    "solver/program_initialization.py": (
        "Allocation of the canonical Source-keyed action-local plan tables.",
        ("empty_constraint_program",),
    ),
    "solver/selected.py": (
        "Sole authoritative action-local exact physical and semantic solve for "
        "training, profiling, and historical trust evaluation.",
        ("solve_selected_action_plan",),
    ),
}

FORBIDDEN_PATHS = (
    HISTORY / "chronology.py",
    HISTORY / "mistaken.py",
    PACKAGE / "solver/historical.py",
    PACKAGE / "_shared_core",
)
FORBIDDEN_TOKENS = {
    "disabled_source_transitions": "transition-indexed retraction state",
    "AcceptedActions": "fixed-point-owned accepted-action carrier",
    "_solve_accepted_actions": "separate historical root solver route",
    "HistoricalSourceDependencies": "duplicate historical dependency carrier",
    "MultiRootExactSummary": "fixed-point-only multi-root result carrier",
    "_MultiRootInterpretationAggregate": "fixed-point-only multi-root work state",
    "solve_exact_multi_root": "separate historical multi-root solve",
    "historical_multi_root_solver": "obsolete multi-root capacity or diagnostic",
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
EXPECTED_ROOT_EXPORTS = {"FollowViolation", "HGroupRuntime"}

COHESION_REVIEWS = {
    "history/source_advancement.py:project_source_graph_boundary": (
        "One lifecycle transition over aligned relationship and obligation lanes; "
        "splitting it would expose a private intermediate state."
    ),
    "history/source_graph.py:compile_source_graph": (
        "One chronological scan creates stable nodes and projects effective "
        "geometry; the fixed point consumes its closed result through a small "
        "interface."
    ),
    "history/source_view.py:source_graph_view": (
        "One boundary projection compacts surviving graph relationships without "
        "rebuilding convention meaning."
    ),
    "profiling/execution.py:run_profile": (
        "Existing command lifecycle coordinator with no semantic ownership."
    ),
    "profiling/supervision.py:_project_supervised_outcome": (
        "Existing atomic terminal supervision projection."
    ),
    "profiling/supervision.py:supervise_profile_worker": (
        "Existing worker lifetime boundary kept atomic for cleanup."
    ),
    "projections/evaluation.py:_profile_telemetry_from_result": (
        "Single schema-aligned projection of an already completed result; it does "
        "not prepare or resolve history."
    ),
    "projections/profile_result.py:empty_hsm_profile_telemetry": (
        "Single fixed-shape profiler initializer containing padding only."
    ),
    "replay/archive.py:ArchiveReplay.initialize_archive": (
        "Existing canonical archive initialization transaction."
    ),
    "replay/archive.py:ArchiveReplay._record_card_jax": (
        "Existing atomic Stable Card mutation across aligned archive columns."
    ),
    "rules/clues/context.py:prepare_clue_context": (
        "Sole action-local clue context for current and accepted actions."
    ),
    "rules/clues/outputs.py:_append_clue_output_rows": (
        "Atomic output and provenance append over aligned rows."
    ),
    "rules/relationships/emission.py:_append_connection_tables": (
        "Atomic connection, prerequisite, Decision, and provenance append."
    ),
    "rules/relationships/emission.py:_append_obligation_tables": (
        "Atomic obligation, witness, Decision, and provenance append."
    ),
    "rules/relationships/emission.py:_append_relationship_outputs": (
        "Atomic paired output and provenance append for stable relationship "
        "subjects."
    ),
    "rules/relationships/emission.py:append_clue_relationship_rows": (
        "One rule-owned composition transaction for connection, obligation, and "
        "dependent output rows; splitting it would expose partially emitted "
        "relationship state."
    ),
    "solver/activation.py:_reduce_output_contributions": (
        "Existing exact leaf reducer over one aligned output schema."
    ),
    "solver/catalogue.py:solve_exact_catalogue_program": (
        "Sole profiler collector over independent canonical action plans."
    ),
    "solver/decisions.py:_scoped_relevant_decisions": (
        "Existing backward relevance closure over the Decision DAG."
    ),
    "solver/decisions.py:_advance_sequential_search": (
        "Existing depth-first exact-search state transition."
    ),
    "solver/decisions.py:_advance_sequential_search.advance_active": (
        "Nested active branch remains within its owning DFS transition."
    ),
    "solver/knowledge.py:_solve_knowledge_frame_cached": (
        "Existing exact cache transaction with explicit correctness-neutral paths."
    ),
    "solver/program_initialization.py:_empty_tables": (
        "Single fixed-shape allocation transaction for aligned canonical tables."
    ),
    "solver/relations.py:_apply_identity_relations": (
        "Existing monotone propagation pass over correlated identity relations."
    ),
}


def _production_files() -> list[Path]:
    """Return every handwritten H-Group production module."""

    return sorted(PACKAGE.rglob("*.py"))


def _relative(path: Path) -> str:
    return path.relative_to(PACKAGE).as_posix()


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(PACKAGE).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_import(module: str, path: Path, node: ast.ImportFrom) -> str | None:
    current = (
        module.split(".") if path.name == "__init__.py" else module.split(".")[:-1]
    )
    if node.level:
        if node.level > len(current) + 1:
            return None
        current = current[: len(current) - node.level + 1]
    else:
        current = []
    if node.module:
        current.extend(node.module.split("."))
    return ".".join(current) or None


def _dependency_graph(files: list[Path]) -> dict[str, set[str]]:
    """Return direct internal imports for every production module."""

    modules = {_module_name(path): path for path in files}
    graph: dict[str, set[str]] = defaultdict(set)
    for module, path in modules.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported = _resolve_import(module, path, node)
                if imported in modules:
                    graph[module].add(imported)
            elif isinstance(node, ast.Import):
                graph[module].update(
                    alias.name for alias in node.names if alias.name in modules
                )
        graph.setdefault(module, set())
    return graph


def _cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Return deterministic closed paths in the import graph."""

    cycles: list[list[str]] = []
    active: list[str] = []
    finished: set[str] = set()

    def visit(module: str) -> None:
        if module in active:
            start = active.index(module)
            cycles.append(active[start:] + [module])
            return
        if module in finished:
            return
        active.append(module)
        for dependency in sorted(graph[module]):
            visit(dependency)
        active.pop()
        finished.add(module)

    for module in sorted(graph):
        visit(module)
    return cycles


def _function_rows(path: Path) -> list[tuple[str, int]]:
    """Measure inclusive physical spans for every function and method."""

    rows: list[tuple[str, int]] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def _record(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            name = ".".join((*self.scope, node.name))
            start = min(
                (decorator.lineno for decorator in node.decorator_list),
                default=node.lineno,
            )
            rows.append((name, (node.end_lineno or node.lineno) - start + 1))
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        visit_FunctionDef = _record
        visit_AsyncFunctionDef = _record

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

    Visitor().visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
    return rows


def _root_exports() -> set[str]:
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


def _validate(
    files: list[Path],
) -> tuple[dict[str, int], list[tuple[str, str, int]]]:
    """Validate final ownership, residue, dependency, and physical-size gates."""

    failures: list[str] = []
    current_paths = {_relative(path) for path in files}
    absent = AFFECTED_CURRENT_PATHS - current_paths
    if absent:
        failures.append("affected production paths are absent: " + ", ".join(absent))
    if set(AFFECTED_MODULE_RESPONSIBILITIES) != AFFECTED_CURRENT_PATHS:
        failures.append("responsibility map does not equal the affected module set")
    for relative, (_responsibility, interfaces) in sorted(
        AFFECTED_MODULE_RESPONSIBILITIES.items()
    ):
        path = PACKAGE / relative
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        owned = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        missing = set(interfaces) - owned
        if missing:
            failures.append(f"{relative} does not own: {', '.join(sorted(missing))}")
    for path in FORBIDDEN_PATHS:
        if path.exists():
            failures.append(f"displaced path remains: {path.relative_to(ROOT)}")

    line_counts: dict[str, int] = {}
    function_counts: list[tuple[str, str, int]] = []
    fixed_point_owners: list[str] = []
    for path in files:
        relative = _relative(path)
        source = path.read_text(encoding="utf-8")
        if path.name in FORBIDDEN_BASENAMES:
            failures.append(f"generic catch-all remains: {relative}")
        for token, description in FORBIDDEN_TOKENS.items():
            if token in source:
                failures.append(f"{description} remains in {relative}: {token}")
        if "def resolve_mistaken_actions" in source:
            fixed_point_owners.append(relative)
        if relative.startswith("history/"):
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                private = [
                    name.name for name in node.names if name.name.startswith("_")
                ]
                if private:
                    failures.append(
                        f"private reach-through from {relative}: {', '.join(private)}"
                    )
        count = len(source.splitlines())
        line_counts[relative] = count
        if count > 1000:
            failures.append(f"production file exceeds 1000 lines: {relative}:{count}")
        for name, length in _function_rows(path):
            function_counts.append((relative, name, length))
            key = f"{relative}:{name}"
            if length > 300:
                failures.append(f"function exceeds 300 lines: {key}:{length}")
            if length > 200 and key not in COHESION_REVIEWS:
                failures.append(f"missing >200-line cohesion review: {key}:{length}")

    if fixed_point_owners != ["history/fixed_point.py"]:
        failures.append(
            "Mistaken Action fixed point owner is not unique: "
            + ", ".join(fixed_point_owners)
        )
    if _root_exports() != EXPECTED_ROOT_EXPORTS:
        failures.append("root exports differ from the two durable workflows")
    history_init = (HISTORY / "__init__.py").read_text(encoding="utf-8")
    history_tree = ast.parse(history_init)
    if (
        any(
            isinstance(node, (ast.Import, ast.ImportFrom))
            and not (isinstance(node, ast.ImportFrom) and node.module == "__future__")
            for node in history_tree.body
        )
        or "__all__" in history_init
    ):
        failures.append("history package marker became a re-export facade")
    fixed_point = (HISTORY / "fixed_point.py").read_text(encoding="utf-8")
    for required in (
        "history.historical_roots",
        "history.source_graph",
        "history.program",
        "solve_selected_action_plan(",
        "updated_disabled != disabled",
        "~sources.literal",
    ):
        if required not in fixed_point:
            failures.append(f"fixed-point invariant is absent: {required}")
    for forbidden in ("random.", "random(", "time.", "time(", "uuid"):
        if forbidden in fixed_point:
            failures.append(f"nondeterministic fixed-point input remains: {forbidden}")
    selected_solver = (PACKAGE / "solver/selected.py").read_text(encoding="utf-8")
    if "canonical_decision_keys(" not in selected_solver:
        failures.append("authoritative solver lost canonical Decision ordering")
    graph = _dependency_graph(files)
    for cycle in _cycles(graph):
        failures.append("dependency cycle: " + " -> ".join(cycle))
    if failures:
        raise RuntimeError(
            "issue #234 architecture gate failed:\n- " + "\n- ".join(failures)
        )
    return line_counts, function_counts


def _render(
    files: list[Path],
    line_counts: dict[str, int],
    function_counts: list[tuple[str, str, int]],
) -> str:
    """Render the complete deterministic issue #234 evidence report."""

    lines = [
        "# H-Group issue #234 Mistaken Action fixed-point architecture evidence",
        "",
        "Generated by `scripts/generate_h_group_issue_234_architecture_report.py`.",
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
    for relative in sorted(AFFECTED_MODULE_RESPONSIBILITIES):
        responsibility, interfaces = AFFECTED_MODULE_RESPONSIBILITIES[relative]
        rendered_interfaces = ", ".join(f"`{name}`" for name in interfaces)
        lines.append(f"| `{relative}` | {responsibility} | {rendered_interfaces} |")
    lines.extend(
        [
            "",
            "## Permitted dependency direction",
            "",
            "Prepared replay → accepted-action interpretation and chronological "
            "Source graph → one history-owned fixed point → canonical action-local "
            "exact solver → selected or profiler projection. The fixed point reads "
            "only declared interfaces, profiler code remains downstream, and the "
            "validated production import graph is acyclic.",
            "",
            "## Direct affected-module dependency map",
            "",
        ]
    )
    graph = _dependency_graph(files)
    for relative in sorted(AFFECTED_CURRENT_PATHS):
        module = _module_name(PACKAGE / relative)
        dependencies = ", ".join(sorted(graph[module])) or "(none)"
        lines.append(f"- `{module}` → {dependencies}")
    lines.extend(
        [
            "",
            "## Physical line-count report",
            "",
            "Comments and docstrings are counted. The generator enforces the "
            "1,000-line file maximum and reviews every production function above "
            "200 lines; no function may exceed 300 lines.",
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
    for relative, name, length in function_counts:
        if relative in AFFECTED_CURRENT_PATHS:
            lines.append(f"| `{relative}` | `{name}` | {length} |")
    lines.extend(["", "### Explicit decomposition and cohesion review", ""])
    reviewed = False
    for relative, name, length in function_counts:
        if relative in AFFECTED_CURRENT_PATHS and length > 200:
            reviewed = True
            key = f"{relative}:{name}"
            lines.append(f"- `{key}` ({length} lines): {COHESION_REVIEWS[key]}")
    if not reviewed:
        lines.append("No affected function or method exceeds 200 physical lines.")
    lines.extend(
        [
            "",
            "## Zero-residue and deletion inventory",
            "",
            "| Former fixed-point dependency or carrier | Final disposition |",
            "| --- | --- |",
            "| `history/chronology.py` mixed accepted-root/fixed-point owner | Deleted; accepted roots live with interpretation and the loop lives only in `history/fixed_point.py`. |",
            "| `history/mistaken.py` one-record shallow shard | Deleted; proof state is colocated with the fixed point. |",
            "| `AcceptedActions` fixed-point carrier | Deleted; `HistoricalActionRoots` is the sole canonical accepted-root relation. |",
            "| `_solve_accepted_actions` historical multi-root route | Deleted; fixed-point orchestration invokes `solve_selected_action_plan` directly per canonical root. |",
            "| Transition-indexed disabled-Source masks | Deleted; one Source-row set is the sole monotone semantic state. |",
            "| Output-level `source_transition_index` duplicate | Deleted; Derived Beliefs resolve chronology through canonical `source_id`. |",
            "| Fixed-point cache, capacity, and solver arguments | Deleted from the interface; private proof-derived `RuntimeShape` owns all bounds. |",
            "| Former `solver/historical.py`, multi-root results, work state, capacities, diagnostics, and tests | Already deleted by #233 and statically prohibited from returning. |",
            "| Private layout, table-shape, helper-order, cache-layout, and adapter tests | Absent; supported workflow scenarios and the permitted offline proof remain. |",
            "",
            "Every old fixed-point dependency, root solver, duplicate plan, cache, "
            "capacity, work record, result carrier, adapter, translator, import, and "
            "compatibility test is either the sole canonical owner named above or "
            "deleted. No fallback, comparison, dormant, or compatibility route remains.",
            "",
            "## Fixed-point invariants and bounded termination",
            "",
            "`resolve_mistaken_actions` receives one `PreparedHistory`: canonical "
            "historical roots, the immutable chronological Source graph, canonical "
            "action-local plans, and an initially empty Source-row set. Each pass "
            "evaluates roots through `solve_selected_action_plan`, uses that pass-local "
            "proof snapshot to directly retract only Convention Application and "
            "Derived Belief nodes, follows graph edges for dependents, and unions the "
            "corresponding nonliteral Source rows. The prior proof snapshot is "
            "discarded rather than unioned: no Mistaken Action or transition set is "
            "accumulated in the recurrence. Literal and Grounded facts have no "
            "authorized row in that union. All roots are admitted simultaneously, so "
            "row order cannot affect the least fixed point. After at most one changing "
            "pass per accepted Source, one final equality pass leaves its overwritten "
            "proof snapshot aligned with the completed Source set for publication.",
            "",
            "The test-only offline oracle proves, independently for 2–5 players, that "
            "accepted actions and retractable Sources are bounded by the topology's "
            "maximum transitions, every changing pass removes at least one previously "
            "enabled Source, and one additional pass observes equality. Six "
            "propagation steps close the acyclic node-kind graph, and both retained "
            "runtime shapes have sufficient Source storage and boundary-derived "
            "iteration bounds. No allocator index or row placement is published as a "
            "runtime API.",
            "",
            "## Determinism proof",
            "",
            "The fixed point has no random, clock, UUID, unordered-container, or "
            "external inputs. It traverses the immutable historical-root prefix in "
            "canonical row order, evaluates every root through the same exact "
            "selected-action solver, admits each pass with commutative Boolean "
            "scatter-max and union operations, and stops only on the deterministic "
            "Source-set equality check or the proved static bound. Each latest proof "
            "snapshot overwrites the prior snapshot and is never unioned or read by "
            "the next transition; only the disabled-Source set can alter the next "
            "solve. The final snapshot is projected for publication only after "
            "equality and cannot feed progression.",
            "",
            "Consequently identical prepared inputs produce an identical disabled "
            "Source set and graph recompilation, hence identical surviving Derived "
            "Beliefs. Both selected and catalogue projection then use that same set "
            "and the exact solver's canonical Decision order, so their matching "
            "candidate classifications are identical without per-candidate historical "
            "resolution.",
            "",
            "## Final public exports and no-facade proof",
            "",
            "| Boundary | Export inventory |",
            "| --- | --- |",
            "| H-Group package root | `FollowViolation`, `HGroupRuntime` |",
            "| `history/__init__.py` | None; empty package marker |",
            "| Mistaken Action owner | Direct private imports of `MistakenActions`, `empty_mistaken_actions`, and `resolve_mistaken_actions`; no re-export layer |",
            "| Deleted chronology, mistaken shard, and historical solver paths | None; no alias or compatibility import |",
            "",
            "The executable gate rejects catch-all names, re-export facades, private "
            "reach-through, import cycles, duplicate fixed-point owners, transition "
            "masks, former multi-root machinery, oversized files/functions, and "
            "missing cohesion reviews. The result is one deep fixed-point module, not "
            "a forwarding constellation or distributed monolith.",
            "",
            "## Supported validation inventory",
            "",
            "- `test_workflow_scenarios.py`: accepted selected/profiler parity, "
            "observer privacy, chronological Mistaken Action publication, dependent "
            "relationship retraction, final classifications, and deterministic exact "
            "Decision order through the two approved workflow seams.",
            "- `test_capacity_proofs.py`: offline bounded Source growth, graph closure, "
            "storage sufficiency, and termination for every supported topology.",
            "- `test_replay_architecture.py`: generated ownership, residue, dependency, "
            "export, file, function, no-facade, and no-monolith gates.",
            "",
        ]
    )
    return "\n".join(lines)


def render() -> str:
    """Validate the final architecture and return deterministic evidence."""

    files = _production_files()
    line_counts, function_counts = _validate(files)
    return _render(files, line_counts, function_counts)


def main() -> None:
    """Write the validated architecture evidence document."""

    REPORT.write_text(render(), encoding="utf-8")


if __name__ == "__main__":
    main()
