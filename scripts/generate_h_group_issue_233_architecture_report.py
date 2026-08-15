"""Generate and validate issue #233 chronological Source-graph evidence."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/obl/obl_train/conventions/h_group"
HISTORY = PACKAGE / "history"
REPORT = ROOT / "docs/reference/h-group-issue-233-architecture-evidence.md"

REQUIRED_HISTORY_MODULES = {
    "chronology.py",
    "interpretation.py",
    "mistaken.py",
    "source_advancement.py",
    "source_graph.py",
    "source_schema.py",
    "source_types.py",
    "source_view.py",
}
FORBIDDEN_PATHS = (
    PACKAGE / "projections/chronological_knowledge.py",
    PACKAGE / "rules/clues/history.py",
    PACKAGE / "rules/relationships/advancement.py",
    PACKAGE / "rules/relationships/replay.py",
    PACKAGE / "solver/historical.py",
    PACKAGE / "solver/source_schema.py",
)
FORBIDDEN_TOKENS = {
    "HistoricalSemanticTape": "historical semantic tape carrier",
    "HistoricalSemanticTimeline": "historical timeline carrier",
    "HistoricalSourceFacts": "historical-only Source fact schema",
    "HistoricalBoundaryProjection": "historical boundary adapter",
    "HistoricalSemanticReplay": "historical replay carrier",
    "CompiledMultiRootSemantics": "parallel multi-root Program carrier",
    "CompiledSemanticRootIndex": "parallel semantic-root index",
    "MultiRootExactSummary": "multi-root exact result carrier",
    "_MultiRootInterpretationAggregate": "multi-root reducer carrier",
    "solve_exact_multi_root": "multi-root solver entry point",
    "solve_exact_selected_program": "superseded selected solver entry point",
    "_enumerate_multi_root_program": "multi-root search implementation",
    "historical_multi_root_solver": "obsolete multi-root diagnostic",
    "compile_historical_semantic_tape": "historical tape compiler",
    "accepted_clue_contexts": "historical clue-context carrier",
    "_prepare_historical_clue_context": "historical clue translator",
    "materialize_historical_relationship_source": (
        "historical-only relationship materializer"
    ),
    "append_current_play_discard_plan": "current-only Play/Discard plan owner",
    "compile_current_play_discard_classification": (
        "current-only Play/Discard classifier"
    ),
    "compile_current_relationship_catalogue": ("current-only relationship classifier"),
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
AFFECTED_CURRENT_PATHS = {
    "history/chronology.py",
    "history/interpretation.py",
    "history/source_advancement.py",
    "history/source_graph.py",
    "history/source_schema.py",
    "history/source_types.py",
    "history/source_view.py",
    "profiling/rendering.py",
    "projections/evaluation.py",
    "projections/knowledge.py",
    "projections/profile_result.py",
    "projections/program_result.py",
    "projections/semantic.py",
    "projections/work.py",
    "rules/clues/action_plan.py",
    "rules/clues/good_touch.py",
    "rules/play_discard/classification.py",
    "rules/play_discard/plan.py",
    "rules/relationships/ownership.py",
    "rules/relationships/responses.py",
    "rules/relationships/schema.py",
    "solver/catalogue.py",
    "solver/diagnostics.py",
    "solver/executable.py",
    "solver/knowledge_plan.py",
    "solver/program_initialization.py",
    "solver/results.py",
    "solver/selected.py",
    "solver/work.py",
}
AFFECTED_MODULE_RESPONSIBILITIES = {
    "history/chronology.py": (
        "Accepted-action roots and the monotone Mistaken Action fixed point over "
        "action-local exact solves.",
        ("AcceptedActions", "resolve_mistaken_actions"),
    ),
    "history/interpretation.py": (
        "Accepted action roots, exact pre-action boundaries, actor-relative "
        "evidence, and action-local plan orchestration.",
        (
            "compile_chronological_knowledge",
            "interpret_accepted_actions",
            "append_current_action_plans",
        ),
    ),
    "history/source_advancement.py": (
        "Chronological relationship and Derived Belief creation, advancement, "
        "retraction, and effective geometry.",
        (
            "project_source_graph_boundary",
            "effective_geometry_from_projection",
        ),
    ),
    "history/source_graph.py": (
        "Deterministic chronological Source nodes and dependency edges.",
        ("compile_source_graph", "install_clue_sources"),
    ),
    "history/source_schema.py": (
        "Executable Source, evidence-availability, and provenance relations.",
        ("SourceTable", "EvidenceAvailabilityTable", "ProvenanceTable"),
    ),
    "history/source_types.py": (
        "Chronological Source graph schemas and their structural invariants.",
        ("SourceNodeKind", "ChronologicalSourceGraph", "SourceGraphView"),
    ),
    "history/source_view.py": (
        "Actor-relative boundary view of surviving graph relationships.",
        ("source_graph_view",),
    ),
    "profiling/rendering.py": (
        "Command-owned text projection after deletion of obsolete historical "
        "multi-root telemetry.",
        ("technical_telemetry_rows", "format_production_success_report"),
    ),
    "projections/evaluation.py": (
        "Composition of prepared history and exact solving into the two "
        "workflow-owned projections.",
        ("evaluate_selected_action_jax", "evaluate_profiled_catalogue_jax"),
    ),
    "projections/knowledge.py": (
        "Projection of exact chronological knowledge into workflow-owned "
        "semantic rows and HSM Card Beliefs.",
        (
            "project_compiled_knowledge",
            "project_profiled_catalogue_knowledge",
            "project_modeled_self_beliefs",
        ),
    ),
    "projections/profile_result.py": (
        "Profiler-only result, fixed-shape telemetry, and typed failure records.",
        (
            "HSMProfiledCatalogueComputation",
            "HSMProfileTelemetry",
            "HSMEvaluationFailure",
        ),
    ),
    "projections/program_result.py": (
        "One canonical action-plan solve and reduction into supported output, "
        "relationship, and belief rows.",
        ("solve_compiled_action_plan",),
    ),
    "projections/semantic.py": (
        "Private semantic projection assembled for downstream workflow owners.",
        ("HSMResult", "empty_hsm_result"),
    ),
    "projections/work.py": (
        "Projection of exact knowledge-solving work into bounded workflow "
        "diagnostics.",
        ("merge_knowledge_work_diagnostics",),
    ),
    "rules/clues/action_plan.py": (
        "One direct/focused clue, Good Touch, Save, Tempo, MCVP, and relationship "
        "plan for current and accepted actions.",
        ("compile_clue_action_plan",),
    ),
    "rules/clues/good_touch.py": (
        "Good Touch, known-Trash side touches, and correlated duplicate " "conditions.",
        ("append_good_touch", "project_source_good_touch"),
    ),
    "rules/play_discard/classification.py": (
        "Canonical action-local Play and Discard classification rows and "
        "explanation facts.",
        ("PlayDiscardFacts", "compile_play_discard_classification"),
    ),
    "rules/play_discard/plan.py": (
        "One Play/Discard and relationship-response plan for current and "
        "accepted actions.",
        ("append_play_discard_action_plan",),
    ),
    "rules/relationships/ownership.py": (
        "Play Connection prerequisites, Prompt candidates, Finesse ownership, "
        "and stable relationship creation.",
        (
            "PromptConnectionPlan",
            "create_play_connections",
            "project_clue_play_connections",
        ),
    ),
    "rules/relationships/responses.py": (
        "Current Prompt/Finesse responses, Play readiness, and relationship-owned "
        "action-plan rows.",
        (
            "ActionRelationshipFacts",
            "classify_current_relationships",
            "install_action_relationship_rows",
        ),
    ),
    "rules/relationships/schema.py": (
        "Relationship-owned executable, replay, and Source-boundary schemas.",
        (
            "PlayConnectionTable",
            "ObligationTable",
            "RelationshipState",
            "SourceGraphBoundary",
        ),
    ),
    "solver/catalogue.py": (
        "Profiler catalogue collection over independent canonical action plans.",
        ("solve_exact_catalogue_program",),
    ),
    "solver/diagnostics.py": (
        "Exact-solver completion and capacity diagnostic records.",
        ("SolverDiagnostics", "CapacityDiagnostics"),
    ),
    "solver/executable.py": (
        "Canonical Guarded Temporal Constraint Program composed from behavioral "
        "owner relations.",
        ("GuardedTemporalConstraintProgram",),
    ),
    "solver/knowledge_plan.py": (
        "Bounded Knowledge Frame, grounded-domain, and physical-copy cardinality "
        "compilation.",
        ("compile_guarded_program",),
    ),
    "solver/program_initialization.py": (
        "Fixed-capacity exact-solver Program initialization for one topology.",
        ("empty_constraint_program",),
    ),
    "solver/results.py": (
        "Immutable exact-solver Program, traversal-state, result, and scheduler "
        "records.",
        ("ExactSemanticProgram", "ExactSolveResult", "ExactSelectedSolveResult"),
    ),
    "solver/selected.py": (
        "One selected-action exact-solve collector shared by training and "
        "historical trust checks.",
        ("solve_selected_action_plan",),
    ),
    "solver/work.py": (
        "Saturating exact-solver work counters and bounded capacity diagnostics.",
        (
            "empty_knowledge_work_counts",
            "knowledge_work_counts",
            "add_knowledge_work_counts",
        ),
    ),
}
COHESION_REVIEWS = {
    "history/source_advancement.py:project_source_graph_boundary": (
        "One chronological lifecycle transition over correlated connection and "
        "obligation lanes; splitting it would create an intermediate carrier."
    ),
    "history/source_graph.py:compile_source_graph": (
        "One ordered Source scan that creates stable nodes, advances earlier "
        "relationships, and records deterministic dependency edges."
    ),
    "history/source_view.py:source_graph_view": (
        "One boundary projection that compacts surviving connection and obligation "
        "nodes without rebuilding convention meaning."
    ),
    "profiling/execution.py:run_profile": (
        "Existing command lifecycle coordinator; phases are explicit and it owns "
        "no H-Group interpretation semantics."
    ),
    "profiling/supervision.py:_project_supervised_outcome": (
        "Existing terminal supervision projection kept cohesive around one result."
    ),
    "profiling/supervision.py:supervise_profile_worker": (
        "Existing worker lifetime boundary kept atomic for process cleanup."
    ),
    "projections/evaluation.py:_profile_telemetry_from_result": (
        "Single schema-aligned profiler projection; no historical interpreter or "
        "Source graph is constructed here."
    ),
    "projections/profile_result.py:empty_hsm_profile_telemetry": (
        "Single fixed-shape telemetry initializer containing padding only."
    ),
    "replay/archive.py:ArchiveReplay.initialize_archive": (
        "Existing canonical archive initialization transaction."
    ),
    "replay/archive.py:ArchiveReplay._record_card_jax": (
        "Existing atomic Stable Card mutation across aligned archive columns."
    ),
    "rules/clues/context.py:prepare_clue_context": (
        "Sole action-local clue context used for current and accepted actions."
    ),
    "rules/clues/outputs.py:_append_clue_output_rows": (
        "Atomic output/provenance append whose aligned rows cannot be split safely."
    ),
    "rules/relationships/emission.py:_append_connection_tables": (
        "Atomic connection, prerequisite, Decision, and provenance append."
    ),
    "rules/relationships/emission.py:_append_obligation_tables": (
        "Atomic obligation, witness, Decision, and provenance append."
    ),
    "rules/relationships/emission.py:_append_relationship_outputs": (
        "Atomic paired output/provenance append for stable relationship subjects."
    ),
    "solver/activation.py:_reduce_output_contributions": (
        "Existing exact leaf reducer over one aligned output schema."
    ),
    "solver/catalogue.py:solve_exact_catalogue_program": (
        "Sole profiler catalogue collector over independent canonical action plans."
    ),
    "solver/decisions.py:_scoped_relevant_decisions": (
        "Existing backward relevance closure over the Decision DAG."
    ),
    "solver/decisions.py:_advance_sequential_search": (
        "Existing depth-first state-machine transition with one durable state."
    ),
    "solver/decisions.py:_advance_sequential_search.advance_active": (
        "Nested active-state branch remains within its owning DFS transition."
    ),
    "solver/knowledge.py:_solve_knowledge_frame_cached": (
        "Existing exact cache transaction with explicit hit/miss/fallback paths."
    ),
    "solver/program_initialization.py:_empty_tables": (
        "Single fixed-shape allocation transaction for aligned Program tables."
    ),
    "solver/relations.py:_apply_identity_relations": (
        "Existing monotone propagation pass over correlated identity relations."
    ),
}


def _production_files() -> list[Path]:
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
    """Build the direct internal-import graph for production modules.

    Args:
        files: H-Group production modules to parse.

    Returns:
        A mapping from each canonical package module name to the set of package
        modules it imports directly. Every input module is present, including
        modules with no internal dependencies.
    """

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
    """Find deterministic closed paths in a module dependency graph.

    Args:
        graph: Direct dependencies keyed by canonical package module name. Every
            dependency must also be present as a key.

    Returns:
        Discovered cycles in sorted traversal order. Each cycle repeats its
        starting module as the final element so the closing edge is explicit.
    """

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
    """Measure every function's physical source span in lexical order.

    Args:
        path: Python module to parse.

    Returns:
        Tuples of qualified lexical function name and inclusive physical line
        count. Class and enclosing-function names qualify nested definitions.
    """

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
            end = node.end_lineno or node.lineno
            rows.append((name, end - start + 1))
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


def _validate(files: list[Path]) -> tuple[dict[str, int], list[tuple[str, str, int]]]:
    """Validate the final issue #233 architecture and collect size evidence.

    Args:
        files: Complete set of current H-Group production Python modules.

    Returns:
        A pair containing physical line counts keyed by package-relative file
        name and function rows of ``(file, qualified name, physical lines)``.

    Raises:
        RuntimeError: If required history ownership is missing; displaced or
            forbidden residue remains; an affected inventory path is absent;
            exports, dependencies, or shared plan owners violate the contract;
            or a file/function exceeds its physical-size gate without the
            required cohesion review.
    """

    failures: list[str] = []
    current_paths = {_relative(path) for path in files}
    absent_affected_paths = AFFECTED_CURRENT_PATHS - current_paths
    if absent_affected_paths:
        failures.append(
            "affected production paths are absent: "
            + ", ".join(sorted(absent_affected_paths))
        )
    mapped_paths = set(AFFECTED_MODULE_RESPONSIBILITIES)
    if mapped_paths != AFFECTED_CURRENT_PATHS:
        missing_responsibilities = AFFECTED_CURRENT_PATHS - mapped_paths
        unexpected_responsibilities = mapped_paths - AFFECTED_CURRENT_PATHS
        if missing_responsibilities:
            failures.append(
                "affected modules lack responsibility/interface entries: "
                + ", ".join(sorted(missing_responsibilities))
            )
        if unexpected_responsibilities:
            failures.append(
                "responsibility/interface entries are not affected modules: "
                + ", ".join(sorted(unexpected_responsibilities))
            )
    for relative, (responsibility, interfaces) in sorted(
        AFFECTED_MODULE_RESPONSIBILITIES.items()
    ):
        if not responsibility.strip() or not interfaces:
            failures.append(f"empty responsibility/interface entry: {relative}")
            continue
        path = PACKAGE / relative
        if not path.is_file():
            continue
        module_tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        owned_names = {
            node.name
            for node in module_tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        missing_interfaces = set(interfaces) - owned_names
        if missing_interfaces:
            failures.append(
                f"mapped interfaces are not owned by {relative}: "
                + ", ".join(sorted(missing_interfaces))
            )
    missing = REQUIRED_HISTORY_MODULES - {path.name for path in HISTORY.glob("*.py")}
    if missing:
        failures.append("missing history owners: " + ", ".join(sorted(missing)))
    for path in FORBIDDEN_PATHS:
        if path.exists():
            failures.append(f"obsolete path remains: {path.relative_to(ROOT)}")

    line_counts: dict[str, int] = {}
    function_counts: list[tuple[str, str, int]] = []
    for path in files:
        relative = _relative(path)
        source = path.read_text(encoding="utf-8")
        if path.name in FORBIDDEN_BASENAMES:
            failures.append(f"generic catch-all remains: {relative}")
        for token, description in FORBIDDEN_TOKENS.items():
            if token in source:
                failures.append(f"{description} remains in {relative}: {token}")
        if relative.startswith("rules/") and "history.source" in source:
            failures.append(f"rule owner reaches back into history: {relative}")
        if relative.startswith("history/"):
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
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
            if length > 300:
                failures.append(
                    f"function exceeds unwaivable 300-line maximum: {relative}:{name}:{length}"
                )
            if length > 200 and f"{relative}:{name}" not in COHESION_REVIEWS:
                failures.append(f"missing >200-line cohesion review: {relative}:{name}")

    if _root_exports() != EXPECTED_ROOT_EXPORTS:
        failures.append("root public exports differ from the two retained workflows")
    history_init = (HISTORY / "__init__.py").read_text(encoding="utf-8")
    history_init_tree = ast.parse(history_init)
    history_exports = [
        node
        for node in history_init_tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and not (isinstance(node, ast.ImportFrom) and node.module == "__future__")
    ]
    if history_exports or "__all__" in history_init:
        failures.append("history package marker became a re-export facade")
    interpretation = (HISTORY / "interpretation.py").read_text(encoding="utf-8")
    for forwarder in (
        "def _compile_chronological_knowledge",
        "def _interpret_accepted_actions",
    ):
        if forwarder in interpretation:
            failures.append(f"history forwarding wrapper remains: {forwarder}")
    if interpretation.count("compile_clue_action_plan(") != 2:
        failures.append(
            "current and accepted clues do not share exactly one plan owner"
        )
    if interpretation.count("append_play_discard_action_plan(") != 2:
        failures.append("current and accepted Play/Discard do not share one plan owner")
    source_types = (HISTORY / "source_types.py").read_text(encoding="utf-8")
    for kind in (
        "CONVENTION_APPLICATION",
        "DERIVED_BELIEF",
        "PLAY_CONNECTION",
        "CONNECTION_OBLIGATION",
        "JUSTIFICATION_FORMULA",
        "MEANING_CONSTRAINT",
    ):
        if kind not in source_types:
            failures.append(f"chronological Source graph lacks {kind}")
    source_graph = (HISTORY / "source_graph.py").read_text(encoding="utf-8")
    for coordinate in ("node_source_transition", "edge_from", "edge_to"):
        if coordinate not in source_graph:
            failures.append(f"Source graph lacks deterministic coordinate {coordinate}")
    for cycle in _cycles(_dependency_graph(files)):
        failures.append("dependency cycle: " + " -> ".join(cycle))
    if failures:
        raise RuntimeError(
            "issue #233 architecture gate failed:\n- " + "\n- ".join(failures)
        )
    return line_counts, function_counts


def _render(
    files: list[Path],
    line_counts: dict[str, int],
    function_counts: list[tuple[str, str, int]],
) -> str:
    """Render deterministic Markdown from validated architecture evidence.

    Args:
        files: Complete current H-Group production module set.
        line_counts: Validated physical line counts keyed by package-relative
            production path.
        function_counts: Validated ``(path, qualified name, physical lines)``
            rows for every production function.

    Returns:
        The complete issue #233 architecture-evidence document.

    Raises:
        KeyError: If validated size or cohesion evidence is incomplete for an
            affected file or a function above the review threshold.
    """

    affected = [path for path in files if _relative(path) in AFFECTED_CURRENT_PATHS]
    lines = [
        "# H-Group issue #233 chronological Source-graph architecture evidence",
        "",
        "Generated by `scripts/generate_h_group_issue_233_architecture_report.py`.",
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
        interface_list = ", ".join(f"`{interface}`" for interface in interfaces)
        lines.append(f"| `{relative}` | {responsibility} | {interface_list} |")
    lines.extend(
        [
            "",
            "## Permitted dependency direction",
            "",
            "Canonical replay and actor evidence → history ownership and chronological Source graph → canonical clue/Play/Discard rule owners → canonical Program → selected exact solver → selected/profiler projections → profiler rendering. Literal and Grounded facts enter the Program outside retractable convention Sources. Rule owners do not import history modules, profiler rendering remains downstream of semantic calculation, and the static import graph is acyclic.",
            "",
            "## Direct history and affected-module import graph",
            "",
        ]
    )
    graph = _dependency_graph(files)
    affected_modules = {
        _module_name(PACKAGE / relative) for relative in AFFECTED_CURRENT_PATHS
    }
    for module in sorted(graph):
        if module.startswith("history") or module in affected_modules:
            dependencies = ", ".join(sorted(graph[module])) or "(none)"
            lines.append(f"- `{module}` → {dependencies}")
    lines.extend(
        [
            "",
            "## Physical line-count report",
            "",
            "Comments and docstrings are counted; no production file is excluded from the 1,000-line and 300-line gates.",
            "",
            "| File | Physical lines |",
            "| --- | ---: |",
        ]
    )
    for path in affected:
        relative = _relative(path)
        lines.append(f"| `{relative}` | {line_counts[relative]} |")
    lines.extend(
        [
            "",
            "### Affected function and method line counts",
            "",
            "Every function and method in every affected production module is "
            "listed, including definitions at or below 200 lines. Inclusive "
            "physical spans count decorators, comments, and docstrings.",
            "",
            "| File | Function or method | Physical lines |",
            "| --- | --- | ---: |",
        ]
    )
    for relative, name, length in function_counts:
        if relative in AFFECTED_CURRENT_PATHS:
            lines.append(f"| `{relative}` | `{name}` | {length} |")
    lines.extend(["", "### Explicit decomposition and cohesion review", ""])
    for relative, name, length in function_counts:
        if length > 200:
            key = f"{relative}:{name}"
            lines.append(f"- `{key}` ({length} lines): {COHESION_REVIEWS[key]}")
    lines.extend(
        [
            "",
            "## Zero-residue and deletion inventory",
            "",
            "| Former carrier/copy | Final disposition |",
            "| --- | --- |",
            "| `solver/historical.py` fused multi-root solver and reducers | Deleted; every accepted action uses `solve_selected_action_plan`. |",
            "| `CompiledMultiRootSemantics` and `CompiledSemanticRootIndex` | Deleted; accepted roots retain only actor, action ID, and exact pre-action boundary. |",
            "| `solve_exact_selected_program` catalogue wrapper | Deleted; the shared selected solver is the sole selected-action interface. |",
            "| Historical clue-context carrier and translator | Deleted; current and accepted clues call `prepare_clue_context` and `compile_clue_action_plan`. |",
            "| Historical/current Play/Discard and relationship names | Deleted; action-local owners are phase-neutral. |",
            "| Historical semantic tape schemas and old compiler | Deleted; the chronological graph has typed nodes, edges, stable relationship IDs, and boundary views. |",
            "| Obsolete multi-root capacities, caches, diagnostics, and profiler counters | Deleted with the multi-root solver. |",
            "| `profiling/rendering.py` historical multi-root limit label and grouped-calculation telemetry row | Deleted with `HISTORICAL_MULTI_ROOT_SOLVER_INVOCATIONS`; canonical historical-root telemetry remains. |",
            "| Private layout/helper tests for historical carriers | Deleted; supported selected-training and installed-profiler scenarios retain behavioral coverage. |",
            "| Old owners under `rules/clues/history.py`, `rules/relationships/{advancement,replay}.py`, and `solver/source_schema.py` | Deleted; chronological ownership and Source schemas live under `history/`. |",
            "",
            "Every former historical compiler, rule copy, carrier, translator, schema, capacity, import, compatibility route, and private test is canonical or deleted; none remains deprecated, unreachable, or comparison-only.",
            "",
            "## Chronological graph proof",
            "",
            "`SourceNodeKind` fixes transition/lane-major coordinates for Convention Applications, Derived Beliefs, Play Connections, Connection Obligations, Justification Formulas, and Meaning Constraints. `compile_source_graph` emits stable node and edge arrays whose Source transition is the chronology coordinate. Disabled convention Sources remove their derived nodes; Literal and Grounded Program rows are outside this graph and cannot be retracted. Boundary views compact only surviving relationships and preserve creation-time relationship identities.",
            "",
            "## Supported test-file inventory",
            "",
            "| Test file | Supported coverage retained for #233 |",
            "| --- | --- |",
            "| `test_workflow_scenarios.py` | Selected-training chronology, actor-relative hidden evidence, Play/Discard, direct/focused clue rules, Save/2-Save/Critical-Save, Prompt/Finesse relationship advancement, installed-profiler hindsight, and Mistaken Action publication. |",
            "| `test_replay_architecture.py` | Executable ownership, dependency, residue, export, size, and no-facade gate through this generator. |",
            "| `test_capacity_proofs.py` | Retained topology and canonical Program allocation proof after obsolete historical capacities were deleted. |",
            "",
            "## Final public exports and no-facade proof",
            "",
            "| Module boundary | Final export inventory |",
            "| --- | --- |",
            "| H-Group package root | `FollowViolation`, `HGroupRuntime` |",
            "| `history/__init__.py` | None; empty package marker |",
            "| Deleted solver historical surface | None; no compatibility export or alias |",
            "| Direct history modules | Private implementation modules imported by named owner only |",
            "",
            "The executable gate rejects old files and tokens, generic catch-all basenames, rule-to-history imports, private history reach-through, dependency cycles, oversized files/functions, missing cohesion reviews, and any divergence between current and accepted action plan owners. No forwarder, re-export facade, speculative adapter, or distributed historical monolith remains.",
            "",
            "## Validation evidence",
            "",
            "The issue #233 implementation commits record the permitted targeted checks, architecture gate, compileall check, generator idempotence check, inventory-to-diff comparison, and their actual passing results.",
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
    """Write the validated architecture evidence."""

    REPORT.write_text(render(), encoding="utf-8")


if __name__ == "__main__":
    main()
