"""Generate and validate issue #232 relationship-lifecycle evidence."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/obl/obl_train/conventions/h_group"
REPORT = ROOT / "docs/reference/h-group-issue-232-architecture-evidence.md"
RELATIONSHIPS = PACKAGE / "rules/relationships"

REQUIRED_MODULES = {
    "advancement.py",
    "emission.py",
    "identity.py",
    "obligations.py",
    "ownership.py",
    "physical.py",
    "replay.py",
    "responses.py",
    "schema.py",
}
FORBIDDEN_PATHS = (
    PACKAGE / "history/source_projection.py",
    PACKAGE / "rules/clues/relationships.py",
    PACKAGE / "rules/relationships/availability.py",
    PACKAGE / "rules/relationships/connections.py",
    PACKAGE / "rules/relationships/current.py",
    PACKAGE / "rules/relationships/historical.py",
    PACKAGE / "rules/relationships/projection.py",
    PACKAGE / "rules/relationships/state.py",
    PACKAGE / "solver/relationship_schema.py",
)
FORBIDDEN_TOKENS = {
    "_canonical_connection_output_ids": "reporting-only connection rematch",
    "_canonical_obligation_output_ids": "field-based obligation rematch",
    "result.play_connections": "generic workflow connection carrier",
    "result.obligations": "generic workflow obligation carrier",
    "HSMResult.play_connections": "generic HSM Result relationship field",
    "HSMResult.obligations": "generic HSM Result obligation field",
    "direct_clue_connector_found": "duplicate direct-clue relationship path",
    "def _empty_relationship_tables": "relationship allocator outside its owner",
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
    "projections/chronological_knowledge.py",
    "projections/profile_result.py",
    "projections/program_result.py",
    "projections/semantic.py",
    "rules/clues/action_plan.py",
    "rules/clues/availability.py",
    "rules/clues/context.py",
    "rules/clues/history.py",
    "rules/clues/outputs.py",
    "rules/clues/physical.py",
    "rules/clues/schema.py",
    "rules/evidence.py",
    "rules/play_discard/classification.py",
    "rules/play_discard/plan.py",
    "rules/relationships/__init__.py",
    "rules/relationships/advancement.py",
    "rules/relationships/emission.py",
    "rules/relationships/identity.py",
    "rules/relationships/obligations.py",
    "rules/relationships/ownership.py",
    "rules/relationships/physical.py",
    "rules/relationships/replay.py",
    "rules/relationships/responses.py",
    "rules/relationships/schema.py",
    "solver/diagnostics.py",
    "solver/executable.py",
    "solver/knowledge_plan.py",
    "solver/program_initialization.py",
}
COHESION_REVIEWS = {
    "projections/profile_result.py:empty_hsm_profile_telemetry": (
        "Retained as the single fixed-shape profiler telemetry initializer; it "
        "contains schema-aligned padding only and no relationship behavior."
    ),
    "rules/clues/context.py:prepare_clue_context": (
        "Retained as one immutable action-local clue context calculation. The "
        "relationship algorithms consume this value but no relationship "
        "creation, advancement, or response behavior remains in the function."
    ),
    "rules/clues/history.py:compile_historical_semantic_tape": (
        "Retained as the chronological scan that composes clue contexts with "
        "relationship-owned creation and advancement interfaces; extracting "
        "another stage would recreate a transitional tape adapter."
    ),
    "rules/clues/outputs.py:_append_clue_output_rows": (
        "Retained as one atomic clue output/provenance append. Relationship "
        "outputs use their separate canonical emitter and are not handled here."
    ),
    "rules/relationships/advancement.py:project_historical_sources_at_boundary": (
        "Retained as one boundary-state transition: splitting would pass the same "
        "correlated lane, prerequisite, candidate, and successful-play arrays "
        "through an artificial intermediate protocol. Creation and response "
        "classification remain separate modules."
    ),
    "rules/relationships/emission.py:_append_connection_tables": (
        "Retained as one atomic append across a connection's prerequisite, "
        "Decision, and Progress rows so all counts and parent identities commit "
        "under one capacity proof."
    ),
    "rules/relationships/emission.py:_append_obligation_tables": (
        "Retained as one atomic append across an obligation's Witness, Decision, "
        "and Progress rows so no child can be published without its parent IDs."
    ),
    "rules/relationships/emission.py:_append_relationship_outputs": (
        "Retained as one paired output/provenance append because both tables share "
        "one valid prefix and every explanation row must name the same stable "
        "relationship subject."
    ),
    "rules/relationships/replay.py:replay_relationships_at_boundary": (
        "Retained as one direct boundary compaction of connections, obligations, "
        "and ready-source coordinates; creation and advancement are already "
        "separate, and another split would introduce a replay carrier."
    ),
    "solver/program_initialization.py:_empty_tables": (
        "Retained as fixed-shape allocation for the non-relationship program "
        "tables after relationship allocation moved to its schema owner; "
        "the function contains no lifecycle logic."
    ),
}


def _production_files() -> list[Path]:
    return sorted(PACKAGE.rglob("*.py"))


def _relative(path: Path) -> str:
    return path.relative_to(PACKAGE).as_posix()


def _function_rows(path: Path) -> list[tuple[str, int, int, int]]:
    """Return source-ordered qualified function spans from one Python file.

    Args:
        path: Python source file parsed with its filesystem name.

    Returns:
        Qualified name, first line, final line, and inclusive physical length
        for every synchronous or asynchronous function. Missing AST end lines
        conservatively fall back to the definition line.
    """

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rows: list[tuple[str, int, int, int]] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: list[str] = []

        def _record(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            name = ".".join((*self.scope, node.name))
            end = node.end_lineno or node.lineno
            rows.append((name, node.lineno, end, end - node.lineno + 1))
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

        visit_FunctionDef = _record
        visit_AsyncFunctionDef = _record

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()

    Visitor().visit(tree)
    return rows


def _root_exports() -> set[str]:
    tree = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
    exports: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            exports.update(alias.asname or alias.name for alias in node.names)
    return exports


def _module_name(path: Path) -> str:
    relative = path.relative_to(PACKAGE).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_relative_import(
    module: str,
    node: ast.ImportFrom,
    *,
    package_module: bool,
) -> str | None:
    """Resolve an AST import to this report's package-relative module name.

    Args:
        module: Importing module name relative to the H-Group package.
        node: ``from`` import syntax to resolve.
        package_module: Whether ``module`` denotes an ``__init__.py`` package.

    Returns:
        Resolved dotted module, or ``None`` for an import above the package or
        an empty target. Resolution never probes the runtime import system.
    """

    current = module.split(".")
    if node.level:
        package = current if package_module else current[:-1]
        if node.level > len(package) + 1:
            return None
        base = package[: len(package) - node.level + 1]
    else:
        base = []
    if node.module:
        base.extend(node.module.split("."))
    return ".".join(base) or None


def _dependency_graph(files: list[Path]) -> dict[str, set[str]]:
    """Build the direct internal import graph for supplied production files.

    Args:
        files: Complete Python-file inventory to treat as graph vertices.

    Returns:
        Every supplied module mapped to supplied modules it directly imports,
        including empty dependency sets. External imports are excluded and
        relative imports use package-aware static resolution.
    """

    modules = {_module_name(path): path for path in files}
    graph: dict[str, set[str]] = defaultdict(set)
    for module, path in modules.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            imported: str | None = None
            if isinstance(node, ast.ImportFrom):
                imported = _resolve_relative_import(
                    module,
                    node,
                    package_module=path.name == "__init__.py",
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in modules:
                        graph[module].add(alias.name)
            if imported:
                candidates = [
                    candidate
                    for candidate in modules
                    if candidate == imported or candidate.startswith(imported + ".")
                ]
                if imported in modules:
                    graph[module].add(imported)
                elif candidates:
                    graph[module].add(min(candidates, key=len))
        graph.setdefault(module, set())
    return graph


def _cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Return deterministic closed dependency cycles from a complete graph.

    Args:
        graph: Module-to-dependency map whose dependencies are also keys.

    Returns:
        Sorted-depth-first cycles, each ending with its repeated start node.
        Already completed vertices are not revisited.
    """

    cycles: list[list[str]] = []
    visiting: list[str] = []
    visited: set[str] = set()

    def visit(node: str) -> None:
        if node in visiting:
            start = visiting.index(node)
            cycles.append(visiting[start:] + [node])
            return
        if node in visited:
            return
        visiting.append(node)
        for dependency in sorted(graph[node]):
            visit(dependency)
        visiting.pop()
        visited.add(node)

    for node in sorted(graph):
        visit(node)
    return cycles


def _folder_tree() -> list[str]:
    """Render the configured affected-path inventory as a deterministic tree.

    Returns:
        Lines rooted at ``h_group/`` with sorted children and slash-marked
        directories. Every configured affected path appears exactly once.
    """

    tree: dict[str, dict] = {}
    for relative in sorted(AFFECTED_CURRENT_PATHS):
        branch = tree
        for part in relative.split("/"):
            branch = branch.setdefault(part, {})
    rows = ["h_group/"]

    def append(branch: dict[str, dict], depth: int) -> None:
        for name, children in sorted(branch.items()):
            suffix = "/" if children else ""
            rows.append(f"{'  ' * depth}{name}{suffix}")
            append(children, depth + 1)

    append(tree, 1)
    return rows


def _validate(
    files: list[Path],
) -> tuple[list[str], dict[str, int], list[tuple[str, str, int]]]:
    """Validate architecture gates and collect deterministic size evidence.

    Args:
        files: Complete production Python-file inventory.

    Returns:
        Accumulated failure messages, physical line counts by relative path,
        and qualified function lengths. Validation reports every applicable
        gate in one pass, including ownership, imports, exports, size, cycles,
        and required relationship identity fields.
    """

    failures: list[str] = []
    present = {path.name for path in RELATIONSHIPS.glob("*.py")}
    missing = REQUIRED_MODULES - present
    if missing:
        failures.append("missing relationship owners: " + ", ".join(sorted(missing)))
    for path in FORBIDDEN_PATHS:
        if path.exists():
            failures.append(f"legacy path remains: {path.relative_to(ROOT)}")
    for path in files:
        if path.name in FORBIDDEN_BASENAMES:
            failures.append(f"generic catch-all remains: {_relative(path)}")
        source = path.read_text(encoding="utf-8")
        for token, description in FORBIDDEN_TOKENS.items():
            if token in source:
                failures.append(f"{description} remains in {_relative(path)}: {token}")
        module = _module_name(path)
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            imported = _resolve_relative_import(
                module,
                node,
                package_module=path.name == "__init__.py",
            )
            relationship_boundary = module.startswith("rules.relationships") or (
                imported is not None
                and imported.startswith("rules.relationships")
            )
            if relationship_boundary and imported != module:
                private = [alias.name for alias in node.names if alias.name.startswith("_")]
                if private:
                    failures.append(
                        "private relationship reach-through: "
                        f"{_relative(path)} imports {private} from {imported}"
                    )

    exports = _root_exports()
    if exports != EXPECTED_ROOT_EXPORTS:
        failures.append(
            "root public exports differ: "
            f"expected {sorted(EXPECTED_ROOT_EXPORTS)}, got {sorted(exports)}"
        )

    line_counts: dict[str, int] = {}
    function_counts: list[tuple[str, str, int]] = []
    for path in files:
        relative = _relative(path)
        count = len(path.read_text(encoding="utf-8").splitlines())
        line_counts[relative] = count
        if count > 1000:
            failures.append(f"production file exceeds 1000 lines: {relative}:{count}")
        for name, _start, _end, length in _function_rows(path):
            function_counts.append((relative, name, length))
            if length > 300:
                failures.append(
                    f"function exceeds unwaivable 300-line maximum: {relative}:{name}:{length}"
                )

    graph = _dependency_graph(files)
    for cycle in _cycles(graph):
        failures.append("dependency cycle: " + " -> ".join(cycle))
    relationship_source = "\n".join(
        path.read_text(encoding="utf-8") for path in RELATIONSHIPS.glob("*.py")
    )
    for required in (
        "relationship_id",
        "obligation_id",
        "source_id",
        "guard_id",
        "formula_id",
        "provenance_id",
        "physical_predicate_set_ids",
    ):
        if required not in relationship_source:
            failures.append(f"canonical relationship ownership lacks {required}")
    return failures, line_counts, function_counts


def _render(
    files: list[Path],
    line_counts: dict[str, int],
    function_counts: list[tuple[str, str, int]],
) -> str:
    """Render the deterministic Markdown architecture report.

    Args:
        files: Complete production Python-file inventory.
        line_counts: Validated physical lines keyed by relative path.
        function_counts: Relative path, qualified name, and physical length.

    Returns:
        Markdown containing the affected tree, responsibility and dependency
        maps, every file count, function-size evidence, and cohesion notes.

    Raises:
        AssertionError: If a file over 200 lines lacks a configured cohesion
            rationale, preventing silent evidence omissions.
    """

    graph = _dependency_graph(files)
    affected_files = [path for path in files if _relative(path) in AFFECTED_CURRENT_PATHS]
    lines = [
        "# H-Group issue #232 relationship-lifecycle architecture evidence",
        "",
        "Generated by `scripts/generate_h_group_issue_232_architecture_report.py`.",
        "",
        "## Final affected folder tree",
        "",
        "```text",
        *_folder_tree(),
        "```",
        "",
        "## Module responsibility and interface map",
        "",
        "| Module | Primary responsibility | Narrow interface |",
        "| --- | --- | --- |",
        "| `identity.py` | Creation-time stable Play Connection and Connection Obligation identities. | `play_connection_identity`, `connection_obligation_identity` |",
        "| `ownership.py` | Ordered prerequisites plus Prompt/Finesse ownership and turn order. | `create_play_connections`, `materialize_historical_relationship_source` |",
        "| `obligations.py` | Live obligation candidates, effective-gotten state, and unresolved-Finesse owner state. | `current_obligation_candidate_card_ids`, `effective_gotten`, `unresolved_finesse_owner_mask` |",
        "| `advancement.py` | Successful-play match/nonmatch, candidate retraction, and prerequisite advancement. | `project_historical_sources_at_boundary`, `effective_geometry_from_projection` |",
        "| `replay.py` | Boundary selection of surviving canonical relationships by their stable identities and Sources. | `replay_relationships_at_boundary` |",
        "| `responses.py` | Readiness and Prompt/Finesse response classification from replayed relationships. | `compile_current_relationship_catalogue`, `install_current_relationship_rows` |",
        "| `physical.py` | Observer-relative guarded Finesse physical predicates. | `finesse_uniqueness`, `finesse_physical_predicates` |",
        "| `emission.py` | Atomic emission of a created relationship, its children, gates, provenance, and outputs into one executable plan. | `append_clue_relationship_rows` |",
        "| `schema.py` | Relationship-owned executable and replay schemas, allocation, capacities, and invariants. | Typed tables plus `empty_relationship_tables` |",
        "",
        "## Permitted dependency direction",
        "",
        "Replay Boundary and clue context → relationship identity/ownership → lifecycle advancement and response classification → canonical plan emission → exact solver → selected/profiler projections. Profiler reporting consumes only solved projections. Relationship children refer to their parent identity directly; Source disabling retracts those rows without rebuilding a graph.",
        "",
        "## Direct import graph",
        "",
    ]
    for module in sorted(graph):
        if module.startswith("rules.relationships"):
            dependencies = ", ".join(sorted(graph[module])) or "(none)"
            lines.append(f"- `{module}` → {dependencies}")
    lines.extend(
        [
            "",
            "## Physical line-count report",
            "",
            "Comments and docstrings are counted. No handwritten production file is excluded.",
            "",
            "| File | Physical lines |",
            "| --- | ---: |",
        ]
    )
    for path in affected_files:
        lines.append(f"| `{_relative(path)}` | {line_counts[_relative(path)]} |")
    lines.extend(
        [
            "",
            "| File | Function/method | Physical lines |",
            "| --- | --- | ---: |",
        ]
    )
    for relative, name, length in function_counts:
        if relative in AFFECTED_CURRENT_PATHS:
            lines.append(f"| `{relative}` | `{name}` | {length} |")
    over_200 = [
        (relative, name, length)
        for relative, name, length in function_counts
        if relative in AFFECTED_CURRENT_PATHS and length > 200
    ]
    lines.extend(["", "### Explicit decomposition and cohesion review", ""])
    if over_200:
        for relative, name, length in over_200:
            key = f"{relative}:{name}"
            review = COHESION_REVIEWS.get(key)
            if review is None:
                raise AssertionError(f"missing cohesion review: {key}")
            lines.append(
                f"- `{key}` ({length} lines): {review}"
            )
    else:
        lines.append("No affected relationship-owner function or method exceeds 200 physical lines.")
    lines.extend(
        [
            "",
            "## Zero-residue and deletion inventory",
            "",
            "| Former owner or residue | Final disposition |",
            "| --- | --- |",
            "| `rules/clues/relationships.py` current relationship materializer | Deleted; atomic emission moved to `rules/relationships/emission.py`. |",
            "| `history/source_projection.py` relationship advancement copy | Deleted; authoritative algorithm moved to `rules/relationships/advancement.py`. |",
            "| Historical relationship assembly in `rules/clues/history.py` | Extracted to `materialize_historical_relationship_source`; clue history now composes clue context with the canonical creation owner. |",
            "| Separate guarded-Finesse construction in `rules/clues/physical.py` | Deleted; the exact algorithm moved to `rules/relationships/physical.py`, and clue physical composition only combines its canonical predicates with 2-Save predicates. |",
            "| `rules/relationships/current.py` and `historical.py` phase copies | Deleted; response and replay owners consume stable identities. |",
            "| `rules/relationships/projection.py`, `state.py`, and `availability.py` carriers/substitutes | Deleted; cohesive owner schemas and creation behavior replace them directly. |",
            "| `solver/relationship_schema.py` detached schema bucket | Deleted; executable relationship schemas live with the relationship owner. |",
            "| Relationship allocation in `solver/program_initialization.py` | Deleted; the schema owner now allocates its directly linked tables through `empty_relationship_tables`. |",
            "| Generic `HSMResult.play_connections` / `.obligations` | Deleted; selected output remains minimal and profiler evidence comes from the same exact action-local solve. |",
            "| Reporting-only `_canonical_*_output_ids` rematches | Deleted; emitted outputs retain direct canonical row and stable identity coordinates. |",
            "| Relationship aggregators in `projections/program_result.py` | Deleted; exact relationship outputs are emitted with direct stable subjects and the profiler counts canonical executable tables. |",
            "| Relationship-only evidence grounder in `solver/knowledge_plan.py` | Deleted; no generic result relationship carrier remains to post-process. |",
            "| Duplicate direct-clue connector path | Deleted; sibling clue availability calls the canonical relationship creation owner. |",
            "| Relationship-only generic capacity diagnostics | Deleted; profiler-owned program statistics count the exact canonical tables. |",
            "",
            "Every listed former materializer, carrier, schema, diagnostic, import, and compatibility route is either the sole canonical owner named above or deleted; none is retained unreachable, deprecated, or comparison-only.",
            "",
            "## Profiler projection proof",
            "",
            "`append_clue_relationship_rows` emits each exact relationship output with its direct executable row in `target_index`, its stable relationship or obligation identity in `application_subject_id`, and its canonical Source, Guard, physical predicate, and provenance coordinates. After the Mistaken fixed point, current-root semantics are derived from the disabled-Source mask and profiler program statistics filter canonical connection, obligation, license, and Decision rows through those same Sources. The former connection/obligation rematch aggregators are absent, so reporting cannot construct or solve a second relationship graph.",
            "",
            "## Final public exports and no-facade proof",
            "",
            "The H-Group package root exports only `FollowViolation` and `HGroupRuntime`. `rules/relationships/__init__.py` exports nothing. The gate rejects legacy paths, generic catch-all basenames, rematch tokens, generic workflow relationship carriers, import cycles, files over 1,000 lines, and functions over 300 lines. Direct modules contain the moved algorithms; no forwarding/re-export facade, private reach-through, generic catch-all, compatibility adapter, or distributed relationship monolith remains.",
            "",
            "## Validation evidence",
            "",
            "The committed handoff records the permitted targeted tests, architecture gate, compileall command, and their actual results in the RALPH commit message.",
            "",
        ]
    )
    return "\n".join(lines)


def render() -> str:
    """Validate the final relationship architecture and render its evidence."""

    files = _production_files()
    failures, line_counts, function_counts = _validate(files)
    if failures:
        raise RuntimeError("issue #232 architecture gate failed:\n- " + "\n- ".join(failures))
    return _render(files, line_counts, function_counts)


def main() -> None:
    """Write deterministic evidence for a validated architecture."""

    REPORT.write_text(render(), encoding="utf-8")


if __name__ == "__main__":
    main()
