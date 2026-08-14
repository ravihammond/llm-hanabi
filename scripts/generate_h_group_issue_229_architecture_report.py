"""Generate executable architecture evidence for H-Group issue #229."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "src/obl/obl_train/conventions/h_group"
TEST_SOURCE = REPO / "tests/obl/obl_train/conventions/h_group"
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
    "rules/play_discard/ownership.py",
    "rules/play_discard/clue_license_context.py",
    "rules/play_discard/licenses.py",
    "history/knowledge.py",
    "history/program_schema.py",
    "outcomes.py",
    "projections/program_schema.py",
    "projections/row_packing.py",
    "rules/relationships/program_schema.py",
    "solver/source_formulas.py",
    "solver.py",
)
FORBIDDEN_BASENAMES = {
    "common.py",
    "compilation.py",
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
    "PlayDiscardClassification",
    "SelectedRelationshipState",
    "HierarchyWork",
    "PhysicalEvaluationPlan",
    "SolverPlan",
    "TrainingWorldFold",
    "WorldFold",
    "SelectedPlayDiscardState",
    "_attach_response_dependencies",
    "_classify_action",
    "_play_discard_rule_rows",
    "_project_current_action_facts",
    "analyze_selected_action",
    "analyze_selected_semantics",
    "classify_current_action",
    "evaluate_physical_action",
    "finalize_profiled_play_discard",
    "project_profiler_catalogue",
    "project_selected_follow_violation",
    "remove_provisional_play_discard_rows",
    "select_play_discard_state",
    "select_relationship_state",
)
EXPECTED_EXPORTS = ("FollowViolation", "HGroupRuntime")

PLAY_DISCARD_OWNER = "rules/play_discard/classification.py"
RELATIONSHIP_OWNER_PREFIX = "rules/relationships/"
PLAY_DISCARD_RULE_TOKENS = (
    "TRASH_BEFORE_CHOP",
    "EARLY_GAME",
    "KNOWN_TRASH_DISCARD",
    "CHOP_DISCARD",
)
RELATIONSHIP_RULE_TOKENS = ("PROMPT_RESPONSE", "FINESSE_RESPONSE")
REPORTING_FORBIDDEN_CALL_PREFIXES = (
    "classify_",
    "compile_",
    "evaluate_",
    "solve_",
)
DOCUMENTED_TRANSFORMATIONS = {
    (
        "rules/clues/license_context.py",
        "prepare_historical_clue_license_context",
    ),
    ("rules/clues/licenses.py", "_compile_physical_license_rows"),
    ("rules/clues/licenses.py", "compile_clue_action_license_opportunities"),
    ("rules/relationships/licenses.py", "_response_dependency_rows"),
    ("rules/relationships/licenses.py", "attach_response_dependencies"),
    ("rules/play_discard/classification.py", "_classify_play_discard"),
    (
        "rules/play_discard/classification.py",
        "compile_current_play_discard_classification",
    ),
}

# Dependencies point from a consumer to the owners it may import. This is the
# path-contracted form of the dependencies-first order documented by the PRD.
OWNER_DEPENDENCIES = {
    "replay": set(),
    "solver": {"replay"},
    "rules": {"replay", "solver"},
    "history": {"replay", "rules", "solver"},
    "projections": {"history", "replay", "rules", "solver"},
    "<root>": {"projections", "replay", "solver"},
    "profiling": {"<root>", "projections", "replay", "rules", "solver"},
}

RESPONSIBILITIES = (
    (
        "replay/",
        "authority normalization, archive chronology, and one observer projection",
    ),
    ("history/", "chronological archive facts and relationship materialization"),
    ("solver/", "sole exact propagation, cardinality, matching, support, and folds"),
    ("rules/play_discard/", "current Play/Discard formulas, evidence, and final rows"),
    (
        "rules/relationships/",
        "Prompt/Finesse ownership, readiness, progress, and retraction",
    ),
    (
        "projections/",
        "chronological composition plus selected/profile collectors over one exact solve",
    ),
    ("profiling/", "command execution and reporting from retained solve telemetry"),
    ("runtime.py", "narrow composition for the two supported runtime pathways"),
)

DISPOSITIONS = (
    (
        "current Play/Discard classifier, final rows, and discard evidence",
        "sole canonical owner",
        "rules/play_discard/classification.py compiled into the exact executable",
    ),
    (
        "current Prompt/Finesse readiness, response, and retraction",
        "sole canonical owner",
        "rules/relationships/",
    ),
    (
        "selected and candidate hierarchy reduction",
        "sole canonical owner",
        "solver/hierarchy.py invoked by exact interpretation reducers",
    ),
    (
        "_shared_core/analyzer.py",
        "deleted",
        "rules/play_discard/classification.py; rules/relationships/current.py",
    ),
    (
        "_shared_core/clue_availability.py",
        "deleted",
        "rules/clues/availability.py is the sole canonical owner",
    ),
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
        "deleted",
        "owned modules in history/, projections/, rules/, and solver/",
    ),
    ("root solver.py", "deleted", "solver/ exact-domain modules"),
    (
        "root contract.py",
        "deleted",
        "replay, rule, projection, and solver-owned schemas",
    ),
    ("root program.py", "deleted", "solver/executable.py and owned schema modules"),
    ("root pipeline.py", "deleted", "projections/evaluation.py"),
    (
        "root physical_semantics.py",
        "deleted",
        "no adapter; exact domains flow directly",
    ),
    (
        "root profiler/ and profile*.py",
        "deleted",
        "profiling/ command/reporting ownership",
    ),
    (
        "provisional Play/Discard row clearing and post-solve replacement",
        "deleted",
        "pre-solve owner rows retained by the exact result",
    ),
    (
        "tracer hierarchy-work tests",
        "deleted",
        "public selected/profile parity plus exact-solve counter evidence",
    ),
    (
        "SelectedPlayDiscardState and SelectedRelationshipState carriers",
        "deleted",
        "durable relationship facts and exact solver result",
    ),
    (
        "play_discard/ownership.py forwarding adapter",
        "deleted",
        "no replacement adapter",
    ),
    (
        "play_discard/clue_license_context.py cross-family context",
        "deleted",
        "clues/license_context.py and relationships/clue_context.py",
    ),
    (
        "play_discard/licenses.py cross-family aggregate compiler",
        "deleted",
        "clues/licenses.py and relationships/licenses.py",
    ),
    (
        "projection/history/relationship duplicate executable schemas",
        "deleted",
        "solver/source_schema.py, output_schema.py, and relationship_schema.py",
    ),
    (
        "projection-owned classifier result boundary imported by rules",
        "deleted",
        "rules/evidence.py and solver-owned executable vocabulary",
    ),
    (
        "transitional Play/Discard plans, folds, matchers, and propagators",
        "deleted",
        "general exact behavior remains solely under solver/",
    ),
    (
        "Play/Discard-only capacities, allocators, caches, and diagnostics",
        "deleted",
        "solver-owned general capacities and diagnostics",
    ),
    (
        "tracer-only Play/Discard schemas and explanation adapters",
        "deleted",
        "candidate-local exact output contributions",
    ),
    (
        "displaced Play/Discard imports and compatibility tests",
        "deleted",
        "public selected/profiler workflow scenarios",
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


def module_contract(tree: ast.Module) -> str:
    """Return the first sentence of one required module ownership contract."""

    docstring = ast.get_docstring(tree, clean=True)
    if not docstring:
        raise AssertionError("every production module needs an ownership docstring")
    return " ".join(docstring.split()).split(". ", 1)[0].rstrip(".") + "."


def public_interfaces(tree: ast.Module) -> tuple[str, ...]:
    """Return public top-level classes and functions declared by one module."""

    return tuple(
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    )


def call_identifier(node: ast.Call) -> str | None:
    """Return the terminal identifier of one direct or attribute call."""

    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def call_locations(
    trees: dict[str, ast.Module], identifier: str
) -> list[tuple[str, int]]:
    """Return every production call site for one terminal identifier."""

    return sorted(
        (relative, node.lineno)
        for relative, tree in trees.items()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and call_identifier(node) == identifier
    )


def shallow_forwarder(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether a function only returns one delegated call."""

    body = list(node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body.pop(0)
    return (
        len(body) == 1
        and isinstance(body[0], ast.Return)
        and isinstance(body[0].value, ast.Call)
    )


def documented_arguments(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Return parameter entries from one cleaned Google-style Args section."""

    docstring = ast.get_docstring(node, clean=True) or ""
    lines = docstring.splitlines()
    try:
        start = lines.index("Args:") + 1
    except ValueError:
        return []
    arguments: list[str] = []
    for line in lines[start:]:
        if line and not line.startswith(" "):
            break
        stripped = line.strip()
        if (
            line.startswith("    ")
            and not line.startswith("        ")
            and ":" in stripped
        ):
            arguments.append(stripped.split(":", 1)[0])
    return arguments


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


def owner_name(module: str) -> str:
    """Return the declared domain owner for a source-relative module."""

    return module.split(".", 1)[0] if "." in module else "<root>"


def contracted_owner_graph(
    graph: dict[str, set[str]],
) -> tuple[dict[str, set[str]], dict[tuple[str, str], list[tuple[str, str]]]]:
    """Contract module imports to domain owners with concrete edge evidence."""

    contracted = {owner: set() for owner in OWNER_DEPENDENCIES}
    evidence: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for module, dependencies in graph.items():
        owner = owner_name(module)
        if owner not in contracted:
            raise AssertionError(f"undeclared H-Group owner: {owner}")
        for dependency in sorted(dependencies):
            dependency_owner = owner_name(dependency)
            if dependency_owner == owner:
                continue
            contracted[owner].add(dependency_owner)
            evidence[(owner, dependency_owner)].append((module, dependency))
    return contracted, evidence


def validate(
    files: list[Path], graph: dict[str, set[str]]
) -> list[tuple[str, int, str]]:
    """Validate residue, boundaries, exports, and physical size limits."""

    trees = {
        path.relative_to(SOURCE).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
        for path in files
    }
    for relative in FORBIDDEN_PATHS:
        if (SOURCE / relative).exists():
            raise AssertionError(f"legacy path remains: {relative}")
    for path in sorted(TEST_SOURCE.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for symbol in FORBIDDEN_SYMBOLS:
            if symbol in text:
                raise AssertionError(f"displaced compatibility test remains: {path}")
        for module in (
            "play_discard.ownership",
            "play_discard.licenses",
            "play_discard.clue_license_context",
        ):
            if module in text:
                raise AssertionError(f"test imports displaced module {module}: {path}")
    for path in files:
        relative = path.relative_to(SOURCE).as_posix()
        if path.name in FORBIDDEN_BASENAMES:
            raise AssertionError(f"generic dumping-ground module remains: {path}")
        text = path.read_text(encoding="utf-8")
        for symbol in FORBIDDEN_SYMBOLS:
            if symbol in text:
                raise AssertionError(f"displaced symbol {symbol} remains in {path}")
        line_count = len(text.splitlines())
        if line_count > 1000:
            raise AssertionError(f"production file exceeds 1000 lines: {path}")
        tree = trees[relative]
        module_contract(tree)
        if any(
            isinstance(node, ast.ImportFrom)
            and any(alias.name == "*" for alias in node.names)
            for node in ast.walk(tree)
        ):
            raise AssertionError(f"star-import facade remains: {relative}")
        functions = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
        if (
            path.name != "__init__.py"
            and functions
            and not classes
            and all(shallow_forwarder(function) for function in functions)
        ):
            raise AssertionError(f"shallow forwarding module remains: {relative}")

        if relative.startswith("rules/") and relative != "rules/meaning.py":
            for token in PLAY_DISCARD_RULE_TOKENS:
                if token in text and relative != PLAY_DISCARD_OWNER:
                    raise AssertionError(
                        f"Play/Discard semantic {token} escaped its owner: {relative}"
                    )
            for token in RELATIONSHIP_RULE_TOKENS:
                if token in text and not relative.startswith(RELATIONSHIP_OWNER_PREFIX):
                    raise AssertionError(
                        f"relationship semantic {token} escaped its owner: {relative}"
                    )

    play_discard_tree = trees[PLAY_DISCARD_OWNER]
    relationship_imports = [
        alias.name
        for node in ast.walk(play_discard_tree)
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and "relationships" in node.module
        for alias in node.names
    ]
    if relationship_imports != ["CurrentRelationshipFacts"]:
        raise AssertionError(
            "Play/Discard must consume only CurrentRelationshipFacts; got "
            f"{relationship_imports}"
        )
    relationship_attributes = {
        node.attr
        for node in ast.walk(play_discard_tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "relationships"
    }
    durable_relationship_facts = {
        "effective_gotten_by_slot",
        "finesse_follow",
        "prompt_follow",
        "ready_play",
    }
    if relationship_attributes - durable_relationship_facts:
        raise AssertionError(
            "Play/Discard reaches through the relationship boundary: "
            f"{sorted(relationship_attributes - durable_relationship_facts)}"
        )

    compiler_calls = call_locations(
        trees, "compile_current_play_discard_classification"
    )
    if len(compiler_calls) != 1 or compiler_calls[0][0] != (
        "projections/action_context.py"
    ):
        raise AssertionError(
            "current Play/Discard compiler must have one pre-solve composition call; "
            f"got {compiler_calls}"
        )
    for exact_entry in (
        "solve_exact_selected_program",
        "solve_exact_catalogue_program",
    ):
        locations = call_locations(trees, exact_entry)
        if len(locations) != 1 or locations[0][0] != "projections/action_context.py":
            raise AssertionError(
                f"{exact_entry} must have one projection call; got {locations}"
            )
    for relative, tree in trees.items():
        for function in (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ):
            calls = {
                call_identifier(node)
                for node in ast.walk(function)
                if isinstance(node, ast.Call)
            }
            if "compile_current_play_discard_classification" in calls and (
                "solve_exact_selected_program" in calls
                or "solve_exact_catalogue_program" in calls
            ):
                raise AssertionError(
                    f"classification and exact solve are interleaved in {relative}:"
                    f"{function.lineno}"
                )

    catalogue_function = next(
        node
        for node in trees["solver/catalogue.py"].body
        if isinstance(node, ast.FunctionDef)
        and node.name == "solve_exact_catalogue_program"
    )
    candidate_solve_calls = [
        node
        for node in ast.walk(catalogue_function)
        if isinstance(node, ast.Call)
        and call_identifier(node) == "_enumerate_selected_program_with_work"
    ]
    if len(candidate_solve_calls) != 1:
        raise AssertionError(
            "catalogue candidates must use one exact selected solve route"
        )

    reporting_tree = trees["profiling/reporting.py"]
    forbidden_reporting_calls = sorted(
        {
            identifier
            for node in ast.walk(reporting_tree)
            if isinstance(node, ast.Call)
            if (identifier := call_identifier(node)) is not None
            if identifier.startswith(REPORTING_FORBIDDEN_CALL_PREFIXES)
        }
    )
    if forbidden_reporting_calls:
        raise AssertionError(
            "report construction performs semantic/physical evaluation: "
            f"{forbidden_reporting_calls}"
        )

    for relative, function_name in sorted(DOCUMENTED_TRANSFORMATIONS):
        function = next(
            (
                node
                for node in trees[relative].body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == function_name
            ),
            None,
        )
        if function is None:
            raise AssertionError(
                f"documented transformation disappeared: {relative}:{function_name}"
            )
        signature_arguments = [
            argument.arg
            for argument in (
                *function.args.posonlyargs,
                *function.args.args,
                *function.args.kwonlyargs,
            )
            if argument.arg not in {"self", "cls"}
        ]
        if function.args.vararg is not None:
            signature_arguments.append(function.args.vararg.arg)
        if function.args.kwarg is not None:
            signature_arguments.append(function.args.kwarg.arg)
        args_entries = documented_arguments(function)
        if args_entries != signature_arguments:
            raise AssertionError(
                f"Google Args mismatch in {relative}:{function.lineno}: "
                f"signature={signature_arguments}, documented={args_entries}"
            )
        docstring = ast.get_docstring(function, clean=True) or ""
        required_contract_terms = ("Returns:", "shape", "mask")
        missing_terms = [
            term for term in required_contract_terms if term not in docstring
        ]
        if missing_terms or not any(
            term in docstring.lower()
            for term in ("hidden", "observer", "privacy", "private")
        ):
            raise AssertionError(
                f"incomplete shape/privacy contract in {relative}:{function.lineno}"
            )

    if {disposition for _, disposition, _ in DISPOSITIONS} - {
        "deleted",
        "sole canonical owner",
    }:
        raise AssertionError("inventory dispositions must be binary and literal")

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
        tree = trees[relative]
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
    owner_graph, owner_evidence = contracted_owner_graph(graph)
    for owner, dependencies in owner_graph.items():
        forbidden = dependencies - OWNER_DEPENDENCIES[owner]
        if forbidden:
            dependency = sorted(forbidden)[0]
            examples = ", ".join(
                f"{module}->{target}"
                for module, target in owner_evidence[(owner, dependency)][:3]
            )
            raise AssertionError(
                f"forbidden owner dependency {owner}->{dependency}: {examples}"
            )
    topological_order(owner_graph)
    return reviews


def render() -> str:
    """Render the complete checked evidence report."""

    files = production_files()
    graph = import_graph(files)
    reviews = validate(files, graph)
    trees = {
        path.relative_to(SOURCE).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
        for path in files
    }
    owner_graph, owner_evidence = contracted_owner_graph(graph)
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
        "Every production module is included. Interfaces are direct top-level definitions,",
        "not inferred re-exports; `—` marks an intentionally private composition module.",
        "",
        "| Module | Direct public interface | Module contract |",
        "| --- | --- | --- |",
        *(
            f"| `{relative}` | "
            f"`{'; '.join(public_interfaces(trees[relative])) or '—'}` | "
            f"{module_contract(trees[relative])} |"
            for relative in sorted(trees)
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
        "Every disposition is validated to be literally `sole canonical owner` or `deleted`.",
        "The generator rejects every former path, displaced symbol/call, generic catch-all",
        "basename, star-import or shallow-forwarder facade, package-root export change,",
        "cross-owner private import, owner violation, dependency cycle, file over 1000 physical",
        "lines, and function over 300 physical lines. It also compares every parameter of the",
        f"{len(DOCUMENTED_TRANSFORMATIONS)} shape-sensitive affected transformations against its",
        "Google-style `Args` section and requires Returns, shape/mask, and privacy contracts.",
        "",
        "## Dependency direction proof",
        "",
        "Dependencies point from a consumer to an owner it may import. The declared",
        "dependencies-first owner direction and the actual contracted edges are:",
        "",
        "| Consumer owner | Permitted dependencies | Actual dependencies | Evidence |",
        "| --- | --- | --- | --- |",
        *(
            f"| `{owner}` | "
            f"`{', '.join(sorted(OWNER_DEPENDENCIES[owner])) or '—'}` | "
            f"`{', '.join(sorted(owner_graph[owner])) or '—'}` | "
            + "; ".join(
                f"{dependency}: "
                + ", ".join(
                    f"{module}->{target}"
                    for module, target in owner_evidence[(owner, dependency)][:2]
                )
                for dependency in sorted(owner_graph[owner])
            )
            + " |"
            for owner in topological_order(owner_graph)
        ),
        "",
        "The contracted owner graph is acyclic. Its checked dependencies-first order is:",
        "",
        "`" + " -> ".join(topological_order(owner_graph)) + "`",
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
        "## Canonical Play/Discard solve-route proof",
        "",
        "| Checked route | Static call sites |",
        "| --- | --- |",
        *(
            f"| `{identifier}` | "
            + ", ".join(
                f"`{relative}:{line}`"
                for relative, line in call_locations(trees, identifier)
            )
            + " |"
            for identifier in (
                "compile_current_play_discard_classification",
                "solve_exact_selected_program",
                "solve_exact_catalogue_program",
            )
        ),
        "",
        "The current compiler has one pre-solve composition call. The selected and catalogue",
        "entry points each have one exact-solve call and no function combines an exact solve with",
        "post-solve Play/Discard compilation. Catalogue solving contains one candidate-local",
        "`_enumerate_selected_program_with_work` call. `profiling/reporting.py` contains no",
        "`classify_*`, `compile_*`, `evaluate_*`, or `solve_*` calls; it only projects and formats",
        "the retained candidate result.",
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
        "The semantic-token ownership check places current Trash/Early Game/evidence writes only",
        "in `rules/play_discard/classification.py` and Prompt/Finesse classifier writes only under",
        "`rules/relationships/`. The Play/Discard AST imports only the durable",
        "`CurrentRelationshipFacts` boundary and reaches only its four declared fields. The",
        "facade scan found zero star imports and zero modules composed solely of shallow forwarding",
        "functions. These checks, the contracted owner DAG, direct interface inventory, narrow root",
        "exports, cross-owner private-import ban, and binary residue inventory prove the resulting",
        "boundaries",
        "rather than relying on a hard-coded no-facade/no-monolith conclusion.",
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
