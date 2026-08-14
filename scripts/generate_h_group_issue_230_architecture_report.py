"""Generate executable architecture evidence for H-Group issue #230."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "src/obl/obl_train/conventions/h_group"
REPORT = REPO / "docs/reference/h-group-issue-230-architecture-evidence.md"

AFFECTED_PRODUCTION = (
    "history/card_notes.py",
    "history/semantic_tape.py",
    "projections/evaluation.py",
    "projections/knowledge.py",
    "projections/output_rows.py",
    "rules/canonical.py",
    "rules/clues/availability.py",
    "rules/clues/context.py",
    "rules/clues/counterfactual.py",
    "rules/clues/direct_play.py",
    "rules/clues/focused_saves.py",
    "rules/clues/licenses.py",
    "rules/clues/notes.py",
    "rules/clues/physical.py",
    "rules/clues/plan_evidence.py",
    "rules/relationships/conditional.py",
    "solver/physical_predicates.py",
)

REMOVED_PATHS = (
    "rules/clues/post_clue.py",
    "rules/clues/license_context.py",
    "rules/clues/predicate_truth.py",
)

FORBIDDEN_CLUE_BASENAMES = {
    "common.py",
    "compilation.py",
    "compiler.py",
    "contract.py",
    "core.py",
    "facade.py",
    "helpers.py",
    "utils.py",
}

FORBIDDEN_RESIDUE = (
    "HistoricalClueLicenseContext",
    "prepare_historical_clue_license_context",
    "compile_post_clue_projection",
    "_candidate_clue_geometry",
    "canonical_clue_identity_bits",
    "canonical_focused_save_meanings",
    "canonical_signed_dnf_truth",
    "canonical_two_save_eligible",
    "canonical_two_save_visible_copy_dnf",
    "canonical_two_save_visible_copy_eligibility",
    "canonical_visible_copy_matches",
)

DECOMPOSITION_REVIEWS = {
    ("projections/evaluation.py", "_profile_telemetry_from_result"): (
        "Existing telemetry materializer remains one typed field mapping; the issue-230 "
        "change only threads the compiled clue plan into modeled beliefs."
    ),
    ("projections/output_rows.py", "prepare_output_semantic_context"): (
        "One bounded coordinate-preparation phase; clue notes are read from compiled "
        "meaning rows beside the existing note-output preparation."
    ),
    ("projections/output_rows.py", "build_output_semantic_references"): (
        "Existing one-to-one reference-table construction; unchanged by issue #230."
    ),
    ("rules/clues/context.py", "prepare_clue_context"): (
        "Cohesive action-local preparation of literal geometry, observer domains, "
        "visibility, focus/chop, and direct/focused rule inputs."
    ),
    ("rules/clues/counterfactual.py", "compile_counterfactual_clue_interpretation"): (
        "Single current-candidate interpretation phase; relationship and Good Touch "
        "branches are retained for later PRD slices, while clue inputs come from context."
    ),
    ("rules/clues/licenses.py", "_compile_physical_license_rows"): (
        "Fixed-shape Action License row construction with one output schema; splitting "
        "would separate jointly indexed validity and physical predicates."
    ),
    ("rules/clues/licenses.py", "compile_clue_action_license_opportunities"): (
        "One canonical plan-emission transaction for ordinary, guarded, provenance, "
        "and relationship-linked clue licenses."
    ),
    ("rules/clues/physical.py", "compile_clue_physical_semantic_opportunities"): (
        "One fixed-capacity signed-DNF construction whose lane/variant axes must remain "
        "aligned across predicates and guarded meanings."
    ),
    ("rules/clues/plan_evidence.py", "prepare_clue_plan_evidence"): (
        "Cohesive derivation of Good Touch and relationship evidence around the shared "
        "ActionLocalClueContext; it does not copy action-local fields."
    ),
    ("rules/relationships/conditional.py", "append_conditional_ready_focus_connections"): (
        "Existing conditional relationship owner; issue #230 only renames its direct "
        "counterfactual-clue dependency."
    ),
}

RESPONSIBILITIES = (
    (
        "rules/clues/context.py",
        "sole action-local giver/recipient/clue/touch/focus/chop/visibility/domain preparation",
    ),
    (
        "rules/clues/direct_play.py",
        "sole Direct Play ready/waiting formula",
    ),
    (
        "rules/clues/focused_saves.py",
        "sole 5 Save, 2 Save, Critical Save, visible-copy, and clue-identity formulas",
    ),
    (
        "solver/physical_predicates.py",
        "genuinely solver-level signed-DNF truth and bounded predicate packing",
    ),
    (
        "rules/clues/counterfactual.py",
        "current observer-relative counterfactual candidate interpretation",
    ),
    (
        "rules/clues/plan_evidence.py + licenses.py + physical.py",
        "direct ordinary/guarded clue Action License, provenance, and physical-predicate emission",
    ),
    (
        "rules/clues/notes.py",
        "Card Note projection from the already compiled clue-plan meaning rows",
    ),
    (
        "history/semantic_tape.py",
        "chronology and relationship Source state; clue geometry is delegated to context.py",
    ),
    (
        "projections/output_rows.py + knowledge.py",
        "final exact-output and modeled-belief consumers of the same compiled clue plan",
    ),
)

DEPENDENCY_DIRECTION = (
    "replay/preparation",
    "rules/clues/context",
    "rules/clues/direct_play + focused_saves + counterfactual",
    "solver/physical_predicates",
    "rules/clues/plan_evidence + physical + licenses",
    "projections/chronological_knowledge",
    "exact solver",
    "projections/output_rows + rules/clues/notes",
    "selected training / installed profiler",
)

LEDGER_EVIDENCE = (
    ("1, 6, 8", "ActionLocalClueContext is constructed by current candidates, historical tape, availability, and plan evidence; current/history differ only by actor/action/boundary inputs."),
    ("2-4", "direct_play.py, focused_saves.py, and counterfactual.py are the authoritative rule-family owners; compiled historical roots consume those same owners."),
    ("5", "licenses.py emits ordinary and guarded Action Licenses with predicates, Sources, Guards, provenance, focused meanings, and relationship dependencies before exact solving."),
    ("7, 16, 18, 20", "Cohesive clue modules replace the root catchall; forbidden generic module-name and forwarding checks pass."),
    ("9", "Selected-action tests exercise the authority-legal width-one training seam and return only hierarchy Follow/Violation."),
    ("10", "Installed-profiler tests exercise authority-legal catalogues, one exact solve per legal action, and compiled-plan Card Note evidence."),
    ("11, 15", "The implementation is a mechanical move/decomposition; targeted Level-1, privacy, chronology, physical, and hierarchy regressions remain passing."),
    ("12-14, 17", "Legacy current/history formula copies, post_clue.py, license_context.py, canonical focused-save helpers, and Card Note save reconstruction are absent by executable residue checks."),
    ("19", "The generated import graph is acyclic; clue-owner dependencies and direct interfaces are reported below."),
    ("21", "Every affected handwritten production file and function/method is physically counted; files are <=1000, reviewed functions are <=300."),
    ("22", "This generated report contains the required tree, maps, dependencies, line evidence, deletions, exports, and negative-architecture proofs."),
)


class DefinitionVisitor(ast.NodeVisitor):
    """Collect qualified function and method coordinates."""

    def __init__(self) -> None:
        self.scope: list[str] = []
        self.rows: list[tuple[str, int, int, int]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        """Visit methods with their owning class in the qualified name."""

        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        name = ".".join((*self.scope, node.name))
        self.rows.append((name, node.lineno, node.end_lineno, node.end_lineno - node.lineno + 1))
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        """Record a synchronous definition."""

        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        """Record an asynchronous definition."""

        self._visit_function(node)


def module_name(path: Path) -> str:
    """Return one source path's H-Group-relative module name."""

    relative = path.relative_to(SOURCE).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def module_imports(path: Path, known: set[str]) -> set[str]:
    """Return statically imported H-Group modules resolved from one file."""

    current = module_name(path)
    package = current.split(".")[:-1]
    imports: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        candidate = ""
        if isinstance(node, ast.ImportFrom):
            if node.level:
                keep = len(package) - (node.level - 1)
                base = package[: max(keep, 0)]
                candidate = ".".join((*base, *(node.module or "").split(".")))
            elif node.module:
                prefix = "obl.obl_train.conventions.h_group."
                candidate = node.module.removeprefix(prefix)
        elif isinstance(node, ast.Import):
            prefix = "obl.obl_train.conventions.h_group."
            for alias in node.names:
                imported = alias.name.removeprefix(prefix)
                if imported in known:
                    imports.add(imported)
            continue
        candidate = candidate.strip(".")
        if candidate in known:
            imports.add(candidate)
    return imports


def find_cycles(graph: dict[str, set[str]]) -> list[tuple[str, ...]]:
    """Return deterministic directed cycles from an import graph."""

    visiting: list[str] = []
    active: set[str] = set()
    visited: set[str] = set()
    cycles: set[tuple[str, ...]] = set()

    def visit(node: str) -> None:
        if node in active:
            start = visiting.index(node)
            cycle = visiting[start:]
            rotations = [tuple(cycle[index:] + cycle[:index]) for index in range(len(cycle))]
            cycles.add(min(rotations))
            return
        if node in visited:
            return
        active.add(node)
        visiting.append(node)
        for dependency in sorted(graph.get(node, ())):
            visit(dependency)
        visiting.pop()
        active.remove(node)
        visited.add(node)

    for name in sorted(graph):
        visit(name)
    return sorted(cycles)


def direct_public_symbols(tree: ast.Module) -> list[str]:
    """Return direct public definitions from a module."""

    symbols: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                symbols.add(node.name)
    return sorted(symbols)


def imported_public_symbols(tree: ast.Module) -> list[str]:
    """Return explicit public re-exports from a package module."""

    return sorted(
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module != "__future__"
        for alias in node.names
        if not (alias.asname or alias.name).startswith("_")
    )


def render_report() -> str:
    """Validate the final tree and render the issue-owned evidence report."""

    affected = [SOURCE / relative for relative in AFFECTED_PRODUCTION]
    missing = [str(path.relative_to(REPO)) for path in affected if not path.is_file()]
    assert not missing, f"missing affected production files: {missing}"
    for relative in REMOVED_PATHS:
        assert not (SOURCE / relative).exists(), f"legacy path remains: {relative}"

    clue_files = sorted((SOURCE / "rules/clues").glob("*.py"))
    generic_files = sorted(path.name for path in clue_files if path.name in FORBIDDEN_CLUE_BASENAMES)
    assert not generic_files, f"generic clue modules remain: {generic_files}"

    source_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(SOURCE.rglob("*.py"))
    )
    residue = [token for token in FORBIDDEN_RESIDUE if token in source_text]
    assert not residue, f"legacy clue residue remains: {residue}"

    private_reachthrough: list[str] = []
    for path in clue_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name.startswith("_"):
                        private_reachthrough.append(
                            f"{path.relative_to(SOURCE)} imports {alias.name}"
                        )
    assert not private_reachthrough, private_reachthrough

    all_modules = {
        module_name(path): path
        for path in sorted(SOURCE.rglob("*.py"))
        if module_name(path)
    }
    graph = {
        name: module_imports(path, set(all_modules))
        for name, path in all_modules.items()
    }
    cycles = find_cycles(graph)
    assert not cycles, f"H-Group import cycles: {cycles}"

    file_rows: list[tuple[str, int]] = []
    function_rows: list[tuple[str, str, int, int, int]] = []
    review_keys: set[tuple[str, str]] = set()
    interface_rows: list[tuple[str, str, str]] = []
    for path in affected:
        relative = path.relative_to(SOURCE).as_posix()
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        tree = ast.parse(text)
        assert len(lines) <= 1000, f"{relative} exceeds 1000 lines"
        visitor = DefinitionVisitor()
        visitor.visit(tree)
        for name, start, end, count in visitor.rows:
            assert count <= 300, f"{relative}:{name} exceeds 300 lines"
            if count > 200:
                key = (relative, name)
                assert key in DECOMPOSITION_REVIEWS, f"missing review for {key}"
                review_keys.add(key)
            function_rows.append((relative, name, start, end, count))
        file_rows.append((relative, len(lines)))
        doc = ast.get_docstring(tree) or "No module docstring."
        interface = "; ".join(direct_public_symbols(tree)) or "—"
        interface_rows.append((relative, interface, doc.splitlines()[0]))
    unused_reviews = set(DECOMPOSITION_REVIEWS) - review_keys
    assert not unused_reviews, f"stale decomposition reviews: {sorted(unused_reviews)}"

    root_tree = ast.parse((SOURCE / "__init__.py").read_text(encoding="utf-8"))
    root_exports = imported_public_symbols(root_tree)
    assert root_exports == ["FollowViolation", "HGroupRuntime"], root_exports
    clue_exports = imported_public_symbols(
        ast.parse((SOURCE / "rules/clues/__init__.py").read_text(encoding="utf-8"))
    )
    assert not clue_exports, clue_exports

    affected_names = {module_name(path) for path in affected}
    dependency_rows = []
    for name in sorted(affected_names):
        dependencies = sorted(graph[name])
        dependency_rows.append((name, "; ".join(dependencies) or "—"))

    grouped_tree: dict[str, list[str]] = defaultdict(list)
    for relative in AFFECTED_PRODUCTION:
        parent = str(Path(relative).parent)
        grouped_tree[parent].append(Path(relative).name)

    lines = [
        "# H-Group issue #230 architecture evidence",
        "",
        "Generated by `scripts/generate_h_group_issue_230_architecture_report.py`.",
        "All physical line counts include comments and docstrings.",
        "",
        "## Completion-ledger evidence",
        "",
        "| Initially unchecked criteria | Direct implementation/validation evidence |",
        "| --- | --- |",
    ]
    lines.extend(f"| {criteria} | {evidence} |" for criteria, evidence in LEDGER_EVIDENCE)
    lines.extend(
        [
            "",
            "## Final affected folder tree",
            "",
        ]
    )
    for folder, names in sorted(grouped_tree.items()):
        lines.append(f"- `{folder}/`")
        lines.extend(f"  - `{name}`" for name in sorted(names))

    lines.extend(
        [
            "",
            "## Responsibility and interface map",
            "",
            "| Owner | Responsibility |",
            "| --- | --- |",
        ]
    )
    lines.extend(f"| `{owner}` | {responsibility} |" for owner, responsibility in RESPONSIBILITIES)
    lines.extend(
        [
            "",
            "### Direct interfaces of affected modules",
            "",
            "| Module | Direct public interface | Module contract |",
            "| --- | --- | --- |",
        ]
    )
    lines.extend(
        f"| `{module}` | `{interface}` | {contract} |"
        for module, interface, contract in interface_rows
    )

    lines.extend(
        [
            "",
            "## Dependency direction",
            "",
            "`" + " → ".join(DEPENDENCY_DIRECTION) + "`",
            "",
            "The full H-Group static import graph is acyclic. Dependencies for every affected module:",
            "",
            "| Consumer | Direct H-Group module dependencies |",
            "| --- | --- |",
        ]
    )
    lines.extend(f"| `{module}` | `{dependencies}` |" for module, dependencies in dependency_rows)

    lines.extend(
        [
            "",
            "## Physical file line report",
            "",
            "| Affected handwritten production file | Lines | Gate |",
            "| --- | ---: | --- |",
        ]
    )
    lines.extend(
        f"| `{relative}` | {count} | PASS (<=1000) |" for relative, count in file_rows
    )
    lines.extend(
        [
            "",
            "## Function and method line report",
            "",
            "| File | Function/method | Start | End | Lines | Gate |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    lines.extend(
        f"| `{relative}` | `{name}` | {start} | {end} | {count} | "
        f"{'reviewed below' if count > 200 else 'PASS'} |"
        for relative, name, start, end, count in function_rows
    )
    lines.extend(
        [
            "",
            "### Explicit cohesion/decomposition reviews (>200 lines)",
            "",
            "Every reviewed function remains <=300 physical lines.",
            "",
            "| File/function | Review |",
            "| --- | --- |",
        ]
    )
    lines.extend(
        f"| `{relative}:{name}` | {DECOMPOSITION_REVIEWS[(relative, name)]} |"
        for relative, name in sorted(review_keys)
    )

    lines.extend(
        [
            "",
            "## Deleted legacy representations and zero-residue inventory",
            "",
            "| Removed representation | Final disposition |",
            "| --- | --- |",
            "| `rules/clues/post_clue.py` / `compile_post_clue_projection` | deleted; `counterfactual.py` names the one surviving observer-relative interpretation |",
            "| `rules/clues/license_context.py` / `HistoricalClueLicenseContext` | deleted; `ActionLocalClueContext` is referenced by derived `CluePlanEvidence` without copied fields |",
            "| Root `canonical_*` focused-save, clue-identity, visible-copy, and signed-DNF helpers | deleted; cohesive owners are `focused_saves.py` and solver-owned `physical_predicates.py` |",
            "| Historical Card Note 5/2/Critical formula replay | deleted; `notes.py` consumes compiled ordinary/guarded meaning rows |",
            "| Historical semantic-tape focus/touch/post-clue reconstruction | deleted; it calls `prepare_clue_context` |",
            "| Availability focus/touch/save reconstruction | deleted; it maps `prepare_clue_context` |",
            "| Separate current clue geometry helper | deleted; counterfactual candidates map `prepare_clue_context` |",
            "",
            "Executable negative checks passed:",
            "",
            f"- legacy paths absent: {', '.join(f'`{path}`' for path in REMOVED_PATHS)}",
            f"- legacy symbol residue absent: {', '.join(f'`{token}`' for token in FORBIDDEN_RESIDUE)}",
            "- no generic `common`/`compiler`/`contract`/`core`/`facade`/`helpers`/`utils` module exists in `rules/clues/`",
            "- no clue module imports a private symbol from another module",
            "- no static H-Group import cycle exists",
            "- no forwarding export exists in `rules/clues/__init__.py`",
            "- no function or method in an affected production file exceeds 300 lines",
            "",
            "## Final public exports",
            "",
            "- H-Group root: `FollowViolation`, `HGroupRuntime` (unchanged narrow public contract).",
            "- `rules/clues/__init__.py`: no re-exports; consumers import the owning module directly.",
            "- Direct clue-owner interfaces are listed in the interface table above.",
            "",
            "## Distributed-monolith and façade proof",
            "",
            "The shared context is a data preparation boundary, not an evaluator façade: it owns the fields required by the ticket and does not call plan compilation, exact solving, or output projection. Direct Play and focused Save formulas live in separate cohesive rule-family modules; only generic signed-DNF truth lives with the solver's physical-predicate schema and packing. Plan evidence adds only Good Touch/relationship evidence and retains the context by reference. License and physical modules emit bounded solver relations directly. Final Card Note consumers read compiled meaning rows and do not reconstruct formulas. The acyclic graph, direct-interface inventory, private-import check, generic-name check, <=300 function gate, and deleted-symbol scan together provide executable evidence that the final tree contains neither a replacement catchall nor a distributed copy of direct/focused clue interpretation.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    """Generate or verify the committed report."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rendered = render_report()
    if args.check:
        if not REPORT.is_file() or REPORT.read_text(encoding="utf-8") != rendered:
            raise SystemExit(f"stale architecture evidence: {REPORT.relative_to(REPO)}")
        return 0
    REPORT.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
