"""Generate executable architecture evidence for H-Group issue #230."""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "src/obl/obl_train/conventions/h_group"
TESTS = REPO / "tests/obl/obl_train/conventions/h_group"
REPORT = REPO / "docs/reference/h-group-issue-230-architecture-evidence.md"

AFFECTED_PRODUCTION = (
    "history/source_projection.py",
    "projections/chronological_knowledge.py",
    "projections/declared_notes.py",
    "projections/evaluation.py",
    "projections/knowledge.py",
    "projections/program_result.py",
    "rules/canonical.py",
    "rules/clues/action_plan.py",
    "rules/clues/availability.py",
    "rules/clues/branch.py",
    "rules/clues/context.py",
    "rules/clues/counterfactual.py",
    "rules/clues/direct_play.py",
    "rules/clues/focused_saves.py",
    "rules/clues/history.py",
    "rules/clues/license_rows.py",
    "rules/clues/licenses.py",
    "rules/clues/outputs.py",
    "rules/clues/physical.py",
    "rules/clues/relationships.py",
    "rules/play_discard/classification.py",
    "rules/play_discard/plan.py",
    "rules/relationships/historical.py",
    "rules/relationships/projection.py",
    "solver/capacities.py",
    "solver/knowledge_plan.py",
    "solver/physical_predicates.py",
    "solver/relations.py",
)

REMOVED_PATHS = (
    "history/card_notes.py",
    "history/semantic_tape.py",
    "projections/action_context.py",
    "projections/action_semantics.py",
    "projections/output_metadata.py",
    "projections/output_rows.py",
    "projections/relationship_rows.py",
    "projections/source_formulas.py",
    "rules/clues/post_clue.py",
    "rules/clues/license_context.py",
    "rules/clues/predicate_truth.py",
    "rules/clues/plan_evidence.py",
    "rules/clues/notes.py",
    "rules/relationships/conditional.py",
    "rules/relationships/clue_context.py",
    "rules/relationships/guarded.py",
    "rules/relationships/licenses.py",
    "rules/relationships/license_packing.py",
    "solver/license_opportunities.py",
)

FORBIDDEN_CLUE_BASENAMES = {
    "common.py",
    "compilation.py",
    "compiler.py",
    "contract.py",
    "core.py",
    "facade.py",
    "helpers.py",
    "models.py",
    "utils.py",
    "engine.py",
}

class ResidueInventoryItem(NamedTuple):
    """One issue-owned legacy item and its checked final disposition."""

    category: str
    legacy: str
    disposition: str
    forbidden_tokens: tuple[str, ...] = ()


RESIDUE_INVENTORY = (
    ResidueInventoryItem(
        "current clue route",
        "current/post-clue `HSMResult` compiler route",
        "deleted; current roots call the sole `compile_clue_action_plan` interface",
        ("_compile_current_action_licenses", "solve_projected_action_semantics"),
    ),
    ResidueInventoryItem(
        "current sibling availability",
        "selected Early Game's authority-legal sibling clue dependency",
        "retained as the sole scalar owner in `rules/clues/availability.py`; it prepares one context per sibling, uses the canonical rule-family owners, and emits no parallel result or plan",
    ),
    ResidueInventoryItem(
        "historical compiler file",
        "`history/semantic_tape.py` clue-owned Source interpretation",
        "deleted; accepted-source behavior is owned by `rules/clues/history.py`",
    ),
    ResidueInventoryItem(
        "card-note paths",
        "`history/card_notes.py` and `rules/clues/notes.py` meaning reconstruction",
        "deleted; generic result projection consumes canonical output rows",
    ),
    ResidueInventoryItem(
        "parallel composition",
        "`projections/action_context.py` / `action_semantics.py` clue recompilation",
        "deleted; `program_result.py` is a one-way Program-to-result consumer",
        ("aggregate_projected_action_semantics", "prepare_action_semantic_context"),
    ),
    ResidueInventoryItem(
        "output opportunity path",
        "`output_metadata.py` / `output_rows.py` result-to-output packing",
        "deleted; behavioral owners emit Output Contributions and provenance",
        ("build_output_semantic_metadata", "pack_output_contribution_rows"),
    ),
    ResidueInventoryItem(
        "source formula adapter",
        "`source_formulas.py` reconstructed Source-linked predicate formulas",
        "deleted; direct canonical rows carry their Source and predicate gates",
        ("attach_source_linked_predicate_formulas",),
    ),
    ResidueInventoryItem(
        "old file",
        "`rules/clues/post_clue.py`",
        "deleted; Counterfactual Post-Clue Projection is private clue behavior",
        ("compile_post_clue_projection",),
    ),
    ResidueInventoryItem(
        "relationship adapter",
        "`pack_projected_relationship_rows` result-to-program reconstruction",
        "deleted; the clue owner emits canonical relationship tables",
        ("pack_projected_relationship_rows",),
    ),
    ResidueInventoryItem(
        "relationship adapter",
        "`relationship_source_references` reconstructed clue Sources and Guards",
        "deleted; canonical relationship rows carry their own references",
        ("relationship_source_references",),
    ),
    ResidueInventoryItem(
        "guarded relationship carrier",
        "`GuardedResultSemanticReferences` side metadata",
        "deleted; physical guards live on canonical relationship/output rows",
        ("GuardedResultSemanticReferences",),
    ),
    ResidueInventoryItem(
        "generic clue forwarding module",
        "`rules/relationships/clue_context.py` historical clue forwarding context",
        "deleted; accepted and current roots consume `ActionLocalClueContext` inside the clue owner",
        (
            "HistoricalClueRelationshipContext",
            "prepare_historical_clue_relationship_context",
        ),
    ),
    ResidueInventoryItem(
        "guarded relationship reconstruction",
        "guarded Finesse append and conditional effective geometry",
        "deleted; clue relationships are emitted in the action-local plan",
        ("append_guarded_finesse_relationships", "conditional_effective_geometry"),
    ),
    ResidueInventoryItem(
        "context builder",
        "`HistoricalClueLicenseContext` and its preparation function",
        "deleted; `ActionLocalClueContext` is the sole action-local context",
        ("HistoricalClueLicenseContext", "prepare_historical_clue_license_context"),
    ),
    ResidueInventoryItem(
        "provisional result",
        "`CluePlanEvidence` / `prepare_clue_plan_evidence`",
        "deleted; clue behavior writes the canonical action-local plan directly",
        (
            "CluePlanEvidence",
            "prepare_clue_plan_evidence",
            "ClueOutputPayload",
            "_emit_clue_relationships",
        ),
    ),
    ResidueInventoryItem(
        "current compiler",
        "`compile_counterfactual_clue_interpretation` returning an `HSMResult`",
        "deleted; current roots call `compile_clue_action_plan`",
        ("compile_counterfactual_clue_interpretation",),
    ),
    ResidueInventoryItem(
        "opportunity schema",
        "`ActionLicenseOpportunities`",
        "deleted; clue owners write `ActionLicenseTable` rows",
        ("ActionLicenseOpportunities",),
    ),
    ResidueInventoryItem(
        "opportunity schema",
        "`CluePhysicalSemanticOpportunities`",
        "deleted; clue physical behavior writes `PhysicalPredicateSetTable` rows",
        ("CluePhysicalSemanticOpportunities",),
    ),
    ResidueInventoryItem(
        "guard schema",
        "`GuardedClueLicenseOpportunities`",
        "deleted; guarded clue relationships are emitted into the canonical plan",
        ("GuardedClueLicenseOpportunities",),
    ),
    ResidueInventoryItem(
        "physical opportunity",
        "`CorrelatedGoodTouchDuplicateOpportunities`",
        "deleted; correlated predicates are canonical Action License rows",
        ("CorrelatedGoodTouchDuplicateOpportunities",),
    ),
    ResidueInventoryItem(
        "parallel-plan adapter",
        "`RootActionLicenseOpportunities`",
        "deleted; one action-local plan is updated in place",
        ("RootActionLicenseOpportunities",),
    ),
    ResidueInventoryItem(
        "root-license adapter",
        "root opportunity validation, combination, and resolved-row packer",
        "deleted; clue action-plan writers append canonical license rows in place",
        (
            "_validate_opportunity_axes",
            "_combine_root_rows",
            "_pack_resolved_license_rows",
            "PackedActionLicenses",
        ),
    ),
    ResidueInventoryItem(
        "license path",
        "`compile_clue_action_license_opportunities`",
        "deleted; `compile_clue_action_plan` is the sole behavioral entrypoint",
        ("compile_clue_action_license_opportunities",),
    ),
    ResidueInventoryItem(
        "packing adapter",
        "`pack_action_license_opportunities` and its representation boundary",
        "deleted; no result-to-opportunity-to-program packing remains",
        ("pack_action_license_opportunities",),
    ),
    ResidueInventoryItem(
        "compiled schema",
        "`CompiledCluePhysicalSemantics`",
        "deleted; retained output references canonical plan rows",
        ("CompiledCluePhysicalSemantics",),
    ),
    ResidueInventoryItem(
        "guard path",
        "conditional clue decoding/focus and geometry-license reconstruction",
        "deleted; guarded relationships are emitted by the clue owner",
        (
            "append_conditional_ready_focus_connections",
            "_conditional_clue_classifications",
            "append_conditional_geometry_action_licenses",
        ),
    ),
    ResidueInventoryItem(
        "physical-opportunity path",
        "clue physical and guarded opportunity constructors",
        "deleted; the physical clue owner writes canonical predicate tables",
        (
            "empty_clue_physical_semantic_opportunities",
            "empty_guarded_clue_license_opportunities",
            "compile_clue_physical_semantic_opportunities",
            "compile_guarded_clue_license_opportunities",
        ),
    ),
    ResidueInventoryItem(
        "detached capacity",
        "solver-owned guarded-clue and conditional-geometry capacities",
        "deleted or colocated with the clue behavior that allocates the rows",
        (
            "guarded_clue_physical_predicate_set_count",
            "guarded_clue_action_license_count",
            "conditional_geometry_action_license_count",
        ),
    ),
    ResidueInventoryItem(
        "root helper copy",
        "root `canonical_*` clue/focused-save and signed-DNF helpers",
        "deleted; sole owners are focused clue modules and physical predicates",
        (
            "canonical_clue_identity_bits",
            "canonical_focused_save_meanings",
            "canonical_signed_dnf_truth",
            "canonical_two_save_eligible",
            "canonical_two_save_visible_copy_dnf",
            "canonical_two_save_visible_copy_eligibility",
            "canonical_visible_copy_matches",
        ),
    ),
    ResidueInventoryItem(
        "current geometry copy",
        "`_candidate_clue_geometry`",
        "deleted; geometry is prepared only in `ActionLocalClueContext`",
        ("_candidate_clue_geometry",),
    ),
    ResidueInventoryItem(
        "card-note meaning path",
        "historical ready/waiting and focused-Save reconstruction",
        "deleted with `history/card_notes.py` and `rules/clues/notes.py`; Card Notes project canonical Program outputs",
    ),
    ResidueInventoryItem(
        "implementation-coupled proof",
        "conditional-geometry opportunity capacity proof rows",
        "deleted from test oracles with the displaced allocator route",
        ("conditional_geometry_action_license",),
    ),
    ResidueInventoryItem(
        "route-owned allocator",
        "opportunity and output packer allocation coordinates",
        "deleted with the displaced opportunity/output packing routes",
        ("compact_projected_action_licenses", "prepare_output_semantic_context"),
    ),
    ResidueInventoryItem(
        "route-owned diagnostic",
        "opportunity/packing representation-boundary diagnostics",
        "deleted; diagnostics now report only canonical Program and exact-solver state",
    ),
    ResidueInventoryItem(
        "route-owned cache",
        "provisional clue-result or opportunity cache",
        "absent; retained caches are generic exact-solver work caches",
    ),
    ResidueInventoryItem(
        "route-owned import",
        "imports of provisional clue results, opportunities, and packers",
        "deleted and checked by forbidden-token plus narrow-interface scans",
    ),
    ResidueInventoryItem(
        "compatibility test",
        "tests coupled to provisional schemas, capacities, or forwarding routes",
        "deleted or rewritten through selected/profiler behavior; test residue is scanned",
    ),
)

FORBIDDEN_RESIDUE = tuple(
    token
    for item in RESIDUE_INVENTORY
    for token in item.forbidden_tokens
)

SOLE_OWNER_SYMBOLS = {
    "prepare_clue_context": "rules/clues/context.py",
    "direct_play_meaning": "rules/clues/direct_play.py",
    "focused_save_meanings": "rules/clues/focused_saves.py",
    "compile_clue_action_plan": "rules/clues/licenses.py",
}

# Non-clue composition code may consume only these narrow, responsibility-owned
# interfaces. Private clue implementations and context/formula owners stay inside
# ``rules/clues``.
PUBLIC_CLUE_MODULES = {
    "rules.clues.availability",
    "rules.clues.history",
    "rules.clues.licenses",
}

ALLOWED_CONTEXT_CALLERS = {
    "rules/clues/availability.py",
    "rules/clues/history.py",
    "rules/clues/licenses.py",
}

FORBIDDEN_DEPENDENCY_PREFIXES = {
    "history": "rules.clues",
    "replay": "rules.clues",
    "rules.relationships": "rules.clues",
    "solver": "rules.clues",
}

DECOMPOSITION_REVIEWS = {
    ("history/source_projection.py", "project_historical_sources_at_boundary"): (
        "The replay-owned Source projection keeps the fixed canonical Source fields "
        "and their boundary/evidence gates aligned in one vectorized transaction."
    ),
    ("projections/evaluation.py", "_profile_telemetry_from_result"): (
        "Existing telemetry materializer remains one typed field mapping; the issue-230 "
        "change only threads the compiled clue plan into modeled beliefs."
    ),
    ("rules/clues/action_plan.py", "_prepare_license_semantics"): (
        "The clue owner derives the mutually dependent branch, output, physical, and "
        "license columns once from one prepared context before canonical writes."
    ),
    ("rules/clues/context.py", "prepare_clue_context"): (
        "Cohesive action-local preparation of literal geometry, observer domains, "
        "visibility, focus/chop, and direct/focused rule inputs."
    ),
    ("rules/clues/counterfactual.py", "interpret_clue_contexts"): (
        "One observer-relative rule-family evaluation produces classification facts and "
        "the exact canonical connection projection without a provisional result."
    ),
    ("rules/clues/history.py", "compile_historical_semantic_tape"): (
        "One chronological scan prepares accepted clue contexts and their Sources at "
        "pre-action Replay Boundaries for reuse by the shared clue compiler."
    ),
    ("rules/clues/license_rows.py", "compile_physical_license_rows"): (
        "Canonical Action License row construction keeps jointly indexed validity, "
        "Sources, Guards, provenance, and physical predicates together."
    ),
    ("rules/clues/outputs.py", "_prepare_clue_output_rows"): (
        "The output owner derives Card Notes, focused meanings, classifier outputs, and "
        "provenance as aligned canonical Program columns."
    ),
    ("rules/clues/physical.py", "compile_clue_physical_semantics"): (
        "One direct fixed-capacity signed-DNF emission whose lane/variant axes remain "
        "aligned across predicates and guarded meanings."
    ),
    ("rules/clues/relationships.py", "_append_connection_tables"): (
        "The relationship owner writes connections, ordered prerequisites, and witness "
        "rows together because they share canonical connection IDs."
    ),
    ("rules/clues/relationships.py", "_append_relationship_outputs"): (
        "Relationship outputs and provenance are written together from the canonical "
        "connection/obligation IDs they expose to result projection."
    ),
    (
        "rules/relationships/historical.py",
        "project_historical_connections_at_boundary",
    ): (
        "The replay relationship projection remains one fixed-schema temporal filter "
        "over canonical rows and does not decode or reconstruct clue meaning."
    ),
    ("solver/relations.py", "_apply_identity_relations"): (
        "The exact solver jointly propagates canonical card, connection, obligation, "
        "and output identity relations; connection prerequisites are consumed through "
        "their bounded canonical child slices rather than a dense adapter matrix."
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
        "private observer-relative Counterfactual Post-Clue Projection",
    ),
    (
        "rules/clues/availability.py",
        "sole selected-width scalar sibling-clue availability query for Early Game; no result, opportunity, or executable-plan copy",
    ),
    (
        "rules/clues/licenses.py",
        "sole root-facing clue interface; emits Sources, Guards, provenance, relationships, physical predicates, and Action Licenses directly into the canonical plan",
    ),
    (
        "rules/clues/physical.py",
        "direct clue-owned signed-DNF and physical-predicate table emission",
    ),
    (
        "rules/clues/branch.py + license_rows.py + outputs.py + relationships.py",
        "cohesive direct writers for branch restrictions, Action Licenses, semantic outputs/provenance, and canonical Play relationships",
    ),
    (
        "rules/clues/history.py",
        "accepted historical Source chronology using the same clue contexts and rule-family owners",
    ),
    (
        "projections/declared_notes.py + program_result.py + knowledge.py",
        "generic chronological note and exact Program-to-HSMResult projection; never constructs plan rows",
    ),
    (
        "solver/relations.py",
        "exact solver consumes each canonical connection's bounded prerequisite slice without a dense relationship adapter",
    ),
)

DEPENDENCY_DIRECTION = (
    "replay/preparation",
    "rules/clues/context + direct_play + focused_saves + counterfactual",
    "rules/clues/branch + physical + relationships + license_rows + outputs + licenses",
    "projections/chronological_knowledge",
    "exact solver",
    "projections/declared_notes + program_result + knowledge",
    "selected training / installed profiler",
)

LEDGER_EVIDENCE = (
    ("#2 — one Direct Play owner", "`direct_play_meaning` is the sole ready/waiting formula; the profiler parity node proves an accepted Source response and a current ready-Play clue in one compiled plan."),
    ("#5 — direct canonical emission", "`compile_clue_action_plan` writes Action Licenses, predicates, Sources, Guards, provenance, focused meanings, and relationships directly into the canonical Program."),
    ("#6 — prepare clue evidence once", "Historical roots reuse the context stored by the chronological history owner; current roots prepare one context in the plan entrypoint, and every downstream clue consumer receives its geometry, domains, chop, visibility, and visible-copy inputs."),
    ("#8 — identical current/history rule families", "Both roots enter `compile_clue_action_plan`, `interpret_clue_contexts`, and the same direct canonical writers; only actor, action, and pre-action Replay Boundary inputs differ."),
    ("#12 — delete parallel meaning routes", "Executable checks reject separate current, historical, Card Note, post-clue, physical-opportunity, guarded-clue, and root-license routes."),
    ("#13 — delete provisional carriers/adapters", "`CluePlanEvidence`, `RootActionLicenseOpportunities`, result translators, packers, and the relationship forwarding module are absent from production and tests."),
    ("#14 — delete representation-owned residue", "The item inventory and token scans cover route-only schemas, capacities, allocators, proof rows, diagnostics, caches, imports, and compatibility tests."),
    ("#17 — zero-residue inventory", "Every named old/transitional compiler, context, result, note, opportunity, Guard, license, adapter, schema, capacity, import, and test category is classified below as sole owner or deleted."),
    ("#18 — approved clue ownership", "Clue behavior lives under `rules/clues/` behind `compile_clue_action_plan`; non-clue modules consume only the three narrow durable clue interfaces."),
    ("#19 — acyclic colocated package", "The generated full import graph is acyclic, enforces dependency direction and private-import boundaries, and rejects clue schemas or capacities in `solver/`."),
    ("#20 — no facade or distributed monolith", "Cohesive owners replace the cross-boundary carrier chain; generic module-name, forwarding export, file/function size, and direct trace checks pass."),
    ("#22 — complete ticket evidence", "This deterministic report contains the affected tree, maps, dependency direction, line evidence, deletions, exports, root traces, and negative-architecture proofs."),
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


def relative_source_path(path: Path) -> str:
    """Return a stable H-Group-relative source path."""

    return path.relative_to(SOURCE).as_posix()


def defined_symbols(path: Path) -> set[str]:
    """Return every class and function name defined by one Python module."""

    return {
        node.name
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }


def called_symbols(path: Path) -> set[str]:
    """Return terminal names of every statically visible function call."""

    called: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            called.add(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            called.add(node.func.attr)
    return called


def clue_imports(path: Path) -> list[tuple[str, str]]:
    """Return clue-module imports as ``(module, imported symbol)`` rows."""

    rows: list[tuple[str, str]] = []
    current = module_name(path)
    package = current.split(".")[:-1]
    prefix = "obl.obl_train.conventions.h_group."
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                keep = len(package) - (node.level - 1)
                base = package[: max(keep, 0)]
                imported_module = ".".join((*base, *(node.module or "").split(".")))
            else:
                imported_module = (node.module or "").removeprefix(prefix)
            imported_module = imported_module.strip(".")
            if imported_module.startswith("rules.clues"):
                rows.extend((imported_module, alias.name) for alias in node.names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_module = alias.name.removeprefix(prefix)
                if imported_module.startswith("rules.clues"):
                    rows.append((imported_module, alias.asname or alias.name))
    return rows


def bitwise_or_leaf_names(node: ast.AST) -> set[str]:
    """Return names joined by a bitwise-or expression."""

    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return bitwise_or_leaf_names(node.left) | bitwise_or_leaf_names(node.right)
    if isinstance(node, ast.Name):
        return {node.id}
    return set()


def duplicate_direct_play_formulas(path: Path) -> list[int]:
    """Return lines that locally reconstruct Direct Play as ready-or-waiting."""

    duplicates: list[int] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.BitOr):
            continue
        leaves = bitwise_or_leaf_names(node)
        ready = "ready" in leaves or "ready_play" in leaves
        waiting = "waiting" in leaves or "waiting_play" in leaves
        if ready and waiting:
            duplicates.append(node.lineno)
    return sorted(set(duplicates))


def ownership_layer(module: str) -> str:
    """Return the issue-owned dependency layer for one module."""

    return module.split(".", maxsplit=1)[0]


def render_report() -> str:
    """Validate the final tree and render the issue-owned evidence report."""

    architecture_errors: list[str] = []
    affected = [SOURCE / relative for relative in AFFECTED_PRODUCTION]
    missing = [str(path.relative_to(REPO)) for path in affected if not path.is_file()]
    if missing:
        architecture_errors.append(f"missing affected production files: {missing}")
    for relative in REMOVED_PATHS:
        if (SOURCE / relative).exists():
            architecture_errors.append(f"legacy path remains: {relative}")

    clue_files = sorted((SOURCE / "rules/clues").glob("*.py"))
    generic_files = sorted(path.name for path in clue_files if path.name in FORBIDDEN_CLUE_BASENAMES)
    if generic_files:
        architecture_errors.append(f"generic clue modules remain: {generic_files}")

    source_files = sorted(SOURCE.rglob("*.py"))
    source_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in source_files
    )
    production_residue = [token for token in FORBIDDEN_RESIDUE if token in source_text]
    if production_residue:
        architecture_errors.append(
            f"legacy production residue remains: {production_residue}"
        )
    test_text = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(TESTS.rglob("*.py"))
    )
    test_residue = [token for token in FORBIDDEN_RESIDUE if token in test_text]
    if test_residue:
        architecture_errors.append(
            f"implementation-coupled test residue remains: {test_residue}"
        )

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
    for path in source_files:
        if path.parent == SOURCE / "rules/clues":
            continue
        for imported_module, symbol in clue_imports(path):
            if symbol.startswith("_"):
                private_reachthrough.append(
                    f"{relative_source_path(path)} imports private clue symbol {symbol}"
                )
            if imported_module not in PUBLIC_CLUE_MODULES:
                private_reachthrough.append(
                    f"{relative_source_path(path)} reaches through {imported_module}.{symbol}"
                )
    if private_reachthrough:
        architecture_errors.append(
            f"private or non-interface clue reach-through: {sorted(private_reachthrough)}"
        )

    all_modules = {
        module_name(path): path
        for path in source_files
        if module_name(path)
    }
    graph = {
        name: module_imports(path, set(all_modules))
        for name, path in all_modules.items()
    }
    cycles = find_cycles(graph)
    if cycles:
        architecture_errors.append(f"H-Group import cycles: {cycles}")

    for consumer, dependencies in graph.items():
        for consumer_prefix, forbidden_prefix in FORBIDDEN_DEPENDENCY_PREFIXES.items():
            if consumer.startswith(consumer_prefix):
                forbidden = sorted(
                    dependency
                    for dependency in dependencies
                    if dependency.startswith(forbidden_prefix)
                )
                if forbidden:
                    architecture_errors.append(
                        f"forbidden dependency direction {consumer} -> {forbidden}"
                    )

    definitions: dict[str, list[str]] = defaultdict(list)
    call_sites: dict[str, list[str]] = defaultdict(list)
    for path in source_files:
        relative = relative_source_path(path)
        for symbol in defined_symbols(path):
            definitions[symbol].append(relative)
        for symbol in called_symbols(path):
            call_sites[symbol].append(relative)
    for symbol, owner in SOLE_OWNER_SYMBOLS.items():
        actual = sorted(definitions.get(symbol, ()))
        if actual != [owner]:
            architecture_errors.append(
                f"{symbol} must be defined only by {owner}; found {actual}"
            )

    actual_context_callers = set(call_sites.get("prepare_clue_context", ()))
    if actual_context_callers != ALLOWED_CONTEXT_CALLERS:
        architecture_errors.append(
            "prepare_clue_context callers must be exactly "
            f"{sorted(ALLOWED_CONTEXT_CALLERS)}; found {sorted(actual_context_callers)}"
        )
    plan_callers = sorted(set(call_sites.get("compile_clue_action_plan", ())))
    if plan_callers != ["projections/chronological_knowledge.py"]:
        architecture_errors.append(
            "current and historical roots must share the chronological clue-plan call; "
            f"found {plan_callers}"
        )
    required_trace_calls = {
        "rules/clues/history.py": {
            "prepare_clue_context",
            "direct_play_meaning",
        },
        "rules/clues/licenses.py": {
            "prepare_clue_context",
            "interpret_clue_contexts",
            "append_clue_action_plan_relations",
        },
        "rules/clues/action_plan.py": {
            "append_clue_branch",
            "compile_clue_physical_semantics",
            "append_action_license_rows",
            "append_clue_relationship_rows",
            "append_clue_outputs",
        },
        "projections/program_result.py": {
            "solve_exact_selected_program",
            "solve_exact_catalogue_program",
        },
    }
    for relative, required in required_trace_calls.items():
        actual = called_symbols(SOURCE / relative)
        missing_calls = sorted(required - actual)
        if missing_calls:
            architecture_errors.append(
                f"canonical root-to-plan trace is missing {relative} calls {missing_calls}"
            )

    output_owner = (SOURCE / "rules/clues/outputs.py").read_text(encoding="utf-8")
    result_owner = (SOURCE / "projections/program_result.py").read_text(
        encoding="utf-8"
    )
    if "OutputKind.CLUE_FOCUS" not in output_owner:
        architecture_errors.append(
            "clue owner does not emit canonical clue-focus geometry"
        )
    if "OutputKind.CLUE_FOCUS" not in result_owner:
        architecture_errors.append(
            "generic result projection does not consume clue-focus geometry"
        )

    for path in source_files:
        relative = relative_source_path(path)
        if relative != "rules/clues/direct_play.py":
            duplicate_lines = duplicate_direct_play_formulas(path)
            if duplicate_lines:
                architecture_errors.append(
                    f"duplicate Direct Play ready/waiting formula at {relative}:{duplicate_lines}"
                )
        if relative == "rules/clues/physical.py" and "select_chop_slot" in called_symbols(path):
            architecture_errors.append(
                "rules/clues/physical.py rebuilds visible-chop geometry instead of consuming context"
            )

    for path in sorted((SOURCE / "solver").glob("*.py")):
        misplaced = sorted(
            symbol for symbol in defined_symbols(path) if "clue" in symbol.lower()
        )
        if misplaced:
            architecture_errors.append(
                f"clue schema/capacity definitions detached in {relative_source_path(path)}: {misplaced}"
            )

    root_tree = ast.parse((SOURCE / "__init__.py").read_text(encoding="utf-8"))
    root_exports = imported_public_symbols(root_tree)
    if root_exports != ["FollowViolation", "HGroupRuntime"]:
        architecture_errors.append(f"unexpected H-Group root exports: {root_exports}")
    clue_exports = imported_public_symbols(
        ast.parse((SOURCE / "rules/clues/__init__.py").read_text(encoding="utf-8"))
    )
    if clue_exports:
        architecture_errors.append(
            f"rules/clues/__init__.py forwarding exports remain: {clue_exports}"
        )

    if architecture_errors:
        formatted = "\n- ".join(architecture_errors)
        raise AssertionError(f"issue #230 architecture violations:\n- {formatted}")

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
            "## Direct root-to-plan architecture traces",
            "",
            "- Current clue: `chronological_knowledge.compile_multi_root_semantics` → `clues.compile_clue_action_plan` → one `prepare_clue_context` → `interpret_clue_contexts` → `append_clue_action_plan_relations` → clue-owned branch restrictions, physical predicates, canonical relationships, Action Licenses, Outputs, and provenance → generic exact solve/result projection.",
            "- Accepted historical clue: `clues.history.compile_historical_semantic_tape` prepares the pre-action `ActionLocalClueContext` and Direct Play Source through `direct_play_meaning`; the historical root then enters the same `compile_clue_action_plan`, reuses that context, and follows the identical interpretation and canonical-write calls. Only actor, accepted action, and pre-action Replay Boundary inputs differ.",
            "- Card Notes: accepted clue Output Contributions → `declared_notes.project_declared_card_notes`; no `HSMResult`, note compiler, opportunity schema, or packer is traversed before the canonical plan.",
            "- Current and historical focused 2 Save: the selected workflow compiles an accepted rank-2 clue beside a current rank-2 candidate; the installed profiler projects the accepted note and current focus/meaning from the same plan, and selected/profiler classifications agree.",
        ]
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
            "| Category | Legacy item or route | Final disposition |",
            "| --- | --- | --- |",
        ]
    )
    lines.extend(
        f"| {item.category} | {item.legacy} | {item.disposition} |"
        for item in RESIDUE_INVENTORY
    )
    lines.extend(
        [
            "",
            "Executable negative checks passed:",
            "",
            f"- legacy paths absent: {', '.join(f'`{path}`' for path in REMOVED_PATHS)}",
            f"- legacy symbol residue absent: {', '.join(f'`{token}`' for token in FORBIDDEN_RESIDUE)}",
            "- no generic `common`/`compiler`/`contract`/`core`/`engine`/`facade`/`helpers`/`models`/`utils` module exists in `rules/clues/`",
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
            "`ActionLocalClueContext` is a data-preparation boundary, not an evaluator façade: it owns the clue geometry and evidence fields and does not solve or project results. Direct Play and focused Save formulas live in their cohesive rule-family modules. Branch, relationship, physical, license, output, and historical owners write the canonical Program directly. `program_result.py` only disables Sources, compacts already-emitted rows, solves, and projects canonical tables; it has no clue import and cannot reconstruct solver rows. The acyclic graph, exact interface inventory, private-import check, item-level residue checks, line gates, and direct current/historical call trace prove that no forwarding façade, parallel carrier, or distributed clue compiler remains.",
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
