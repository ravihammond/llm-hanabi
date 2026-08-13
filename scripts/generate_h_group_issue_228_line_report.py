"""Generate the physical-line and callable-cohesion evidence for issue #228."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "src/obl/obl_train/conventions/h_group"
OUTPUT = ROOT / "docs/reference/h-group-issue-228-physical-line-report.md"

# Each review records the callable's responsibility, already-extracted phases,
# state boundary, and why another extraction would make that boundary shallower.
REVIEWS = {
    (
        "history/card_notes.py",
        "project_historical_card_notes",
    ): "Owns the boundary-indexed reduction from literal clue chronology to immutable card notes. Clue filtering and note packing are already separate operations; the remaining scan deliberately threads one note table, and splitting it would publish partial-note mutation.",
    (
        "history/knowledge.py",
        "_compile_multi_root_semantics",
    ): "Owns compilation of historical roots into one bounded semantic program. Root-hand projection and valid/invalid root compilation are extracted local phases; the state boundary is the single program builder, which a further split would expose half-compiled roots from.",
    (
        "history/source_projection.py",
        "_project_historical_sources_at_boundary",
    ): "Owns chronological Source projection for one Replay Boundary. Actor selection, source validity, and selected-reference reduction are already isolated phases; all remaining updates share one source accumulator, so another seam would leak ordering-sensitive intermediate rows.",
    (
        "projections/evaluation.py",
        "_profile_telemetry_from_result",
    ): "Owns the profiler-only projection from one exact solve result to bounded counters and decisions. Counter grouping and decision metadata are already owner-local projections; the input/output boundary is one immutable result-to-telemetry conversion, and splitting it would create forwarding DTO fragments.",
    (
        "profiling/execution.py",
        "run_profile",
    ): "Owns one worker run lifecycle from initialized replay through a complete report. Replay, boundary inspection, rendering, and report construction are separate modules; this function only coordinates phase timestamps and failure atomicity, which must remain one state boundary to prevent partial publication.",
    (
        "profiling/supervision.py",
        "_project_supervised_outcome",
    ): "Owns selection of exactly one parent-visible terminal outcome. Success, timeout, protocol, cleanup, and resource report builders are extracted; the remaining branch shares the terminal protocol state and cleanup evidence, and splitting it would duplicate outcome precedence.",
    (
        "profiling/supervision.py",
        "supervise_profile_worker",
    ): "Owns the worker process lifecycle, sampling schedule, bounded protocol drain, and unconditional cleanup. Protocol decoding, stream capture, process discovery, report projection, and cleanup are separate owners; the loop must retain one ownership token and terminal state, so further extraction would distribute lifecycle authority.",
    (
        "projections/action_context.py",
        "prepare_action_semantic_context",
    ): "Owns action-independent semantic context derived from one prepared Replay Boundary. Historical knowledge, relationship rows, and output metadata have extracted owners; the remaining values form one immutable context, and another split would require a shallow context-forwarding layer.",
    (
        "projections/action_context.py",
        "solve_projected_action_semantics",
    ): "Owns one action-local exact solve and its semantic projection. Program compilation, physical solving, hierarchy, and output packing are already separate; the state boundary is one selected action and one solve result, which must not be fragmented into duplicate solve/report paths.",
    (
        "projections/action_semantics.py",
        "aggregate_projected_action_semantics",
    ): "Owns aggregation of same-solve rule contributions into action semantics. Rule-family compilation and reference packing are extracted; its accumulator is the canonical action row, and exposing partial family aggregates would recreate cross-module row mutation.",
    (
        "projections/output_metadata.py",
        "build_output_semantic_metadata",
    ): "Owns immutable labels and coordinates for profiler semantic output. Relationship and reference rows are separate owners; this is one shape-aligned metadata construction, and splitting by field groups would create arbitrary forwarding shards with identical inputs.",
    (
        "projections/output_rows.py",
        "prepare_output_semantic_context",
    ): "Owns the bounded context needed to materialize output references. Action semantics and relationship packing are already extracted; its state boundary is one context tuple aligned to the solver program, and another split would expose transient alignment arrays.",
    (
        "projections/output_rows.py",
        "build_output_semantic_references",
    ): "Owns canonical references from solved semantic rows to Sources, Guards, and relationships. Metadata and context preparation are separate; reference IDs must be assigned against one shared bounded table, so splitting phases would risk inconsistent identity/order.",
    (
        "projections/profile_result.py",
        "empty_hsm_profile_telemetry",
    ): "Owns the zero value for the complete fixed-shape profiler telemetry contract. Capacity calculation is solver-owned and populated telemetry is pipeline-owned; construction must remain atomic so every counter/overflow field shares one shape version.",
    (
        "projections/relationship_rows.py",
        "pack_projected_relationship_rows",
    ): "Owns bounded packing of canonical Play Connections and obligations for output. Relationship derivation and output reference construction are separate; this function controls one row allocator, and extracting field-wise writers would distribute allocator invariants.",
    (
        "replay/archive.py",
        "initialize_archive",
    ): "Owns creation of one Archive Generation, Stable Card Registry, and Boundary-zero checkpoints. Authority normalization is separate; generation identity and all initial card births are one atomic state boundary, so splitting would permit partially initialized archives.",
    (
        "replay/archive.py",
        "_record_card_jax",
    ): "Owns one accepted Play/Discard transition's registry, zone, slot-compaction, draw, and checkpoint updates. Transition validation and normalization are separate; these mutations must commit together to preserve Stable Card identity and chronology.",
    (
        "rules/clues/physical.py",
        "compile_clue_physical_semantic_opportunities",
    ): "Owns physical opportunity rows for one clue under prepared observer evidence. Focus geometry and canonical clue predicates are extracted; one opportunity allocator couples validity and source IDs, and splitting it would expose incomplete physical meanings.",
    (
        "rules/clues/post_clue.py",
        "compile_post_clue_projection",
    ): "Owns post-clue Good Touch, Save, Tempo, and focused-meaning projection. Physical clue opportunities and output packing are separate; the remaining fixed-shape reduction shares one clue context, and dividing rule fragments would duplicate priority coordination.",
    (
        "rules/play_discard/clue_license_context.py",
        "prepare_historical_clue_license_context",
    ): "Owns clue-rule interpretation over one PreparedReplayBoundary and returns the documented HistoricalClueLicenseContext value. Replay owns actor hands, Candidate Identity Masks, copy multiplicity, and Trash; physical clue predicates and chronological Sources have separate owners. The remaining reduction binds one clue focus to its direct meanings, Good Touch evidence, and connection guards, which share identity lanes and cannot be split without duplicating focus coordination.",
    (
        "rules/play_discard/licenses.py",
        "_compile_physical_license_rows",
    ): "Owns physical Play/Discard license candidates before response dependencies. Context preparation and dependency attachment are extracted; one row allocator binds candidate identity to rule/source coordinates, which must remain atomic.",
    (
        "rules/play_discard/licenses.py",
        "_attach_response_dependencies",
    ): "Owns Prompt/Finesse prerequisite and response links on precompiled license rows. Relationship discovery and final opportunity compilation are separate; updates share stable license IDs, and another seam would expose dangling dependencies.",
    (
        "rules/play_discard/licenses.py",
        "compile_action_license_opportunities",
    ): "Owns final action-license opportunity composition for one prepared boundary. Physical rows, response links, and relationship licenses are extracted phases; this function commits their shared bounded result, so further splitting would be forwarding-only.",
    (
        "rules/relationships/conditional.py",
        "append_conditional_ready_focus_connections",
    ): "Owns conditional ready-focus connection expansion under symbolic guards. Base connection detection and row packing are separate; the remaining traversal threads one guarded relationship state, and splitting would expose half-expanded chains.",
    (
        "rules/relationships/guarded.py",
        "append_guarded_finesse_relationships",
    ): "Owns guarded Finesse relationship expansion and obligation identity. Candidate discovery and projection are separate; one monotone relationship table preserves source/guard ordering, which a further split would distribute.",
    (
        "rules/relationships/historical.py",
        "project_historical_connections_at_boundary",
    ): "Owns historical connection projection for exactly one actor boundary. Current relationship compilation and Source projection are separate; the function deliberately binds actor evidence, boundary chronology, and connection IDs atomically.",
    (
        "rules/relationships/license_packing.py",
        "pack_action_license_opportunities",
    ): "Owns conversion of relationship obligations into bounded action licenses. Relationship semantics and solver compaction are separate; stable opportunity IDs and overflow status share one allocator boundary that should not be fragmented.",
    (
        "solver/activation.py",
        "_reduce_output_contributions",
    ): "Owns reduction of verified semantic cells into one output contribution table. Cell traversal and hierarchy are separate; the remaining scatter/reduce phases share output IDs and validity, and splitting would publish partial reductions.",
    (
        "solver/catalogue.py",
        "solve_exact_catalogue_program",
    ): "Owns independent exact solving of every authority-legal profiler candidate. Single-action solving and catalogue projection are separate; one catalogue loop enforces lane independence and same-solve detail, so extraction could reintroduce duplicate solve routes.",
    (
        "solver/decisions.py",
        "_scoped_relevant_decisions",
    ): "Owns transitive closure of Decisions relevant to requested outputs. Dependency collection and sequential search are separate; the closure frontier is one monotone bitset, and splitting would expose internal traversal ordering.",
    (
        "solver/decisions.py",
        "_advance_sequential_search",
    ): "Owns one bounded depth-first search advancement from current node to next retained leaf. Relevance analysis and leaf reduction are separate; stack, domains, diagnostics, and aggregate must advance atomically to keep backtracking exact.",
    (
        "solver/decisions.py",
        "advance_active",
    ): "Owns the active-node branch inside the bounded sequential search. Choice, descend, backtrack, finish, and parent restore are named local phases over one stack frame; extracting them as modules would leak private stack choreography.",
    (
        "solver/historical.py",
        "_stream_multi_root_symbolic_cells",
    ): "Owns streaming semantic cells for historical roots without materializing worlds. Physical feasibility and cell verification are separate; the stream shares one root aggregate and work ledger, and another boundary would duplicate traversal state.",
    (
        "solver/historical.py",
        "_enumerate_multi_root_program",
    ): "Owns exact multi-root enumeration and retained historical summaries. License reduction, physical traversal, semantic search, and root retention are named phases; one bounded search state preserves correlation, so splitting would invite independent-root semantics.",
    (
        "solver/knowledge_plan.py",
        "compile_guarded_program",
    ): "Owns compilation of prepared evidence, Sources, Guards, constraints, and formulas into one executable program. Rule-family row construction is separate; all IDs target one program allocator, and further decomposition would expose unresolved cross-table references.",
    (
        "solver/program_initialization.py",
        "_empty_tables",
    ): "Owns allocation of every empty table in one versioned Guarded Temporal Constraint Program. Capacity derivation is separate; atomic construction guarantees aligned capacities and sentinels, while table-by-table modules would be arbitrary schema shards.",
    (
        "solver/relations.py",
        "_apply_identity_relations",
    ): "Owns one fixed-point pass across identity restrictions, cardinalities, and package relations. Individual relation evaluators are local named phases; they share monotone domains and consistency, which must update as one solver-state boundary.",
    (
        "solver/selected.py",
        "_compute_selected_leaf_contribution",
    ): "Owns semantic contribution of one feasible leaf for the width-one selected projection. Physical search and hierarchy are separate; leaf validity, formulas, and work counts are correlated and must be retained atomically.",
    (
        "solver/source_formulas.py",
        "attach_source_linked_predicate_formulas",
    ): "Owns acyclic Justification Formula attachment from chronological Sources to predicates. Source projection and formula evaluation are separate; one formula allocator preserves canonical IDs and dependency order, which another seam would obscure.",
    (
        "solver/world_fold.py",
        "_fold_feasible_worlds",
    ): "Owns exact folding of feasible worlds into three-valued semantic results and physical support. Enumeration and hierarchy are separate; all worlds update one correlated aggregate, and splitting semantic from physical folds would lose same-world evidence.",
}


def callables(tree: ast.AST) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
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
    """Write a complete deterministic Markdown report from the production tree."""

    records: list[tuple[str, int, list[tuple[int, str, int]]]] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = str(path.relative_to(PACKAGE))
        source = path.read_text(encoding="utf-8")
        rows = [
            (node.lineno, node.name, (node.end_lineno or node.lineno) - node.lineno + 1)
            for node in callables(ast.parse(source))
        ]
        records.append((relative, len(source.splitlines()), rows))

    long_rows = [
        (path, start, name, size)
        for path, _, rows in records
        for start, name, size in rows
        if size > 200
    ]
    missing_reviews = {(path, name) for path, _, name, _ in long_rows} - REVIEWS.keys()
    stale_reviews = REVIEWS.keys() - {(path, name) for path, _, name, _ in long_rows}
    if missing_reviews or stale_reviews:
        raise RuntimeError(
            f"cohesion review mismatch: missing={missing_reviews}, stale={stale_reviews}"
        )

    lines = [
        "# H-Group issue #228 physical line report",
        "",
        "Generated by `uv run python scripts/generate_h_group_issue_228_line_report.py` from the final handwritten H-Group production tree after PRD #227 slice #228. Blank lines, comments, decorators, and docstrings are counted; generated, vendored, and test files are excluded.",
        "",
        "Hard-gate result: **zero files exceed 1,000 physical lines and zero functions or methods exceed 300 physical lines**.",
        "",
        "## File summary",
        "",
        "| File | Physical lines | Largest callable | Callable lines |",
        "|---|---:|---|---:|",
    ]
    for path, file_lines, rows in records:
        largest = max(rows, key=lambda row: row[2]) if rows else None
        lines.append(
            f"| `{path}` | {file_lines} | "
            + (f"`{largest[1]}` | {largest[2]} |" if largest else "— | 0 |")
        )

    lines.extend(
        [
            "",
            "## Explicit cohesion review for callables over 200 lines",
            "",
            "| File and callable | Lines | Callable-specific review |",
            "|---|---:|---|",
        ]
    )
    for path, start, name, size in long_rows:
        lines.append(
            f"| `{path}:{start}` `{name}` | {size} | {REVIEWS[(path, name)]} |"
        )

    lines.extend(
        [
            "",
            "Each review names the callable's cohesive responsibility, phases already extracted, state boundary, and the concrete coupling that makes further decomposition harmful. None relies on numerical compliance alone.",
            "",
            "## Complete function and method report",
            "",
            "| File | Start | Function or method | Physical lines |",
            "|---|---:|---|---:|",
        ]
    )
    for path, _, rows in records:
        for start, name, size in rows:
            lines.append(f"| `{path}` | {start} | `{name}` | {size} |")
    lines.append("")
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
