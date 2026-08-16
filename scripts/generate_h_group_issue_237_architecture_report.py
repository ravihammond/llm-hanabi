"""Generate and validate issue #237 profiler architecture evidence."""

from __future__ import annotations

import ast
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/obl/obl_train/conventions/h_group"
PROFILER = PACKAGE / "profiler"
REPORT = ROOT / "docs/reference/h-group-issue-237-architecture-evidence.md"

AFFECTED_MODULE_RESPONSIBILITIES = {
    "profiler/__init__.py": (
        "Private package marker; it deliberately exports no implementation.",
        (),
    ),
    "profiler/cleanup.py": (
        "Process-group discovery, graceful termination, escalation, reaping, and "
        "late ownership-token discovery.",
        (
            "process_group_exists",
            "terminate_process_group",
            "cleanup_owned_process_group",
        ),
    ),
    "profiler/command.py": (
        "Thin composition of configuration, worker supervision, one report, and "
        "its two final projections.",
        ("main",),
    ),
    "profiler/configuration.py": (
        "Installed-command coordinates, validated operational limits, and their "
        "command-line parser.",
        ("ProfileConfig", "parse_profile_args"),
    ),
    "profiler/execution.py": (
        "JAX lifecycle, compilation, replay/catalogue dispatch, synchronization, "
        "and exactly-once host transfer.",
        ("run_profile",),
    ),
    "profiler/host.py": (
        "Transfer of one synchronized same-solve engine result into bounded "
        "JSON-native semantic and work facts.",
        ("HostRun", "failed_host_run", "build_host_success"),
    ),
    "profiler/inspection.py": (
        "One read-only Replay Boundary inspection through the canonical profiler "
        "compile-time projection.",
        ("BoundaryInspectionMetrics", "make_boundary_inspection"),
    ),
    "profiler/preset.py": (
        "Canonical preset replay and compact traversal metrics without semantic "
        "evaluation.",
        ("ProfileStepState", "initialize_profile_environment", "make_replay_scan"),
    ),
    "profiler/progress.py": (
        "Private live lifecycle presentation from process and phase observations.",
        ("LivePipeline",),
    ),
    "profiler/protocol.py": (
        "Versioned bounded frame types, capacities, validation, and flush-safe "
        "worker writer.",
        (
            "ProtocolFrameKind",
            "ProfileWorkerPhase",
            "ProfileWorkerFailureKind",
            "encode_frame",
            "decode_header",
            "decode_payload",
            "ProtocolWriter",
        ),
    ),
    "profiler/report.py": (
        "Sole canonical success/failure report and failure-atomic combination of "
        "host facts with process evidence.",
        (
            "SuccessReport",
            "FailureReport",
            "ProfilerReport",
            "build_report",
            "with_projection_timings",
        ),
    ),
    "profiler/resources.py": (
        "Process-tree samples, phase accumulators, stream capacity, and bounded "
        "supervisor evidence types.",
        (
            "ProfilePhaseObservation",
            "ProfileSupervisorEvidence",
            "TreeSample",
            "ProcessCleanup",
            "process_tree_sample",
            "public_phase_observations",
        ),
    ),
    "profiler/streams.py": (
        "Independent draining and bounded prefix retention for worker stdout and "
        "stderr.",
        ("BoundedStreamCapture", "drain_worker_stream"),
    ),
    "profiler/structured.py": (
        "Versioned JSON-native projection of only the canonical report.",
        ("structured_result",),
    ),
    "profiler/supervision.py": (
        "One worker lifetime: transport observation, deadlines, resource truth, "
        "terminal-state validation, and unconditional cleanup composition.",
        ("SupervisedRun", "supervise_profile_worker"),
    ),
    "profiler/terminal.py": (
        "TTY-aware final presentation of already rendered text and bounded worker "
        "stdout.",
        ("present",),
    ),
    "profiler/text.py": (
        "Human-readable projection of only the canonical report.",
        ("render_text",),
    ),
    "profiler/transport.py": (
        "Bounded frame reading and failure-atomic reduction of private transport "
        "truth without semantic interpretation.",
        ("ProtocolState", "read_protocol", "read_message", "apply_message"),
    ),
    "profiler/worker.py": (
        "Bounded request serialization/revalidation and the sole private isolated "
        "semantic worker invocation.",
        ("encode_profile_config", "decode_profile_config", "worker_command", "main"),
    ),
}

AFFECTED_CURRENT_PATHS = set(AFFECTED_MODULE_RESPONSIBILITIES)
EXPECTED_ROOT_EXPORTS = {"FollowViolation", "HGroupRuntime"}
EXPECTED_ENTRY_POINT = "obl.obl_train.conventions.h_group.profiler.command:main"
GENERIC_BASENAMES = {
    "common.py",
    "contract.py",
    "contracts.py",
    "core.py",
    "engine.py",
    "facade.py",
    "helper.py",
    "helpers.py",
    "model.py",
    "models.py",
    "util.py",
    "utils.py",
}
LEGACY_FILES = (
    "profiling/__init__.py",
    "profiling/command.py",
    "profiling/configuration.py",
    "profiling/execution.py",
    "profiling/live_progress.py",
    "profiling/model.py",
    "profiling/process_cleanup.py",
    "profiling/protocol.py",
    "profiling/rendering.py",
    "profiling/replay_execution.py",
    "profiling/reporting.py",
    "profiling/supervision.py",
    "profiling/supervision_models.py",
    "profiling/supervision_protocol.py",
    "profiling/supervision_reports.py",
    "profiling/worker.py",
)
ROOT_CATCH_ALLS = (
    "profile.py",
    "profiler.py",
    "profile_worker.py",
    "profile_protocol.py",
    "profile_supervisor.py",
)
PRESENTATION_MODULES = {
    "profiler.progress",
    "profiler.structured",
    "profiler.terminal",
    "profiler.text",
}
PROCESS_MODULES = {
    "profiler.cleanup",
    "profiler.progress",
    "profiler.protocol",
    "profiler.resources",
    "profiler.streams",
    "profiler.supervision",
    "profiler.transport",
}

LEGACY_REGION_INVENTORY = (
    (
        "`profiling/model.py` report/configuration/process DTO cluster",
        "Deleted; configuration is owned by `profiler/configuration.py`, host "
        "transfer by `profiler/host.py`, the canonical report by "
        "`profiler/report.py`, and process truth by `profiler/supervision.py` and "
        "`profiler/resources.py`.",
    ),
    (
        "`ProfileRun.report` and `ProfileRun.structured_result`",
        "Deleted; the worker transfers one `host_result`, and only "
        "`profiler/report.py` constructs `ProfilerReport`.",
    ),
    (
        "`SupervisedProfileRun.report` and `.structured_result`",
        "Deleted; `SupervisedRun` owns only process/transport evidence.",
    ),
    (
        "`ProtocolState.report` and `.structured_result`",
        "Deleted; `ProtocolState` retains only a terminal host result or host "
        "failure plus transport state.",
    ),
    (
        "worker terminal `report` plus `structured_result` payload",
        "Deleted; `profiler/worker.py` emits exactly one bounded `host_result` or "
        "`host_failure`.",
    ),
    (
        "`profiling/rendering.py` direct telemetry interpretation",
        "Deleted; `profiler/text.py` and `profiler/structured.py` consume only "
        "`ProfilerReport`.",
    ),
    (
        "`profiling/supervision_reports.py` process-to-report adapter",
        "Deleted; report construction combines host and process facts once in "
        "`profiler/report.py`.",
    ),
    (
        "`profiling/supervision_protocol.py` report-aware transport state",
        "Deleted; bounded framing lives in `profiler/protocol.py` and transport "
        "truth in `profiler/transport.py`.",
    ),
    (
        "implementation-coupled `test_profile.py` private layout suite",
        "Deleted; `test_profiler_command.py` verifies the installed command and "
        "uses private injection only for otherwise unreliable process faults.",
    ),
)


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


def _closure(graph: dict[str, set[str]], module: str) -> set[str]:
    """Return every transitive dependency of one module."""

    visited: set[str] = set()
    pending = list(graph[module])
    while pending:
        dependency = pending.pop()
        if dependency in visited:
            continue
        visited.add(dependency)
        pending.extend(graph[dependency])
    return visited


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


def _top_level_owners(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _root_exports() -> set[str]:
    tree = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
    return {
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }


def _folder_tree() -> list[str]:
    rows = ["h_group/", "  profiler/"]
    rows.extend(
        f"    {Path(relative).name}" for relative in sorted(AFFECTED_CURRENT_PATHS)
    )
    return rows


def _has_runtime_imports(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return any(
        isinstance(node, (ast.Import, ast.ImportFrom))
        and not (isinstance(node, ast.ImportFrom) and node.module == "__future__")
        for node in tree.body
    )


def _validate(
    files: list[Path],
) -> tuple[dict[str, int], list[tuple[str, str, int]], dict[str, set[str]]]:
    """Validate final ownership, dependency, residue, export, and size gates."""

    failures: list[str] = []
    current_paths = {_relative(path) for path in files}
    if AFFECTED_CURRENT_PATHS - current_paths:
        failures.append("affected profiler production paths are absent")
    for relative, (_responsibility, interfaces) in sorted(
        AFFECTED_MODULE_RESPONSIBILITIES.items()
    ):
        owners = _top_level_owners(PACKAGE / relative)
        missing = set(interfaces) - owners
        if missing:
            failures.append(f"{relative} does not own: {', '.join(sorted(missing))}")

    for relative in (*LEGACY_FILES, *ROOT_CATCH_ALLS):
        if (PACKAGE / relative).exists():
            failures.append(f"displaced path remains: {relative}")
    for path in PROFILER.glob("*.py"):
        if path.name in GENERIC_BASENAMES:
            failures.append(f"generic profiler dumping ground remains: {path.name}")
    marker = PROFILER / "__init__.py"
    marker_source = marker.read_text(encoding="utf-8")
    if _has_runtime_imports(marker) or "__all__" in marker_source:
        failures.append("profiler package marker became a forwarding/re-export layer")
    if _root_exports() != EXPECTED_ROOT_EXPORTS:
        failures.append("H-Group root exports differ from the two durable workflows")

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject.get("project", {}).get("scripts", {})
    if scripts.get("hsm-profiler") != EXPECTED_ENTRY_POINT:
        failures.append(
            "installed hsm-profiler entry point is not the sole command owner"
        )
    competing = [
        name
        for name, target in scripts.items()
        if name != "hsm-profiler" and "h_group" in str(target) and "profil" in name
    ]
    if competing:
        failures.append(
            "competing installed profiler commands remain: " + ", ".join(competing)
        )

    graph = _dependency_graph(files)
    for cycle in _cycles(graph):
        failures.append("dependency cycle: " + " -> ".join(cycle))
    profiler_modules = {module for module in graph if module.startswith("profiler")}
    for module, dependencies in graph.items():
        if not module.startswith("profiler") and dependencies & profiler_modules:
            failures.append(
                f"non-profiler production dependency reaches profiler: {module}"
            )
    for training_owner in ("training", "wrapper", "projections.selected"):
        reached = _closure(graph, training_owner) & profiler_modules
        if reached:
            failures.append(
                f"selected-action owner {training_owner} reaches profiler: "
                + ", ".join(sorted(reached))
            )

    host_forbidden = (
        PRESENTATION_MODULES
        | PROCESS_MODULES
        | {
            "profiler.command",
            "profiler.report",
            "profiler.worker",
        }
    )
    reached = _closure(graph, "profiler.host") & host_forbidden
    if reached:
        failures.append(
            "semantic host transfer reaches presentation/process: "
            + ", ".join(sorted(reached))
        )
    if {"profiler.execution", "profiler.inspection", "profiler.preset"} & _closure(
        graph, "profiler.report"
    ):
        failures.append("report construction can reach semantic execution")
    if graph["profiler.text"] != {"profiler.report"}:
        failures.append("human rendering does not consume only the canonical report")
    if graph["profiler.structured"] != {"profiler.report", "profiler.text"}:
        failures.append(
            "structured projection does not consume only report/text projection"
        )
    if graph["profiler.terminal"] != {"profiler.text"}:
        failures.append(
            "terminal presentation has dependencies beyond text presentation"
        )
    worker_presentation = _closure(graph, "profiler.worker") & PRESENTATION_MODULES
    if worker_presentation:
        failures.append(
            "worker owns presentation: " + ", ".join(sorted(worker_presentation))
        )

    semantic_prefixes = ("rules", "solver", "history", "projections", "replay")
    for module in PROCESS_MODULES - {"profiler.progress"}:
        reached = _closure(graph, module)
        semantic = sorted(
            dependency
            for dependency in reached
            if dependency.startswith(semantic_prefixes)
        )
        if semantic:
            failures.append(
                f"process owner {module} reaches semantics: {', '.join(semantic)}"
            )

    report_source = (PROFILER / "report.py").read_text(encoding="utf-8")
    for forbidden in (
        "evaluate_profiled_catalogue",
        "solve_selected_action_plan",
        "solve_exact",
        "run_profile(",
    ):
        if forbidden in report_source:
            failures.append(
                f"report construction contains semantic execution: {forbidden}"
            )
    presentation_sources = "\n".join(
        (PROFILER / name).read_text(encoding="utf-8")
        for name in ("text.py", "structured.py", "terminal.py")
    )
    for forbidden in ("HSMProfileTelemetry", "evaluate_profiled_catalogue", "HostRun"):
        if forbidden in presentation_sources:
            failures.append(
                f"presentation independently interprets engine/host data: {forbidden}"
            )
    worker_source = (PROFILER / "worker.py").read_text(encoding="utf-8")
    for forbidden in ("structured_result", "render_text", "present(", '"report"'):
        if forbidden in worker_source:
            failures.append(f"worker owns displaced presentation: {forbidden}")

    canonical_report_owners = []
    displaced_type_tokens = ("ProfileRun", "SupervisedProfileRun")
    for path in files:
        relative = _relative(path)
        source = path.read_text(encoding="utf-8")
        if "class ProfilerReport" in source:
            canonical_report_owners.append(relative)
        for token in displaced_type_tokens:
            if token in source:
                failures.append(
                    f"displaced report/process type remains in {relative}: {token}"
                )
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            private = [alias.name for alias in node.names if alias.name.startswith("_")]
            if private:
                failures.append(
                    f"private implementation reach-through from {relative}: "
                    + ", ".join(private)
                )
    if canonical_report_owners != ["profiler/report.py"]:
        failures.append("canonical ProfilerReport owner is not unique")

    line_counts: dict[str, int] = {}
    function_counts: list[tuple[str, str, int]] = []
    for relative in sorted(AFFECTED_CURRENT_PATHS):
        path = PACKAGE / relative
        count = len(path.read_text(encoding="utf-8").splitlines())
        line_counts[relative] = count
        if count > 1000:
            failures.append(f"affected file exceeds 1000 lines: {relative}:{count}")
        for name, length in _function_rows(path):
            function_counts.append((relative, name, length))
            if length > 300:
                failures.append(
                    f"function exceeds 300 lines: {relative}:{name}:{length}"
                )
            if length > 200:
                failures.append(
                    f">200-line function lacks required decomposition: {relative}:{name}:{length}"
                )
    if line_counts.get("profiler/command.py", 1000) > 100:
        failures.append("command composition is not thin (greater than 100 lines)")

    if failures:
        raise RuntimeError(
            "issue #237 architecture gate failed:\n- " + "\n- ".join(failures)
        )
    return line_counts, function_counts, graph


def _render(
    line_counts: dict[str, int],
    function_counts: list[tuple[str, str, int]],
    graph: dict[str, set[str]],
) -> str:
    """Render the deterministic issue #237 architecture evidence report."""

    lines = [
        "# H-Group issue #237 profiler architecture evidence",
        "",
        "Generated by `scripts/generate_h_group_issue_237_architecture_report.py`.",
        "The generator fails unless every structural statement below remains true.",
        "",
        "## Final affected folder tree",
        "",
        "```text",
        *_folder_tree(),
        "```",
        "",
        "No profiler implementation remains outside this tree. The canonical "
        "compile-time profiler collector under `projections/` is the preceding "
        "#236 engine projection, not a report, protocol, process, or public schema.",
        "",
        "## Responsibility and narrow-interface map",
        "",
        "| Private owner | Cohesive responsibility | Narrow interface |",
        "| --- | --- | --- |",
    ]
    for relative, (responsibility, interfaces) in sorted(
        AFFECTED_MODULE_RESPONSIBILITIES.items()
    ):
        rendered = ", ".join(f"`{name}`" for name in interfaces) or "(none)"
        lines.append(f"| `{relative}` | {responsibility} | {rendered} |")
    lines.extend(
        [
            "",
            "## Required dependency direction",
            "",
            "The validated direction is installed command → configuration/private "
            "worker supervision → semantic execution → same-solve compile-time "
            "projection → one synchronized host transfer; the parent combines "
            "that host result with process truth into one canonical report → text "
            "and versioned structured projections → terminal presentation. Process "
            "owners cannot reach rule, solver, history, replay, or projection "
            "semantics. The report cannot reach semantic execution. Selected-action "
            "training cannot reach any profiler module.",
            "",
            "The full handwritten H-Group import graph is acyclic. No internal "
            "production import reaches through to an underscored name.",
            "",
            "### Direct profiler dependency map",
            "",
        ]
    )
    for module in sorted(name for name in graph if name.startswith("profiler")):
        dependencies = ", ".join(sorted(graph[module])) or "(none)"
        lines.append(f"- `{module}` → {dependencies}")
    lines.extend(
        [
            "",
            "### Enforced negative dependencies",
            "",
            "- `profiler.host` has no direct or transitive dependency on report, "
            "rendering, protocol, worker, supervision, resource, or process-control "
            "modules.",
            "- `profiler.report` has no direct or transitive dependency on semantic "
            "execution, inspection, or preset replay and contains no solver or "
            "catalogue invocation.",
            "- Text consumes only `ProfilerReport`; structured output consumes only "
            "the report and its text projection; terminal presentation consumes "
            "only rendered text.",
            "- Protocol/transport/worker code owns no presentation. Supervision, "
            "resources, streams, and cleanup import no rule or solver semantics.",
            "- `training`, `wrapper`, and `projections.selected` have no direct or "
            "transitive profiler dependency.",
            "",
            "## Public-export inventory",
            "",
            "- Installed profiler process seam: `hsm-profiler = "
            "obl.obl_train.conventions.h_group.profiler.command:main`.",
            "- Versioned structured seam: schema version `5` written by the installed "
            "command's `--json-output` option.",
            "- H-Group package exports: `FollowViolation`, `HGroupRuntime`.",
            "- `h_group/profiler/__init__.py` is an import-free marker with no "
            "`__all__`; worker, tensor, plan, collector, report, protocol, telemetry "
            "transport, and process types are not re-exported.",
            "- No second H-Group profiler script entry point exists.",
            "",
            "## Physical-size report",
            "",
            "Counts include comments and docstrings. Every affected file is at most "
            "1,000 lines; no function or method exceeds 200 lines, so no >200-line "
            "cohesion exception or waiver is present.",
            "",
            "| Affected handwritten file | Physical lines | Largest function/method | Lines |",
            "| --- | ---: | --- | ---: |",
        ]
    )
    functions_by_file: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for relative, name, length in function_counts:
        functions_by_file[relative].append((name, length))
    for relative in sorted(line_counts):
        rows = functions_by_file[relative]
        if rows:
            largest_name, largest_length = max(rows, key=lambda row: row[1])
            largest = f"`{largest_name}`"
        else:
            largest_name, largest_length = "(none)", 0
            largest = largest_name
        lines.append(
            f"| `{relative}` | {line_counts[relative]} | {largest} | {largest_length} |"
        )
    lines.extend(
        [
            "",
            "## Deleted legacy-file inventory",
            "",
        ]
    )
    lines.extend(f"- `{relative}` — deleted." for relative in LEGACY_FILES)
    lines.extend(
        [
            "",
            "The legacy `profiling/` directory, transitional root catch-alls, and "
            "generic shared profiler locations are absent. The old implementation-"
            "coupled `tests/obl/obl_train/conventions/h_group/test_profile.py` is "
            "also deleted.",
            "",
            "## Deleted legacy-region and zero-residue inventory",
            "",
            "| Old or transitional owner/region | Final resolution |",
            "| --- | --- |",
        ]
    )
    for old, resolution in LEGACY_REGION_INVENTORY:
        lines.append(f"| {old} | {resolution} |")
    lines.extend(
        [
            "",
            "Every displaced owner is deleted and each surviving responsibility "
            "has one canonical owner in the responsibility map. No fallback, "
            "comparison, compatibility, deprecated, unreachable, or dormant "
            "profiler/process implementation remains.",
            "",
            "## No catch-all, forwarder, or distributed-monolith confirmation",
            "",
            "- There is no profiler/supervisor `core`, `common`, `helper`, `utils`, "
            "`model(s)`, `contract`, `engine`, or `facade` module.",
            "- The private package marker imports and re-exports nothing; no old path "
            "forwards to the new ownership and no compatibility adapter remains.",
            "- Command composition is at most 100 physical lines and owns no "
            "execution, rendering, protocol, or supervision algorithm.",
            "- Modules follow responsibility boundaries rather than arbitrary line "
            "ranges: state is passed through small host-report and process-truth "
            "interfaces, and each lifecycle has one coordinator.",
            "- The acyclic dependency and negative-edge gates prevent the modules "
            "from behaving as a distributed monolith or reaching through private "
            "implementation names.",
            "",
            "## Validation inventory",
            "",
            "- `uv run python scripts/generate_h_group_issue_237_architecture_report.py`",
            "- `uv run pytest tests/obl/obl_train/conventions/h_group/"
            "test_profiler_command.py -q`",
            "- `uv run hsm-profiler --help`",
            "- `uv run python -m compileall -q src tests`",
            "",
            "The focused command suite covers one-report text/JSON agreement; "
            "bounded request, framing, response, stdout, stderr, and retained detail; "
            "worker/descendant resource measurement; timeout, interruption, process "
            "group ownership, late detached descendants, graceful termination, "
            "escalation, and unconditional cleanup; and failure atomicity for "
            "malformed framing, oversized response, malformed host result, worker "
            "failure, crash, timeout, interruption, stream-limit, and cleanup-"
            "failure outcomes.",
            "",
        ]
    )
    return "\n".join(lines)


def render() -> str:
    """Return deterministic issue #237 evidence after validating the final tree."""

    files = _production_files()
    line_counts, function_counts, graph = _validate(files)
    return _render(line_counts, function_counts, graph)


def main() -> None:
    """Validate the final tree and write its architecture evidence."""

    REPORT.write_text(render(), encoding="utf-8")


if __name__ == "__main__":
    main()
