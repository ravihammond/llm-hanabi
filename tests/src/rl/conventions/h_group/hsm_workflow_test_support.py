"""Prove unrelated workflows remain usable without canonical HSM code."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
from typing import Iterable

import pytest


REPO_ROOT = Path(__file__).resolve().parents[5]
HSM_MODULE_PREFIX = "rl.conventions.h_group"
HSM_SOURCE_ROOT = REPO_ROOT / "src" / "rl" / "conventions" / "h_group"
SOURCE_SEARCH_ROOTS = (
    REPO_ROOT / "src",
    REPO_ROOT / "src" / "rl",
    REPO_ROOT / "src" / "rl" / "proxy_eval",
)

_REMOVED_ROUTE_SYMBOLS = (
    "HSM_EVAL_DIAGNOSTICS",
    "HSM_EVAL_PERFORMANCE",
    "HSMSelectedActionPerformanceSidecar",
    "JAXMARLHSMEvaluationDecision",
    "JAXMARLHSMEvaluationState",
    "hsm_action_time",
    "hsm_performance_sidecar",
    "policy_proposal",
    "run_willflame_comparison",
    "selected_action_profiler",
    "willflame_comparison",
)

_HSM_IMPORT_AUDIT_ENV = "HSM_IMPORT_AUDIT_PATH"
_HSM_SOURCE_ROOT_ENV = "HSM_SOURCE_ROOT"
_HSM_BLOCKER = """
import importlib.abc
from importlib.machinery import SourceFileLoader
import os
from pathlib import Path
import sys

_ALIASES = (
    "conventions.h_group",
    "rl.conventions.h_group",
)
_AUDIT_PATH = Path(os.environ["HSM_IMPORT_AUDIT_PATH"])
_SOURCE_ROOT = Path(os.environ["HSM_SOURCE_ROOT"]).resolve()


def _record(kind, target, origin=""):
    '''Append one prohibited HSM access to the inherited audit log.

    Args:
        kind: Kind of blocked import or source load.
        target: Requested module name.
        origin: Optional physical source path.
    '''

    # Append the process ID and load details so child-process attempts remain visible.
    with _AUDIT_PATH.open("a", encoding="utf-8") as stream:
        stream.write(f"{os.getpid()}\\t{kind}\\t{target}\\t{origin}\\n")


class _MissingCanonicalHSM(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        '''Reject canonical HSM imports by their supported module aliases.

        Args:
            fullname: Qualified module name requested by the importer.
            path: Optional package search path.
            target: Optional existing module being reloaded.

        Returns:
            None for unrelated imports.
        '''

        # Check the requested name, record a prohibited match, and reject it before module loading.
        if any(fullname == alias or fullname.startswith(alias + ".") for alias in _ALIASES):
            _record("module", fullname)
            raise ModuleNotFoundError(f"canonical HSM is unavailable: {fullname}")
        return None


_original_exec_module = SourceFileLoader.exec_module


def _exec_module_without_hsm(loader, module):
    '''Reject HSM source files even when loaded under another module name.

    Args:
        loader: Source loader about to execute a module.
        module: Module receiving the loaded source.

    Returns:
        Original loader result for unrelated source.
    '''

    # Resolve the physical source location before delegating permitted module execution.
    origin = Path(loader.path).resolve()
    if origin == _SOURCE_ROOT or _SOURCE_ROOT in origin.parents:
        _record("source", getattr(module, "__name__", "<unknown>"), str(origin))
        raise ModuleNotFoundError(f"canonical HSM source is unavailable: {origin}")
    return _original_exec_module(loader, module)


SourceFileLoader.exec_module = _exec_module_without_hsm
sys.meta_path.insert(0, _MissingCanonicalHSM())
"""


def _run_without_hsm(
    source: str,
    *,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    """Run one workflow while auditing HSM access in it and Python children.

    Args:
        source: Python program run under the HSM blocker.
        timeout: Maximum child-process duration in seconds.

    Returns:
        Completed process result, with a failure status and retained audit details after any HSM access.
    """

    # Install the same blocker in the workflow and its Python children, then retain every access attempt.

    with tempfile.TemporaryDirectory() as directory:
        blocker_root = Path(directory)
        (blocker_root / "sitecustomize.py").write_text(
            textwrap.dedent(_HSM_BLOCKER),
            encoding="utf-8",
        )
        audit_path = blocker_root / "hsm-import-attempts.tsv"
        audit_path.touch()
        python_path = os.pathsep.join(
            (
                str(blocker_root),
                str(REPO_ROOT / "src"),
            )
        )
        environment = os.environ.copy()
        environment["PYTHONPATH"] = python_path
        environment[_HSM_IMPORT_AUDIT_ENV] = str(audit_path)
        environment[_HSM_SOURCE_ROOT_ENV] = str(HSM_SOURCE_ROOT)
        completed = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(source)],
            cwd=REPO_ROOT,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        attempts = audit_path.read_text(encoding="utf-8").splitlines()

    if not attempts:
        return completed
    details = "\n".join(f"HSM access: {attempt}" for attempt in attempts)
    stderr = "\n".join(part for part in (completed.stderr.rstrip(), details) if part)
    return subprocess.CompletedProcess(
        args=completed.args,
        returncode=completed.returncode or 86,
        stdout=completed.stdout,
        stderr=stderr,
    )


def _module_name(path: Path) -> str:
    """Return one production Python module name relative to ``src``.

    Args:
        path: Source file whose module or dependencies are inspected.

    Returns:
        Package-qualified module name relative to the source directory.
    """

    # Derive the installed module name from its actual source location.

    relative = path.relative_to(REPO_ROOT / "src").with_suffix("")
    parts = relative.parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


@dataclass(frozen=True)
class _DependencyEdge:
    """One statically resolved path by which production can load local code."""

    target: Path
    kind: str
    detail: str


@dataclass(frozen=True)
class _WorkflowRoot:
    """A production module or function that starts one unrelated workflow."""

    path: Path
    function: str | None = None


def _module_alias(path: Path, search_root: Path) -> str | None:
    """Return the import alias for a path under one runtime search root.

    Args:
        path: Source file whose module or dependencies are inspected.
        search_root: Source directory defining an import-alias root.

    Returns:
        Import alias under the search root, or None when the file is outside it.
    """

    # Resolve only files belonging to this search root before trimming package suffixes.

    try:
        relative = path.relative_to(search_root).with_suffix("")
    except ValueError:
        return None
    parts = relative.parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


@lru_cache(maxsize=1)
def _local_module_index() -> dict[str, Path]:
    """Index every supported package and script-style alias by physical file.

    Returns:
        Map of supported import aliases to their first source-file owner.
    """

    index: dict[str, Path] = {}
    for search_root in SOURCE_SEARCH_ROOTS:
        for path in sorted(search_root.rglob("*.py")):
            alias = _module_alias(path, search_root)
            if not alias:
                continue
            # Match PYTHONPATH precedence: the first search root owning an alias
            # is the file Python imports for script-style execution.
            index.setdefault(alias, path)
    return index


def _resolve_local_module(module: str) -> Path | None:
    """Resolve a local module or its longest importable package prefix.

    Args:
        module: Package-qualified module name to resolve or visit.

    Returns:
        Resolved local module file, or None when no package prefix resolves.
    """

    # Try the full module name before walking back through its package prefixes.

    index = _local_module_index()
    candidate = module
    while candidate:
        if candidate in index:
            return index[candidate]
        candidate = candidate.rpartition(".")[0]
    return None


def _relative_import_base(path: Path, node: ast.ImportFrom) -> str:
    """Resolve an ImportFrom base against the canonical ``src`` package.

    Args:
        path: Source file whose module or dependencies are inspected.
        node: Syntax node being inspected.

    Returns:
        Absolute package base for the import statement.
    """

    # Resolve relative import levels from the containing package.

    if not node.level:
        return node.module or ""
    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    package_parts = package.split(".") if package else []
    keep = len(package_parts) - node.level + 1
    prefix = ".".join(package_parts[:keep])
    return ".".join(part for part in (prefix, node.module or "") if part)


def _import_bindings(path: Path, tree: ast.AST) -> dict[str, Path]:
    """Map imported names to their physical local module owners.

    Args:
        path: Source file whose module or dependencies are inspected.
        tree: Parsed syntax tree for the source file.

    Returns:
        Mapping from imported local names to resolved production files.
    """

    # Keep each imported local name tied to its actual production file.

    bindings: dict[str, Path] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                target = _resolve_local_module(alias.name)
                if target is not None:
                    bindings[alias.asname or alias.name.split(".", maxsplit=1)[0]] = target
        elif isinstance(node, ast.ImportFrom):
            base = _relative_import_base(path, node)
            for alias in node.names:
                target = _resolve_local_module(f"{base}.{alias.name}")
                if target is None:
                    target = _resolve_local_module(base)
                if target is not None:
                    bindings[alias.asname or alias.name] = target
    return bindings


def _call_name(node: ast.expr) -> str:
    """Return a dotted static call name when one is available.

    Args:
        node: Syntax node being inspected.

    Returns:
        Dotted static name, or an empty string when the expression is dynamic.
    """

    # Reconstruct a dotted name only from ordinary names and attribute access.

    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        owner = _call_name(node.value)
        return f"{owner}.{node.attr}" if owner else node.attr
    return ""


def _script_target(value: str) -> Path | None:
    """Resolve a static Python script operand to a production file.

    Args:
        value: Literal script operand to resolve.

    Returns:
        Resolved production script, or None when absent or ambiguous.
    """

    # Check explicit script locations before accepting a unique source-tree match.

    if not value.endswith(".py"):
        return None
    path = Path(value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if path.is_file() and path.is_relative_to(REPO_ROOT / "src"):
        return path.resolve()
    matches = sorted((REPO_ROOT / "src").rglob(Path(value).name))
    return matches[0].resolve() if len(matches) == 1 else None


class _DependencyVisitor(ast.NodeVisitor):
    """Collect local load edges while retaining their execution class."""

    _REFLECTIVE_CALLS = {
        "__import__",
        "importlib.import_module",
        "runpy.run_module",
        "runpy.run_path",
    }
    _FILE_LOADER_CALLS = {
        "importlib.util.spec_from_file_location",
        "spec_from_file_location",
        "SourceFileLoader",
        "importlib.machinery.SourceFileLoader",
    }
    _SUBPROCESS_CALLS = {
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "subprocess.Popen",
        "subprocess.run",
    }

    def __init__(self, path: Path, tree: ast.AST) -> None:
        """Record import bindings and start outside any function or optional branch.

        Args:
            path: Source file whose module or dependencies are inspected.
            tree: Parsed syntax tree for the source file.
        """

        # Record import bindings and start outside any function or optional branch.
        self.path = path
        self.bindings = _import_bindings(path, tree)
        self.edges: set[_DependencyEdge] = set()
        self.unresolved: set[str] = set()
        self._function_depth = 0
        self._branch: str | None = None
        self._scope: ast.AST = tree

    def _import_kind(self) -> str:
        """Preserve branch classification before considering deferred function execution.

        Returns:
            Current branch classification, or the direct/lazy import classification.
        """

        # Preserve branch classification before considering deferred function execution.
        return self._branch or ("lazy" if self._function_depth else "direct")

    def _add_module(self, module: str, kind: str, detail: str) -> None:
        """Add an edge only when the requested name resolves to a local production file.

        Args:
            module: Package-qualified module name to resolve or visit.
            kind: Execution class of the dependency edge.
            detail: Source description retained with the dependency edge.
        """

        # Add an edge only when the requested name resolves to a local production file.
        target = _resolve_local_module(module)
        if target is not None:
            self.edges.add(_DependencyEdge(target.resolve(), kind, detail))

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        """Record every imported module under the current execution context.

        Args:
            node: Syntax node being inspected.
        """

        # Resolve each imported module and retain whether this load is direct, deferred, or conditional.
        for alias in node.names:
            self._add_module(alias.name, self._import_kind(), alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        """Resolve imported attributes through their containing module when needed.

        Args:
            node: Syntax node being inspected.
        """

        # Resolve the import base and each selected member against actual local files.
        base = _relative_import_base(self.path, node)
        for alias in node.names:
            requested = f"{base}.{alias.name}"
            target = _resolve_local_module(requested)
            self._add_module(
                requested if target is not None else base,
                self._import_kind(),
                requested,
            )

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """Track the function scope while visiting its body, then restore its enclosing scope.

        Args:
            node: Syntax node being inspected.
        """

        # Track the function scope while visiting its body, then restore its enclosing scope.
        previous_scope = self._scope
        self._scope = node
        self._function_depth += 1
        self.generic_visit(node)
        self._function_depth -= 1
        self._scope = previous_scope

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        """Use the same deferred-import traversal for ordinary functions.

        Args:
            node: Syntax node being inspected.
        """

        # Visit the function body as deferred execution, then restore the enclosing scope.
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        """Use the same deferred-import traversal for asynchronous functions.

        Args:
            node: Syntax node being inspected.
        """

        # Apply the same deferred-execution traversal to an asynchronous function.
        self._visit_function(node)

    def visit_Try(self, node: ast.Try) -> None:  # noqa: N802
        """Classify the primary branch as optional and exception handlers as fallback paths.

        Args:
            node: Syntax node being inspected.
        """

        # Distinguish optional imports in the try body from fallback imports in its handlers.
        previous = self._branch
        self._branch = "optional"
        for statement in node.body:
            self.visit(statement)
        self._branch = "fallback"
        for handler in node.handlers:
            self.visit(handler)
        for statement in (*node.orelse, *node.finalbody):
            self.visit(statement)
        self._branch = previous

    def visit_If(self, node: ast.If) -> None:  # noqa: N802
        """Retain the current branch for the body and mark alternate paths as fallbacks.

        Args:
            node: Syntax node being inspected.
        """

        # Track the conditional branch while inspecting its possible dependency edges.
        previous = self._branch
        for statement in node.body:
            self.visit(statement)
        if node.orelse:
            self._branch = "fallback"
            for statement in node.orelse:
                self.visit(statement)
        self._branch = previous

    def _add_reflective_edge(self, node: ast.Call, call_name: str) -> None:
        """Require a literal load target and report unresolved dynamic targets explicitly.

        Args:
            node: Syntax node being inspected.
            call_name: Dotted name of the invoked loader or subprocess API.
        """

        # Require a literal load target and report unresolved dynamic targets explicitly.
        argument_index = 1 if call_name in self._FILE_LOADER_CALLS else 0
        if len(node.args) <= argument_index:
            self.unresolved.add(f"reflective:{call_name}:{node.lineno}:missing-target")
            return
        target_node = node.args[argument_index]
        if not isinstance(target_node, ast.Constant) or not isinstance(
            target_node.value, str
        ):
            self.unresolved.add(f"reflective:{call_name}:{node.lineno}:dynamic-target")
            return
        requested = target_node.value
        if call_name in self._FILE_LOADER_CALLS or call_name == "runpy.run_path":
            target = _script_target(requested)
        else:
            target = _resolve_local_module(requested)
        if target is not None:
            self.edges.add(
                _DependencyEdge(target.resolve(), "reflective", f"{call_name}({requested})")
            )

    def _add_callback_edges(self, node: ast.Call) -> None:
        """Follow imported owners passed as arguments without inventing local module bindings.

        Args:
            node: Syntax node being inspected.
        """

        # Follow imported owners passed as arguments without inventing local module bindings.
        candidates = [*node.args, *(keyword.value for keyword in node.keywords)]
        for candidate in candidates:
            owner = candidate
            while isinstance(owner, ast.Attribute):
                owner = owner.value
            if not isinstance(owner, ast.Name):
                continue
            target = self.bindings.get(owner.id)
            if target is not None:
                self.edges.add(
                    _DependencyEdge(
                        target.resolve(),
                        "callback",
                        f"callable {owner.id} at line {node.lineno}",
                    )
                )

    def _add_subprocess_edges(self, node: ast.Call) -> None:
        """Inspect script operands and module launches within the enclosing call scope.

        Args:
            node: Syntax node being inspected.
        """

        # Inspect script operands and module launches within the enclosing call scope.
        constants = [
            child.value
            for child in ast.walk(self._scope)
            if isinstance(child, ast.Constant) and isinstance(child.value, str)
        ]
        for value in constants:
            target = _script_target(value)
            if target is not None:
                self.edges.add(
                    _DependencyEdge(
                        target,
                        "subprocess",
                        f"Python script {value!r} near line {node.lineno}",
                    )
                )
        for child in ast.walk(self._scope):
            if not isinstance(child, (ast.List, ast.Tuple)):
                continue
            values = child.elts
            for index, item in enumerate(values[:-1]):
                if not (
                    isinstance(item, ast.Constant)
                    and item.value == "-m"
                    and isinstance(values[index + 1], ast.Constant)
                    and isinstance(values[index + 1].value, str)
                ):
                    continue
                module = values[index + 1].value
                target = _resolve_local_module(module)
                if target is not None:
                    self.edges.add(
                        _DependencyEdge(
                            target.resolve(),
                            "subprocess",
                            f"python -m {module} near line {node.lineno}",
                        )
                    )

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        """Record reflective, callback, and subprocess dependencies before visiting nested expressions.

        Args:
            node: Syntax node being inspected.
        """

        # Inspect reflective loads, callbacks, and subprocess operands before visiting nested calls.
        call_name = _call_name(node.func)
        if call_name in self._REFLECTIVE_CALLS | self._FILE_LOADER_CALLS:
            self._add_reflective_edge(node, call_name)
        self._add_callback_edges(node)
        if call_name in self._SUBPROCESS_CALLS:
            self._add_subprocess_edges(node)
        self.generic_visit(node)


def _find_function(tree: ast.AST, name: str) -> ast.AST:
    """Return the uniquely named function used as a route-sensitive root.

    Args:
        tree: Parsed syntax tree for the source file.
        name: Function name identifying the scoped graph root.

    Returns:
        Unique matching function node.
    """

    # Require exactly one matching function before narrowing the graph root.

    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
    ]
    if len(matches) != 1:
        raise AssertionError(f"expected one function {name!r}, found {len(matches)}")
    return matches[0]


def _dependency_edges(
    path: Path,
    *,
    function: str | None = None,
) -> tuple[set[_DependencyEdge], set[str]]:
    """Return resolved and fail-closed dynamic edges from one physical root.

    Args:
        path: Source file whose module or dependencies are inspected.
        function: Optional function name restricting the starting traversal scope.

    Returns:
        Resolved dependency edges and unresolved dynamic-load descriptions.
    """

    tree = ast.parse(path.read_text(encoding="utf-8"))
    visitor = _DependencyVisitor(path, tree)
    visitor.visit(_find_function(tree, function) if function else tree)

    # A scoped callback can call an imported function without passing it as an
    # argument. Retain that imported owner without broadening to module startup.
    if function:
        scope = _find_function(tree, function)
        for node in ast.walk(scope):
            if not isinstance(node, ast.Call):
                continue
            owner = node.func
            while isinstance(owner, ast.Attribute):
                owner = owner.value
            if isinstance(owner, ast.Name) and owner.id in visitor.bindings:
                visitor.edges.add(
                    _DependencyEdge(
                        visitor.bindings[owner.id].resolve(),
                        "callback",
                        f"callback call {owner.id} at line {node.lineno}",
                    )
                )
    return visitor.edges, visitor.unresolved


def _hsm_reachability_failures(
    roots: tuple[_WorkflowRoot, ...],
) -> tuple[list[str], list[str]]:
    """Trace physical local dependencies and report any HSM or dynamic path.

    Args:
        roots: Existing workflow module or function roots to audit.

    Returns:
        Forbidden HSM chains and unresolved dynamic chains, in traversal order.
    """

    # Traverse each file and function root once while retaining the complete dependency chain.

    failures: list[str] = []
    unresolved: list[str] = []
    queue: list[tuple[Path, str | None, tuple[str, ...]]] = [
        (root.path.resolve(), root.function, (str(root.path.relative_to(REPO_ROOT)),))
        for root in roots
    ]
    visited: set[tuple[Path, str | None]] = set()
    while queue:
        path, function, chain = queue.pop(0)
        key = (path, function)
        if key in visited:
            continue
        visited.add(key)
        edges, dynamic = _dependency_edges(path, function=function)
        unresolved.extend(f"{' -> '.join(chain)} -> {item}" for item in sorted(dynamic))
        for edge in sorted(edges, key=lambda item: (str(item.target), item.kind, item.detail)):
            next_step = (
                f"{edge.kind}:{edge.detail} => {edge.target.relative_to(REPO_ROOT)}"
            )
            next_chain = (*chain, next_step)
            if edge.target == HSM_SOURCE_ROOT or HSM_SOURCE_ROOT in edge.target.parents:
                failures.append(" -> ".join(next_chain))
                continue
            queue.append((edge.target, None, next_chain))
    return failures, unresolved


def _import_targets(path: Path, modules: set[str]) -> set[str]:
    """Return local static import targets, including relative imports.

    Args:
        path: Source file whose module or dependencies are inspected.
        modules: Known HSM module names eligible for graph edges.

    Returns:
        Known module names imported by the given source file.
    """

    # Resolve each import against the known module set to build the HSM dependency graph.

    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    targets: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        imported: Iterable[tuple[str, tuple[ast.alias, ...]]]
        if isinstance(node, ast.Import):
            imported = ((alias.name, (alias,)) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package_parts = package.split(".") if package else []
                keep = len(package_parts) - node.level + 1
                prefix = ".".join(package_parts[:keep])
                base = ".".join(part for part in (prefix, node.module or "") if part)
            else:
                base = node.module or ""
            imported = ((base, tuple(node.names)),)
        else:
            continue

        for base, aliases in imported:
            for alias in aliases:
                candidate = ".".join(part for part in (base, alias.name) if part)
                if candidate in modules:
                    # A named sibling supplies its own contract. Adding the facade
                    # too would make every package re-export an artificial cycle.
                    targets.add(candidate)
                elif base in modules:
                    # Ordinary symbols and direct imports still depend on their
                    # actual defining module, including a genuine public facade.
                    targets.add(base)
    return targets


def _find_cycle(graph: dict[str, set[str]]) -> tuple[str, ...]:
    """Return one directed cycle, or an empty tuple for an acyclic graph.

    Args:
        graph: Directed import adjacency map.

    Returns:
        One directed cycle, including its repeated start, or an empty tuple.
    """

    # Track the current traversal path separately from previously visited modules.

    visited: set[str] = set()
    active: list[str] = []
    active_set: set[str] = set()

    def visit(module: str) -> tuple[str, ...]:
        """Report the active suffix when traversal reaches a module already on the current path.

        Args:
            module: Package-qualified module name to resolve or visit.

        Returns:
            Cycle reached from this module, or an empty tuple if none is found.
        """

        # Report the active suffix when traversal reaches a module already on the current path.
        if module in active_set:
            start = active.index(module)
            return (*active[start:], module)
        if module in visited:
            return ()
        visited.add(module)
        active.append(module)
        active_set.add(module)
        for dependency in sorted(graph[module]):
            cycle = visit(dependency)
            if cycle:
                return cycle
        active.pop()
        active_set.remove(module)
        return ()

    for module in sorted(graph):
        cycle = visit(module)
        if cycle:
            return cycle
    return ()




def _unrelated_workflow_roots(train_root):
    """List the existing evaluation and consumer entry points for graph traversal.

    Args:
        train_root: Actual installed RL source directory.

    Returns:
        Existing workflow names mapped to their source and function roots.
    """

    # Retain each workflow and its existing module or function boundary in the graph audit.
    workflows = {
        "folder": (_WorkflowRoot(train_root / "evaluation" / "eval_folder.py"),),
        "rendering": (
            _WorkflowRoot(train_root / "evaluation" / "eval_folder.py", "run_folder_eval"),
            _WorkflowRoot(train_root / "evaluation" / "game_render.py", "render_self_play_game"),
            _WorkflowRoot(train_root / "evaluation" / "hanabi_render.py"),
        ),
        "replay": (
            _WorkflowRoot(train_root / "evaluation" / "manual_game.py", "play_game"),
            _WorkflowRoot(REPO_ROOT / "src" / "hanabi_live" / "replay.py"),
        ),
        "self-play": (
            _WorkflowRoot(train_root / "evaluation" / "eval.py", "evaluate"),
            _WorkflowRoot(train_root / "evaluation" / "cross_play.py", "get_cross_play_scores"),
        ),
        "cross-play": (
            _WorkflowRoot(train_root / "evaluation" / "eval.py", "evaluate"),
            _WorkflowRoot(train_root / "evaluation" / "cross_play.py", "get_cross_play_scores"),
        ),
        "proxy": (
            _WorkflowRoot(train_root / "proxy_eval" / "sample_crossplay.py"),
            _WorkflowRoot(train_root / "proxy_eval" / "run_pipeline_eval.py"),
        ),
        "belief": (
            _WorkflowRoot(train_root / "evaluation" / "eval.py", "evaluate"),
            _WorkflowRoot(train_root / "evaluation" / "belief_evaluation.py", "evaluate_belief_models"),
        ),
        "training-triggered": (
            _WorkflowRoot(train_root / "pipelines" / "pipeline_train.py", "run_proxy_eval"),
            _WorkflowRoot(train_root / "training" / "training_evaluation.py", "log_eval_policy_metrics"),
            _WorkflowRoot(train_root / "training" / "training_evaluation.py", "log_eval_bm_metrics"),
        ),
        "normal-live": (
            _WorkflowRoot(REPO_ROOT / "src" / "hanabi_live" / "cli.py"),
        ),
        "external-willflame": (
            _WorkflowRoot(REPO_ROOT / "src" / "willflame_interface" / "eval_driver.py"),
            _WorkflowRoot(REPO_ROOT / "src" / "willflame_interface" / "bridge.py"),
        ),
    }
    return workflows
