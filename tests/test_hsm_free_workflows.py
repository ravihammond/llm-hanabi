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


REPO_ROOT = Path(__file__).resolve().parents[1]
HSM_MODULE_PREFIX = "obl.obl_train.conventions.h_group"
HSM_SOURCE_ROOT = REPO_ROOT / "src" / "obl" / "obl_train" / "conventions" / "h_group"
SOURCE_SEARCH_ROOTS = (
    REPO_ROOT / "src",
    REPO_ROOT / "src" / "obl" / "obl_train",
    REPO_ROOT / "src" / "obl" / "obl_train" / "proxy_eval",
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
    "obl.obl_train.conventions.h_group",
)
_AUDIT_PATH = Path(os.environ["HSM_IMPORT_AUDIT_PATH"])
_SOURCE_ROOT = Path(os.environ["HSM_SOURCE_ROOT"]).resolve()


def _record(kind, target, origin=""):
    with _AUDIT_PATH.open("a", encoding="utf-8") as stream:
        stream.write(f"{os.getpid()}\\t{kind}\\t{target}\\t{origin}\\n")


class _MissingCanonicalHSM(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == alias or fullname.startswith(alias + ".") for alias in _ALIASES):
            _record("module", fullname)
            raise ModuleNotFoundError(f"canonical HSM is unavailable: {fullname}")
        return None


_original_exec_module = SourceFileLoader.exec_module


def _exec_module_without_hsm(loader, module):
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
    """Run one workflow while auditing HSM access in it and Python children."""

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
    """Return one production Python module name relative to ``src``."""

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
    """Return the import alias for a path under one runtime search root."""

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
    """Index every supported package and script-style alias by physical file."""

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
    """Resolve a local module or its longest importable package prefix."""

    index = _local_module_index()
    candidate = module
    while candidate:
        if candidate in index:
            return index[candidate]
        candidate = candidate.rpartition(".")[0]
    return None


def _relative_import_base(path: Path, node: ast.ImportFrom) -> str:
    """Resolve an ImportFrom base against the canonical ``src`` package."""

    if not node.level:
        return node.module or ""
    module = _module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    package_parts = package.split(".") if package else []
    keep = len(package_parts) - node.level + 1
    prefix = ".".join(package_parts[:keep])
    return ".".join(part for part in (prefix, node.module or "") if part)


def _import_bindings(path: Path, tree: ast.AST) -> dict[str, Path]:
    """Map imported names to their physical local module owners."""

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
    """Return a dotted static call name when one is available."""

    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        owner = _call_name(node.value)
        return f"{owner}.{node.attr}" if owner else node.attr
    return ""


def _script_target(value: str) -> Path | None:
    """Resolve a static Python script operand to a production file."""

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
        self.path = path
        self.bindings = _import_bindings(path, tree)
        self.edges: set[_DependencyEdge] = set()
        self.unresolved: set[str] = set()
        self._function_depth = 0
        self._branch: str | None = None
        self._scope: ast.AST = tree

    def _import_kind(self) -> str:
        return self._branch or ("lazy" if self._function_depth else "direct")

    def _add_module(self, module: str, kind: str, detail: str) -> None:
        target = _resolve_local_module(module)
        if target is not None:
            self.edges.add(_DependencyEdge(target.resolve(), kind, detail))

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        for alias in node.names:
            self._add_module(alias.name, self._import_kind(), alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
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
        previous_scope = self._scope
        self._scope = node
        self._function_depth += 1
        self.generic_visit(node)
        self._function_depth -= 1
        self._scope = previous_scope

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        self._visit_function(node)

    def visit_Try(self, node: ast.Try) -> None:  # noqa: N802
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
        previous = self._branch
        for statement in node.body:
            self.visit(statement)
        if node.orelse:
            self._branch = "fallback"
            for statement in node.orelse:
                self.visit(statement)
        self._branch = previous

    def _add_reflective_edge(self, node: ast.Call, call_name: str) -> None:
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
        call_name = _call_name(node.func)
        if call_name in self._REFLECTIVE_CALLS | self._FILE_LOADER_CALLS:
            self._add_reflective_edge(node, call_name)
        self._add_callback_edges(node)
        if call_name in self._SUBPROCESS_CALLS:
            self._add_subprocess_edges(node)
        self.generic_visit(node)


def _find_function(tree: ast.AST, name: str) -> ast.AST:
    """Return the uniquely named function used as a route-sensitive root."""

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
    """Return resolved and fail-closed dynamic edges from one physical root."""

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
    """Trace physical local dependencies and report any HSM or dynamic path."""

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
    """Return local static import targets, including relative imports."""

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
            if base in modules:
                targets.add(base)
            for alias in aliases:
                candidate = ".".join(part for part in (base, alias.name) if part)
                if candidate in modules:
                    targets.add(candidate)
    return targets


def _find_cycle(graph: dict[str, set[str]]) -> tuple[str, ...]:
    """Return one directed cycle, or an empty tuple for an acyclic graph."""

    visited: set[str] = set()
    active: list[str] = []
    active_set: set[str] = set()

    def visit(module: str) -> tuple[str, ...]:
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


@pytest.mark.parametrize(
    ("edge_class", "source"),
    (
        ("direct", "import obl.obl_train.conventions.h_group"),
        ("direct-alias", "import conventions.h_group"),
        (
            "lazy",
            """
            def load_hsm():
                import obl.obl_train.conventions.h_group

            load_hsm()
            """,
        ),
        (
            "optional",
            """
            try:
                import obl.obl_train.conventions.h_group
            except ModuleNotFoundError:
                pass
            """,
        ),
        (
            "reflective",
            """
            import importlib

            importlib.import_module("obl.obl_train.conventions.h_group")
            """,
        ),
        (
            "reflective-source",
            f"""
            import importlib.util

            spec = importlib.util.spec_from_file_location(
                "renamed_semantics",
                {str(HSM_SOURCE_ROOT / 'config.py')!r},
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            """,
        ),
        (
            "callback",
            """
            def callback():
                import obl.obl_train.conventions.h_group

            callback()
            """,
        ),
        (
            "subprocess",
            """
            import subprocess
            import sys

            subprocess.run(
                [sys.executable, "-c", "import obl.obl_train.conventions.h_group"],
                check=False,
            )
            """,
        ),
        (
            "fallback",
            """
            try:
                import unavailable_primary
            except ModuleNotFoundError:
                try:
                    import obl.obl_train.conventions.h_group
                except ModuleNotFoundError:
                    pass
            """,
        ),
    ),
    ids=(
        "direct",
        "direct-alias",
        "lazy",
        "optional",
        "reflective",
        "reflective-source",
        "callback",
        "subprocess",
        "fallback",
    ),
)
def test_hsm_blocker_rejects_every_runtime_edge_class(
    edge_class: str,
    source: str,
) -> None:
    """The runtime blocker fails on every direct or indirect HSM load form."""

    del edge_class
    completed = _run_without_hsm(source)

    assert completed.returncode != 0, completed.stderr


def test_training_triggered_proxy_evaluation_runs_without_hsm() -> None:
    """The training host and its evaluation children need no eager HSM import."""

    completed = _run_without_hsm(
        """
        import importlib
        from pathlib import Path
        import subprocess
        import sys
        import tempfile
        from unittest.mock import patch

        sys.path.insert(0, str(Path.cwd() / "src" / "obl" / "obl_train"))
        from obl.obl_train import pipeline_train

        train = importlib.import_module("obl.obl_train.train")
        real_run = subprocess.run


        def import_training_entry(command, *, env):
            assert command[1] == "train.py"
            return real_run(
                [
                    sys.executable,
                    "-c",
                    (
                        "from pathlib import Path; import sys; "
                        "sys.path.insert(0, str(Path.cwd() / 'src' / 'obl' / "
                        "'obl_train')); import train"
                    ),
                ],
                env=env,
                check=False,
            )

        with tempfile.TemporaryDirectory() as directory:
            training_dir = Path(directory) / "training"
            with patch.object(pipeline_train.subprocess, "run", import_training_entry):
                pipeline_train.run_step(
                    {
                        "name": "IPPO",
                        "config_file": "legacy.yaml",
                        "save_path": str(training_dir),
                    },
                    gpu=None,
                    dry_run=False,
                )
            assert training_dir.is_dir()

            checkpoint_dir = Path(directory) / "policy"
            checkpoint_dir.mkdir()
            pipeline_train.run_proxy_eval(
                {"name": "OBL_L1", "save_path": str(checkpoint_dir)},
                gpu=None,
                dry_run=False,
                num_rollouts=1,
            )
            assert (checkpoint_dir / "proxy_eval").is_dir()

        assert train.make_train.__name__ == "make_train"
        """,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize(
    ("workflow", "nodes"),
    (
        (
            "folder",
            (
                "tests/obl/obl_train/test_eval_folder.py::"
                "test_run_folder_eval_calls_cross_play_once_for_folder",
            ),
        ),
        (
            "self-play-and-cross-play",
            (
                "tests/obl/obl_train/test_eval_folder.py::"
                "test_run_folder_eval_all_models_runs_sp_and_xp",
                "tests/obl/obl_train/test_eval_folder.py::"
                "test_get_cross_play_scores_uses_num_games_with_explicit_game_seed",
            ),
        ),
        (
            "rendering",
            (
                "tests/obl/obl_train/test_eval_folder.py::"
                "test_run_folder_eval_render_uses_single_game_renderer",
                "tests/obl/obl_train/test_eval_folder.py::"
                "test_compact_game_state_renders_complete_authority_snapshot",
            ),
        ),
        (
            "replay",
            (
                "tests/hanabi_live/test_cli_replay.py::"
                "test_replay_open_imports_saved_replay_and_prints_local_url",
            ),
        ),
        (
            "proxy",
            (
                "tests/test_h_group_integration_boundaries.py::"
                "test_proxy_evaluation_uses_raw_authority_inside_log_wrapper",
            ),
        ),
        (
            "normal-live",
            (
                "tests/hanabi_live/test_cli_play.py::"
                "test_play_runs_random_bot_and_writes_replay_without_hsm_modules",
            ),
        ),
        (
            "external-willflame",
            (
                "tests/willflame_interface/test_eval_driver.py::"
                "test_run_eval_uses_external_bot_url_without_spawning_adapter",
            ),
        ),
    ),
    ids=(
        "folder",
        "self-play-and-cross-play",
        "rendering",
        "replay",
        "proxy",
        "normal-live",
        "external-willflame",
    ),
)
def test_named_workflow_behavior_runs_without_hsm(
    workflow: str,
    nodes: tuple[str, ...],
) -> None:
    """Execute each workflow's nearest supported behavior under the blocker."""

    del workflow
    arguments = ["-q", *nodes]
    completed = _run_without_hsm(
        f"""
        import pytest

        raise SystemExit(pytest.main({arguments!r}))
        """,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_belief_evaluation_schedule_runs_without_hsm() -> None:
    """Belief evaluation omits HSM and still dispatches its supported callback."""

    completed = _run_without_hsm(
        """
        from pathlib import Path
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        import jax.numpy as jnp

        sys.path.insert(0, str(Path.cwd() / "src" / "obl" / "obl_train"))
        import eval as evaluation


        class FakeEnvironment:
            agents = ("agent_0", "agent_1")
            num_agents = 2
            num_colors = 5
            num_ranks = 5
            hand_size = 5

            def observation_space(self, _agent):
                return SimpleNamespace(shape=(8,))

            def action_space(self, _agent):
                return SimpleNamespace(n=21)


        class FakeAgent:
            def __init__(self, _config, _environment):
                pass

            def initialize_params(self, *_args):
                return {"weights": jnp.zeros((1,))}


        base_config = {
            "ENV_NAME": "hanabi",
            "ENV_KWARGS": {"num_agents": 2},
            "OBL": False,
            "ACTING_PLAYER_ONLY": False,
            "PUBLIC_RNN": False,
            "NUM_ENVS": 1,
            "SEED": 0,
            "LAYER_WIDTH": 8,
            "NUM_RNN_LAYERS": 1,
            "NUM_FF_LAYERS_ENCODER": 1,
            "NUM_FF_LAYERS_DECODER": 0,
            "BELIEF_MODEL_FOLDER": False,
            "BM_LR": 0.001,
            "ACTOR_CRITIC_FOLDER": False,
            "RNN": False,
            "EVAL_POLICY": False,
            "EVAL_BELIEF_MODEL": True,
        }
        belief_calls = []


        def evaluate_beliefs(_state, _params, conv_idx, config):
            belief_calls.append((conv_idx, config["VERIFIER_TYPE"]))
            return jnp.asarray([0.75]), jnp.asarray([0.5])


        with (
            patch.object(evaluation.jaxmarl, "make", return_value=FakeEnvironment()),
            patch.object(
                evaluation,
                "BeliefModel",
                return_value=SimpleNamespace(apply=lambda *_args, **_kwargs: None),
            ),
            patch.object(
                evaluation.TrainState,
                "create",
                side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
            ),
            patch.object(evaluation, "Agent", FakeAgent),
            patch.object(
                evaluation.ActorCritic,
                "initialize_hidden_state",
                return_value=jnp.zeros((1, 1, 8)),
            ),
            patch.object(
                evaluation,
                "get_verifier",
                return_value=(object(), ["Legacy"]),
            ),
            patch.object(evaluation, "evaluate_belief_models", evaluate_beliefs),
        ):
            hsm_config = dict(
                base_config,
                VERIFIER_TYPE="h-group",
                HSM_ENABLE_MCVP=False,
            )
            evaluation.evaluate(hsm_config)
            assert belief_calls == []

            legacy_config = dict(
                base_config,
                VERIFIER_TYPE="unit",
                CONVENTIONS=[["C", 0, "R", 1]],
            )
            evaluation.evaluate(legacy_config)

        assert belief_calls == [(0, "unit")]
        """,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_evaluation_subprocess_and_fallback_boundaries_run_without_hsm() -> None:
    """Folder streaming and proxy fallback execute inherited Python children."""

    completed = _run_without_hsm(
        """
        from pathlib import Path
        import subprocess
        import sys
        import tempfile
        from unittest.mock import patch

        train_root = Path.cwd() / "src" / "obl" / "obl_train"
        sys.path.insert(0, str(train_root))
        sys.path.insert(0, str(train_root / "proxy_eval"))

        from obl.obl_train import eval_folder
        import run_pipeline_eval

        assert eval_folder._run_streaming(
            [sys.executable, "-c", "print('folder-child-ok')"],
            repo_root=Path.cwd(),
        ) == 0

        with tempfile.TemporaryDirectory() as directory:
            pipeline_root = Path(directory) / "pipeline"
            checkpoint_dir = pipeline_root / "OBL_L1"
            checkpoint_dir.mkdir(parents=True)
            (checkpoint_dir / "seed_0.safetensors").write_bytes(b"")
            (checkpoint_dir / "pipeline_config.yaml").write_text(
                "{}\\n",
                encoding="utf-8",
            )
            results_root = Path(directory) / "results"
            run_pipeline_eval._eval_pipeline_run(
                pipeline_root,
                results_root,
                num_rollouts=1,
                gpu=None,
                dry_run=True,
                resume=False,
                use_vmap=False,
            )
            assert (results_root / "OBL_L1" / "summary.json").is_file()

        real_run = subprocess.run


        def run_proxy_child(_command, **_kwargs):
            return real_run(
                [sys.executable, "-c", "print('Cross-play result: 17.0')"],
                check=False,
                capture_output=True,
                text=True,
            )


        with patch.object(run_pipeline_eval.subprocess, "run", run_proxy_child):
            output = run_pipeline_eval._run_crossplay(
                "policy-one.yaml",
                "policy-two.yaml",
                num_rollouts=1,
                gpu=None,
                dry_run=False,
            )

        assert run_pipeline_eval.parse_score(output) == 17.0
        """,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_evaluation_workflows_import_with_canonical_hsm_unavailable() -> None:
    """Every supported evaluation entry point stays outside canonical HSM."""

    completed = _run_without_hsm(
        f"""
        import importlib
        from pathlib import Path
        import sys

        train_root = Path.cwd() / "src" / "obl" / "obl_train"
        sys.path.insert(0, str(train_root))
        sys.path.insert(0, str(train_root / "proxy_eval"))
        for module_name in (
            "eval",
            "eval_folder",
            "utils",
            "obl.obl_train.hanabi_render",
            "obl.obl_train.manual_game",
            "obl.obl_train.proxy_eval.sample_crossplay",
            "obl.obl_train.pipeline_train",
        ):
            importlib.import_module(module_name)

        imported_hsm = sorted(
            name
            for name in sys.modules
            if name == {HSM_MODULE_PREFIX!r}
            or name.startswith({HSM_MODULE_PREFIX!r} + ".")
        )
        assert imported_hsm == [], imported_hsm
        """
    )

    assert completed.returncode == 0, completed.stderr


def test_normal_live_and_external_willflame_stay_hsm_free() -> None:
    """Normal live setup and raw Willflame conversion need no canonical HSM."""

    completed = _run_without_hsm(
        f"""
        import json
        from pathlib import Path
        import sys
        import tempfile

        from hanabi_live import cli
        from willflame_interface import bridge, eval_driver

        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / "single-game.json"
            exit_code = cli.main(
                [
                    "--unified",
                    "--num-players",
                    "2",
                    "--write-artifact",
                    str(artifact),
                    "--no-start-stack",
                ]
            )
            payload = json.loads(artifact.read_text(encoding="utf-8"))

        assert exit_code == 0
        assert payload["mode"] == "single_game"
        assert bridge.bot_action_to_jax(
            {{"type": bridge.ACTION_COLOUR, "target": 1, "value": 2}},
            actor=0,
        ) == 12
        assert eval_driver.run_eval.__name__ == "run_eval"
        assert not hasattr(eval_driver, "run_willflame_comparison")
        assert not hasattr(bridge, "run_willflame_comparison")

        imported_hsm = sorted(
            name
            for name in sys.modules
            if name == {HSM_MODULE_PREFIX!r}
            or name.startswith({HSM_MODULE_PREFIX!r} + ".")
        )
        assert imported_hsm == [], imported_hsm
        """
    )

    assert completed.returncode == 0, completed.stderr


def test_each_unrelated_workflow_has_no_static_path_to_hsm() -> None:
    """Every approved workflow root has a closed local graph outside HSM."""

    train_root = REPO_ROOT / "src" / "obl" / "obl_train"
    workflows = {
        "folder": (_WorkflowRoot(train_root / "eval_folder.py"),),
        "rendering": (
            _WorkflowRoot(train_root / "eval_folder.py", "run_folder_eval"),
            _WorkflowRoot(train_root / "utils.py", "render_self_play_game"),
            _WorkflowRoot(train_root / "hanabi_render.py"),
        ),
        "replay": (
            _WorkflowRoot(train_root / "manual_game.py", "play_game"),
            _WorkflowRoot(REPO_ROOT / "src" / "hanabi_live" / "replay.py"),
        ),
        "self-play": (
            _WorkflowRoot(train_root / "eval.py", "evaluate"),
            _WorkflowRoot(train_root / "utils.py", "get_cross_play_scores"),
        ),
        "cross-play": (
            _WorkflowRoot(train_root / "eval.py", "evaluate"),
            _WorkflowRoot(train_root / "utils.py", "get_cross_play_scores"),
        ),
        "proxy": (
            _WorkflowRoot(train_root / "proxy_eval" / "sample_crossplay.py"),
            _WorkflowRoot(train_root / "proxy_eval" / "run_pipeline_eval.py"),
        ),
        "belief": (
            _WorkflowRoot(train_root / "eval.py", "evaluate"),
            _WorkflowRoot(train_root / "utils.py", "evaluate_belief_models"),
        ),
        "training-triggered": (
            _WorkflowRoot(train_root / "pipeline_train.py", "run_proxy_eval"),
            _WorkflowRoot(train_root / "train.py", "log_eval_policy_metrics"),
            _WorkflowRoot(train_root / "train.py", "log_eval_bm_metrics"),
        ),
        "normal-live": (
            _WorkflowRoot(REPO_ROOT / "src" / "hanabi_live" / "cli.py"),
        ),
        "external-willflame": (
            _WorkflowRoot(REPO_ROOT / "src" / "willflame_interface" / "eval_driver.py"),
            _WorkflowRoot(REPO_ROOT / "src" / "willflame_interface" / "bridge.py"),
        ),
    }

    failures: dict[str, list[str]] = {}
    unresolved: dict[str, list[str]] = {}
    for workflow, roots in workflows.items():
        workflow_failures, workflow_unresolved = _hsm_reachability_failures(roots)
        if workflow_failures:
            failures[workflow] = workflow_failures
        if workflow_unresolved:
            unresolved[workflow] = workflow_unresolved

    assert failures == {}
    assert unresolved == {}


@pytest.mark.parametrize(
    ("kind", "source"),
    (
        ("direct", "import obl.obl_train.conventions.h_group.training"),
        (
            "lazy",
            "def load():\n    import obl.obl_train.conventions.h_group.training\n",
        ),
        (
            "optional",
            "try:\n    import obl.obl_train.conventions.h_group.training\nexcept ImportError:\n    pass\n",
        ),
        (
            "fallback",
            "try:\n    import absent_dependency\nexcept ImportError:\n    import obl.obl_train.conventions.h_group.training\n",
        ),
        (
            "reflective",
            "import importlib\nimportlib.import_module('obl.obl_train.conventions.h_group.training')\n",
        ),
        (
            "callback",
            "from obl.obl_train.conventions.h_group import training\nregister(training)\n",
        ),
        (
            "subprocess",
            "import subprocess, sys\nsubprocess.run([sys.executable, '-m', 'obl.obl_train.conventions.h_group.training'])\n",
        ),
    ),
)
def test_static_graph_rejects_every_hsm_edge_class(
    tmp_path: Path,
    kind: str,
    source: str,
) -> None:
    """The static proof is mutation-sensitive to every prohibited edge class."""

    fixture = tmp_path / "workflow.py"
    fixture.write_text(source, encoding="utf-8")

    edges, unresolved = _dependency_edges(fixture)
    matching = [
        edge
        for edge in edges
        if edge.kind == kind
        and (edge.target == HSM_SOURCE_ROOT or HSM_SOURCE_ROOT in edge.target.parents)
    ]

    assert matching, sorted(edges, key=lambda edge: (edge.kind, str(edge.target)))
    assert unresolved == set()


def test_removed_evaluation_live_debug_and_comparison_routes_have_zero_residue() -> None:
    """Removed workflow symbols do not survive under another production owner."""

    residue: dict[str, list[str]] = {}
    production_files = sorted((REPO_ROOT / "src").rglob("*.py"))
    production_files.extend(sorted((REPO_ROOT / "configs").rglob("*.yaml")))
    production_files.append(REPO_ROOT / "pyproject.toml")
    for path in production_files:
        text = path.read_text(encoding="utf-8")
        found = [symbol for symbol in _REMOVED_ROUTE_SYMBOLS if symbol in text]
        if found:
            residue[str(path.relative_to(REPO_ROOT))] = found

    assert residue == {}


def test_hsm_production_graph_and_physical_sizes_conform() -> None:
    """The retained HSM graph is acyclic, domain-oriented, and within gates."""

    paths = sorted(HSM_SOURCE_ROOT.rglob("*.py"))
    modules = {_module_name(path) for path in paths}
    graph = {
        _module_name(path): _import_targets(path, modules)
        for path in paths
    }
    oversized_files: dict[str, int] = {}
    oversized_functions: dict[str, int] = {}
    for path in paths:
        source = path.read_text(encoding="utf-8")
        line_count = len(source.splitlines())
        if line_count > 1_000:
            oversized_files[str(path.relative_to(HSM_SOURCE_ROOT))] = line_count
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            function_lines = (node.end_lineno or node.lineno) - node.lineno + 1
            if function_lines > 300:
                coordinate = f"{path.relative_to(HSM_SOURCE_ROOT)}:{node.lineno}:{node.name}"
                oversized_functions[coordinate] = function_lines

    forbidden_folders = {
        "common",
        "contracts",
        "core",
        "engine",
        "helpers",
        "models",
        "utils",
    }
    actual_folders = {
        path.name for path in HSM_SOURCE_ROOT.rglob("*") if path.is_dir()
    }

    assert _find_cycle(graph) == ()
    assert oversized_files == {}
    assert oversized_functions == {}
    assert forbidden_folders.isdisjoint(actual_folders)
    assert not [
        path
        for path in HSM_SOURCE_ROOT.rglob("*")
        if path.is_dir() and not any(path.iterdir())
    ]
