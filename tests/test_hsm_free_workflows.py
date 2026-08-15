"""Prove unrelated workflows remain usable without canonical HSM code."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
HSM_MODULE_PREFIX = "obl.obl_train.conventions.h_group"
HSM_SOURCE_ROOT = REPO_ROOT / "src" / "obl" / "obl_train" / "conventions" / "h_group"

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


def _run_without_hsm(source: str) -> subprocess.CompletedProcess[str]:
    """Run one production workflow with canonical HSM imports rejected."""

    python_path = os.pathsep.join(
        (
            str(REPO_ROOT / "src"),
            str(REPO_ROOT / "src" / "obl" / "obl_train"),
            str(REPO_ROOT / "src" / "obl" / "obl_train" / "proxy_eval"),
        )
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = python_path
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        cwd=REPO_ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _module_name(path: Path) -> str:
    """Return one production Python module name relative to ``src``."""

    relative = path.relative_to(REPO_ROOT / "src").with_suffix("")
    parts = relative.parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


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


def test_evaluation_workflows_import_with_canonical_hsm_unavailable() -> None:
    """Every supported evaluation entry point stays outside canonical HSM."""

    completed = _run_without_hsm(
        f"""
        import importlib
        import importlib.abc
        import sys

        class MissingCanonicalHSM(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == {HSM_MODULE_PREFIX!r} or fullname.startswith(
                    {HSM_MODULE_PREFIX!r} + "."
                ):
                    raise ModuleNotFoundError(fullname)
                return None

        sys.meta_path.insert(0, MissingCanonicalHSM())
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
        import importlib.abc
        import json
        from pathlib import Path
        import sys
        import tempfile

        class MissingCanonicalHSM(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == {HSM_MODULE_PREFIX!r} or fullname.startswith(
                    {HSM_MODULE_PREFIX!r} + "."
                ):
                    raise ModuleNotFoundError(fullname)
                return None

        sys.meta_path.insert(0, MissingCanonicalHSM())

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


def test_only_selected_training_imports_canonical_hsm_outside_its_package() -> None:
    """No unrelated production module has a static or reflective HSM edge."""

    importers: list[str] = []
    reflective_importers: list[str] = []
    for path in sorted((REPO_ROOT / "src").rglob("*.py")):
        if path.is_relative_to(HSM_SOURCE_ROOT):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported = [node.module or ""]
                if node.module == "obl.obl_train.conventions":
                    imported.extend(
                        f"{node.module}.{alias.name}" for alias in node.names
                    )
            else:
                imported = []
            if any(
                name == HSM_MODULE_PREFIX or name.startswith(HSM_MODULE_PREFIX + ".")
                for name in imported
            ):
                importers.append(str(path.relative_to(REPO_ROOT)))

            if not isinstance(node, ast.Call) or not node.args:
                continue
            if isinstance(node.args[0], ast.Constant) and isinstance(
                node.args[0].value, str
            ):
                requested = node.args[0].value
                if requested == HSM_MODULE_PREFIX or requested.startswith(
                    HSM_MODULE_PREFIX + "."
                ):
                    reflective_importers.append(str(path.relative_to(REPO_ROOT)))

    assert sorted(set(importers)) == ["src/obl/obl_train/train.py"]
    assert reflective_importers == []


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
