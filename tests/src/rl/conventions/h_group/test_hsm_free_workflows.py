"""Prove unrelated workflows remain usable without canonical HSM code."""

import ast
from pathlib import Path

import pytest

from tests.src.rl.conventions.h_group.hsm_workflow_cases import (
    TRAINING_TRIGGERED_PROXY_EVALUATION_RUNS_WITHOUT_HSM_SOURCE,
    BELIEF_EVALUATION_SCHEDULE_RUNS_WITHOUT_HSM_SOURCE,
    EVALUATION_SUBPROCESS_AND_FALLBACK_BOUNDARIES_RUN_WITHOUT_HSM_SOURCE,
    RUNTIME_EDGE_CASES,
    WORKFLOW_CASES,
)

from tests.src.rl.conventions.h_group.hsm_workflow_test_support import (
    _unrelated_workflow_roots,
    REPO_ROOT,
    HSM_MODULE_PREFIX,
    HSM_SOURCE_ROOT,
    SOURCE_SEARCH_ROOTS,
    _REMOVED_ROUTE_SYMBOLS,
    _HSM_IMPORT_AUDIT_ENV,
    _HSM_SOURCE_ROOT_ENV,
    _HSM_BLOCKER,
    _run_without_hsm,
    _module_name,
    _DependencyEdge,
    _WorkflowRoot,
    _module_alias,
    _local_module_index,
    _resolve_local_module,
    _relative_import_base,
    _import_bindings,
    _call_name,
    _script_target,
    _DependencyVisitor,
    _find_function,
    _dependency_edges,
    _hsm_reachability_failures,
    _import_targets,
    _find_cycle,
)

@pytest.mark.parametrize(
    ("edge_class", "source"),
    RUNTIME_EDGE_CASES,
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
    """The runtime blocker fails on every direct or indirect HSM load form.

    Args:
        edge_class: Parametrized loading-edge label.
        source: Python program run under the HSM blocker.
    """

    # Exercise the supplied loading edge and require the blocker to reject it.

    del edge_class
    completed = _run_without_hsm(source)

    assert completed.returncode != 0, completed.stderr


def test_training_triggered_proxy_evaluation_runs_without_hsm() -> None:
    """The training host and its evaluation children need no eager HSM import."""

    # Run the existing host and child-process scenario with HSM access blocked.

    completed = _run_without_hsm(
        TRAINING_TRIGGERED_PROXY_EVALUATION_RUNS_WITHOUT_HSM_SOURCE,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize(
    ("workflow", "nodes"),
    WORKFLOW_CASES,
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
    """Execute each workflow's nearest supported behavior under the blocker.

    Args:
        workflow: Parametrized workflow label.
        nodes: Existing pytest node IDs for this workflow.
    """

    # Run the selected existing behavior cases under the same inherited import blocker.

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

    # Exercise the existing mocked callback schedule without starting a belief trainer.

    completed = _run_without_hsm(
        BELIEF_EVALUATION_SCHEDULE_RUNS_WITHOUT_HSM_SOURCE,
        timeout=60,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_evaluation_subprocess_and_fallback_boundaries_run_without_hsm() -> None:
    """Folder streaming and proxy fallback execute inherited Python children."""

    # Retain the folder and proxy subprocess behavior while auditing HSM access.

    completed = _run_without_hsm(
        EVALUATION_SUBPROCESS_AND_FALLBACK_BOUNDARIES_RUN_WITHOUT_HSM_SOURCE,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_evaluation_workflows_import_with_canonical_hsm_unavailable() -> None:
    """Every supported evaluation entry point stays outside canonical HSM."""

    # Import every evaluation entry point before checking that no canonical HSM module loaded.

    completed = _run_without_hsm(
        f"""
        import importlib
        from pathlib import Path
        import sys

        for module_name in (
            "rl.evaluation.eval",
            "rl.evaluation.eval_folder",
            "rl.models.checkpoint_storage",
            "rl.envs.rollout",
            "rl.evaluation.cross_play",
            "rl.evaluation.game_render",
            "rl.evaluation.evaluation_plots",
            "rl.evaluation.belief_evaluation",
            "rl.training.training_metrics",
            "rl.evaluation.hanabi_render",
            "rl.evaluation.manual_game",
            "rl.proxy_eval.sample_crossplay",
            "rl.pipelines.pipeline_train",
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

    # Exercise normal Live setup and raw action conversion under the inherited blocker.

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

    # Follow each workflow root and require both HSM paths and unresolved loads to remain absent.

    train_root = REPO_ROOT / "src" / "rl"
    workflows = _unrelated_workflow_roots(train_root)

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
        ("direct", "import rl.conventions.h_group.training"),
        (
            "lazy",
            "def load():\n    import rl.conventions.h_group.training\n",
        ),
        (
            "optional",
            "try:\n    import rl.conventions.h_group.training\nexcept ImportError:\n    pass\n",
        ),
        (
            "fallback",
            "try:\n    import absent_dependency\nexcept ImportError:\n    import rl.conventions.h_group.training\n",
        ),
        (
            "reflective",
            "import importlib\nimportlib.import_module('rl.conventions.h_group.training')\n",
        ),
        (
            "callback",
            "from rl.conventions.h_group import training\nregister(training)\n",
        ),
        (
            "subprocess",
            "import subprocess, sys\nsubprocess.run([sys.executable, '-m', 'rl.conventions.h_group.training'])\n",
        ),
    ),
)
def test_static_graph_rejects_every_hsm_edge_class(
    tmp_path: Path,
    kind: str,
    source: str,
) -> None:
    """The static proof is mutation-sensitive to every prohibited edge class.

    Args:
        tmp_path: Isolated directory for the source mutation fixture.
        kind: Execution class of the dependency edge.
        source: Python program run under the HSM blocker.
    """

    # Parse the supplied mutation and require its exact prohibited dependency class to be found.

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

    # Search the existing production inputs for every retired workflow symbol.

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

    # Build the HSM graph before checking its existing size and directory constraints.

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
