"""Executable final-acceptance evidence for issue #239 and PRD #227."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import subprocess
import tomllib

from scripts import generate_h_group_issue_239_architecture_record as architecture
from scripts import generate_h_group_issue_237_architecture_report as profiler_evidence

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/obl/obl_train/conventions/h_group"
HISTORY_BASE = "e0e6613f7f9d752cf97c9e19e586569dd7f1dbba"
ISSUE_START = "7281f3af34432c06a10687bf721e6f4d64d25902"

EXPLICIT_ADJACENT_PATHS = {
    ".gitmodules",
    "CONTEXT.md",
    "pyproject.toml",
    "uv.lock",
    "configs/hanabi_live/docker_willflame_debug.yaml",
    "src/obl/obl_train/conventions/utils.py",
    "src/obl/obl_train/eval.py",
    "src/obl/obl_train/eval_folder.py",
    "src/obl/obl_train/pipeline_train.py",
    "src/obl/obl_train/proxy_eval/sample_crossplay.py",
    "src/obl/obl_train/train.py",
    "src/hanabi_live/adapters/__init__.py",
    "src/hanabi_live/adapters/jaxmarl_layout.py",
    "src/hanabi_live/adapters/obl_model.py",
    "src/hanabi_live/willflame.py",
    "src/willflame_interface/__init__.py",
    "src/willflame_interface/bridge.py",
    "src/willflame_interface/client.py",
    "src/willflame_interface/eval_driver.py",
    "src/willflame_interface/package.json",
    "src/willflame_interface/server.js",
    "tests/obl/obl_train/conventions/test_configuration_routes.py",
    "third_party/hanabi-live",
    "third_party/willflame-bot",
}

SLICE_SUBJECTS = {
    228: "Canonical replay and observer-relative Replay Boundary preparation",
    229: "One current Play and Discard classification",
    230: "One direct and focused-clue interpretation",
    231: "One Good Touch, Save Principle, Tempo, and MCVP decision",
    232: "One Play Connection, Prompt, Finesse, and Connection Obligation lifecycle",
    233: "One accepted historical-action interpretation and chronological Source graph",
    234: "One Mistaken Action fixed point",
    235: "One exact physical solve, semantic fold, and hierarchy",
    236: "Exactly two compile-time projections",
    237: "One profiler command, report model, and process boundary",
    238: "Preserve HSM-free evaluation, normal live play, and real Willflame behavior",
}


def _table_rows(document: str, heading: str) -> list[list[str]]:
    """Return normalized cells from one generated Markdown table."""

    section = document.split(heading, 1)[1].split("\n## ", 1)[0]
    rows: list[list[str]] = []
    for line in section.splitlines():
        if not line.startswith("|") or "---" in line:
            continue
        cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        if cells[0] not in {
            "File",
            "Module",
            "Owner",
            "Historical owner",
            "Path",
        }:
            rows.append(cells)
    return rows


def _qualified_functions(path: Path) -> set[str]:
    """Discover every function and method through the Python syntax tree."""

    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()

    def walk(body: list[ast.stmt], prefix: str = "") -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}.{node.name}" if prefix else node.name
                names.add(name)
                walk(node.body, name)
            elif isinstance(node, ast.ClassDef):
                name = f"{prefix}.{node.name}" if prefix else node.name
                walk(node.body, name)

    walk(tree.body)
    return names


def _git(*args: str) -> str:
    """Return checked Git text for independent acceptance discovery."""

    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _is_in_scope_path(path: str) -> bool:
    """Classify the PRD-owned code, evidence, workflow, and dependency paths."""

    lowered = path.lower()
    return (
        path in EXPLICIT_ADJACENT_PATHS
        or path.startswith("src/obl/obl_train/conventions/h_group/")
        or path.startswith("tests/obl/obl_train/conventions/h_group/")
        or path.startswith("docs/h-group/")
        or (path.startswith("docs/adr/") and ("hsm" in lowered or "h-group" in lowered))
        or (
            path.startswith("docs/reference/")
            and ("h-group" in lowered or "hsm" in lowered)
        )
        or (path.startswith("scripts/") and ("h_group" in lowered or "hsm" in lowered))
        or (
            path.startswith("tests/")
            and ("h_group" in lowered or "hsm" in lowered or "willflame" in lowered)
        )
        or (path.startswith("src/") and ("/hsm_" in lowered or "willflame" in lowered))
        or (
            path.startswith("configs/") and ("hsm" in lowered or "willflame" in lowered)
        )
    )


def _scope_paths() -> set[str]:
    """Return every historical or current path owned by #185/#227 evidence."""

    base = set(_git("ls-tree", "-r", "--name-only", HISTORY_BASE).splitlines())
    changed = set(
        _git(
            "log",
            "--format=",
            "--name-only",
            f"{HISTORY_BASE}..{ISSUE_START}",
        ).splitlines()
    )
    current = {path for path in _git("ls-files").splitlines() if (ROOT / path).exists()}
    return {path for path in base | changed | current if _is_in_scope_path(path)}


def _historical_dependencies() -> set[str]:
    """Return every declared project dependency across the audited history."""

    commits = {
        HISTORY_BASE,
        ISSUE_START,
        *_git(
            "log",
            "--format=%H",
            f"{HISTORY_BASE}..{ISSUE_START}",
            "--",
            "pyproject.toml",
        ).splitlines(),
    }
    requirements: set[str] = set()
    for commit in commits:
        project = tomllib.loads(_git("show", f"{commit}:pyproject.toml"))
        requirements.update(project["project"]["dependencies"])
    current = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements.update(current["project"]["dependencies"])
    return requirements


def test_final_architecture_record_is_complete_and_current() -> None:
    """The committed record is a deterministic projection of every hard gate."""

    generated = architecture.render()
    committed = architecture.REPORT.read_text(encoding="utf-8")

    assert (
        hashlib.sha256(committed.encode()).digest()
        == hashlib.sha256(generated.encode()).digest()
    ), "regenerate the issue #239 final architecture record"
    for heading in (
        "## Final folder tree",
        "## Module responsibility and interface map",
        "## Complete import dependency graph",
        "## Complete physical line-count report",
        "## Public-export inventory",
        "## Former giant-owner disposition",
        "## Complete zero-residue inventory",
        "## No-catch-all, no-forwarder, and no-distributed-monolith confirmation",
        "## Independent evidence and retained authority adapters",
        "## Integrated two-path trace",
        "## Eleven-slice validation matrix",
        "## Final acceptance",
    ):
        assert heading in generated
    assert "Zero unresolved dispositions." in generated
    assert "No known in-scope cleanup remains." in generated


def test_final_record_replaces_stale_slice_snapshots_with_exact_integrated_evidence() -> (
    None
):
    """The retained evidence names every actual slice and renders against HEAD."""

    retained_generators = {
        path.name
        for path in (ROOT / "scripts").glob(
            "generate_h_group_issue_*_architecture_report.py"
        )
    }
    assert retained_generators == {"generate_h_group_issue_237_architecture_report.py"}
    assert profiler_evidence.render() == profiler_evidence.REPORT.read_text(
        encoding="utf-8"
    )

    generated = architecture.render()
    for issue, subject in SLICE_SUBJECTS.items():
        assert f"| #{issue} | {subject} |" in generated


def test_final_record_makes_every_required_unqualified_declaration() -> None:
    """The implementation handoff states all three issue #239 conclusions."""

    generated = architecture.render()

    assert "#227's implementation is complete." in generated
    assert "No known in-scope cleanup remains." in generated
    assert "The tree is ready for #226 to audit independently." in generated


def test_size_report_covers_every_production_file_and_callable_exactly() -> None:
    """Functionless files and nested callables are part of the hard size gate."""

    generated = architecture.render()
    rows = _table_rows(generated, "## Complete physical line-count report")
    production_paths = {
        path.relative_to(ROOT).as_posix() for path in PACKAGE.rglob("*.py")
    }
    reported_paths = {row[0] for row in rows}
    assert reported_paths == production_paths

    expected_functions = {
        (path.relative_to(ROOT).as_posix(), name)
        for path in PACKAGE.rglob("*.py")
        for name in _qualified_functions(path)
    }
    reported_functions = {
        (row[0], row[2]) for row in rows if row[2] != "(file ownership)"
    }
    assert reported_functions == expected_functions


def test_public_export_inventory_exactly_matches_packages_and_entry_points() -> None:
    """Every literal ``__all__`` name and installed script is enumerated."""

    expected: set[tuple[str, str, str]] = set()
    for path in PACKAGE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in node.targets
            ):
                continue
            assert isinstance(node.value, (ast.List, ast.Tuple))
            expected.update(
                (
                    path.relative_to(ROOT).as_posix(),
                    element.value,
                    "package __all__",
                )
                for element in node.value.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            )

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    expected.update(
        ("pyproject.toml", f"{name} = {target}", "installed entry point")
        for name, target in project["project"]["scripts"].items()
    )

    rows = _table_rows(architecture.render(), "## Public-export inventory")
    reported = {(row[0], row[1], row[2]) for row in rows}
    assert reported == expected


def test_zero_residue_inventory_has_exact_prd_scope_and_resolved_dispositions() -> None:
    """Production, adjacent workflows, evidence, docs, and dependencies are covered."""

    rows = _table_rows(architecture.render(), "## Complete zero-residue inventory")
    expected_paths = _scope_paths()
    reported_paths = {row[0] for row in rows}

    assert reported_paths == expected_paths
    assert {
        "tests/test_h_group_issue_228_evidence.py",
        "tests/test_h_group_issue_239_acceptance.py",
        "tests/test_hsm_free_workflows.py",
    } <= reported_paths
    assert all(row[-1].startswith(("canonical —", "deleted —")) for row in rows)
    assert {
        "adapter",
        "capacity/constant",
        "class",
        "configuration",
        "dependency",
        "documentation",
        "entry-point",
        "function",
        "import",
        "method",
        "module",
        "schema-field",
        "test",
    } <= {row[1] for row in rows}

    expected_current_callables = {
        (path.relative_to(ROOT).as_posix(), name)
        for path in PACKAGE.rglob("*.py")
        for name in _qualified_functions(path)
    }
    reported_current_callables = {
        (row[0], row[2])
        for row in rows
        if row[0].startswith("src/obl/obl_train/conventions/h_group/")
        and row[1] in {"function", "method"}
        and row[-1].startswith("canonical —")
    }
    assert reported_current_callables == expected_current_callables


def test_former_owner_inventory_exactly_matches_history_packages_and_dependencies() -> (
    None
):
    """Every historical owner has cohesive current ownership or deletion."""

    scope_paths = _scope_paths()
    production_paths = {
        path
        for path in scope_paths
        if path.startswith("src/obl/obl_train/conventions/h_group/")
        and path.endswith(".py")
    }
    packages = {
        parent.as_posix()
        for path in production_paths
        for parent in Path(path).parents
        if parent.as_posix().startswith("src/obl/obl_train/conventions/h_group")
    }
    expected = {
        *(f"file:{path}" for path in scope_paths),
        *(f"package:{path}" for path in packages),
        *(f"dependency:{requirement}" for requirement in _historical_dependencies()),
        "dependency:third_party/hanabi-live",
        "dependency:third_party/willflame-bot",
    }

    rows = _table_rows(architecture.render(), "## Former giant-owner disposition")
    assert {row[0] for row in rows} == expected
    assert all(row[-1].startswith(("canonical —", "deleted —")) for row in rows)
