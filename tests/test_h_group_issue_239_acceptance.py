"""Verify executable final-acceptance evidence for issue #239 and PRD #227.

These tests treat every commit from ``HISTORY_BASE`` through ``HEAD`` as an
immutable audit input and require the complete Git object database locally.
They also inspect current tracked working-tree contents so the generated record
can be verified before its commit. The architecture module caches repository
discovery, so tests must not mutate ``HEAD`` or tracked files after rendering
begins in the pytest process.
"""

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
HISTORY_BASE = "e70e661147a348f8e3f167e5b0707e17a11ac71b"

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
        """Collect nested callable names with stable lexical qualification.

        Args:
            body: Statements in the current module, class, or callable body.
            prefix: Qualified lexical owner accumulated by the traversal.
        """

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
    """Classify paths inherently owned by H-Group across the audited trees."""

    lowered = path.lower()
    return (
        path.startswith("src/obl/obl_train/conventions/h_group/")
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
    """Discover PRD paths independently from complete history and fixed boundaries."""

    base = set(_git("ls-tree", "-r", "--name-only", HISTORY_BASE).splitlines())
    changed = set(
        _git(
            "log",
            "--format=",
            "--name-only",
            "--no-renames",
            f"{HISTORY_BASE}..HEAD",
        ).splitlines()
    )
    changed.discard("")
    current = {path for path in _git("ls-files").splitlines() if (ROOT / path).exists()}
    unrelated_history = {
        ".gitignore",
        "docs/reference/qbittorrent-proton-macos-binding.md",
        "package.json",
        "sandcastle_output.txt",
    }
    unrelated_history.update(
        path for path in changed if path.startswith(".sandcastle/")
    )
    retained_boundaries = {
        ".gitmodules",
        "CONTEXT.md",
        "src/hanabi_live/adapters/__init__.py",
        "src/hanabi_live/adapters/jaxmarl_layout.py",
        "src/hanabi_live/adapters/obl_model.py",
        "src/hanabi_live/willflame.py",
        "src/obl/obl_train/pipeline_train.py",
        "src/willflame_interface/__init__.py",
        "src/willflame_interface/bridge.py",
        "src/willflame_interface/client.py",
        "src/willflame_interface/eval_driver.py",
        "src/willflame_interface/package.json",
        "src/willflame_interface/server.js",
        "third_party/willflame-bot",
        "uv.lock",
    }
    intrinsic = {path for path in base | changed | current if _is_in_scope_path(path)}
    return intrinsic | (changed - unrelated_history) | retained_boundaries


def _historical_dependencies() -> set[str]:
    """Return every declared project dependency across the audited history."""

    commits = {
        HISTORY_BASE,
        *_git(
            "log",
            "--format=%H",
            f"{HISTORY_BASE}..HEAD",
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


class _IndependentSurfaceVisitor(ast.NodeVisitor):
    """Discover Python ownership surfaces independently from the generator."""

    def __init__(self, path: str) -> None:
        self._is_test = path.startswith("tests/")
        self._prefix = ""
        self._in_class = False
        self.surfaces: set[tuple[str, str]] = {("module", path)}

    def _qualified(self, name: str) -> str:
        """Qualify a name with its lexical class or callable owner."""

        return f"{self._prefix}.{name}" if self._prefix else name

    def _visit_lexical_body(
        self,
        body: list[ast.stmt],
        *,
        prefix: str,
        in_class: bool,
    ) -> None:
        """Visit a class or callable body with its lexical ownership context."""

        previous = self._prefix, self._in_class
        self._prefix, self._in_class = prefix, in_class
        for statement in body:
            self.visit(statement)
        self._prefix, self._in_class = previous

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Record one import-from statement in its lexical owner."""

        imported = "." * node.level + (node.module or "")
        prefix = f"{self._prefix}:" if self._prefix else ""
        self.surfaces.update(
            ("import", f"{prefix}{imported}:{alias.name}") for alias in node.names
        )

    def visit_Import(self, node: ast.Import) -> None:
        """Record one direct import statement in its lexical owner."""

        prefix = f"{self._prefix}:" if self._prefix else ""
        self.surfaces.update(
            ("import", f"{prefix}{alias.name}") for alias in node.names
        )

    def visit_Assign(self, node: ast.Assign) -> None:
        """Record module constants and class schema fields."""

        if not self._prefix or self._in_class:
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    continue
                name = self._qualified(target.id)
                kind = (
                    "schema-field"
                    if self._in_class
                    else "capacity/constant" if target.id.isupper() else "assignment"
                )
                self.surfaces.add((kind, name))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """Record one annotated module constant or class schema field."""

        if (not self._prefix or self._in_class) and isinstance(node.target, ast.Name):
            name = self._qualified(node.target.id)
            kind = (
                "schema-field"
                if self._in_class
                else "capacity/constant" if node.target.id.isupper() else "assignment"
            )
            self.surfaces.add((kind, name))

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Record a function and visit every statement nested below it."""

        name = self._qualified(node.name)
        kind = (
            "test"
            if self._is_test and node.name.startswith("test_")
            else "method" if self._in_class else "function"
        )
        self.surfaces.add((kind, name))
        self._visit_lexical_body(node.body, prefix=name, in_class=False)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Record a class and visit every statement nested below it."""

        name = self._qualified(node.name)
        kind = "adapter" if node.name.endswith("Adapter") else "class"
        self.surfaces.add((kind, name))
        self._visit_lexical_body(node.body, prefix=name, in_class=True)


def _independent_surfaces(path: str, source: str) -> set[tuple[str, str]]:
    """Return every inventory surface using independent acceptance discovery."""

    if path.endswith(".py"):
        visitor = _IndependentSurfaceVisitor(path)
        visitor.visit(ast.parse(source))
        return visitor.surfaces

    kind = (
        "documentation"
        if path.endswith(".md")
        else (
            "dependency"
            if path in {"pyproject.toml", "uv.lock", ".gitmodules"}
            or path.startswith("third_party/")
            else (
                "configuration"
                if path.endswith((".yaml", ".yml", ".json", ".toml"))
                else "workflow-file"
            )
        )
    )
    surfaces = {(kind, path)}
    if path == "pyproject.toml" and source:
        project = tomllib.loads(source)
        surfaces.update(
            ("dependency", requirement)
            for requirement in project["project"]["dependencies"]
        )
        surfaces.update(
            ("entry-point", f"{name}={target}")
            for name, target in project["project"]["scripts"].items()
        )
    return surfaces


def _git_blob_text(blob_ids: set[str]) -> dict[str, str]:
    """Read Git blobs in one batch for independent historical discovery."""

    ordered = sorted(blob_ids)
    process = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        check=True,
        input="".join(f"{blob}\n" for blob in ordered).encode(),
        capture_output=True,
    )
    output = process.stdout
    offset = 0
    sources: dict[str, str] = {}
    for requested in ordered:
        header_end = output.index(b"\n", offset)
        object_id, object_type, raw_size = output[offset:header_end].split()
        assert object_id.decode() == requested
        assert object_type == b"blob"
        size = int(raw_size)
        content_start = header_end + 1
        content_end = content_start + size
        sources[requested] = output[content_start:content_end].decode()
        assert output[content_end : content_end + 1] == b"\n"
        offset = content_end + 1
    assert offset == len(output)
    return sources


def _independent_zero_residue_rows() -> set[tuple[str, ...]]:
    """Build the exact historical/current inventory without generator helpers."""

    scope_paths = _scope_paths()
    commits = [
        HISTORY_BASE,
        *_git(
            "rev-list",
            "--topo-order",
            "--reverse",
            f"{HISTORY_BASE}..HEAD",
        ).splitlines(),
    ]
    trees: list[tuple[str, list[tuple[str, str | None]]]] = []
    blob_ids: set[str] = set()
    for commit in commits:
        raw_tree = subprocess.run(
            ["git", "ls-tree", "-r", "-z", commit],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
        entries: list[tuple[str, str | None]] = []
        for raw_row in raw_tree.split(b"\0"):
            if not raw_row:
                continue
            metadata, raw_path = raw_row.split(b"\t", 1)
            path = raw_path.decode()
            if path not in scope_paths:
                continue
            mode, _, raw_blob = metadata.split()
            blob = None if mode == b"160000" else raw_blob.decode()
            entries.append((path, blob))
            if blob is not None:
                blob_ids.add(blob)
        trees.append((commit, entries))

    sources = _git_blob_text(blob_ids)
    parsed: dict[tuple[str, str | None], set[tuple[str, str]]] = {}
    occurrences: dict[tuple[str, str, str], list[str]] = {}
    for commit, entries in trees:
        for path, blob in entries:
            cache_key = path, blob
            if cache_key not in parsed:
                parsed[cache_key] = _independent_surfaces(
                    path, "" if blob is None else sources[blob]
                )
            for kind, name in parsed[cache_key]:
                occurrences.setdefault((path, kind, name), []).append(commit)

    tracked = set(_git("ls-files").splitlines())
    current: set[tuple[str, str, str]] = set()
    for path in sorted(scope_paths & tracked):
        absolute = ROOT / path
        if not absolute.exists():
            continue
        source = "" if absolute.is_dir() else absolute.read_text(encoding="utf-8")
        for kind, name in _independent_surfaces(path, source):
            key = path, kind, name
            current.add(key)
            occurrences.setdefault(key, []).append("issue-239")

    def short(commit: str) -> str:
        return commit if commit == "issue-239" else commit[:12]

    return {
        (
            path,
            kind,
            name,
            short(found[0]),
            short(found[-1]),
            (
                "canonical — sole current owner"
                if (path, kind, name) in current
                else "deleted — physically absent"
            ),
        )
        for (path, kind, name), found in occurrences.items()
    }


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

    assert architecture.HISTORY_BASE == HISTORY_BASE
    rows = _table_rows(architecture.render(), "## Complete zero-residue inventory")
    expected_paths = _scope_paths()
    reported_paths = {row[0] for row in rows}

    assert reported_paths == expected_paths
    assert {
        "src/hanabi_live/cli.py",
        "src/hanabi_live/config.py",
        "src/hanabi_live/control_api.py",
        "src/hanabi_live/single_game.py",
        "src/obl/obl_train/constraints/adaptive.py",
        "src/obl/obl_train/production_step.py",
        "src/obl/obl_train/wrappers.py",
        "tests/hanabi_live/test_config.py",
        "tests/hanabi_live/test_persistent_single_game.py",
        "tests/obl/obl_train/constraints/test_adaptive_training_wiring.py",
        "tests/obl/obl_train/test_production_step.py",
    } <= reported_paths
    assert {
        "tests/test_h_group_issue_228_evidence.py",
        "tests/test_h_group_issue_239_acceptance.py",
        "tests/test_hsm_free_workflows.py",
    } <= reported_paths
    assert {
        (
            "tests/obl/obl_train/conventions/test_configuration_routes.py",
            "test",
            "test_h_group_contract_documents_final_cutover_and_cpu_gate",
        ),
        (
            "tests/obl/obl_train/conventions/test_configuration_routes.py",
            "test",
            "test_h_group_contract_documents_unified_profiler_resource_handoff",
        ),
    } <= {
        (row[0], row[1], row[2])
        for row in rows
        if row[-1] == "deleted — physically absent"
    }
    assert any(
        row[:3]
        == [
            "scripts/generate_h_group_issue_239_architecture_record.py",
            "capacity/constant",
            "FORMER_GIANTS",
        ]
        and row[-1].startswith("deleted —")
        for row in rows
    )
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


def test_zero_residue_inventory_exactly_matches_every_historical_and_current_surface() -> (
    None
):
    """Every statement container contributes to the exact inventory surface."""

    rows = _table_rows(architecture.render(), "## Complete zero-residue inventory")
    reported = {tuple(row) for row in rows}

    assert reported == _independent_zero_residue_rows()
    current_imports = {
        (path, kind, surface, last, disposition)
        for path, kind, surface, _, last, disposition in reported
        if kind == "import"
    }
    assert (
        "src/obl/obl_train/train.py",
        "import",
        "make_train:obl.obl_train.conventions.h_group:HGroupRuntime",
        "issue-239",
        "canonical — sole current owner",
    ) in current_imports
    assert {
        (
            "src/obl/obl_train/conventions/h_group/training.py",
            "import",
            "jaxmarl.environments.multi_agent_env:MultiAgentEnv",
            "issue-239",
            "canonical — sole current owner",
        ),
        (
            "src/obl/obl_train/conventions/h_group/training.py",
            "import",
            ".wrapper:HGroupWrapper",
            "issue-239",
            "canonical — sole current owner",
        ),
    } <= current_imports


def test_former_owner_inventory_exactly_matches_history_packages_and_dependencies() -> (
    None
):
    """Every historical owner has cohesive current ownership or deletion."""

    scope_paths = _scope_paths()
    production_paths = {
        path for path in scope_paths if path.startswith("src/") and path.endswith(".py")
    }
    packages = {
        parent.as_posix()
        for path in production_paths
        for parent in Path(path).parents
        if parent.as_posix().startswith("src/")
    }
    expected = {
        *(f"file:{path}" for path in scope_paths),
        *(f"package:{path}" for path in packages),
        *(f"dependency:{requirement}" for requirement in _historical_dependencies()),
        "dependency:third_party/hanabi-live",
        "dependency:third_party/willflame-bot",
    }

    rows = _table_rows(architecture.render(), "## Former giant-owner disposition")
    reported = {row[0] for row in rows}
    assert reported == expected
    assert {
        "file:src/hanabi_live/config.py",
        "file:src/hanabi_live/single_game.py",
        "file:src/obl/obl_train/production_step.py",
        "package:src/hanabi_live",
        "package:src/obl/obl_train",
    } <= reported
    assert all(row[-1].startswith(("canonical —", "deleted —")) for row in rows)
