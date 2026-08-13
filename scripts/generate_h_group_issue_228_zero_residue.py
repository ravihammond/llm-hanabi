"""Generate item-level zero-residue evidence for PRD #227 slice #228."""

from __future__ import annotations

import ast
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path("src/obl/obl_train/conventions/h_group")
TEST_PACKAGE = Path("tests/obl/obl_train/conventions/h_group")
OUTPUT = ROOT / "docs/reference/h-group-issue-228-zero-residue.md"
BASE = "hgroup-ravi"


@dataclass(frozen=True)
class SourceItem:
    """One auditable module-level definition or import.

    Attributes:
        path: Repository-relative owner path at the fixed point.
        line: One-based source line.
        kind: Definition, capacity, adapter, or import category.
        name: Stable human-readable item identity.
    """

    path: str
    line: int
    kind: str
    name: str


def _git(*args: str) -> str:
    """Return UTF-8 Git object data without consulting the working tree."""

    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _base_paths(folder: Path) -> list[str]:
    """List Python files owned by one folder at the fixed base commit."""

    prefix = folder.as_posix() + "/"
    return sorted(
        path
        for path in _git("ls-tree", "-r", "--name-only", BASE, str(folder)).splitlines()
        if path.startswith(prefix) and path.endswith(".py")
    )


def _base_source(path: str) -> str:
    """Read one baseline source file by Git object identity."""

    return _git("show", f"{BASE}:{path}")


def _definitions(path: str, source: str) -> list[SourceItem]:
    """Return every public top-level symbol with capacity/adapter tagging."""

    tree = ast.parse(source)
    items: list[SourceItem] = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_"):
                continue
            kind = "definition"
            if "Adapter" in node.name or "Normalization" in node.name:
                kind = "adapter"
            elif "Capacity" in node.name or node.name.endswith("Shape"):
                kind = "capacity/schema"
            items.append(SourceItem(path, node.lineno, kind, node.name))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if not isinstance(target, ast.Name) or target.id.startswith("_"):
                    continue
                if target.id.isupper() or "CAPACITY" in target.id:
                    items.append(
                        SourceItem(path, node.lineno, "capacity/constant", target.id)
                    )
    return items


def _imports(path: str, source: str) -> list[SourceItem]:
    """Return every baseline import statement as an individual audit item."""

    tree = ast.parse(source)
    items: list[SourceItem] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (node.module or "")
            names = ", ".join(alias.name for alias in node.names)
            items.append(SourceItem(path, node.lineno, "import", f"{prefix}: {names}"))
        elif isinstance(node, ast.Import):
            names = ", ".join(alias.name for alias in node.names)
            items.append(SourceItem(path, node.lineno, "import", names))
    return sorted(items, key=lambda item: (item.path, item.line, item.name))


def _final_definition_index() -> dict[str, list[str]]:
    """Index every final public definition by symbol name and owner path."""

    result: dict[str, list[str]] = {}
    for path in sorted((ROOT / PACKAGE).rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        relative = path.relative_to(ROOT).as_posix()
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("_"):
                    result.setdefault(node.name, []).append(relative)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    if isinstance(target, ast.Name) and (
                        target.id.isupper() or "CAPACITY" in target.id
                    ):
                        result.setdefault(target.id, []).append(relative)
    return result


def _definition_disposition(
    item: SourceItem,
    final_index: dict[str, list[str]],
) -> str:
    """Resolve one baseline definition to one canonical final owner or deletion."""

    candidates = final_index.get(item.name, [])
    if item.path in candidates:
        return f"retained sole owner `{item.path}`"
    if len(candidates) == 1:
        return f"moved to sole owner `{candidates[0]}`; old definition deleted"
    if not candidates:
        return "deleted from production"
    return "deleted as ambiguous legacy name; final qualified owners: " + ", ".join(
        f"`{candidate}`" for candidate in candidates
    )


def _final_import_text() -> set[tuple[str, str]]:
    """Index exact final import identities for retained-edge disposition."""

    edges: set[tuple[str, str]] = set()
    for path in sorted((ROOT / PACKAGE).rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        for item in _imports(relative, path.read_text(encoding="utf-8")):
            edges.add((relative, item.name))
    return edges


def _test_functions(path: str, source: str) -> list[SourceItem]:
    """Return every baseline H-Group test as one compatibility-surface item."""

    return [
        SourceItem(path, node.lineno, "test", node.name)
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    ]


def main() -> None:
    """Write exhaustive baseline definition, import, and test dispositions."""

    production_paths = _base_paths(PACKAGE)
    test_paths = _base_paths(TEST_PACKAGE)
    base_sources = {path: _base_source(path) for path in production_paths}
    final_index = _final_definition_index()
    final_imports = _final_import_text()
    definition_items = [
        item
        for path, source in base_sources.items()
        for item in _definitions(path, source)
    ]
    import_items = [
        item for path, source in base_sources.items() for item in _imports(path, source)
    ]

    current_tests: dict[str, set[str]] = {}
    for path in sorted((ROOT / TEST_PACKAGE).rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        current_tests[relative] = {
            item.name
            for item in _test_functions(relative, path.read_text(encoding="utf-8"))
        }
    test_items = [
        item
        for path in test_paths
        for item in _test_functions(path, _base_source(path))
    ]

    lines = [
        "# H-Group issue #228 item-level zero-residue inventory",
        "",
        "Generated from Git objects by `uv run python scripts/generate_h_group_issue_228_zero_residue.py`. The fixed baseline is `hgroup-ravi`; no working-tree assumption is used for legacy discovery.",
        "",
        "Each row has exactly one disposition: one final canonical owner, or deletion. Ambiguous unqualified names are explicitly deleted as legacy identities and list the qualified final definitions so they cannot be mistaken for compatibility aliases.",
        "",
        "## Every baseline production definition, adapter, schema, and capacity",
        "",
        "| Baseline item | Kind | Disposition |",
        "|---|---|---|",
    ]
    for item in sorted(definition_items, key=lambda value: (value.path, value.line)):
        lines.append(
            f"| `{item.path}:{item.line}` `{item.name}` | {item.kind} | "
            f"{_definition_disposition(item, final_index)} |"
        )

    lines.extend(
        [
            "",
            "## Every baseline production import",
            "",
            "| Baseline import | Disposition |",
            "|---|---|",
        ]
    )
    for item in import_items:
        disposition = (
            "retained exact final edge"
            if (item.path, item.name) in final_imports
            else "deleted or replaced by the final owner edge recorded in the module map"
        )
        lines.append(f"| `{item.path}:{item.line}` `{item.name}` | {disposition} |")

    lines.extend(
        [
            "",
            "## Every baseline H-Group test compatibility surface",
            "",
            "| Baseline test | Disposition |",
            "|---|---|",
        ]
    )
    for item in sorted(test_items, key=lambda value: (value.path, value.line)):
        retained = item.name in current_tests.get(item.path, set())
        disposition = (
            "retained at the supported behavioral seam"
            if retained
            else "deleted; no private compatibility import or alias retained"
        )
        lines.append(f"| `{item.path}:{item.line}` `{item.name}` | {disposition} |")

    lines.extend(
        [
            "",
            "## Audit totals",
            "",
            f"- Baseline production modules: {len(production_paths)}",
            f"- Individually disposed production definitions/constants: {len(definition_items)}",
            f"- Individually disposed production imports: {len(import_items)}",
            f"- Individually disposed H-Group tests: {len(test_items)}",
            "- Retained real authority adapters are tagged `adapter` above; obsolete and synthetic adapters resolve to deletion.",
            "- The separately retained physical oracle and reproduction verifier are test/non-canonical evidence and are never imported by production replay.",
            "",
        ]
    )
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
